from __future__ import annotations

import hashlib
import inspect
import io
import json
import logging
import math
import re
import sqlite3
import tarfile
import uuid
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from app.config import Settings
from app.exporter import (
    annotate_latest_readouts,
    flatten_study,
    normalize_date_sort_key,
    readout_rank_key,
    to_csv_bytes,
    to_xlsx_bytes,
    trial_group_key,
)
from app.graph import extraction_graph
from app.ocr import parse_pdf_cached
from app.planner import generate_extraction_plan, sanitize_plan
from app.schemas import ExtractionPlan, HarmonizedStudy, ReadoutType
from app.semantic_router import route_study_types

logger = logging.getLogger("clinical_extract_api")

WatchSource = Literal["pubmed", "europe_pmc", "clinicaltrials", "local_folder"]
ReadoutPolicy = Literal["all", "latest_only", "primary_only"]
ScreeningConsensus = Literal["majority", "unanimous", "any"]
DiscoveredStatus = Literal[
    "extracted",
    "queued_abstract_only",
    "queued_for_extraction",
    "pending_screening",
    "screened_out",
    "superseded_readout",
    "failed",
]
StudyCategory = Literal[
    "clinical_trial_readout",
    "clinical_trial_registry",
    "subgroup_or_exploratory_readout",
    "translational_or_correlative",
    "review_or_meta_analysis",
    "health_economics_or_cea",
    "preclinical_or_animal",
    "behavioral_or_non_drug",
    "protocol_only",
    "wrong_indication_or_biomarker",
    "other_irrelevant",
]

PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EUROPE_PMC_FULLTEXT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
NCBI_PMC_OA_URL = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"
OPENALEX_DOI_URL = "https://api.openalex.org/works/https://doi.org/{doi}"
CTGOV_STUDIES_URL = "https://clinicaltrials.gov/api/v2/studies"

_NCT_RE = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)

WATCH_QUERY_PROMPT = """\
You are a clinical literature search specialist. Given a plain-English clinical indication/setting
(e.g., "first-line HER2-positive metastatic breast cancer"), generate clean, high-precision search parameters
for finding clinical trial publications on Europe PMC / PubMed and ClinicalTrials.gov.

Rules:
- `literature_query`: Concise boolean search string using ONLY plain quoted phrases, parentheses, AND, and OR.
  NEVER use PubMed bracket tags like `[MeSH Terms]`, `[Publication Type]`, or `[tiab]` — those break Europe PMC and ClinicalTrials.gov!
  Keep it to 3 focused clauses max (avoid over-constraining with 4-5 AND clauses that miss landmark trials like CLEOPATRA whose abstract says "no previous chemotherapy" instead of "first-line"). Example:
  `("HER2-positive" OR "HER2+") AND ("metastatic breast cancer" OR "advanced breast cancer") AND ("first-line" OR "previously untreated" OR "no previous" OR "phase 3" OR "randomized")`
- `ctgov_condition`: Standard ClinicalTrials.gov disease/condition name without extra line-of-therapy words that cause zero matches (e.g., "HER2-Positive Breast Cancer", NOT "First-Line HER2-Positive Metastatic Breast Cancer").
- `ctgov_intervention`: Optional drug class if specifically mentioned by the user, otherwise null.
- `extraction_question`: A reusable research question covering the key baseline biomarkers, covariates,
  efficacy endpoints (including HRs/landmark rates if relevant), and drug-class AEs for this indication.
"""

_PUBMED_TAG_RE = re.compile(r"\[[^\]]+\]")
_TRIAL_TERM_RE = re.compile(
    r"\b(phase\s*(?:1|2|3|i|ii|iii)|randomi[sz]ed|clinical\s+trial|placebo|open-label|double-blind)\b",
    re.IGNORECASE,
)
_DEFAULT_TRIAL_CLAUSE = '("phase 2" OR "phase 3" OR "phase II" OR "phase III" OR "randomized" OR "clinical trial")'


def _strip_pubmed_tags(query: str) -> str:
    """Remove PubMed-only field tags like [MeSH Terms] or [Publication Type] for Europe PMC / CT.gov."""
    cleaned = _PUBMED_TAG_RE.sub("", query)
    return re.sub(r"\s+", " ", cleaned).strip()


def _ensure_clinical_trial_clause(query: str) -> str:
    """Ensure indication-generated queries filter for clinical trials rather than preclinical/review papers."""
    cleaned = _strip_pubmed_tags(query)
    if not cleaned:
        return cleaned
    if _TRIAL_TERM_RE.search(cleaned):
        return cleaned
    return f"({cleaned}) AND {_DEFAULT_TRIAL_CLAUSE}"


_EPMC_FIELD_QUALIFIER_RE = re.compile(
    r"\b(?:TITLE_ABS|TITLE|ABSTRACT|PUB_TYPE|OPEN_ACCESS|FIRST_PDATE):",
)
_EPMC_TERM_RE = re.compile(r'"[^"]+"|(?:(?<!:)\b(?!AND\b|OR\b|NOT\b)[A-Za-z0-9][A-Za-z0-9_+-]*)')
_EPMC_EXCLUSION_CLAUSE = (
    'NOT (SRC:PPR OR PUB_TYPE:"Review" OR PUB_TYPE:"Systematic Review" OR PUB_TYPE:"Meta-Analysis" '
    'OR TITLE:"systematic review" OR TITLE:"meta-analysis" OR TITLE:"cost-effectiveness" '
    'OR TITLE:"xenograft" OR TITLE:"study protocol" OR TITLE:"trial protocol")'
)
_PUBMED_CLINICAL_TRIAL_FILTER = (
    '("Clinical Trial"[pt] OR "Randomized Controlled Trial"[pt] '
    'OR "Clinical Trial, Phase II"[pt] OR "Clinical Trial, Phase III"[pt] OR "Clinical Trial, Phase IV"[pt]) '
    'NOT ("Review"[pt] OR "Systematic Review"[pt] OR "Meta-Analysis"[pt] '
    'OR "Editorial"[pt] OR "Comment"[pt] OR "Letter"[pt] OR ("Animals"[mh] NOT "Humans"[mh]))'
)


def _scope_query_to_title_abs(query: str) -> str:
    """Scope bare/quoted query terms to Europe PMC TITLE_ABS so passing full-text citations don't match."""
    cleaned = _strip_pubmed_tags(query)
    if not cleaned or _EPMC_FIELD_QUALIFIER_RE.search(cleaned):
        return cleaned
    return _EPMC_TERM_RE.sub(lambda m: f"TITLE_ABS:{m.group(0)}", cleaned)


SCREENING_PROMPT = """\
You are a clinical oncology literature triage specialist screening candidate publications and trial records
for an interventional clinical trial evidence database.

Given a TARGET INDICATION and a candidate record (title, journal, publication date, source, NCT ID, abstract),
decide whether it is an eligible clinical trial readout (or relevant interventional CT.gov trial record) AND
classify which trial readout it represents.

ACCEPT (`is_relevant = true`) ONLY if the record is:
- An interventional therapeutic clinical trial readout (Phase 1b/2/3/4, randomized or single-arm) reporting
  clinical efficacy and/or safety outcomes for drug/biologic regimens in the TARGET indication, biomarker status,
  and clinical setting (e.g., primary PFS/ORR readout, interim OS readout, updated follow-up, final OS analysis,
  end-of-study analysis, or a clinical efficacy/safety subgroup readout of an eligible trial).
- OR a ClinicalTrials.gov interventional trial record (`source: clinicaltrials`) matching the target indication,
  biomarker, and setting.

REJECT (`is_relevant = false`) if the record is ANY of:
1. Wrong cancer type / disease (e.g., colorectal cancer, gastric cancer when target is breast cancer) -> `wrong_indication_or_biomarker`
2. Wrong biomarker polarity or incompatible disease stage/setting — CHECK CAREFULLY: e.g., HER2-negative / HER2-low / TNBC MUST be rejected when target is HER2-positive; early-stage / adjuvant / neoadjuvant / localized MUST be rejected when target is metastatic/advanced first-line -> `wrong_indication_or_biomarker`
3. Preclinical, animal, mouse xenograft, in-vitro, or nanoparticle formulation study -> `preclinical_or_animal`
4. Systematic review, meta-analysis, network meta-analysis, narrative review, editorial, or commentary -> `review_or_meta_analysis`
5. Cost-effectiveness analysis (CEA), Markov model, budget impact, or health-economics modeling -> `health_economics_or_cea`
6. Behavioral, physical activity, exercise, diet, psychosocial, or supportive-care / toxicity-prevention trials (e.g., preventing hand-foot syndrome, neuropathy, nausea, mucositis, alopecia, or fatigue rather than testing anticancer efficacy) -> `behavioral_or_non_drug`
7. Study protocol / trial-in-progress publication with no efficacy or safety results yet -> `protocol_only`
8. Pure translational, spatial transcriptomics, single-cell, or biomarker correlative sub-study (e.g., small biopsy cohort) without main clinical trial efficacy/safety outcomes -> `translational_or_correlative`

Readout classification rules (when relevant):
- `primary_analysis`: Primary endpoint readout (e.g., primary PFS or primary ORR analysis).
- `interim_analysis`: Planned interim analysis (e.g., interim OS analysis).
- `updated_followup`: Updated multi-year follow-up efficacy/safety readout.
- `final_os_analysis`: Prespecified final overall survival analysis.
- `end_of_study`: End-of-study / long-term final closeout analysis (e.g., 8-year follow-up).
- `subgroup_or_exploratory`: Post-hoc, regional, elderly, Asian, or biomarker subgroup analysis of a trial.
- `unspecified`: Cannot be determined (e.g., CT.gov registry record without readout stage).
- Extract `trial_name` (e.g., "CLEOPATRA", "PERUSE", "PUFFIN", "DESTINY-Breast09") and `nct_id` ("NCT########") if present.
- Extract `readout_label` as a concise phrase (e.g., "Final OS analysis (50-mo follow-up)").
- Extract `median_followup_months` if explicitly reported in the abstract (convert years to months only if clearly stated, e.g., 5 years -> 60.0).
"""


class JudgeVote(BaseModel):
    model: str
    is_relevant: bool
    study_category: StudyCategory
    readout_type: ReadoutType = "unspecified"
    rejection_reason: str | None = None
    trial_name: str | None = None
    nct_id: str | None = None
    readout_label: str | None = None
    median_followup_months: float | None = None


class StudyScreeningDecision(BaseModel):
    is_relevant: bool
    study_category: StudyCategory
    rejection_reason: str | None = None
    trial_name: str | None = None
    nct_id: str | None = None
    readout_type: ReadoutType = "unspecified"
    readout_label: str | None = None
    median_followup_months: float | None = None


_TFIDF_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "between", "by", "can", "compared",
        "for", "from", "had", "has", "have", "in", "into", "is", "it", "its", "may", "no", "not",
        "of", "on", "or", "our", "patients", "results", "study", "that", "the", "their", "there",
        "these", "this", "to", "trial", "using", "was", "we", "were", "who", "with",
    }
)
_TFIDF_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[+-][a-z0-9]+)*[+-]?")

_STAGE0_TITLE_RULES: list[tuple[re.Pattern[str], StudyCategory, str]] = [
    (
        re.compile(r"\b(systematic review|meta-analysis|scoping review|umbrella review|narrative review)\b", re.IGNORECASE),
        "review_or_meta_analysis",
        "Systematic review or meta-analysis (title match)",
    ),
    (
        re.compile(r"\b(cost-effectiveness|cost-utility|budget impact|markov model|economic evaluation)\b", re.IGNORECASE),
        "health_economics_or_cea",
        "Cost-effectiveness / health-economics analysis (title match)",
    ),
    (
        re.compile(r"\b(study protocol|trial protocol|protocol for a)\b", re.IGNORECASE),
        "protocol_only",
        "Study protocol without clinical results (title match)",
    ),
    (
        re.compile(
            r"\b(physical activity intervention|exercise intervention|yoga intervention|mindfulness intervention)\b",
            re.IGNORECASE,
        ),
        "behavioral_or_non_drug",
        "Non-drug behavioral or exercise intervention (title match)",
    ),
    (
        re.compile(
            r"(?:\b(?:induced|chemotherapy-induced)\s+(?:hand-foot syndrome|palmar-plantar erythrodysesthesia|peripheral neuropathy|nausea|vomiting|alopecia|oral mucositis|mucositis)\b"
            r"|\b(?:prevention|prophylaxis|management|treatment|effect\s+of\s+.{2,40}\s+on)\s+(?:.{0,30}\s+)?(?:hand-foot syndrome|palmar-plantar erythrodysesthesia|chemotherapy-induced nausea|chemotherapy-induced peripheral neuropathy|oral mucositis|scalp cooling|cancer-related fatigue|lymphedema)\b)",
            re.IGNORECASE,
        ),
        "behavioral_or_non_drug",
        "Supportive-care / toxicity-management trial rather than anticancer efficacy trial (title match)",
    ),
]
_STAGE0_PRECLINICAL_RE = re.compile(
    r"\b(xenograft|murine model|mouse model|nude mice|cell line|in vitro|nanoencapsulated|nanoparticle)\b",
    re.IGNORECASE,
)
_STAGE0_HUMAN_TRIAL_RE = re.compile(
    r"\b(phase\s*(?:1b|2|3|4|ib|ii|iii|iv)|nct\d{8}|patients were randomi[sz]ed)\b",
    re.IGNORECASE,
)

# Indication-agnostic biomarker polarity & disease-stage patterns for Stage-0 eligibility guardrails
_BIOMARKER_ALIASES: dict[str, str] = {
    "her2": "her2",
    "her-2": "her2",
    "her2/neu": "her2",
    "erbb2": "her2",
    "human epidermal growth factor receptor 2": "her2",
    "hr": "hr",
    "hormone receptor": "hr",
    "er": "hr",
    "estrogen receptor": "hr",
    "egfr": "egfr",
    "alk": "alk",
    "ros1": "ros1",
    "kras": "kras",
    "braf": "braf",
    "brca": "brca",
    "brca1": "brca",
    "brca2": "brca",
    "brca1/2": "brca",
    "pd-l1": "pdl1",
    "pdl1": "pdl1",
    "pik3ca": "pik3ca",
    "ntrk": "ntrk",
    "flt3": "flt3",
    "idh1": "idh1",
    "idh2": "idh2",
    "cldn18.2": "cldn18.2",
    "cd20": "cd20",
    "bcma": "bcma",
}
_GENERIC_BIOMARKER_STOPWORDS = frozenset(
    {
        "node",
        "nodes",
        "lymph",
        "margin",
        "margins",
        "stage",
        "line",
        "arm",
        "phase",
        "grade",
        "high",
        "low",
        "non",
        "post",
        "pre",
        "anti",
        "multi",
        "double",
        "single",
        "open",
        "placebo",
        "first",
        "second",
        "third",
        "triple",
        "treatment",
        "therapy",
    }
)
_GENERIC_BIOMARKER_POLARITY_RE = re.compile(
    r"\b(?P<marker>human\s+epidermal\s+growth\s+factor\s+receptor\s*2|hormone\s+receptor|estrogen\s+receptor|"
    r"[a-z][a-z0-9./-]{1,14})[\s-]*"
    r"(?P<pol>positive|negative|pos|neg|mutant|mutated|mutation|altered|amplified|fusion[\s-]*positive|"
    r"wild[\s-]*type|wt|low|zero|\+|-(?!\w))(?!\w)",
    re.IGNORECASE,
)
_TNBC_RE = re.compile(r"\b(triple[\s-]*negative|tnbc)\b", re.IGNORECASE)
_MSI_HIGH_RE = re.compile(r"\b(msi[\s-]*h|msi[\s-]*high|dmmr|mismatch\s+repair[\s-]*deficient)\b", re.IGNORECASE)
_MSI_LOW_RE = re.compile(r"\b(mss|pmmr|microsatellite\s+stable|mismatch\s+repair[\s-]*proficient)\b", re.IGNORECASE)
_METASTATIC_RE = re.compile(
    r"\b(metastatic|stage\s*(?:iv|4)|unresectable|locally\s+advanced|advanced\s+(?:or\s+metastatic\s+)?(?:breast|lung|nsclc|colorectal|solid|cancer|disease|tumor|tumour)|mbc|first[\s-]*line|front[\s-]*line|1l)\b",
    re.IGNORECASE,
)
_EARLY_STAGE_RE = re.compile(
    r"(?:\bearly[\s-]*(?:stage\s+)?(?:breast|lung|nsclc|colon|colorectal)?\s*cancer\b|\bearly[\s-]*stage\b|\bneoadjuvant\b|(?<!after\s)(?<!post-)(?<!post\s)(?<!prior\s)\badjuvant\b|\bpreoperative\b|\boperable\b|\bresectable\b|\blocali[sz]ed\b)",
    re.IGNORECASE,
)


def extract_biomarker_polarities(text: str) -> dict[str, set[str]]:
    """Extract canonical biomarker polarities ('pos' / 'neg') from any oncology indication or trial title."""
    polarities: dict[str, set[str]] = {}
    if not text:
        return polarities

    if _TNBC_RE.search(text):
        polarities.setdefault("her2", set()).add("neg")
        polarities.setdefault("hr", set()).add("neg")
    if _MSI_HIGH_RE.search(text):
        polarities.setdefault("msi", set()).add("pos")
    if _MSI_LOW_RE.search(text):
        polarities.setdefault("msi", set()).add("neg")

    for match in _GENERIC_BIOMARKER_POLARITY_RE.finditer(text):
        raw_marker = re.sub(r"\s+", " ", match.group("marker").strip().lower()).rstrip("-")
        if raw_marker in _GENERIC_BIOMARKER_STOPWORDS or len(raw_marker) < 2:
            continue
        canonical = _BIOMARKER_ALIASES.get(raw_marker)
        if canonical is None:
            # Allow any novel molecular marker token (e.g. fgfr2, trop2, nectin-4, met) containing a digit or >=3 letters
            if not (any(ch.isdigit() for ch in raw_marker) or (raw_marker.isalpha() and len(raw_marker) >= 3)):
                continue
            canonical = raw_marker.replace("-", "")
        pol_raw = re.sub(r"\s+", " ", match.group("pol").strip().lower())
        if pol_raw in {"positive", "pos", "+", "mutant", "mutated", "mutation", "altered", "amplified"} or pol_raw.startswith("fusion"):
            polarities.setdefault(canonical, set()).add("pos")
        elif pol_raw in {"negative", "neg", "-", "low", "zero", "wt"} or pol_raw.startswith("wild"):
            polarities.setdefault(canonical, set()).add("neg")
    return polarities


def _check_indication_contradictions(title: str, target_indication: str) -> tuple[StudyCategory, str] | None:
    """Catch unambiguous biomarker polarity or early-vs-metastatic setting contradictions for any indication."""
    if not title or not target_indication:
        return None

    target_pols = extract_biomarker_polarities(target_indication)
    title_pols = extract_biomarker_polarities(title)
    for marker, t_set in target_pols.items():
        c_set = title_pols.get(marker)
        if not c_set or len(t_set) != 1 or len(c_set) != 1:
            continue
        t_val = next(iter(t_set))
        c_val = next(iter(c_set))
        if t_val != c_val:
            want_lbl = "positive/mutant" if t_val == "pos" else "negative/wild-type"
            got_lbl = "positive/mutant" if c_val == "pos" else "negative/wild-type"
            return (
                "wrong_indication_or_biomarker",
                f"[Stage-0 biomarker guard] Title specifies {marker.upper()} {got_lbl}, contradicting {marker.upper()} {want_lbl} target",
            )

    t_met = bool(_METASTATIC_RE.search(target_indication))
    t_early = bool(_EARLY_STAGE_RE.search(target_indication))
    c_met = bool(_METASTATIC_RE.search(title))
    c_early = bool(_EARLY_STAGE_RE.search(title))
    if t_met and not t_early and c_early and not c_met:
        return (
            "wrong_indication_or_biomarker",
            "[Stage-0 stage guard] Title specifies early-stage/adjuvant/neoadjuvant setting, contradicting metastatic/advanced target",
        )
    return None


def _tokenize_tfidf(text: str) -> list[str]:
    """Tokenize biomedical text into unigrams + bigrams preserving clinical markers like her2+."""
    unigrams = [
        tok
        for tok in _TFIDF_TOKEN_RE.findall(text.lower())
        if len(tok) >= 2 and tok not in _TFIDF_STOPWORDS
    ]
    bigrams = [f"{unigrams[i]}_{unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


def compute_tfidf_cosine_scores(query_text: str, docs: list[str]) -> list[float]:
    """Compute pure-Python TF-IDF cosine similarity of `query_text` against each document in `docs`."""
    if not docs:
        return []
    q_tokens = _tokenize_tfidf(query_text)
    if not q_tokens:
        return [1.0] * len(docs)

    doc_tokens_list = [_tokenize_tfidf(d) for d in docs]
    all_token_lists = [q_tokens, *doc_tokens_list]
    n_total = len(all_token_lists)

    df: Counter[str] = Counter()
    for toks in all_token_lists:
        for term in set(toks):
            df[term] += 1

    def _tfidf_vec(toks: list[str]) -> tuple[dict[str, float], float]:
        if not toks:
            return {}, 0.0
        tf = Counter(toks)
        vec: dict[str, float] = {}
        sq_sum = 0.0
        for term, cnt in tf.items():
            idf = math.log((n_total + 1.0) / (df[term] + 1.0)) + 1.0
            w = (1.0 + math.log(cnt)) * idf
            vec[term] = w
            sq_sum += w * w
        return vec, math.sqrt(sq_sum)

    q_vec, q_norm = _tfidf_vec(q_tokens)
    if q_norm == 0.0:
        return [0.0] * len(docs)

    scores: list[float] = []
    for d_toks in doc_tokens_list:
        d_vec, d_norm = _tfidf_vec(d_toks)
        if d_norm == 0.0:
            scores.append(0.0)
            continue
        dot = sum(w * d_vec.get(term, 0.0) for term, w in q_vec.items())
        scores.append(round(dot / (q_norm * d_norm), 4))
    return scores


def prefilter_candidate_rules(
    cand: _CandidateStudy,
    target_indication: str = "",
) -> tuple[StudyCategory, str] | None:
    """Fast Stage-0 deterministic rules rejecting obvious non-trial & wrong-biomarker/stage false positives."""
    if cand.source not in {"pubmed", "europe_pmc", "clinicaltrials"}:
        return None
    title = cand.title or ""
    abstract = cand.abstract or ""
    contradiction = _check_indication_contradictions(title, target_indication)
    if contradiction is not None:
        return contradiction
    if cand.source not in {"pubmed", "europe_pmc"}:
        return None
    for pattern, category, reason in _STAGE0_TITLE_RULES:
        if pattern.search(title):
            return category, f"[Stage-0 rule] {reason}"
    if _STAGE0_PRECLINICAL_RE.search(title) and not _STAGE0_HUMAN_TRIAL_RE.search(f"{title} {abstract}"):
        return "preclinical_or_animal", "[Stage-0 rule] Preclinical / xenograft / formulation study (title match)"
    return None


def score_and_prefilter_candidates(
    candidates: list[_CandidateStudy],
    target_indication: str,
    clinical_trials_only: bool = True,
    min_tfidf_score: float = 0.05,
) -> tuple[list[_CandidateStudy], list[_CandidateStudy]]:
    """Score candidates by TF-IDF cosine similarity vs `target_indication`, drop Stage-0 rejects, and rank survivors."""
    if not candidates:
        return [], []

    # Weight title 2x relative to abstract for sharper topic matching
    docs = [f"{c.title or ''} {c.title or ''} {c.abstract or ''}".strip() for c in candidates]
    scores = compute_tfidf_cosine_scores(target_indication, docs)

    survivors: list[_CandidateStudy] = []
    rejected: list[_CandidateStudy] = []
    for cand, score in zip(candidates, scores, strict=True):
        scored = cand.model_copy(update={"tfidf_score": score})
        if cand.source == "local_folder":
            survivors.append(scored)
            continue

        if clinical_trials_only:
            rule_hit = prefilter_candidate_rules(scored, target_indication=target_indication)
            if rule_hit is not None:
                cat, reason = rule_hit
                rejected.append(scored.model_copy(update={"study_category": cat, "rejection_reason": reason}))
                continue

        # Conservative TF-IDF cutoff: only drop unlinked literature with an actual abstract and near-zero lexical overlap
        if (
            min_tfidf_score > 0.0
            and scored.source in {"pubmed", "europe_pmc"}
            and not scored.nct_id
            and len(scored.abstract or "") >= 40
            and score < min_tfidf_score
        ):
            rejected.append(
                scored.model_copy(
                    update={
                        "study_category": "wrong_indication_or_biomarker",
                        "rejection_reason": (
                            f"[Stage-0 TF-IDF] Low title/abstract similarity ({score:.3f} < {min_tfidf_score:.3f}) "
                            f"to '{target_indication}'"
                        ),
                    }
                )
            )
            continue

        survivors.append(scored)

    # Sort survivors highest TF-IDF similarity first (preserving local_folder ordering at top)
    survivors.sort(key=lambda c: (1 if c.source == "local_folder" else 0, c.tfidf_score or 0.0), reverse=True)
    return survivors, rejected


_PLACEHOLDER_STRINGS = frozenset({"unknown", "none", "n/a", "na", "null", "unspecified", "(none)", "(not provided)"})


def _clean_optional_str(val: str | None) -> str | None:
    if not val:
        return None
    cleaned = val.strip()
    if not cleaned or cleaned.lower() in _PLACEHOLDER_STRINGS:
        return None
    return cleaned


def _normalize_title_key(title: str | None) -> str | None:
    if not title:
        return None
    norm = re.sub(r"[^a-z0-9]+", "", title.lower())
    return norm if len(norm) >= 35 else None


async def screen_candidate_study(
    cand: _CandidateStudy,
    target_indication: str,
    settings: Settings,
    model_name: str | None = None,
    keep_alive: str | int | None = None,
    search_instructions: str | None = None,
) -> StudyScreeningDecision:
    """Screen a candidate study's title/abstract for indication eligibility and readout classification."""
    from app.harmonizer import _call_ollama_structured

    instructions_block = (
        f"\nUSER SEARCH & SCREENING INSTRUCTIONS (MUST FOLLOW STRICTLY):\n{search_instructions.strip()}\n"
        if search_instructions and search_instructions.strip()
        else ""
    )
    user_prompt = (
        f"TARGET INDICATION: {target_indication}\n"
        f"{instructions_block}\n"
        f"CANDIDATE RECORD:\n"
        f"- Source: {cand.source}\n"
        f"- External ID: {cand.external_id}\n"
        f"- NCT ID: {cand.nct_id or '(not provided)'}\n"
        f"- Trial Name Hint: {cand.trial_name or '(not provided)'}\n"
        f"- Publication Date: {cand.pub_date or '(not provided)'}\n"
        f"- Journal: {cand.journal or '(not provided)'}\n"
        f"- Title: {cand.title or '(none)'}\n"
        f"- Abstract:\n{(cand.abstract or '(no abstract available)')[:1800]}\n"
    )
    dec = await _call_ollama_structured(
        SCREENING_PROMPT,
        user_prompt,
        StudyScreeningDecision,
        settings,
        model_name=model_name,
        keep_alive=keep_alive,
        num_ctx=4096,
        num_predict=450,
    )
    return dec.model_copy(
        update={
            "trial_name": _clean_optional_str(dec.trial_name),
            "nct_id": _extract_nct_id(dec.nct_id),
            "readout_label": _clean_optional_str(dec.readout_label),
        }
    )


def _is_consensus_decided(
    yes_votes: int,
    no_votes: int,
    remaining_judges: int,
    total_judges: int,
    consensus: ScreeningConsensus,
) -> bool | None:
    """Return locked True/False outcome if remaining judges cannot change the result, else None."""
    if consensus == "unanimous":
        if no_votes > 0:
            return False
        if remaining_judges == 0:
            return yes_votes > 0
        return None
    if consensus == "any":
        if yes_votes > 0:
            return True
        if remaining_judges == 0:
            return False
        return None
    # majority
    needed = (total_judges // 2) + 1
    if yes_votes >= needed:
        return True
    if yes_votes + remaining_judges < needed:
        return False
    return None


def _aggregate_judge_decisions(
    votes: list[tuple[str, StudyScreeningDecision]],
    consensus: ScreeningConsensus,
) -> tuple[StudyScreeningDecision, list[JudgeVote]]:
    """Combine multi-LLM judge votes into one canonical StudyScreeningDecision + audit vote list."""
    vote_records = [
        JudgeVote(
            model=model,
            is_relevant=dec.is_relevant,
            study_category=dec.study_category,
            readout_type=dec.readout_type,
            rejection_reason=dec.rejection_reason,
            trial_name=_clean_optional_str(dec.trial_name),
            nct_id=_extract_nct_id(dec.nct_id),
            readout_label=_clean_optional_str(dec.readout_label),
            median_followup_months=dec.median_followup_months,
        )
        for model, dec in votes
    ]
    yes_votes = [(m, d) for m, d in votes if d.is_relevant]
    no_votes = [(m, d) for m, d in votes if not d.is_relevant]

    if consensus == "unanimous":
        final_relevant = len(no_votes) == 0 and len(yes_votes) > 0
    elif consensus == "any":
        final_relevant = len(yes_votes) > 0
    else:
        final_relevant = len(yes_votes) > len(no_votes)

    winning = yes_votes if final_relevant else no_votes
    primary_dec = winning[0][1]

    # Backfill nullable structured metadata from other agreeing judges
    trial_name = next((_clean_optional_str(d.trial_name) for _, d in winning if _clean_optional_str(d.trial_name)), None)
    nct_id = next((_extract_nct_id(d.nct_id) for _, d in winning if _extract_nct_id(d.nct_id)), None)
    readout_type = next(
        (d.readout_type for _, d in winning if d.readout_type and d.readout_type != "unspecified"),
        primary_dec.readout_type,
    )
    readout_label = next(
        (_clean_optional_str(d.readout_label) for _, d in winning if _clean_optional_str(d.readout_label)), None
    )
    median_fu = next((d.median_followup_months for _, d in winning if d.median_followup_months is not None), None)

    rejection_reason: str | None = None
    if not final_relevant:
        base_reason = next((d.rejection_reason for _, d in no_votes if d.rejection_reason), None) or (
            f"Screened out ({primary_dec.study_category})"
        )
        if len(votes) > 1:
            rejection_reason = f"[{len(no_votes)}/{len(votes)} reject] {base_reason}"
        else:
            rejection_reason = base_reason

    merged = StudyScreeningDecision(
        is_relevant=final_relevant,
        study_category=primary_dec.study_category,
        rejection_reason=rejection_reason,
        trial_name=trial_name,
        nct_id=nct_id,
        readout_type=readout_type,
        readout_label=readout_label,
        median_followup_months=median_fu,
    )
    return merged, vote_records


class WatchProgressState(BaseModel):
    """Live pipeline progress snapshot exposed to the Web UI while a watch job is running."""

    watch_id: str
    running: bool = False
    operation: str = ""
    phase: str = ""
    current_step: int = 0
    total_steps: int = 0
    current_item: str | None = None
    started_at: str | None = None
    updated_at: str | None = None
    logs: list[str] = Field(default_factory=list)


_WATCH_PROGRESS: dict[str, WatchProgressState] = {}
_WATCH_CANCEL_REQUESTED: set[str] = set()


def get_watch_progress(watch_id: str) -> WatchProgressState:
    return _WATCH_PROGRESS.get(watch_id, WatchProgressState(watch_id=watch_id))


def request_watch_cancel(watch_id: str) -> WatchProgressState:
    """Signal a running watch job to stop gracefully after its current LLM call completes."""
    _WATCH_CANCEL_REQUESTED.add(watch_id)
    prog = get_watch_progress(watch_id)
    if prog.running:
        now = _utc_now()
        prog.phase = "Stopping after current item…"
        prog.updated_at = now
        prog.logs.append(f"[{now[11:19]}] Cancel requested — stopping cleanly after current step…")
    return prog


def is_watch_cancelled(watch_id: str) -> bool:
    return watch_id in _WATCH_CANCEL_REQUESTED


class _WatchProgressTracker:
    def __init__(self, watch_id: str, operation: str) -> None:
        _WATCH_CANCEL_REQUESTED.discard(watch_id)
        now = _utc_now()
        self.state = WatchProgressState(
            watch_id=watch_id,
            running=True,
            operation=operation,
            phase="Starting",
            started_at=now,
            updated_at=now,
            logs=[f"[{now[11:19]}] Started: {operation}"],
        )
        _WATCH_PROGRESS[watch_id] = self.state

    def update(
        self,
        *,
        phase: str | None = None,
        current_step: int | None = None,
        total_steps: int | None = None,
        current_item: str | None = None,
        log: str | None = None,
    ) -> None:
        now = _utc_now()
        if phase is not None:
            self.state.phase = phase
        if current_step is not None:
            self.state.current_step = current_step
        if total_steps is not None:
            self.state.total_steps = total_steps
        if current_item is not None:
            self.state.current_item = current_item
        self.state.updated_at = now
        if log:
            self.state.logs.append(f"[{now[11:19]}] {log}")
            if len(self.state.logs) > 50:
                self.state.logs = self.state.logs[-50:]

    def finish(self, summary: str) -> None:
        now = _utc_now()
        self.state.running = False
        self.state.phase = "Completed"
        self.state.current_item = None
        self.state.updated_at = now
        self.state.logs.append(f"[{now[11:19]}] {summary}")
        if len(self.state.logs) > 50:
            self.state.logs = self.state.logs[-50:]


def _vote_to_decision(v: JudgeVote) -> StudyScreeningDecision:
    return StudyScreeningDecision(
        is_relevant=v.is_relevant,
        study_category=v.study_category,
        rejection_reason=v.rejection_reason,
        trial_name=v.trial_name,
        nct_id=v.nct_id,
        readout_type=v.readout_type,
        readout_label=v.readout_label,
        median_followup_months=v.median_followup_months,
    )


def _decisions_to_vote_records(votes: list[tuple[str, StudyScreeningDecision]]) -> list[JudgeVote]:
    return [
        JudgeVote(
            model=model,
            is_relevant=dec.is_relevant,
            study_category=dec.study_category,
            readout_type=dec.readout_type,
            rejection_reason=dec.rejection_reason,
            trial_name=_clean_optional_str(dec.trial_name),
            nct_id=_extract_nct_id(dec.nct_id),
            readout_label=_clean_optional_str(dec.readout_label),
            median_followup_months=dec.median_followup_months,
        )
        for model, dec in votes
    ]


async def screen_candidates_with_judges(
    candidates: list[_CandidateStudy],
    target_indication: str,
    settings: Settings,
    models: list[str] | None = None,
    consensus: ScreeningConsensus = "majority",
    search_instructions: str | None = None,
    on_progress: Callable[[str, int, int, str | None, str | None], None] | None = None,
    on_vote_saved: Callable[[int, list[JudgeVote]], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> tuple[list[tuple[StudyScreeningDecision | None, list[JudgeVote], bool]], list[str]]:
    """Run 1 or more judge models sequentially (batch-by-model, unloading between models) with consensus.

    Resumable: seeds existing `cand.judge_votes` from prior interrupted runs, skips judges that
    already voted on a candidate, checkpoints every new vote via `on_vote_saved`, and marks each
    returned tuple with `is_final` so undecided candidates remain safely in `pending_screening`
    when cancelled or rate-limited.
    """
    from app.config import parse_model_spec
    from app.harmonizer import unload_ollama_model

    judge_models = list(dict.fromkeys(m.strip() for m in (models or []) if m and m.strip()))
    if not judge_models:
        judge_models = [settings.model_name]

    def _norm_judge_key(m: str) -> tuple[str, str]:
        prov, raw_m = parse_model_spec(m, settings)
        return prov, raw_m.lower()

    n_judges = len(judge_models)
    votes_by_idx: dict[int, list[tuple[str, StudyScreeningDecision]]] = {}
    voted_models_by_idx: dict[int, set[tuple[str, str]]] = {}
    decided: dict[int, bool] = {}

    # Seed any saved partial votes from a prior paused/stopped run
    for i, cand in enumerate(candidates):
        seeded = [(v.model, _vote_to_decision(v)) for v in (cand.judge_votes or [])]
        votes_by_idx[i] = seeded
        voted_set = {_norm_judge_key(v.model) for v in (cand.judge_votes or [])}
        voted_models_by_idx[i] = voted_set
        if seeded:
            remaining = sum(1 for m in judge_models if _norm_judge_key(m) not in voted_set)
            total_eff = len(seeded) + remaining
            yes_n = sum(1 for _, d in seeded if d.is_relevant)
            no_n = len(seeded) - yes_n
            locked = _is_consensus_decided(yes_n, no_n, remaining, total_eff, consensus)
            if locked is not None:
                decided[i] = locked

    errors: list[str] = []
    was_cancelled = False
    judge_aborted = False

    for j_idx, model_name in enumerate(judge_models):
        model_key = _norm_judge_key(model_name)
        pending_indices = [
            i
            for i in range(len(candidates))
            if i not in decided and model_key not in voted_models_by_idx[i]
        ]
        if not pending_indices:
            already_done = all(i in decided for i in range(len(candidates)))
            if on_progress:
                msg = (
                    f"All {len(candidates)} candidate(s) reached consensus — skipping Judge {j_idx + 1} ({model_name})."
                    if already_done
                    else f"Judge {j_idx + 1}/{n_judges} ({model_name}) already voted on all remaining candidates — skipping."
                )
                on_progress(
                    f"Judge {j_idx + 1}/{n_judges}: skipped",
                    len(candidates),
                    len(candidates),
                    None,
                    msg,
                )
            if already_done:
                break
            continue

        if on_progress:
            on_progress(
                f"Judge {j_idx + 1}/{n_judges}: {model_name}",
                0,
                len(pending_indices),
                None,
                f"Loading Judge {j_idx + 1}/{n_judges} ({model_name}) to screen {len(pending_indices)} candidate(s)…",
            )

        ran_any = False
        cancelled = False
        for pos, cand_idx in enumerate(pending_indices, start=1):
            if is_cancelled and is_cancelled():
                cancelled = True
                was_cancelled = True
                break
            cand = candidates[cand_idx]
            label = f"{cand.trial_name or cand.nct_id or cand.external_id}: {(cand.title or '')[:75]}"
            if on_progress:
                on_progress(
                    f"Judge {j_idx + 1}/{n_judges}: {model_name}",
                    pos,
                    len(pending_indices),
                    label,
                    None,
                )
            try:
                dec = await screen_candidate_study(
                    cand,
                    target_indication,
                    settings,
                    model_name=model_name,
                    search_instructions=search_instructions,
                )
                ran_any = True
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code
                if status_code == 404:
                    msg = (
                        f"Judge model '{model_name}' not found (404) — "
                        "check the model name or switch judges and click Resume Screening."
                    )
                    logger.warning(msg)
                    errors.append(msg)
                    judge_aborted = True
                    if on_progress:
                        on_progress(f"Judge {j_idx + 1}/{n_judges}: {model_name}", pos, len(pending_indices), None, msg)
                    break
                if status_code == 429:
                    msg = (
                        f"Judge '{model_name}' hit rate limit (HTTP 429) — "
                        "switch this judge model and click Resume Screening to continue where it stopped."
                    )
                    logger.warning(msg)
                    errors.append(msg)
                    judge_aborted = True
                    if on_progress:
                        on_progress(f"Judge {j_idx + 1}/{n_judges}: {model_name}", pos, len(pending_indices), None, msg)
                    break
                logger.warning("Judge %s failed on %s: %s", model_name, cand.external_id, exc)
                errors.append(f"screening ({model_name} / {cand.external_id}): {exc}")
                continue
            except RuntimeError as exc:
                err_txt = str(exc)
                if "quota" in err_txt.lower() or "429" in err_txt or "api key is not configured" in err_txt.lower():
                    msg = f"Judge '{model_name}' stopped: {err_txt}"
                    logger.warning(msg)
                    errors.append(msg)
                    judge_aborted = True
                    if on_progress:
                        on_progress(f"Judge {j_idx + 1}/{n_judges}: {model_name}", pos, len(pending_indices), None, msg)
                    break
                logger.warning("Judge %s failed on %s: %s", model_name, cand.external_id, exc)
                errors.append(f"screening ({model_name} / {cand.external_id}): {exc}")
                continue
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("Judge %s failed on %s: %s", model_name, cand.external_id, exc)
                errors.append(f"screening ({model_name} / {cand.external_id}): {exc}")
                continue

            votes_by_idx[cand_idx].append((model_name, dec))
            voted_models_by_idx[cand_idx].add(model_key)
            if on_vote_saved:
                on_vote_saved(cand_idx, _decisions_to_vote_records(votes_by_idx[cand_idx]))
            remaining_after_this = sum(
                1 for m in judge_models[j_idx + 1 :] if _norm_judge_key(m) not in voted_models_by_idx[cand_idx]
            )
            total_eff = len(votes_by_idx[cand_idx]) + remaining_after_this
            yes_n = sum(1 for _, d in votes_by_idx[cand_idx] if d.is_relevant)
            no_n = len(votes_by_idx[cand_idx]) - yes_n
            locked = _is_consensus_decided(yes_n, no_n, remaining_after_this, total_eff, consensus)
            if locked is not None:
                decided[cand_idx] = locked

        # Unload model from unified memory/VRAM before turning on the next judge
        if n_judges > 1 and ran_any:
            if on_progress:
                on_progress(
                    f"Unloading {model_name}",
                    len(pending_indices),
                    len(pending_indices),
                    None,
                    f"Finished Judge {j_idx + 1}/{n_judges} ({model_name}); unloading from memory…",
                )
            await unload_ollama_model(model_name, settings)
        if cancelled:
            break

    results: list[tuple[StudyScreeningDecision | None, list[JudgeVote], bool]] = []
    incomplete_run = was_cancelled or judge_aborted
    for i in range(len(candidates)):
        votes = votes_by_idx[i]
        if i in decided:
            dec_obj, vote_recs = _aggregate_judge_decisions(votes, consensus)
            results.append((dec_obj, vote_recs, True))
        elif incomplete_run:
            # Keep undecided candidates in pending_screening with partial votes preserved for Resume!
            results.append((None, _decisions_to_vote_records(votes), False))
        elif not votes:
            results.append((None, [], True))
        else:
            dec_obj, vote_recs = _aggregate_judge_decisions(votes, consensus)
            results.append((dec_obj, vote_recs, True))
    return results, errors


class GeneratedWatchQuery(BaseModel):
    literature_query: str
    ctgov_condition: str
    ctgov_intervention: str | None = None
    extraction_question: str


async def generate_watch_query_from_indication(
    indication: str,
    settings: Settings,
    search_instructions: str | None = None,
) -> GeneratedWatchQuery:
    """Translate a natural-language indication + optional search prompt into literature/CT.gov queries."""
    from app.harmonizer import _call_ollama_structured

    user_prompt = f"Target clinical indication/setting:\n{indication.strip()}"
    if search_instructions and search_instructions.strip():
        user_prompt += f"\n\nAdditional user search & inclusion/exclusion instructions:\n{search_instructions.strip()}"

    res = await _call_ollama_structured(
        WATCH_QUERY_PROMPT,
        user_prompt,
        GeneratedWatchQuery,
        settings,
    )
    return res.model_copy(update={"literature_query": _ensure_clinical_trial_clause(res.literature_query)})


class WatchCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=200)
    enabled: bool = Field(default=True, description="Opt-in switch for whether scheduled runs check this watch.")
    indication: str | None = Field(
        default=None,
        max_length=500,
        description="Plain-English clinical indication (e.g., 'first-line HER2-positive breast cancer'). Auto-generates literature/CT.gov queries if query is omitted.",
    )
    search_instructions: str | None = Field(
        default=None,
        max_length=2000,
        description="Optional plain-English prompt directing search query construction AND judge screening inclusion/exclusion rules (e.g., 'Focus on pivotal Phase 3 trials and ADCs; exclude biosimilars').",
    )
    sources: list[WatchSource] = Field(
        default_factory=lambda: ["europe_pmc", "clinicaltrials"],
        min_length=1,
    )
    query: str | None = Field(
        default=None,
        max_length=1000,
        description="Literature search query (PubMed / Europe PMC / ClinicalTrials.gov).",
    )
    condition: str | None = Field(
        default=None,
        max_length=300,
        description="Optional disease/condition filter for ClinicalTrials.gov.",
    )
    intervention: str | None = Field(
        default=None,
        max_length=300,
        description="Optional drug/intervention filter for ClinicalTrials.gov.",
    )
    local_folder: str | None = Field(
        default=None,
        description="Optional local directory path to watch for newly added PDFs.",
    )
    extraction_question: str | None = Field(
        default=None,
        max_length=2000,
        description="Optional research question used to generate a shared ExtractionPlan for this watch.",
    )
    extraction_plan: ExtractionPlan | None = Field(
        default=None,
        description="Optional pre-generated ExtractionPlan pinned to this watch.",
    )
    auto_plan: bool = Field(
        default=True,
        description="If no question/plan is set, auto-triage each newly discovered study by indication.",
    )
    auto_extract: bool = Field(
        default=True,
        description="Automatically run extraction on open-access full text, CT.gov results, and local PDFs.",
    )
    download_pdfs: bool = Field(
        default=True,
        description="Download open-access PDFs (via Europe PMC / PMC / OpenAlex) whenever legally available.",
    )
    pdf_dir: str | None = Field(
        default=None,
        description="Optional directory where downloaded OA PDFs are saved (defaults to cache dir per watch).",
    )
    open_access_only: bool = Field(
        default=False,
        description="If true, bias Europe PMC searches toward open-access articles with downloadable full text/PDFs.",
    )
    clinical_trials_only: bool = Field(
        default=True,
        description="Apply strict API-level clinical trial filters (PubMed [pt], Europe PMC TITLE_ABS + review/preclinical exclusions, CT.gov interventional Phase 2/3/4).",
    )
    screen_relevance: bool = Field(
        default=True,
        description="Run fast Stage-0 TF-IDF + LLM abstract eligibility & readout screening before downloading PDFs or running extraction.",
    )
    screening_models: list[str] = Field(
        default_factory=list,
        description="Optional list of Ollama judge models run sequentially (load -> score batch -> unload -> next) for multi-LLM screening consensus. Defaults to the primary configured model.",
    )
    screening_consensus: ScreeningConsensus = Field(
        default="majority",
        description="Multi-judge aggregation rule: 'majority' (PRISMA dual-screen + tie-breaker), 'unanimous', or 'any'.",
    )
    min_tfidf_score: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Stage-0 TF-IDF cosine similarity floor for unlinked literature abstracts (set 0.0 to disable TF-IDF dropping while still scoring/ranking).",
    )
    follow_ctgov_publications: bool = Field(
        default=True,
        description="Follow ClinicalTrials.gov linked RESULT/DERIVED publication PMIDs to discover pivotal trial readout papers (e.g., CLEOPATRA).",
    )
    readout_policy: ReadoutPolicy = Field(
        default="all",
        description="How to handle multiple readouts of the same trial: 'all' (keep & tag is_latest_readout), 'latest_only' (only download/extract the most updated readout per trial), or 'primary_only'.",
    )
    include_ae: bool = Field(default=True)
    start_date: str | None = Field(
        default=None,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Optional inclusive historical start date (YYYY-MM-DD). Omit to pull from all history.",
    )
    end_date: str | None = Field(
        default=None,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Optional inclusive upper cutoff date (YYYY-MM-DD). Omit to pull up to today.",
    )
    lookback_days: int | None = Field(
        default=None,
        ge=1,
        le=3650,
        description="Optional rolling window in days (ignored if start_date or end_date is set).",
    )
    max_results_per_source: int = Field(default=10, ge=1, le=200)
    target_relevant_count: int | None = Field(
        default=None,
        ge=1,
        le=200,
        description="Optional goal: keep paginating sources until this many relevant trials pass screening (e.g., 25 or 50).",
    )
    out_dir: str | None = Field(
        default=None,
        description="Optional directory where combined watch CSV/XLSX exports are updated after runs.",
    )


class WatchUpdateRequest(BaseModel):
    name: str | None = None
    enabled: bool | None = None
    indication: str | None = None
    search_instructions: str | None = None
    sources: list[WatchSource] | None = None
    query: str | None = None
    condition: str | None = None
    intervention: str | None = None
    local_folder: str | None = None
    extraction_question: str | None = None
    extraction_plan: ExtractionPlan | None = None
    auto_plan: bool | None = None
    auto_extract: bool | None = None
    download_pdfs: bool | None = None
    pdf_dir: str | None = None
    open_access_only: bool | None = None
    clinical_trials_only: bool | None = None
    screen_relevance: bool | None = None
    screening_models: list[str] | None = None
    screening_consensus: ScreeningConsensus | None = None
    min_tfidf_score: float | None = Field(default=None, ge=0.0, le=1.0)
    follow_ctgov_publications: bool | None = None
    readout_policy: ReadoutPolicy | None = None
    include_ae: bool | None = None
    start_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    end_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    lookback_days: int | None = Field(default=None, ge=1, le=3650)
    max_results_per_source: int | None = Field(default=None, ge=1, le=200)
    target_relevant_count: int | None = Field(default=None, ge=1, le=200)
    out_dir: str | None = None


class WatchSubscription(BaseModel):
    id: str
    name: str
    enabled: bool
    indication: str | None = None
    search_instructions: str | None = None
    sources: list[WatchSource]
    query: str | None = None
    condition: str | None = None
    intervention: str | None = None
    local_folder: str | None = None
    extraction_question: str | None = None
    extraction_plan: ExtractionPlan | None = None
    auto_plan: bool = True
    auto_extract: bool = True
    download_pdfs: bool = True
    pdf_dir: str | None = None
    open_access_only: bool = False
    clinical_trials_only: bool = True
    screen_relevance: bool = True
    screening_models: list[str] = Field(default_factory=list)
    screening_consensus: ScreeningConsensus = "majority"
    min_tfidf_score: float = 0.05
    follow_ctgov_publications: bool = True
    readout_policy: ReadoutPolicy = "all"
    include_ae: bool = True
    start_date: str | None = None
    end_date: str | None = None
    lookback_days: int | None = None
    max_results_per_source: int = 10
    target_relevant_count: int | None = None
    out_dir: str | None = None
    created_at: str
    last_checked_at: str | None = None


class DiscoveredStudyRecord(BaseModel):
    id: str
    watch_id: str
    dedup_key: str
    source: WatchSource
    external_id: str
    title: str | None = None
    journal: str | None = None
    pub_date: str | None = None
    doi: str | None = None
    nct_id: str | None = None
    trial_name: str | None = None
    url: str | None = None
    pdf_url: str | None = None
    pdf_path: str | None = None
    abstract: str | None = None
    is_open_access: bool = False
    status: DiscoveredStatus
    study_category: str | None = None
    rejection_reason: str | None = None
    readout_type: ReadoutType | None = None
    readout_label: str | None = None
    median_followup_months: float | None = None
    is_latest_readout: bool | None = None
    tfidf_score: float | None = None
    judge_votes: list[JudgeVote] = Field(default_factory=list)
    thread_id: str | None = None
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
    study: HarmonizedStudy | None = None
    discovered_at: str
    extracted_at: str | None = None


class WatchRunResult(BaseModel):
    watch_id: str
    watch_name: str
    checked_at: str
    sources_checked: list[WatchSource]
    new_discovered: int
    pdfs_downloaded_count: int = 0
    extracted_count: int
    queued_abstract_only_count: int
    queued_for_extraction_count: int
    pending_screening_count: int = 0
    screened_out_count: int = 0
    superseded_count: int = 0
    failed_count: int
    source_errors: list[str] = Field(default_factory=list)
    new_items: list[DiscoveredStudyRecord] = Field(default_factory=list)


class _CandidateStudy(BaseModel):
    existing_record_id: str | None = None
    dedup_key: str
    source: WatchSource
    external_id: str
    title: str | None = None
    journal: str | None = None
    pub_date: str | None = None
    doi: str | None = None
    nct_id: str | None = None
    trial_name: str | None = None
    pmcid: str | None = None
    url: str | None = None
    pdf_urls: list[str] = Field(default_factory=list)
    abstract: str | None = None
    is_open_access: bool = False
    markdown: str | None = None
    pdf_path: str | None = None
    study_category: str | None = None
    rejection_reason: str | None = None
    readout_type: ReadoutType | None = None
    readout_label: str | None = None
    median_followup_months: float | None = None
    tfidf_score: float | None = None
    judge_votes: list[JudgeVote] = Field(default_factory=list)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _extract_nct_id(text: str | None) -> str | None:
    if not text:
        return None
    m = _NCT_RE.search(text)
    return m.group(0).upper() if m else None


def _clean_xml_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    return re.sub(r"\s+", " ", "".join(elem.itertext())).strip()


def _jats_table_to_markdown(table_elem: ET.Element) -> str:
    rows: list[list[str]] = []
    for tr in table_elem.findall(".//tr"):
        cells = [_clean_xml_text(cell).replace("|", "/") for cell in tr if cell.tag in {"th", "td"}]
        if cells:
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    padded = [r + [""] * (width - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def jats_xml_to_markdown(xml_text: str) -> str:
    """Convert Europe PMC / PMC JATS full-text XML (including tables) into clean Markdown."""
    root = ET.fromstring(xml_text)
    parts: list[str] = []

    title_el = root.find(".//article-meta/title-group/article-title")
    if title_el is not None:
        title = _clean_xml_text(title_el)
        if title:
            parts.append(f"# {title}")

    abstract_el = root.find(".//article-meta/abstract")
    if abstract_el is not None:
        abs_text = _clean_xml_text(abstract_el)
        if abs_text:
            parts.append(f"## Abstract\n\n{abs_text}")

    body = root.find(".//body")
    if body is not None:
        for sec in body.findall("./sec"):
            sec_title = _clean_xml_text(sec.find("./title")) or "Section"
            sec_lines = [f"## {sec_title}"]
            for child in sec:
                if child.tag == "p":
                    txt = _clean_xml_text(child)
                    if txt:
                        sec_lines.append(txt)
                elif child.tag == "sec":
                    sub_title = _clean_xml_text(child.find("./title"))
                    if sub_title:
                        sec_lines.append(f"### {sub_title}")
                    for sub_p in child.findall(".//p"):
                        txt = _clean_xml_text(sub_p)
                        if txt:
                            sec_lines.append(txt)
                elif child.tag == "table-wrap":
                    label = _clean_xml_text(child.find("./label"))
                    caption = _clean_xml_text(child.find("./caption"))
                    if label or caption:
                        sec_lines.append(f"### {label}: {caption}".strip(": "))
                    tbl = child.find(".//table")
                    if tbl is not None:
                        md_tbl = _jats_table_to_markdown(tbl)
                        if md_tbl:
                            sec_lines.append(md_tbl)
            parts.append("\n\n".join(sec_lines))

    # Also catch standalone table-wraps (e.g., floats-group at end of JATS XML)
    floats = root.find(".//floats-group")
    if floats is not None:
        for tw in floats.findall(".//table-wrap"):
            label = _clean_xml_text(tw.find("./label")) or "Table"
            caption = _clean_xml_text(tw.find("./caption"))
            tbl = tw.find(".//table")
            if tbl is not None:
                md_tbl = _jats_table_to_markdown(tbl)
                if md_tbl:
                    header = f"## {label}: {caption}" if caption else f"## {label}"
                    parts.append(f"{header}\n\n{md_tbl}")

    return "\n\n".join(parts).strip()


def ctgov_study_to_markdown(study_json: dict[str, Any]) -> str | None:
    """Convert a ClinicalTrials.gov API v2 study JSON (with posted resultsSection) to Markdown."""
    protocol = study_json.get("protocolSection") or {}
    results = study_json.get("resultsSection")
    if not results:
        return None

    ident = protocol.get("identificationModule") or {}
    design = protocol.get("designModule") or {}
    status_mod = protocol.get("statusModule") or {}
    sponsor_mod = protocol.get("sponsorCollaboratorsModule") or {}
    conditions_mod = protocol.get("conditionsModule") or {}
    desc_mod = protocol.get("descriptionModule") or {}

    nct_id = ident.get("nctId", "")
    title = ident.get("officialTitle") or ident.get("briefTitle") or nct_id
    phases = ", ".join(design.get("phases") or [])
    conditions = ", ".join(conditions_mod.get("conditions") or [])
    sponsor = (sponsor_mod.get("leadSponsor") or {}).get("name")

    parts: list[str] = [
        (
            f"## Abstract\nTrial: {title}\nNCT ID: {nct_id}\nPhase: {phases}\nIndication: {conditions}\nSponsor: {sponsor or ''}\n"
            f"Start Date: {(status_mod.get('startDateStruct') or {}).get('date', '')}\n"
            f"Completion Date: {(status_mod.get('primaryCompletionDateStruct') or {}).get('date', '')}\n"
            f"\n{desc_mod.get('briefSummary', '')}"
        )
    ]

    # Baseline characteristics table
    baseline = results.get("baselineCharacteristicsModule") or {}
    b_groups = baseline.get("groups") or []
    group_ids = [g.get("id", "") for g in b_groups]
    group_titles = [g.get("title", g.get("id", "Arm")) for g in b_groups]
    b_measures = baseline.get("measures") or []
    if group_ids and b_measures:
        rows = [
            "| Characteristic | " + " | ".join(group_titles) + " |",
            "| --- | " + " | ".join(["---"] * len(group_titles)) + " |",
        ]
        # Add group denominator counts if present
        denoms = baseline.get("denoms") or []
        if denoms:
            counts_by_g = {c.get("groupId"): c.get("value", "") for c in (denoms[0].get("counts") or [])}
            rows.append("| Enrolled (N) | " + " | ".join(str(counts_by_g.get(gid, "")) for gid in group_ids) + " |")
        for m in b_measures:
            m_title = m.get("title", "")
            unit = m.get("unitOfMeasure", "")
            for cls in m.get("classes") or [{}]:
                cls_title = cls.get("title", "")
                for cat in cls.get("categories") or [{}]:
                    cat_title = cat.get("title", "")
                    label_parts = [p for p in (m_title, cls_title, cat_title) if p]
                    label = " - ".join(label_parts)
                    if unit:
                        label = f"{label} ({unit})"
                    vals_by_g: dict[str, str] = {}
                    for meas in cat.get("measurements") or []:
                        val = meas.get("value", "")
                        lo = meas.get("lowerLimit")
                        hi = meas.get("upperLimit")
                        spread = meas.get("spread")
                        if lo is not None and hi is not None:
                            val = f"{val} ({lo}-{hi})"
                        elif spread is not None:
                            val = f"{val} (+/-{spread})"
                        vals_by_g[meas.get("groupId", "")] = str(val)
                    rows.append(
                        f"| {label.replace('|', '/')} | "
                        + " | ".join(vals_by_g.get(gid, "") for gid in group_ids)
                        + " |"
                    )
        parts.append("## Table 1: Baseline Characteristics\n\n" + "\n".join(rows))

    # Outcome measures
    outcomes_mod = results.get("outcomeMeasuresModule") or {}
    outcome_measures = outcomes_mod.get("outcomeMeasures") or []
    if outcome_measures:
        out_lines = ["## Efficacy Outcome Measures"]
        for om in outcome_measures[:12]:
            om_title = om.get("title", "Outcome")
            om_type = om.get("type", "")
            om_unit = om.get("unitOfMeasure", "")
            om_groups = {g.get("id"): g.get("title", g.get("id")) for g in (om.get("groups") or [])}
            out_lines.append(f"### {om_type}: {om_title} ({om_unit})")
            for cls in om.get("classes") or [{}]:
                for cat in cls.get("categories") or [{}]:
                    for meas in cat.get("measurements") or []:
                        gname = om_groups.get(meas.get("groupId"), meas.get("groupId", ""))
                        val = meas.get("value", "")
                        lo = meas.get("lowerLimit")
                        hi = meas.get("upperLimit")
                        ci = f" (95% CI {lo} to {hi})" if lo is not None and hi is not None else ""
                        out_lines.append(f"- {gname}: {val} {om_unit}{ci}".strip())
            for an in om.get("analyses") or []:
                param = an.get("paramType", "")
                pval = an.get("paramValue", "")
                ci_lo = an.get("ciLowerLimit")
                ci_hi = an.get("ciUpperLimit")
                p_val = an.get("pValue")
                if param and pval:
                    ci_txt = f" (95% CI {ci_lo}-{ci_hi})" if ci_lo is not None and ci_hi is not None else ""
                    p_txt = f", P={p_val}" if p_val else ""
                    out_lines.append(f"- Comparative {param}: {pval}{ci_txt}{p_txt}")
        parts.append("\n".join(out_lines))

    # Adverse events
    ae_mod = results.get("adverseEventsModule") or {}
    ae_groups = ae_mod.get("eventGroups") or []
    if ae_groups:
        ae_g_ids = [g.get("id", "") for g in ae_groups]
        ae_g_titles = [g.get("title", g.get("id", "Arm")) for g in ae_groups]
        ae_lines = ["## Table 2: Adverse Events"]
        for g in ae_groups:
            ae_lines.append(
                f"- {g.get('title')}: Serious AEs {g.get('seriousNumAffected')}/{g.get('seriousNumAtRisk')}, "
                f"Other AEs {g.get('otherNumAffected')}/{g.get('otherNumAtRisk')}, "
                f"Deaths {g.get('deathsNumAffected')}/{g.get('deathsNumAtRisk')}"
            )
        ae_table = [
            "| Adverse Event | Category | " + " | ".join(ae_g_titles) + " |",
            "| --- | --- | " + " | ".join(["---"] * len(ae_g_titles)) + " |",
        ]
        for category, key in (("Serious", "seriousEvents"), ("Other", "otherEvents")):
            for ev in (ae_mod.get(key) or [])[:40]:
                term = (ev.get("term") or "").replace("|", "/")
                stats_by_g: dict[str, str] = {}
                for st in ev.get("stats") or []:
                    aff = st.get("numAffected")
                    risk = st.get("numAtRisk")
                    if aff is not None and risk:
                        pct = round(100.0 * float(aff) / float(risk), 1)
                        stats_by_g[st.get("groupId", "")] = f"{aff}/{risk} ({pct}%)"
                    elif aff is not None:
                        stats_by_g[st.get("groupId", "")] = str(aff)
                ae_table.append(
                    f"| {term} | {category} | "
                    + " | ".join(stats_by_g.get(gid, "") for gid in ae_g_ids)
                    + " |"
                )
        ae_lines.append("\n".join(ae_table))
        parts.append("\n\n".join(ae_lines))

    return "\n\n".join(parts)


def _resolve_date_bounds(
    start_date: str | None,
    end_date: str | None,
    lookback_days: int | None,
) -> tuple[str | None, str | None]:
    """Resolve effective (start_date, end_date) in YYYY-MM-DD; supports historical pulls up to end_date."""
    if start_date or end_date:
        return start_date, end_date
    if lookback_days is not None:
        today = date.today()
        return (today - timedelta(days=lookback_days)).isoformat(), today.isoformat()
    return None, None


def _build_pubmed_esearch_params(
    query: str,
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_days: int | None = None,
    max_results: int = 10,
    clinical_trials_only: bool = True,
) -> dict[str, str]:
    term = query.strip()
    if clinical_trials_only and "[pt]" not in term.lower() and "[publication type]" not in term.lower():
        term = f"({term}) AND {_PUBMED_CLINICAL_TRIAL_FILTER}"
    params: dict[str, str] = {
        "db": "pubmed",
        "term": term,
        "retmode": "json",
        "sort": "pub date" if lookback_days is not None else "relevance",
        "retmax": str(max_results),
    }
    eff_start, eff_end = _resolve_date_bounds(start_date, end_date, lookback_days)
    if eff_start or eff_end:
        params["datetype"] = "pdat"
        params["mindate"] = (eff_start or "1900-01-01").replace("-", "/")
        params["maxdate"] = (eff_end or "2099-12-31").replace("-", "/")
    return params


def _parse_pubmed_efetch_xml(
    xml_text: str,
    nct_hints: dict[str, tuple[str | None, str | None]] | None = None,
) -> list[_CandidateStudy]:
    """Parse PubMed efetch XML into candidate studies, preserving optional CT.gov (nct_id, trial_name) hints."""
    root = ET.fromstring(xml_text)
    candidates: list[_CandidateStudy] = []
    for article in root.findall(".//PubmedArticle"):
        pmid = _clean_xml_text(article.find(".//MedlineCitation/PMID"))
        if not pmid:
            continue
        title = _clean_xml_text(article.find(".//Article/ArticleTitle"))
        journal = _clean_xml_text(article.find(".//Article/Journal/Title"))
        year = _clean_xml_text(article.find(".//Article/Journal/JournalIssue/PubDate/Year"))
        month = _clean_xml_text(article.find(".//Article/Journal/JournalIssue/PubDate/Month"))
        day = _clean_xml_text(article.find(".//Article/Journal/JournalIssue/PubDate/Day"))
        pub_date = "-".join(p for p in (year, month, day) if p) or None
        abstract = " ".join(
            _clean_xml_text(el) for el in article.findall(".//Article/Abstract/AbstractText") if _clean_xml_text(el)
        ) or None

        doi = None
        pmcid = None
        for aid in article.findall(".//PubmedData/ArticleIdList/ArticleId"):
            id_type = (aid.attrib.get("IdType") or "").lower()
            if id_type == "doi":
                doi = _clean_xml_text(aid)
            elif id_type == "pmc":
                pmcid = _clean_xml_text(aid)

        hint_nct, hint_trial = (nct_hints or {}).get(pmid, (None, None))
        nct_id = hint_nct
        if not nct_id:
            for acc in article.findall(".//DataBankList/DataBank/AccessionNumberList/AccessionNumber"):
                found = _extract_nct_id(_clean_xml_text(acc))
                if found:
                    nct_id = found
                    break
        if not nct_id:
            nct_id = _extract_nct_id(abstract) or _extract_nct_id(title)

        candidates.append(
            _CandidateStudy(
                dedup_key=f"pmid:{pmid}",
                source="pubmed",
                external_id=pmid,
                title=title or None,
                journal=journal or None,
                pub_date=pub_date,
                doi=doi,
                nct_id=nct_id,
                trial_name=hint_trial,
                pmcid=pmcid,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                abstract=abstract,
                is_open_access=bool(pmcid),
            )
        )
    return candidates


async def fetch_pubmed_candidates_by_pmids(
    pmids: list[str],
    nct_hints: dict[str, tuple[str | None, str | None]] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_days: int | None = None,
) -> list[_CandidateStudy]:
    """Batch-fetch specific PubMed articles (e.g., ClinicalTrials.gov linked RESULT publications)."""
    clean_pmids = list(dict.fromkeys(p.strip() for p in pmids if p and p.strip().isdigit()))
    if not clean_pmids:
        return []
    async with httpx.AsyncClient(timeout=30.0) as client:
        efetch = await client.get(
            PUBMED_EFETCH_URL,
            params={"db": "pubmed", "id": ",".join(clean_pmids[:50]), "retmode": "xml"},
        )
        efetch.raise_for_status()
        candidates = _parse_pubmed_efetch_xml(efetch.text, nct_hints=nct_hints)

    eff_start, eff_end = _resolve_date_bounds(start_date, end_date, lookback_days)
    if not (eff_start or eff_end):
        return candidates

    lo = normalize_date_sort_key(eff_start) if eff_start else ""
    hi = normalize_date_sort_key(eff_end) if eff_end else ""
    filtered: list[_CandidateStudy] = []
    for cand in candidates:
        pnorm = normalize_date_sort_key(cand.pub_date)
        if not pnorm:
            filtered.append(cand)
            continue
        if lo and pnorm < lo:
            continue
        if hi and pnorm > hi:
            continue
        filtered.append(cand)
    return filtered


async def fetch_pubmed_candidates(
    query: str,
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_days: int | None = None,
    max_results: int = 10,
    clinical_trials_only: bool = True,
    page_state: dict[str, Any] | None = None,
) -> list[_CandidateStudy]:
    """Query PubMed E-utilities for historical or recent studies matching `query` (supports pagination via `page_state`)."""
    esearch_params = _build_pubmed_esearch_params(
        query=query,
        start_date=start_date,
        end_date=end_date,
        lookback_days=lookback_days,
        max_results=max_results,
        clinical_trials_only=clinical_trials_only,
    )
    retstart = int(page_state.get("retstart", 0)) if page_state is not None else 0
    if retstart > 0:
        esearch_params["retstart"] = str(retstart)
    async with httpx.AsyncClient(timeout=30.0) as client:
        esearch = await client.get(PUBMED_ESEARCH_URL, params=esearch_params)
        esearch.raise_for_status()
        esearch_result = esearch.json().get("esearchresult") or {}
        id_list = esearch_result.get("idlist") or []
        if page_state is not None:
            total_count = int(esearch_result.get("count") or 0)
            next_start = retstart + len(id_list)
            page_state["retstart"] = next_start
            page_state["has_more"] = bool(id_list) and next_start < total_count
        if not id_list:
            return []

        efetch = await client.get(
            PUBMED_EFETCH_URL,
            params={"db": "pubmed", "id": ",".join(id_list), "retmode": "xml"},
        )
        efetch.raise_for_status()
        xml_text = efetch.text

    return _parse_pubmed_efetch_xml(xml_text)


def _extract_epmc_pdf_urls(item: dict[str, Any], pmcid: str | None) -> list[str]:
    """Extract open-access / free PDF URLs from Europe PMC fullTextUrlList (excluding 403 ?pdf=render)."""
    urls: list[str] = []
    ft_list = (item.get("fullTextUrlList") or {}).get("fullTextUrl") or []
    for entry in ft_list:
        style = str(entry.get("documentStyle") or "").lower()
        avail = str(entry.get("availabilityCode") or "").upper()
        url = entry.get("url")
        if (
            url
            and style == "pdf"
            and avail in {"OA", "F"}
            and "?pdf=render" not in url
            and url not in urls
        ):
            urls.append(url)
    return urls


def _build_epmc_query(
    query: str,
    open_access_only: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_days: int | None = None,
    clinical_trials_only: bool = True,
) -> str:
    scoped = _scope_query_to_title_abs(query) if clinical_trials_only else _strip_pubmed_tags(query)
    clauses = [f"({scoped})"]
    if clinical_trials_only:
        clauses.append(_EPMC_EXCLUSION_CLAUSE)
    if open_access_only:
        clauses.append("OPEN_ACCESS:Y")
    eff_start, eff_end = _resolve_date_bounds(start_date, end_date, lookback_days)
    if eff_start or eff_end:
        lo = eff_start or "1900-01-01"
        hi = eff_end or "2099-12-31"
        clauses.append(f"FIRST_PDATE:[{lo} TO {hi}]")
    return " AND ".join(clauses)


async def fetch_europe_pmc_candidates(
    query: str,
    max_results: int = 10,
    open_access_only: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_days: int | None = None,
    clinical_trials_only: bool = True,
    page_state: dict[str, Any] | None = None,
) -> list[_CandidateStudy]:
    """Query Europe PMC REST API for historical or recent articles (supports cursorMark pagination)."""
    effective_query = _build_epmc_query(
        query=query,
        open_access_only=open_access_only,
        start_date=start_date,
        end_date=end_date,
        lookback_days=lookback_days,
        clinical_trials_only=clinical_trials_only,
    )
    params: dict[str, str] = {
        "query": effective_query,
        "format": "json",
        "resultType": "core",
        "pageSize": str(max_results),
    }
    cursor = str(page_state.get("cursor_mark") or "*") if page_state is not None else None
    if cursor is not None:
        params["cursorMark"] = cursor
    # Use date sort for rolling watches; omit sort for historical pulls so Europe PMC uses fast native relevance ranking
    if lookback_days is not None:
        params["sort"] = "P_PDATE_D desc"
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.get(
            EUROPE_PMC_SEARCH_URL,
            params=params,
        )
        resp.raise_for_status()
        data = resp.json()

    results = (data.get("resultList") or {}).get("result") or []
    if page_state is not None:
        next_cursor = data.get("nextCursorMark")
        page_state["cursor_mark"] = next_cursor
        page_state["has_more"] = bool(results) and bool(next_cursor) and next_cursor != cursor
    candidates: list[_CandidateStudy] = []
    for item in results:
        pmid = item.get("pmid")
        pmcid = item.get("pmcid")
        doi = item.get("doi")
        ext_id = str(pmid or pmcid or item.get("id") or "")
        if not ext_id:
            continue
        dedup_key = f"pmid:{pmid}" if pmid else (f"pmcid:{pmcid}" if pmcid else f"epmc:{ext_id}")
        abstract = item.get("abstractText")
        title = item.get("title")
        pdf_urls = _extract_epmc_pdf_urls(item, pmcid)
        is_oa = (str(item.get("isOpenAccess", "")).upper() == "Y" and bool(pmcid)) or bool(pdf_urls)
        journal = (item.get("journalInfo") or {}).get("journal", {}).get("title") or item.get("journalTitle")
        nct_id = _extract_nct_id(abstract) or _extract_nct_id(title)
        url = (
            f"https://europepmc.org/article/PMC/{pmcid}"
            if pmcid
            else (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None)
        )
        candidates.append(
            _CandidateStudy(
                dedup_key=dedup_key,
                source="europe_pmc",
                external_id=ext_id,
                title=title,
                journal=journal,
                pub_date=item.get("firstPublicationDate") or item.get("pubYear"),
                doi=doi,
                nct_id=nct_id,
                pmcid=pmcid,
                url=url,
                pdf_urls=pdf_urls,
                abstract=abstract,
                is_open_access=is_oa,
            )
        )
    return candidates


async def lookup_openalex_pdf_url(doi: str) -> str | None:
    """Query OpenAlex (Unpaywall index) for a legal open-access PDF URL for the given DOI."""
    clean_doi = doi.strip().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    if not clean_doi:
        return None
    url = OPENALEX_DOI_URL.format(doi=clean_doi)
    headers = {"User-Agent": "clinical-extract-api/0.2 (open-access literature watcher)"}
    try:
        async with httpx.AsyncClient(timeout=15.0, headers=headers) as client:
            resp = await client.get(url)
            if resp.status_code != 200:
                return None
            data = resp.json()
    except (httpx.HTTPError, ValueError):
        return None

    best_oa = data.get("best_oa_location") or {}
    if best_oa.get("pdf_url"):
        return str(best_oa["pdf_url"])
    for loc in data.get("locations") or []:
        if loc.get("is_oa") and loc.get("pdf_url"):
            return str(loc["pdf_url"])
    return None


def _safe_pdf_filename(cand: _CandidateStudy) -> str:
    readout_tag = cand.readout_type if cand.readout_type and cand.readout_type != "unspecified" else None
    stem_parts = [cand.trial_name, cand.nct_id, readout_tag, cand.pmcid or cand.external_id, cand.title]
    raw = "_".join(p for p in stem_parts if p)
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).strip("_")[:120]
    if not cleaned:
        cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", cand.dedup_key)
    return f"{cleaned}.pdf"


def _parse_ncbi_oa_links(xml_text: str) -> tuple[str | None, str | None]:
    """Parse NCBI PMC OA API XML into HTTPS (pdf_url, tgz_url)."""
    root = ET.fromstring(xml_text)
    pdf_url: str | None = None
    tgz_url: str | None = None
    for link in root.findall(".//record/link"):
        fmt = (link.attrib.get("format") or "").lower()
        href = (link.attrib.get("href") or "").strip()
        if not href:
            continue
        if href.startswith("ftp://ftp.ncbi.nlm.nih.gov/"):
            href = "https://ftp.ncbi.nlm.nih.gov/" + href.removeprefix("ftp://ftp.ncbi.nlm.nih.gov/")
        if fmt == "pdf" and not pdf_url:
            pdf_url = href
        elif fmt == "tgz" and not tgz_url:
            tgz_url = href
    return pdf_url, tgz_url


async def lookup_ncbi_pmc_oa_links(pmcid: str) -> tuple[str | None, str | None]:
    """Query NCBI's official programmatic PMC OA API for direct HTTPS pdf / tgz package links."""
    headers = {"User-Agent": "clinical-extract-api/0.2 (open-access literature watcher)"}
    try:
        async with httpx.AsyncClient(timeout=15.0, headers=headers) as client:
            resp = await client.get(NCBI_PMC_OA_URL, params={"id": pmcid})
            if resp.status_code != 200 or not resp.text.strip():
                return None, None
            return _parse_ncbi_oa_links(resp.text)
    except (httpx.HTTPError, ET.ParseError):
        return None, None


def _extract_pdf_from_tgz(tgz_bytes: bytes) -> bytes | None:
    """Extract the first valid PDF file from an official NCBI PMC OA .tar.gz package."""
    try:
        with tarfile.open(fileobj=io.BytesIO(tgz_bytes), mode="r:gz") as tf:
            pdf_members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(".pdf")]
            # Prefer the largest PDF (main article rather than tiny supplementary figure)
            pdf_members.sort(key=lambda m: m.size, reverse=True)
            for member in pdf_members:
                extracted = tf.extractfile(member)
                if not extracted:
                    continue
                data = extracted.read()
                if len(data) >= 1024 and data[:5].startswith(b"%PDF-"):
                    return data
    except (tarfile.TarError, OSError):
        return None
    return None


async def lookup_epmc_article_meta(pmid: str) -> tuple[str | None, str | None, list[str]]:
    """Look up (pmcid, doi, oa_pdf_urls) on Europe PMC for a PubMed ID."""
    if not pmid or not pmid.strip().isdigit():
        return None, None, []
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(
                EUROPE_PMC_SEARCH_URL,
                params={
                    "query": f"EXT_ID:{pmid.strip()} AND SRC:MED",
                    "format": "json",
                    "resultType": "core",
                    "pageSize": "1",
                },
            )
            if resp.status_code != 200:
                return None, None, []
            results = (resp.json().get("resultList") or {}).get("result") or []
            if not results:
                return None, None, []
            item = results[0]
            pmcid = item.get("pmcid")
            doi = item.get("doi")
            pdf_urls = _extract_epmc_pdf_urls(item, pmcid)
            return pmcid, doi, pdf_urls
    except (httpx.HTTPError, ValueError):
        return None, None, []


async def download_oa_pdf(
    cand: _CandidateStudy,
    dest_dir: Path,
) -> tuple[str | None, str | None]:
    """Attempt to download a valid open-access PDF for `cand`. Returns (saved_path, pdf_url)."""
    pdf_urls: list[str] = []
    tgz_url: str | None = None

    pmcid = cand.pmcid
    doi = cand.doi
    extra_epmc_urls = list(cand.pdf_urls)

    # Enrich bare PMID candidates (e.g., from PubMed or CT.gov linked PMIDs) with Europe PMC pmcid/pdf_urls
    if not pmcid and cand.external_id.isdigit():
        found_pmcid, found_doi, found_urls = await lookup_epmc_article_meta(cand.external_id)
        pmcid = pmcid or found_pmcid
        doi = doi or found_doi
        for u in found_urls:
            if u not in extra_epmc_urls:
                extra_epmc_urls.append(u)

    # 1. Official NCBI PMC Open Access programmatic endpoint (most reliable for PMC OA PDFs)
    if pmcid:
        ncbi_pdf, ncbi_tgz = await lookup_ncbi_pmc_oa_links(pmcid)
        if ncbi_pdf:
            pdf_urls.append(ncbi_pdf)
        tgz_url = ncbi_tgz

    # 2. Direct OA PDF links from Europe PMC metadata
    for u in extra_epmc_urls:
        if "?pdf=render" not in u and u not in pdf_urls:
            pdf_urls.append(u)

    # 3. OpenAlex / Unpaywall OA PDF lookup by DOI
    if doi:
        oa_pdf = await lookup_openalex_pdf_url(doi)
        if oa_pdf and oa_pdf not in pdf_urls:
            pdf_urls.append(oa_pdf)

    # 4. Official NCBI PMC direct PDF endpoint fallback (works for many NIH author manuscripts in PMC)
    if pmcid:
        pmc_direct = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/pdf/"
        if pmc_direct not in pdf_urls:
            pdf_urls.append(pmc_direct)

    headers = {
        "User-Agent": "clinical-extract-api/0.2 (open-access literature watcher)",
        "Accept": "application/pdf,*/*;q=0.8",
    }
    async with httpx.AsyncClient(timeout=45.0, follow_redirects=True, headers=headers) as client:
        for pdf_url in pdf_urls:
            try:
                resp = await client.get(pdf_url)
                if resp.status_code != 200:
                    continue
                content = resp.content
                if len(content) < 1024 or not content[:5].startswith(b"%PDF-"):
                    continue
                dest_dir.mkdir(parents=True, exist_ok=True)
                target = dest_dir / _safe_pdf_filename(cand)
                target.write_bytes(content)
                return str(target.resolve()), pdf_url
            except httpx.HTTPError:
                continue

        # Fallback: extract main PDF from NCBI OA .tar.gz bundle if no standalone PDF link succeeded
        if tgz_url:
            try:
                resp = await client.get(tgz_url)
                if resp.status_code == 200 and resp.content:
                    pdf_bytes = _extract_pdf_from_tgz(resp.content)
                    if pdf_bytes:
                        dest_dir.mkdir(parents=True, exist_ok=True)
                        target = dest_dir / _safe_pdf_filename(cand)
                        target.write_bytes(pdf_bytes)
                        return str(target.resolve()), tgz_url
            except httpx.HTTPError:
                pass
    return None, None


async def fetch_europe_pmc_fulltext_markdown(pmcid: str) -> str | None:
    """Download open-access JATS XML from Europe PMC and convert to Markdown."""
    url = EUROPE_PMC_FULLTEXT_URL.format(pmcid=pmcid)
    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.get(url)
        if resp.status_code != 200 or not resp.text.strip():
            return None
        return jats_xml_to_markdown(resp.text)


def _extract_ctgov_result_pmids(study_json: dict[str, Any]) -> list[str]:
    """Extract linked RESULT/DERIVED publication PMIDs from ClinicalTrials.gov referencesModule."""
    refs = ((study_json.get("protocolSection") or {}).get("referencesModule") or {}).get("references") or []
    pmids: list[str] = []
    for ref in refs:
        ref_type = str(ref.get("type") or "").upper()
        pmid = str(ref.get("pmid") or "").strip()
        if ref_type in {"RESULT", "DERIVED"} and pmid.isdigit() and pmid not in pmids:
            pmids.append(pmid)
    return pmids


_CTGOV_SETTING_WORDS_RE = re.compile(
    r"\b(first-line|first line|1l|second-line|2l|previously untreated|metastatic|locally advanced|advanced|unresectable|stage\s*iv|relapsed|refractory)\b",
    re.IGNORECASE,
)


def _split_ctgov_condition_and_setting(
    condition: str | None,
    indication: str | None = None,
) -> tuple[str | None, str | None]:
    """Clean overly literal setting adjectives out of CT.gov query.cond and move stage keyword to query.term."""
    setting_terms: list[str] = []
    source_text = f"{condition or ''} {indication or ''}".lower()
    for term in ("metastatic", "advanced", "unresectable", "relapsed", "refractory"):
        if term in source_text and term not in setting_terms:
            setting_terms.append(term)
    setting_term = setting_terms[0] if setting_terms else None

    if not condition:
        return None, setting_term
    cleaned = _CTGOV_SETTING_WORDS_RE.sub("", condition)
    cleaned = re.sub(r"[,/]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return (cleaned if len(cleaned) >= 4 else condition.strip()), setting_term


def _build_ctgov_params(
    query: str | None = None,
    condition: str | None = None,
    intervention: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_days: int | None = None,
    max_results: int = 10,
    clinical_trials_only: bool = True,
    setting_term: str | None = None,
) -> dict[str, str]:
    """Build valid ClinicalTrials.gov v2 query parameters (supporting historical date windows)."""
    params: dict[str, str] = {
        "pageSize": str(max_results),
        "sort": "LastUpdatePostDate:desc" if lookback_days is not None else "EnrollmentCount:desc",
    }
    if condition:
        params["query.cond"] = condition.strip()
    if intervention:
        params["query.intr"] = intervention.strip()
    if setting_term and condition:
        params["query.term"] = setting_term.strip()
    elif query and not (condition or intervention):
        params["query.term"] = _strip_pubmed_tags(query)

    adv_clauses: list[str] = []
    if clinical_trials_only:
        adv_clauses.append("AREA[StudyType]INTERVENTIONAL AND AREA[Phase](PHASE2 OR PHASE3 OR PHASE4)")
    eff_start, eff_end = _resolve_date_bounds(start_date, end_date, lookback_days)
    if eff_start or eff_end:
        lo = eff_start or "MIN"
        hi = eff_end or "MAX"
        adv_clauses.append(f"AREA[StudyFirstPostDate]RANGE[{lo},{hi}]")
    if adv_clauses:
        params["filter.advanced"] = " AND ".join(adv_clauses)
    return params


async def fetch_clinicaltrials_study_markdown(nct_id: str) -> str | None:
    """Fetch a single ClinicalTrials.gov v2 study by NCT ID and render its resultsSection to Markdown."""
    clean_nct = _extract_nct_id(nct_id)
    if not clean_nct:
        return None
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(f"{CTGOV_STUDIES_URL}/{clean_nct}")
        if resp.status_code != 200:
            return None
        return ctgov_study_to_markdown(resp.json())


async def fetch_clinicaltrials_candidates(
    query: str | None = None,
    condition: str | None = None,
    intervention: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_days: int | None = None,
    max_results: int = 10,
    clinical_trials_only: bool = True,
    follow_result_publications: bool = True,
    indication: str | None = None,
    page_state: dict[str, Any] | None = None,
) -> list[_CandidateStudy]:
    """Query ClinicalTrials.gov v2 API for studies and optionally follow linked RESULT publication PMIDs."""
    clean_cond, setting_term = _split_ctgov_condition_and_setting(condition, indication)
    use_fallback_query = bool(page_state.get("use_fallback_query")) if page_state is not None else False
    params = _build_ctgov_params(
        query=query,
        condition=clean_cond or condition,
        intervention=intervention,
        start_date=start_date,
        end_date=end_date,
        lookback_days=lookback_days,
        max_results=max_results,
        clinical_trials_only=clinical_trials_only,
        setting_term=None if use_fallback_query else setting_term,
    )
    page_token = page_state.get("page_token") if page_state is not None else None
    if page_token:
        params["pageToken"] = str(page_token)

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(CTGOV_STUDIES_URL, params=params)
        resp.raise_for_status()
        payload_json = resp.json()
        studies = payload_json.get("studies") or []
        # Fallback: if setting_term was too restrictive on page 1, retry without query.term
        if not studies and not page_token and setting_term and (clean_cond or condition):
            fallback_params = _build_ctgov_params(
                query=query,
                condition=clean_cond or condition,
                intervention=intervention,
                start_date=start_date,
                end_date=end_date,
                lookback_days=lookback_days,
                max_results=max_results,
                clinical_trials_only=clinical_trials_only,
                setting_term=None,
            )
            resp2 = await client.get(CTGOV_STUDIES_URL, params=fallback_params)
            resp2.raise_for_status()
            payload_json = resp2.json()
            studies = payload_json.get("studies") or []
            if page_state is not None:
                page_state["use_fallback_query"] = True

    if page_state is not None:
        next_token = payload_json.get("nextPageToken")
        page_state["page_token"] = next_token
        page_state["has_more"] = bool(studies) and bool(next_token)

    candidates: list[_CandidateStudy] = []
    linked_pmids: list[str] = []
    nct_hints: dict[str, tuple[str | None, str | None]] = {}

    for st in studies:
        protocol = st.get("protocolSection") or {}
        ident = protocol.get("identificationModule") or {}
        status_mod = protocol.get("statusModule") or {}
        desc_mod = protocol.get("descriptionModule") or {}
        nct_id = ident.get("nctId")
        if not nct_id:
            continue
        acronym = ident.get("acronym") or None
        md = ctgov_study_to_markdown(st)
        has_results = md is not None
        candidates.append(
            _CandidateStudy(
                dedup_key=f"nct:{nct_id}",
                source="clinicaltrials",
                external_id=nct_id,
                title=ident.get("officialTitle") or ident.get("briefTitle"),
                journal="ClinicalTrials.gov",
                pub_date=(status_mod.get("resultsFirstPostDateStruct") or {}).get("date")
                or (status_mod.get("lastUpdatePostDateStruct") or {}).get("date"),
                nct_id=nct_id,
                trial_name=acronym,
                url=f"https://clinicaltrials.gov/study/{nct_id}",
                abstract=desc_mod.get("briefSummary"),
                is_open_access=has_results,
                markdown=md,
            )
        )
        if follow_result_publications:
            for pmid in _extract_ctgov_result_pmids(st):
                if pmid not in nct_hints:
                    nct_hints[pmid] = (nct_id, acronym)
                    linked_pmids.append(pmid)

    if follow_result_publications and linked_pmids:
        cap = max(20, max_results * 3)
        try:
            linked_pubs = await fetch_pubmed_candidates_by_pmids(
                linked_pmids[:cap],
                nct_hints=nct_hints,
                start_date=start_date,
                end_date=end_date,
                lookback_days=lookback_days,
            )
            candidates.extend(linked_pubs)
        except (httpx.HTTPError, ET.ParseError) as exc:
            logger.warning("Failed to fetch CT.gov linked RESULT PMIDs: %s", exc)

    return candidates


def scan_local_folder_candidates(folder: str) -> list[_CandidateStudy]:
    """Scan a local inbox directory for PDF files keyed by SHA-256 content hash."""
    root = Path(folder).expanduser()
    if not root.exists() or not root.is_dir():
        return []
    candidates: list[_CandidateStudy] = []
    for pdf in sorted(root.rglob("*.pdf")):
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        candidates.append(
            _CandidateStudy(
                dedup_key=f"file:{digest}",
                source="local_folder",
                external_id=pdf.name,
                title=pdf.stem.replace("_", " "),
                journal="Local PDF",
                pub_date=datetime.fromtimestamp(pdf.stat().st_mtime, tz=UTC).date().isoformat(),
                url=str(pdf.resolve()),
                is_open_access=True,
                pdf_path=str(pdf.resolve()),
            )
        )
    return candidates


class StudyWatchStore:
    """SQLite-backed storage for opt-in study watches and discovered/extracted studies."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS watches (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    indication TEXT,
                    search_instructions TEXT,
                    sources_json TEXT NOT NULL,
                    query TEXT,
                    condition TEXT,
                    intervention TEXT,
                    local_folder TEXT,
                    extraction_question TEXT,
                    extraction_plan_json TEXT,
                    auto_plan INTEGER NOT NULL DEFAULT 1,
                    auto_extract INTEGER NOT NULL DEFAULT 1,
                    download_pdfs INTEGER NOT NULL DEFAULT 1,
                    pdf_dir TEXT,
                    open_access_only INTEGER NOT NULL DEFAULT 0,
                    clinical_trials_only INTEGER NOT NULL DEFAULT 1,
                    screen_relevance INTEGER NOT NULL DEFAULT 1,
                    screening_models_json TEXT NOT NULL DEFAULT '[]',
                    screening_consensus TEXT NOT NULL DEFAULT 'majority',
                    min_tfidf_score REAL NOT NULL DEFAULT 0.05,
                    follow_ctgov_publications INTEGER NOT NULL DEFAULT 1,
                    readout_policy TEXT NOT NULL DEFAULT 'all',
                    include_ae INTEGER NOT NULL DEFAULT 1,
                    start_date TEXT,
                    end_date TEXT,
                    lookback_days INTEGER,
                    max_results_per_source INTEGER NOT NULL DEFAULT 10,
                    out_dir TEXT,
                    created_at TEXT NOT NULL,
                    last_checked_at TEXT
                );

                CREATE TABLE IF NOT EXISTS discovered_studies (
                    id TEXT PRIMARY KEY,
                    watch_id TEXT NOT NULL,
                    dedup_key TEXT NOT NULL,
                    source TEXT NOT NULL,
                    external_id TEXT NOT NULL,
                    title TEXT,
                    journal TEXT,
                    pub_date TEXT,
                    doi TEXT,
                    nct_id TEXT,
                    trial_name TEXT,
                    url TEXT,
                    pdf_url TEXT,
                    pdf_path TEXT,
                    abstract TEXT,
                    is_open_access INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    study_category TEXT,
                    rejection_reason TEXT,
                    readout_type TEXT,
                    readout_label TEXT,
                    median_followup_months REAL,
                    is_latest_readout INTEGER,
                    tfidf_score REAL,
                    judge_votes_json TEXT NOT NULL DEFAULT '[]',
                    thread_id TEXT,
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    error_message TEXT,
                    study_json TEXT,
                    discovered_at TEXT NOT NULL,
                    extracted_at TEXT,
                    UNIQUE(watch_id, dedup_key),
                    FOREIGN KEY(watch_id) REFERENCES watches(id) ON DELETE CASCADE
                );
                """
            )
            # Safe additive migrations for existing SQLite databases
            watch_cols = {r["name"] for r in conn.execute("PRAGMA table_info(watches)").fetchall()}
            for col, ddl in (
                ("indication", "TEXT"),
                ("search_instructions", "TEXT"),
                ("download_pdfs", "INTEGER NOT NULL DEFAULT 1"),
                ("pdf_dir", "TEXT"),
                ("open_access_only", "INTEGER NOT NULL DEFAULT 0"),
                ("clinical_trials_only", "INTEGER NOT NULL DEFAULT 1"),
                ("screen_relevance", "INTEGER NOT NULL DEFAULT 1"),
                ("screening_models_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("screening_consensus", "TEXT NOT NULL DEFAULT 'majority'"),
                ("min_tfidf_score", "REAL NOT NULL DEFAULT 0.05"),
                ("follow_ctgov_publications", "INTEGER NOT NULL DEFAULT 1"),
                ("readout_policy", "TEXT NOT NULL DEFAULT 'all'"),
                ("start_date", "TEXT"),
                ("end_date", "TEXT"),
                ("target_relevant_count", "INTEGER"),
            ):
                if col not in watch_cols:
                    conn.execute(f"ALTER TABLE watches ADD COLUMN {col} {ddl}")

            study_cols = {r["name"] for r in conn.execute("PRAGMA table_info(discovered_studies)").fetchall()}
            for col, ddl in (
                ("pdf_url", "TEXT"),
                ("pdf_path", "TEXT"),
                ("trial_name", "TEXT"),
                ("study_category", "TEXT"),
                ("rejection_reason", "TEXT"),
                ("readout_type", "TEXT"),
                ("readout_label", "TEXT"),
                ("median_followup_months", "REAL"),
                ("is_latest_readout", "INTEGER"),
                ("tfidf_score", "REAL"),
                ("judge_votes_json", "TEXT NOT NULL DEFAULT '[]'"),
            ):
                if col not in study_cols:
                    conn.execute(f"ALTER TABLE discovered_studies ADD COLUMN {col} {ddl}")

    @staticmethod
    def _row_to_watch(row: sqlite3.Row) -> WatchSubscription:
        plan = (
            ExtractionPlan.model_validate_json(row["extraction_plan_json"])
            if row["extraction_plan_json"]
            else None
        )
        return WatchSubscription(
            id=row["id"],
            name=row["name"],
            enabled=bool(row["enabled"]),
            indication=row["indication"],
            search_instructions=row["search_instructions"],
            sources=json.loads(row["sources_json"]),
            query=row["query"],
            condition=row["condition"],
            intervention=row["intervention"],
            local_folder=row["local_folder"],
            extraction_question=row["extraction_question"],
            extraction_plan=plan,
            auto_plan=bool(row["auto_plan"]),
            auto_extract=bool(row["auto_extract"]),
            download_pdfs=bool(row["download_pdfs"]),
            pdf_dir=row["pdf_dir"],
            open_access_only=bool(row["open_access_only"]),
            clinical_trials_only=bool(row["clinical_trials_only"]),
            screen_relevance=bool(row["screen_relevance"]),
            screening_models=json.loads(row["screening_models_json"] or "[]"),
            screening_consensus=row["screening_consensus"] or "majority",
            min_tfidf_score=float(row["min_tfidf_score"]) if row["min_tfidf_score"] is not None else 0.05,
            follow_ctgov_publications=bool(row["follow_ctgov_publications"]),
            readout_policy=row["readout_policy"] or "all",
            include_ae=bool(row["include_ae"]),
            start_date=row["start_date"],
            end_date=row["end_date"],
            lookback_days=int(row["lookback_days"]) if row["lookback_days"] else None,
            max_results_per_source=int(row["max_results_per_source"]),
            target_relevant_count=int(row["target_relevant_count"])
            if row["target_relevant_count"] is not None
            else None,
            out_dir=row["out_dir"],
            created_at=row["created_at"],
            last_checked_at=row["last_checked_at"],
        )

    @staticmethod
    def _row_to_discovered(row: sqlite3.Row) -> DiscoveredStudyRecord:
        study = HarmonizedStudy.model_validate_json(row["study_json"]) if row["study_json"] else None
        return DiscoveredStudyRecord(
            id=row["id"],
            watch_id=row["watch_id"],
            dedup_key=row["dedup_key"],
            source=row["source"],
            external_id=row["external_id"],
            title=row["title"],
            journal=row["journal"],
            pub_date=row["pub_date"],
            doi=row["doi"],
            nct_id=row["nct_id"],
            trial_name=row["trial_name"],
            url=row["url"],
            pdf_url=row["pdf_url"],
            pdf_path=row["pdf_path"],
            abstract=row["abstract"],
            is_open_access=bool(row["is_open_access"]),
            status=row["status"],
            study_category=row["study_category"],
            rejection_reason=row["rejection_reason"],
            readout_type=row["readout_type"],
            readout_label=row["readout_label"],
            median_followup_months=float(row["median_followup_months"])
            if row["median_followup_months"] is not None
            else None,
            is_latest_readout=bool(row["is_latest_readout"])
            if row["is_latest_readout"] is not None
            else None,
            tfidf_score=float(row["tfidf_score"]) if row["tfidf_score"] is not None else None,
            judge_votes=[JudgeVote.model_validate(v) for v in json.loads(row["judge_votes_json"] or "[]")],
            thread_id=row["thread_id"],
            warnings=json.loads(row["warnings_json"] or "[]"),
            error_message=row["error_message"],
            study=study,
            discovered_at=row["discovered_at"],
            extracted_at=row["extracted_at"],
        )

    def create_watch(self, req: WatchCreateRequest) -> WatchSubscription:
        watch_id = str(uuid.uuid4())
        now = _utc_now()
        plan_json = sanitize_plan(req.extraction_plan).model_dump_json() if req.extraction_plan else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO watches (
                    id, name, enabled, indication, search_instructions, sources_json, query, condition, intervention,
                    local_folder, extraction_question, extraction_plan_json, auto_plan, auto_extract, download_pdfs,
                    pdf_dir, open_access_only, clinical_trials_only, screen_relevance, screening_models_json,
                    screening_consensus, min_tfidf_score, follow_ctgov_publications, readout_policy, include_ae,
                    start_date, end_date, lookback_days, max_results_per_source, target_relevant_count, out_dir, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    watch_id,
                    req.name,
                    int(req.enabled),
                    req.indication,
                    req.search_instructions,
                    json.dumps(req.sources),
                    req.query,
                    req.condition,
                    req.intervention,
                    req.local_folder,
                    req.extraction_question,
                    plan_json,
                    int(req.auto_plan),
                    int(req.auto_extract),
                    int(req.download_pdfs),
                    req.pdf_dir,
                    int(req.open_access_only),
                    int(req.clinical_trials_only),
                    int(req.screen_relevance),
                    json.dumps(req.screening_models),
                    req.screening_consensus,
                    req.min_tfidf_score,
                    int(req.follow_ctgov_publications),
                    req.readout_policy,
                    int(req.include_ae),
                    req.start_date,
                    req.end_date,
                    req.lookback_days if req.lookback_days is not None else 0,
                    req.max_results_per_source,
                    req.target_relevant_count,
                    req.out_dir,
                    now,
                ),
            )
        return self.get_watch(watch_id)  # type: ignore[return-value]

    def list_watches(self) -> list[WatchSubscription]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM watches ORDER BY created_at DESC").fetchall()
        return [self._row_to_watch(r) for r in rows]

    def get_watch(self, watch_id: str) -> WatchSubscription | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM watches WHERE id = ?", (watch_id,)).fetchone()
        return self._row_to_watch(row) if row else None

    def update_watch(self, watch_id: str, req: WatchUpdateRequest) -> WatchSubscription | None:
        existing = self.get_watch(watch_id)
        if not existing:
            return None
        patch = req.model_dump(exclude_unset=True)
        # If user changed extraction_question without pinning a new plan, clear cached plan so it regenerates
        if "extraction_question" in patch and "extraction_plan" not in patch:
            patch["extraction_plan"] = None
        merged = existing.model_copy(update=patch)
        plan_json = sanitize_plan(merged.extraction_plan).model_dump_json() if merged.extraction_plan else None
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE watches SET
                    name = ?, enabled = ?, indication = ?, search_instructions = ?, sources_json = ?, query = ?,
                    condition = ?, intervention = ?, local_folder = ?, extraction_question = ?,
                    extraction_plan_json = ?, auto_plan = ?, auto_extract = ?, download_pdfs = ?, pdf_dir = ?,
                    open_access_only = ?, clinical_trials_only = ?, screen_relevance = ?, screening_models_json = ?,
                    screening_consensus = ?, min_tfidf_score = ?, follow_ctgov_publications = ?,
                    readout_policy = ?, include_ae = ?, start_date = ?, end_date = ?, lookback_days = ?,
                    max_results_per_source = ?, target_relevant_count = ?, out_dir = ?
                WHERE id = ?
                """,
                (
                    merged.name,
                    int(merged.enabled),
                    merged.indication,
                    merged.search_instructions,
                    json.dumps(merged.sources),
                    merged.query,
                    merged.condition,
                    merged.intervention,
                    merged.local_folder,
                    merged.extraction_question,
                    plan_json,
                    int(merged.auto_plan),
                    int(merged.auto_extract),
                    int(merged.download_pdfs),
                    merged.pdf_dir,
                    int(merged.open_access_only),
                    int(merged.clinical_trials_only),
                    int(merged.screen_relevance),
                    json.dumps(merged.screening_models),
                    merged.screening_consensus,
                    merged.min_tfidf_score,
                    int(merged.follow_ctgov_publications),
                    merged.readout_policy,
                    int(merged.include_ae),
                    merged.start_date,
                    merged.end_date,
                    merged.lookback_days if merged.lookback_days is not None else 0,
                    merged.max_results_per_source,
                    merged.target_relevant_count,
                    merged.out_dir,
                    watch_id,
                ),
            )
        return self.get_watch(watch_id)

    def set_watch_plan(self, watch_id: str, plan: ExtractionPlan) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE watches SET extraction_plan_json = ? WHERE id = ?",
                (sanitize_plan(plan).model_dump_json(), watch_id),
            )

    def mark_checked(self, watch_id: str, checked_at: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE watches SET last_checked_at = ? WHERE id = ?", (checked_at, watch_id))

    def delete_watch(self, watch_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM discovered_studies WHERE watch_id = ?", (watch_id,))
            cur = conn.execute("DELETE FROM watches WHERE id = ?", (watch_id,))
        return cur.rowcount > 0

    def clear_discovered(self, watch_id: str) -> int:
        """Delete discovered study history for a watch so the next run re-discovers and re-screens fresh."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM discovered_studies WHERE watch_id = ?", (watch_id,))
            conn.execute("UPDATE watches SET last_checked_at = NULL WHERE id = ?", (watch_id,))
        return cur.rowcount

    def has_dedup_key(self, watch_id: str, dedup_key: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM discovered_studies WHERE watch_id = ? AND dedup_key = ?",
                (watch_id, dedup_key),
            ).fetchone()
        return row is not None

    def save_discovered(self, rec: DiscoveredStudyRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO discovered_studies (
                    id, watch_id, dedup_key, source, external_id, title, journal, pub_date, doi, nct_id,
                    trial_name, url, pdf_url, pdf_path, abstract, is_open_access, status, study_category,
                    rejection_reason, readout_type, readout_label, median_followup_months, is_latest_readout,
                    tfidf_score, judge_votes_json, thread_id, warnings_json, error_message, study_json,
                    discovered_at, extracted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.id,
                    rec.watch_id,
                    rec.dedup_key,
                    rec.source,
                    rec.external_id,
                    rec.title,
                    rec.journal,
                    rec.pub_date,
                    rec.doi,
                    rec.nct_id,
                    rec.trial_name,
                    rec.url,
                    rec.pdf_url,
                    rec.pdf_path,
                    rec.abstract,
                    int(rec.is_open_access),
                    rec.status,
                    rec.study_category,
                    rec.rejection_reason,
                    rec.readout_type,
                    rec.readout_label,
                    rec.median_followup_months,
                    int(rec.is_latest_readout) if rec.is_latest_readout is not None else None,
                    rec.tfidf_score,
                    json.dumps([v.model_dump() for v in rec.judge_votes]),
                    rec.thread_id,
                    json.dumps(rec.warnings),
                    rec.error_message,
                    rec.study.model_dump_json() if rec.study else None,
                    rec.discovered_at,
                    rec.extracted_at,
                ),
            )

    def get_discovered(self, watch_id: str, study_id: str) -> DiscoveredStudyRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM discovered_studies WHERE watch_id = ? AND id = ?",
                (watch_id, study_id),
            ).fetchone()
        return self._row_to_discovered(row) if row else None

    def list_discovered(
        self,
        watch_id: str,
        status: DiscoveredStatus | None = None,
    ) -> list[DiscoveredStudyRecord]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM discovered_studies WHERE watch_id = ? AND status = ? ORDER BY discovered_at DESC",
                    (watch_id, status),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM discovered_studies WHERE watch_id = ? ORDER BY discovered_at DESC",
                    (watch_id,),
                ).fetchall()
        return [self._row_to_discovered(r) for r in rows]

    def recompute_latest_readouts(self, watch_id: str) -> dict[str, bool | None]:
        """Recompute `is_latest_readout` per trial (nct_id / trial_name) across all eligible studies in a watch."""
        records = self.list_discovered(watch_id)
        groups: dict[str, list[DiscoveredStudyRecord]] = {}
        updates: dict[str, bool | None] = {}

        for rec in records:
            if rec.status in {"screened_out", "pending_screening"}:
                updates[rec.id] = None
                continue
            gkey = trial_group_key(rec.nct_id, rec.trial_name, rec.dedup_key)
            groups.setdefault(gkey, []).append(rec)

        for recs in groups.values():
            # Prefer peer-reviewed / local readout publications over CT.gov registry entries when both exist
            pubs = [r for r in recs if r.source != "clinicaltrials"]
            pool = pubs if pubs else recs
            winner = max(pool, key=lambda r: _record_rank_key(r))
            for r in recs:
                updates[r.id] = r.id == winner.id

        with self._connect() as conn:
            for rec_id, flag in updates.items():
                conn.execute(
                    "UPDATE discovered_studies SET is_latest_readout = ? WHERE id = ?",
                    (int(flag) if flag is not None else None, rec_id),
                )
        return updates


def _record_rank_key(rec: DiscoveredStudyRecord) -> tuple[int, str, str, float, int]:
    meta = rec.study.metadata if rec.study else None
    max_fu = rec.median_followup_months
    if rec.study:
        cohort_fus = [
            c.endpoints.median_followup_months
            for c in rec.study.cohorts
            if c.endpoints.median_followup_months is not None
        ]
        if cohort_fus:
            max_fu = max(cohort_fus)
    return readout_rank_key(
        readout_type=(meta.readout_type if meta and meta.readout_type else None) or rec.readout_type,
        pub_date=rec.pub_date,
        publication_year=meta.publication_year if meta else None,
        data_cutoff_date=meta.data_cutoff_date if meta else None,
        median_followup_months=max_fu,
    )


def _candidate_rank_key(cand: _CandidateStudy) -> tuple[int, str, str, float, int]:
    return readout_rank_key(
        readout_type=cand.readout_type,
        pub_date=cand.pub_date,
        median_followup_months=cand.median_followup_months,
    )


def _merge_candidate(existing: _CandidateStudy, incoming: _CandidateStudy) -> _CandidateStudy:
    """Merge duplicate candidates (e.g., CT.gov linked PMID + Europe PMC OA record) preserving richest metadata."""
    merged_pdfs = list(dict.fromkeys([*existing.pdf_urls, *incoming.pdf_urls]))
    return existing.model_copy(
        update={
            "nct_id": existing.nct_id or incoming.nct_id,
            "trial_name": existing.trial_name or incoming.trial_name,
            "pmcid": existing.pmcid or incoming.pmcid,
            "doi": existing.doi or incoming.doi,
            "abstract": existing.abstract or incoming.abstract,
            "title": existing.title or incoming.title,
            "journal": existing.journal or incoming.journal,
            "pub_date": existing.pub_date or incoming.pub_date,
            "url": existing.url or incoming.url,
            "pdf_urls": merged_pdfs,
            "is_open_access": existing.is_open_access or incoming.is_open_access,
            "markdown": existing.markdown or incoming.markdown,
        }
    )


def build_watch_export_rows(
    records: list[DiscoveredStudyRecord],
    latest_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Flatten extracted watch records, annotate `is_latest_readout`, and optionally keep only latest readouts."""
    all_cohorts: list[dict[str, Any]] = []
    all_aes: list[dict[str, Any]] = []
    for rec in records:
        if rec.status == "extracted" and rec.study:
            c_rows, ae_rows = flatten_study(rec.external_id, rec.study)
            for row in c_rows:
                row["pub_date"] = rec.pub_date
                if not row.get("nct_id") and rec.nct_id:
                    row["nct_id"] = rec.nct_id
                if not row.get("trial_name") and rec.trial_name:
                    row["trial_name"] = rec.trial_name
                if not row.get("readout_type") and rec.readout_type:
                    row["readout_type"] = rec.readout_type
                if not row.get("readout_label") and rec.readout_label:
                    row["readout_label"] = rec.readout_label
            all_cohorts.extend(c_rows)
            all_aes.extend(ae_rows)

    annotated_cohorts = annotate_latest_readouts(all_cohorts, latest_only=latest_only)
    if latest_only and all_aes:
        kept_sources = {r.get("source_id") for r in annotated_cohorts}
        all_aes = [a for a in all_aes if a.get("source_id") in kept_sources]
    return annotated_cohorts, all_aes


def _write_watch_exports(
    out_dir: str,
    records: list[DiscoveredStudyRecord],
    latest_only: bool = False,
) -> None:
    all_cohorts, all_aes = build_watch_export_rows(records, latest_only=latest_only)
    if not all_cohorts:
        return
    dest = Path(out_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "watch_cohorts.csv").write_bytes(to_csv_bytes(all_cohorts))
    if all_aes:
        (dest / "watch_adverse_events.csv").write_bytes(to_csv_bytes(all_aes))
    (dest / "watch_studies.xlsx").write_bytes(
        to_xlsx_bytes(all_cohorts, all_aes, group_by_indication=True)
    )


def _record_to_candidate(rec: DiscoveredStudyRecord) -> _CandidateStudy:
    pmcid: str | None = None
    if rec.url and "/PMC/" in rec.url:
        pmcid = rec.url.rstrip("/").split("/")[-1]
    elif rec.external_id.upper().startswith("PMC"):
        pmcid = rec.external_id.upper()
    return _CandidateStudy(
        existing_record_id=rec.id,
        dedup_key=rec.dedup_key,
        source=rec.source,
        external_id=rec.external_id,
        title=rec.title,
        journal=rec.journal,
        pub_date=rec.pub_date,
        doi=rec.doi,
        nct_id=rec.nct_id,
        trial_name=rec.trial_name,
        pmcid=pmcid,
        url=rec.url,
        abstract=rec.abstract,
        is_open_access=rec.is_open_access,
        pdf_path=rec.pdf_path,
        study_category=rec.study_category,
        rejection_reason=rec.rejection_reason,
        readout_type=rec.readout_type,
        readout_label=rec.readout_label,
        median_followup_months=rec.median_followup_months,
        tfidf_score=rec.tfidf_score,
        judge_votes=list(rec.judge_votes or []),
    )


def _candidate_to_pending_record(
    watch_id: str,
    cand: _CandidateStudy,
    discovered_at: str,
    judge_votes: list[JudgeVote] | None = None,
) -> DiscoveredStudyRecord:
    return DiscoveredStudyRecord(
        id=cand.existing_record_id or str(uuid.uuid4()),
        watch_id=watch_id,
        dedup_key=cand.dedup_key,
        source=cand.source,
        external_id=cand.external_id,
        title=cand.title,
        journal=cand.journal,
        pub_date=cand.pub_date,
        doi=cand.doi,
        nct_id=cand.nct_id,
        trial_name=cand.trial_name,
        url=cand.url,
        pdf_path=cand.pdf_path,
        abstract=cand.abstract,
        is_open_access=cand.is_open_access,
        status="pending_screening",
        study_category=cand.study_category,
        readout_type=cand.readout_type,
        readout_label=cand.readout_label,
        median_followup_months=cand.median_followup_months,
        tfidf_score=cand.tfidf_score,
        judge_votes=list(judge_votes if judge_votes is not None else cand.judge_votes),
        discovered_at=discovered_at,
    )


async def _invoke_fetcher(fn: Callable[..., Any], *, page_state: dict[str, Any] | None, **kwargs: Any) -> Any:
    """Call a source fetcher, passing `page_state` only if accepted (preserves compatibility with mocks)."""
    if page_state is not None and "page_state" in inspect.signature(fn).parameters:
        kwargs["page_state"] = page_state
    res = await fn(**kwargs)
    if page_state is not None and "page_state" not in inspect.signature(fn).parameters:
        page_state["has_more"] = False
    return res


async def _run_watch_pass(
    watch: WatchSubscription,
    store: StudyWatchStore,
    settings: Settings,
    *,
    tracker: _WatchProgressTracker,
    resumed_candidates: list[_CandidateStudy],
    resume_only: bool,
    page_states: dict[str, dict[str, Any]] | None,
    round_label: str = "",
) -> tuple[list[DiscoveredStudyRecord], dict[str, int], list[str]]:
    """Execute one fetch -> Stage-0 -> Stage-1 -> Stage-2/3 pass."""
    candidates: list[_CandidateStudy] = []
    source_errors: list[str] = []

    if resume_only:
        tracker.update(
            phase="Resuming pending screening",
            current_step=0,
            total_steps=len(resumed_candidates),
            log=(
                f"Resuming {len(resumed_candidates)} pending candidate(s) with saved judge votes."
                if resumed_candidates
                else "No pending candidates to resume."
            ),
        )
    else:
        for src_idx, src in enumerate(watch.sources, start=1):
            src_state = page_states.get(src) if page_states is not None else None
            if src_state is not None and not src_state.get("has_more", True):
                continue
            tracker.update(
                phase=f"{round_label}Fetching sources ({src_idx}/{len(watch.sources)})",
                current_step=src_idx,
                total_steps=len(watch.sources),
                current_item=src,
                log=f"{round_label}Querying {src}…",
            )
            before_n = len(candidates)
            try:
                if src == "pubmed":
                    if not watch.query:
                        source_errors.append("pubmed skipped: no query configured")
                        if src_state is not None:
                            src_state["has_more"] = False
                        continue
                    candidates.extend(
                        await _invoke_fetcher(
                            fetch_pubmed_candidates,
                            page_state=src_state,
                            query=watch.query,
                            start_date=watch.start_date,
                            end_date=watch.end_date,
                            lookback_days=watch.lookback_days,
                            max_results=watch.max_results_per_source,
                            clinical_trials_only=watch.clinical_trials_only,
                        )
                    )
                elif src == "europe_pmc":
                    if not watch.query:
                        source_errors.append("europe_pmc skipped: no query configured")
                        if src_state is not None:
                            src_state["has_more"] = False
                        continue
                    candidates.extend(
                        await _invoke_fetcher(
                            fetch_europe_pmc_candidates,
                            page_state=src_state,
                            query=watch.query,
                            max_results=watch.max_results_per_source,
                            open_access_only=watch.open_access_only,
                            start_date=watch.start_date,
                            end_date=watch.end_date,
                            lookback_days=watch.lookback_days,
                            clinical_trials_only=watch.clinical_trials_only,
                        )
                    )
                elif src == "clinicaltrials":
                    if not (watch.query or watch.condition or watch.intervention):
                        source_errors.append("clinicaltrials skipped: no query/condition/intervention configured")
                        if src_state is not None:
                            src_state["has_more"] = False
                        continue
                    candidates.extend(
                        await _invoke_fetcher(
                            fetch_clinicaltrials_candidates,
                            page_state=src_state,
                            query=watch.query,
                            condition=watch.condition,
                            intervention=watch.intervention,
                            start_date=watch.start_date,
                            end_date=watch.end_date,
                            lookback_days=watch.lookback_days,
                            max_results=watch.max_results_per_source,
                            clinical_trials_only=watch.clinical_trials_only,
                            follow_result_publications=watch.follow_ctgov_publications,
                            indication=watch.indication,
                        )
                    )
                elif src == "local_folder":
                    if src_state is not None:
                        src_state["has_more"] = False
                    if not watch.local_folder:
                        source_errors.append("local_folder skipped: no local_folder configured")
                        continue
                    candidates.extend(scan_local_folder_candidates(watch.local_folder))
                tracker.update(log=f"{round_label}{src}: returned {len(candidates) - before_n} candidate(s)")
            except (httpx.HTTPError, ET.ParseError, OSError, ValueError) as exc:
                if src_state is not None:
                    src_state["has_more"] = False
                detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                logger.warning("Watcher source %s failed for watch %s: %s", src, watch.id, detail)
                source_errors.append(f"{src}: {detail}")
                tracker.update(log=f"{round_label}{src} warning: {detail}")

    # Deduplicate within this cycle (by dedup_key AND normalized title to collapse preprint/published duplicates)
    # and skip studies already persisted in this watch
    cycle_by_key: dict[str, _CandidateStudy] = {}
    key_by_title: dict[str, str] = {}
    for cand in candidates:
        if store.has_dedup_key(watch.id, cand.dedup_key):
            continue
        if cand.dedup_key in cycle_by_key:
            cycle_by_key[cand.dedup_key] = _merge_candidate(cycle_by_key[cand.dedup_key], cand)
            continue
        tkey = _normalize_title_key(cand.title) if cand.source in {"pubmed", "europe_pmc"} else None
        if tkey and tkey in key_by_title:
            existing_key = key_by_title[tkey]
            existing = cycle_by_key[existing_key]
            # Prefer peer-reviewed PMID record over preprint/EPMC record
            if cand.dedup_key.startswith("pmid:") and not existing_key.startswith("pmid:"):
                del cycle_by_key[existing_key]
                cycle_by_key[cand.dedup_key] = _merge_candidate(cand, existing)
                key_by_title[tkey] = cand.dedup_key
            else:
                cycle_by_key[existing_key] = _merge_candidate(existing, cand)
            continue
        cycle_by_key[cand.dedup_key] = cand
        if tkey:
            key_by_title[tkey] = cand.dedup_key
    fresh_candidates = list(cycle_by_key.values())
    if not resume_only:
        tracker.update(
            phase="Stage-0 TF-IDF pre-filter",
            current_step=0,
            total_steps=len(fresh_candidates),
            current_item=None,
            log=f"Found {len(fresh_candidates)} new deduplicated candidate(s) across {len(watch.sources)} source(s).",
        )

    new_items: list[DiscoveredStudyRecord] = []
    pdfs_downloaded_count = 0
    extracted_count = 0
    queued_abstract_count = 0
    queued_extract_count = 0
    pending_screening_count = 0
    screened_out_count = 0
    superseded_count = 0
    failed_count = 0

    # Stage 0: Fast deterministic + TF-IDF cosine pre-filter & ranking (zero LLM cost)
    target_indication = watch.indication or watch.condition or watch.query or watch.name
    if resume_only:
        stage0_survivors = list(resumed_candidates)
    elif watch.screen_relevance and fresh_candidates:
        stage0_survivors, stage0_rejected = score_and_prefilter_candidates(
            fresh_candidates,
            target_indication=target_indication,
            clinical_trials_only=watch.clinical_trials_only,
            min_tfidf_score=watch.min_tfidf_score,
        )
        for rej in stage0_rejected:
            rec = DiscoveredStudyRecord(
                id=str(uuid.uuid4()),
                watch_id=watch.id,
                dedup_key=rej.dedup_key,
                source=rej.source,
                external_id=rej.external_id,
                title=rej.title,
                journal=rej.journal,
                pub_date=rej.pub_date,
                doi=rej.doi,
                nct_id=rej.nct_id,
                trial_name=rej.trial_name,
                url=rej.url,
                abstract=rej.abstract,
                is_open_access=rej.is_open_access,
                status="screened_out",
                study_category=rej.study_category,
                rejection_reason=rej.rejection_reason,
                tfidf_score=rej.tfidf_score,
                discovered_at=_utc_now(),
            )
            store.save_discovered(rec)
            new_items.append(rec)
            screened_out_count += 1
        tracker.update(
            log=f"Stage-0 TF-IDF & rules: {len(stage0_survivors)} kept, {len(stage0_rejected)} obvious false positives blocked.",
        )

        # Stage 0b: Semantic study-type router (fast dense/n-gram prototype routing before LLM judges)
        if settings.enable_semantic_router and watch.clinical_trials_only and stage0_survivors:
            routable_indices = [
                idx
                for idx, c in enumerate(stage0_survivors)
                if c.source in {"pubmed", "europe_pmc"} and not c.nct_id
            ]
            if routable_indices:
                tracker.update(
                    phase="Stage-0 semantic router",
                    current_step=0,
                    total_steps=len(routable_indices),
                    current_item=None,
                )
                route_texts = [
                    f"{stage0_survivors[i].title or ''} {stage0_survivors[i].abstract or ''}"[:1500]
                    for i in routable_indices
                ]
                route_decisions, router_backend = await route_study_types(route_texts, settings)
                rejected_idx_set: set[int] = set()
                for idx, rdec in zip(routable_indices, route_decisions, strict=True):
                    if not rdec.should_reject:
                        continue
                    rej = stage0_survivors[idx]
                    rejected_idx_set.add(idx)
                    rec = DiscoveredStudyRecord(
                        id=str(uuid.uuid4()),
                        watch_id=watch.id,
                        dedup_key=rej.dedup_key,
                        source=rej.source,
                        external_id=rej.external_id,
                        title=rej.title,
                        journal=rej.journal,
                        pub_date=rej.pub_date,
                        doi=rej.doi,
                        nct_id=rej.nct_id,
                        trial_name=rej.trial_name,
                        url=rej.url,
                        abstract=rej.abstract,
                        is_open_access=rej.is_open_access,
                        status="screened_out",
                        study_category=rdec.route,
                        rejection_reason=(
                            f"[Stage-0 semantic router ({router_backend})] "
                            f"Routed as {rdec.route} ({rdec.score:.2f} vs trial {rdec.trial_score:.2f})"
                        ),
                        tfidf_score=rej.tfidf_score,
                        discovered_at=_utc_now(),
                    )
                    store.save_discovered(rec)
                    new_items.append(rec)
                    screened_out_count += 1
                if rejected_idx_set:
                    stage0_survivors = [c for i, c in enumerate(stage0_survivors) if i not in rejected_idx_set]
                tracker.update(
                    log=(
                        f"Stage-0 semantic router ({router_backend}): "
                        f"{len(rejected_idx_set)} non-trial false positive(s) routed out, {len(stage0_survivors)} sent to LLM judges."
                    ),
                )
    else:
        stage0_survivors = fresh_candidates

    # Include any previously paused pending_screening candidates alongside fresh Stage-0 survivors
    if not resume_only and resumed_candidates:
        resumed_keys = {rc.dedup_key for rc in resumed_candidates}
        stage0_survivors = [
            *resumed_candidates,
            *[c for c in stage0_survivors if c.dedup_key not in resumed_keys],
        ]
        tracker.update(log=f"Also resuming {len(resumed_candidates)} previously paused candidate(s).")

    # Stage 1: Sequential single- or multi-LLM judge abstract eligibility & readout screening
    eligible_candidates: list[_CandidateStudy] = []
    if watch.screen_relevance and stage0_survivors:
        local_cands = [c for c in stage0_survivors if c.source == "local_folder"]
        to_screen = [c for c in stage0_survivors if c.source != "local_folder"]
        eligible_candidates.extend(local_cands)

        if to_screen:
            # Checkpoint every Stage-0 survivor to SQLite as pending_screening before LLM judges start,
            # so stopping/rate-limiting mid-run preserves exact progress and allows switching models & resuming.
            checkpoint_ts = _utc_now()
            checkpoint_records: list[DiscoveredStudyRecord] = []
            for idx, cand in enumerate(to_screen):
                rec_id = cand.existing_record_id or str(uuid.uuid4())
                if not cand.existing_record_id:
                    cand = cand.model_copy(update={"existing_record_id": rec_id})
                    to_screen[idx] = cand
                cp_rec = _candidate_to_pending_record(watch.id, cand, checkpoint_ts)
                store.save_discovered(cp_rec)
                checkpoint_records.append(cp_rec)

            def _persist_vote(cand_idx: int, vote_recs: list[JudgeVote]) -> None:
                updated_cp = checkpoint_records[cand_idx].model_copy(update={"judge_votes": vote_recs})
                checkpoint_records[cand_idx] = updated_cp
                store.save_discovered(updated_cp)

            judge_results, judge_errors = await screen_candidates_with_judges(
                to_screen,
                target_indication=target_indication,
                settings=settings,
                models=watch.screening_models,
                consensus=watch.screening_consensus,
                search_instructions=watch.search_instructions,
                on_progress=lambda phase, cur, tot, item, log: tracker.update(
                    phase=phase,
                    current_step=cur,
                    total_steps=tot,
                    current_item=item,
                    log=log,
                ),
                on_vote_saved=_persist_vote,
                is_cancelled=lambda: is_watch_cancelled(watch.id),
            )
            source_errors.extend(judge_errors)
            for cand_idx, (cand, (decision, votes, is_final)) in enumerate(
                zip(to_screen, judge_results, strict=True)
            ):
                if not is_final:
                    # Keep undecided candidate safely in pending_screening with its partial judge_votes
                    pending_rec = checkpoint_records[cand_idx].model_copy(update={"judge_votes": votes})
                    store.save_discovered(pending_rec)
                    new_items.append(pending_rec)
                    pending_screening_count += 1
                    continue
                if decision is None:
                    eligible_candidates.append(cand.model_copy(update={"judge_votes": votes}))
                    continue
                if not decision.is_relevant:
                    rec = DiscoveredStudyRecord(
                        id=cand.existing_record_id or str(uuid.uuid4()),
                        watch_id=watch.id,
                        dedup_key=cand.dedup_key,
                        source=cand.source,
                        external_id=cand.external_id,
                        title=cand.title,
                        journal=cand.journal,
                        pub_date=cand.pub_date,
                        doi=cand.doi,
                        nct_id=_extract_nct_id(decision.nct_id) or cand.nct_id,
                        trial_name=decision.trial_name or cand.trial_name,
                        url=cand.url,
                        abstract=cand.abstract,
                        is_open_access=cand.is_open_access,
                        status="screened_out",
                        study_category=decision.study_category,
                        rejection_reason=decision.rejection_reason
                        or f"Screened out ({decision.study_category})",
                        readout_type=decision.readout_type,
                        readout_label=decision.readout_label,
                        median_followup_months=decision.median_followup_months,
                        tfidf_score=cand.tfidf_score,
                        judge_votes=votes,
                        discovered_at=_utc_now(),
                    )
                    store.save_discovered(rec)
                    new_items.append(rec)
                    screened_out_count += 1
                    continue

                eligible_candidates.append(
                    cand.model_copy(
                        update={
                            "study_category": decision.study_category,
                            "trial_name": decision.trial_name or cand.trial_name,
                            "nct_id": _extract_nct_id(decision.nct_id) or cand.nct_id,
                            "readout_type": decision.readout_type,
                            "readout_label": decision.readout_label,
                            "median_followup_months": decision.median_followup_months,
                            "judge_votes": votes,
                        }
                    )
                )
    else:
        eligible_candidates = stage0_survivors

    # Stage 2: Apply readout_policy ('latest_only' or 'primary_only') across literature readouts per trial
    selected_candidates: list[_CandidateStudy] = []
    if watch.readout_policy in {"latest_only", "primary_only"} and eligible_candidates:
        existing_pubs = [
            r
            for r in store.list_discovered(watch.id)
            if r.status not in {"screened_out", "failed", "pending_screening"} and r.source in {"pubmed", "europe_pmc"}
        ]
        # Build per-trial pools containing both existing records ("rec:<id>") and fresh candidates ("cand:<dedup_key>")
        pub_groups: dict[str, list[tuple[str, tuple[int, str, str, float, int], str | None, str]]] = {}
        for r in existing_pubs:
            gkey = trial_group_key(r.nct_id, r.trial_name, r.dedup_key)
            pub_groups.setdefault(gkey, []).append(
                (f"rec:{r.id}", _record_rank_key(r), r.readout_type, normalize_date_sort_key(r.pub_date))
            )
        for cand in eligible_candidates:
            if cand.source not in {"pubmed", "europe_pmc"}:
                continue
            gkey = trial_group_key(cand.nct_id, cand.trial_name, cand.dedup_key)
            pub_groups.setdefault(gkey, []).append(
                (
                    f"cand:{cand.dedup_key}",
                    _candidate_rank_key(cand),
                    cand.readout_type,
                    normalize_date_sort_key(cand.pub_date),
                )
            )

        winning_keys: dict[str, str] = {}
        for gkey, entries in pub_groups.items():
            if watch.readout_policy == "latest_only":
                winning_keys[gkey] = max(entries, key=lambda e: e[1])[0]
            else:
                # primary_only: prefer explicit primary_analysis, else earliest main readout
                primaries = [e for e in entries if e[2] == "primary_analysis"]
                pool = primaries if primaries else [e for e in entries if e[1][0] == 1] or entries
                winning_keys[gkey] = min(pool, key=lambda e: (e[3] or "9999-99-99", e[1][3]))[0]

        for cand in eligible_candidates:
            if cand.source in {"pubmed", "europe_pmc"}:
                gkey = trial_group_key(cand.nct_id, cand.trial_name, cand.dedup_key)
                if winning_keys.get(gkey) != f"cand:{cand.dedup_key}":
                    reason = (
                        "Superseded by a more updated readout for this trial"
                        if watch.readout_policy == "latest_only"
                        else "Filtered out by primary_only readout policy"
                    )
                    rec = DiscoveredStudyRecord(
                        id=cand.existing_record_id or str(uuid.uuid4()),
                        watch_id=watch.id,
                        dedup_key=cand.dedup_key,
                        source=cand.source,
                        external_id=cand.external_id,
                        title=cand.title,
                        journal=cand.journal,
                        pub_date=cand.pub_date,
                        doi=cand.doi,
                        nct_id=cand.nct_id,
                        trial_name=cand.trial_name,
                        url=cand.url,
                        abstract=cand.abstract,
                        is_open_access=cand.is_open_access,
                        status="superseded_readout",
                        study_category=cand.study_category,
                        rejection_reason=reason,
                        readout_type=cand.readout_type,
                        readout_label=cand.readout_label,
                        median_followup_months=cand.median_followup_months,
                        is_latest_readout=False,
                        tfidf_score=cand.tfidf_score,
                        judge_votes=cand.judge_votes,
                        discovered_at=_utc_now(),
                    )
                    store.save_discovered(rec)
                    new_items.append(rec)
                    superseded_count += 1
                    continue
            selected_candidates.append(cand)
    else:
        selected_candidates = eligible_candidates

    # Resolve shared plan once if watch has extraction_question and no pinned plan yet
    shared_plan: ExtractionPlan | None = watch.extraction_plan
    if selected_candidates and watch.auto_extract and not shared_plan and watch.extraction_question:
        try:
            shared_plan = await generate_extraction_plan(watch.extraction_question, settings)
            store.set_watch_plan(watch.id, shared_plan)
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            source_errors.append(f"plan_generation: {exc}")

    pdf_dest_dir = (
        Path(watch.pdf_dir).expanduser()
        if watch.pdf_dir
        else (
            Path(watch.out_dir).expanduser() / "pdfs"
            if watch.out_dir
            else Path(settings.watcher_db_path).parent / "pdfs" / watch.id
        )
    )

    for cand_pos, cand in enumerate(selected_candidates, start=1):
        discovered_at = _utc_now()
        rec_id = cand.existing_record_id or str(uuid.uuid4())
        if is_watch_cancelled(watch.id):
            # Preserve already-approved relevant trials as queued_for_extraction so nothing is lost on stop!
            rec = DiscoveredStudyRecord(
                id=rec_id,
                watch_id=watch.id,
                dedup_key=cand.dedup_key,
                source=cand.source,
                external_id=cand.external_id,
                title=cand.title,
                journal=cand.journal,
                pub_date=cand.pub_date,
                doi=cand.doi,
                nct_id=cand.nct_id,
                trial_name=cand.trial_name,
                url=cand.url,
                pdf_path=cand.pdf_path,
                abstract=cand.abstract,
                is_open_access=cand.is_open_access,
                status="queued_for_extraction",
                study_category=cand.study_category,
                readout_type=cand.readout_type,
                readout_label=cand.readout_label,
                median_followup_months=cand.median_followup_months,
                tfidf_score=cand.tfidf_score,
                judge_votes=cand.judge_votes,
                discovered_at=discovered_at,
            )
            store.save_discovered(rec)
            new_items.append(rec)
            queued_extract_count += 1
            continue
        item_label = f"{cand.trial_name or cand.nct_id or cand.external_id}: {(cand.title or '')[:70]}"
        tracker.update(
            phase="Extracting trials" if watch.auto_extract else "Checking open-access PDFs",
            current_step=cand_pos,
            total_steps=len(selected_candidates),
            current_item=item_label,
        )

        # Attempt to download open-access PDF whenever enabled (for non-local sources)
        saved_pdf_path = cand.pdf_path
        downloaded_pdf_url: str | None = None
        if watch.download_pdfs and not saved_pdf_path and cand.source in {"europe_pmc", "pubmed"}:
            saved_pdf_path, downloaded_pdf_url = await download_oa_pdf(cand, pdf_dest_dir)
            if saved_pdf_path:
                pdfs_downloaded_count += 1
                cand.is_open_access = True

        if not watch.auto_extract:
            rec = DiscoveredStudyRecord(
                id=rec_id,
                watch_id=watch.id,
                dedup_key=cand.dedup_key,
                source=cand.source,
                external_id=cand.external_id,
                title=cand.title,
                journal=cand.journal,
                pub_date=cand.pub_date,
                doi=cand.doi,
                nct_id=cand.nct_id,
                trial_name=cand.trial_name,
                url=cand.url,
                pdf_url=downloaded_pdf_url,
                pdf_path=saved_pdf_path,
                abstract=cand.abstract,
                is_open_access=cand.is_open_access,
                status="queued_for_extraction",
                study_category=cand.study_category,
                readout_type=cand.readout_type,
                readout_label=cand.readout_label,
                median_followup_months=cand.median_followup_months,
                tfidf_score=cand.tfidf_score,
                judge_votes=cand.judge_votes,
                discovered_at=discovered_at,
            )
            store.save_discovered(rec)
            new_items.append(rec)
            queued_extract_count += 1
            continue

        # Attempt to obtain full-text Markdown (prefer crisp JATS XML, fall back to Marker OCR on downloaded/local PDF)
        markdown = cand.markdown
        error_msg: str | None = None
        try:
            if markdown is None and cand.pmcid and cand.is_open_access:
                markdown = await fetch_europe_pmc_fulltext_markdown(cand.pmcid)
            if markdown is None and saved_pdf_path:
                pdf_file = Path(saved_pdf_path)
                markdown = await parse_pdf_cached(pdf_file.read_bytes(), pdf_file.name, settings)
        except (httpx.HTTPError, ET.ParseError, OSError, ValueError, RuntimeError) as exc:
            error_msg = f"Full-text retrieval failed: {exc}"

        if error_msg:
            rec = DiscoveredStudyRecord(
                id=rec_id,
                watch_id=watch.id,
                dedup_key=cand.dedup_key,
                source=cand.source,
                external_id=cand.external_id,
                title=cand.title,
                journal=cand.journal,
                pub_date=cand.pub_date,
                doi=cand.doi,
                nct_id=cand.nct_id,
                trial_name=cand.trial_name,
                url=cand.url,
                pdf_url=downloaded_pdf_url,
                pdf_path=saved_pdf_path,
                abstract=cand.abstract,
                is_open_access=cand.is_open_access,
                status="failed",
                study_category=cand.study_category,
                readout_type=cand.readout_type,
                readout_label=cand.readout_label,
                median_followup_months=cand.median_followup_months,
                tfidf_score=cand.tfidf_score,
                judge_votes=cand.judge_votes,
                error_message=error_msg,
                discovered_at=discovered_at,
            )
            store.save_discovered(rec)
            new_items.append(rec)
            failed_count += 1
            continue

        if not markdown or len(markdown.strip()) < 80:
            # Paywalled journal article or CT.gov trial without posted results -> queue digest entry
            rec = DiscoveredStudyRecord(
                id=rec_id,
                watch_id=watch.id,
                dedup_key=cand.dedup_key,
                source=cand.source,
                external_id=cand.external_id,
                title=cand.title,
                journal=cand.journal,
                pub_date=cand.pub_date,
                doi=cand.doi,
                nct_id=cand.nct_id,
                trial_name=cand.trial_name,
                url=cand.url,
                pdf_url=downloaded_pdf_url,
                pdf_path=saved_pdf_path,
                abstract=cand.abstract,
                is_open_access=False,
                status="queued_abstract_only",
                study_category=cand.study_category,
                readout_type=cand.readout_type,
                readout_label=cand.readout_label,
                median_followup_months=cand.median_followup_months,
                tfidf_score=cand.tfidf_score,
                judge_votes=cand.judge_votes,
                discovered_at=discovered_at,
            )
            store.save_discovered(rec)
            new_items.append(rec)
            queued_abstract_count += 1
            continue

        # Run LangGraph extraction workflow on the newly discovered full-text study
        thread_id = str(uuid.uuid4())
        try:
            graph_result = await extraction_graph.ainvoke(
                {
                    "source_id": Path(saved_pdf_path).name if saved_pdf_path else cand.external_id,
                    "markdown": markdown,
                    "question": None if shared_plan else watch.extraction_question,
                    "extraction_plan": shared_plan.model_dump() if shared_plan else None,
                    "auto_plan": watch.auto_plan if (not shared_plan and not watch.extraction_question) else False,
                    "include_ae": watch.include_ae,
                    "max_chunks": 5,
                    "enable_gap_fill": True,
                    "gap_fill_attempts": 0,
                    "max_gap_fill_attempts": 1,
                    "retry_targets": ["metadata", "baseline", "endpoints", "ae"]
                    if watch.include_ae
                    else ["metadata", "baseline", "endpoints"],
                },
                config={"configurable": {"thread_id": thread_id, "settings": settings}},
            )
            study_obj = HarmonizedStudy.model_validate(graph_result["study"])
            cohort_fus = [
                c.endpoints.median_followup_months
                for c in study_obj.cohorts
                if c.endpoints.median_followup_months is not None
            ]
            resolved_fu = max(cohort_fus) if cohort_fus else cand.median_followup_months
            resolved_readout_type = (
                study_obj.metadata.readout_type
                if study_obj.metadata.readout_type and study_obj.metadata.readout_type != "unspecified"
                else cand.readout_type
            )
            rec = DiscoveredStudyRecord(
                id=rec_id,
                watch_id=watch.id,
                dedup_key=cand.dedup_key,
                source=cand.source,
                external_id=cand.external_id,
                title=cand.title,
                journal=cand.journal,
                pub_date=cand.pub_date,
                doi=cand.doi,
                nct_id=cand.nct_id or study_obj.metadata.nct_id,
                trial_name=study_obj.metadata.trial_name or cand.trial_name,
                url=cand.url,
                pdf_url=downloaded_pdf_url,
                pdf_path=saved_pdf_path,
                abstract=cand.abstract,
                is_open_access=True,
                status="extracted",
                study_category=cand.study_category,
                readout_type=resolved_readout_type,
                readout_label=study_obj.metadata.readout_label or cand.readout_label,
                median_followup_months=resolved_fu,
                tfidf_score=cand.tfidf_score,
                judge_votes=cand.judge_votes,
                thread_id=thread_id,
                warnings=graph_result.get("warnings", []),
                study=study_obj,
                discovered_at=discovered_at,
                extracted_at=_utc_now(),
            )
            store.save_discovered(rec)
            new_items.append(rec)
            extracted_count += 1
        except Exception as exc:  # noqa: BLE001
            rec = DiscoveredStudyRecord(
                id=rec_id,
                watch_id=watch.id,
                dedup_key=cand.dedup_key,
                source=cand.source,
                external_id=cand.external_id,
                title=cand.title,
                journal=cand.journal,
                pub_date=cand.pub_date,
                doi=cand.doi,
                nct_id=cand.nct_id,
                trial_name=cand.trial_name,
                url=cand.url,
                pdf_url=downloaded_pdf_url,
                pdf_path=saved_pdf_path,
                abstract=cand.abstract,
                is_open_access=cand.is_open_access,
                status="failed",
                study_category=cand.study_category,
                readout_type=cand.readout_type,
                readout_label=cand.readout_label,
                median_followup_months=cand.median_followup_months,
                tfidf_score=cand.tfidf_score,
                judge_votes=cand.judge_votes,
                error_message=str(exc),
                discovered_at=discovered_at,
            )
            store.save_discovered(rec)
            new_items.append(rec)
            failed_count += 1

    return (
        new_items,
        {
            "pdfs_downloaded": pdfs_downloaded_count,
            "extracted": extracted_count,
            "queued_abstract": queued_abstract_count,
            "queued_extract": queued_extract_count,
            "pending_screening": pending_screening_count,
            "screened_out": screened_out_count,
            "superseded": superseded_count,
            "failed": failed_count,
        },
        source_errors,
    )


async def run_watch_cycle(
    watch_id: str,
    store: StudyWatchStore,
    settings: Settings,
    resume_only: bool = False,
    target_relevant_count: int | None = None,
    max_pages: int = 8,
) -> WatchRunResult:
    """Execute one or more paginated poll-and-screen cycles until `target_relevant_count` is reached (or resume paused screening)."""
    watch = store.get_watch(watch_id)
    if not watch:
        raise ValueError(f"Watch '{watch_id}' not found")

    checked_at = _utc_now()
    existing_pending_records = store.list_discovered(watch.id, status="pending_screening")
    resumed_candidates = [_record_to_candidate(r) for r in existing_pending_records]

    effective_target = target_relevant_count if target_relevant_count is not None else watch.target_relevant_count
    op_label = (
        "Resume Screening"
        if resume_only
        else (f"Discover & Screen (Target: {effective_target})" if effective_target else "Discover & Screen")
    )
    tracker = _WatchProgressTracker(watch.id, op_label)

    def _count_relevant() -> int:
        return sum(
            1
            for r in store.list_discovered(watch.id)
            if r.status not in {"screened_out", "pending_screening", "failed"}
        )

    all_new_items: list[DiscoveredStudyRecord] = []
    all_source_errors: list[str] = []
    totals = {
        "pdfs_downloaded": 0,
        "extracted": 0,
        "queued_abstract": 0,
        "queued_extract": 0,
        "pending_screening": 0,
        "screened_out": 0,
        "superseded": 0,
        "failed": 0,
    }

    if effective_target and not resume_only and not resumed_candidates and _count_relevant() >= effective_target:
        cur_rel = _count_relevant()
        tracker.finish(f"Already at {cur_rel}/{effective_target} relevant trials — raise Target to search deeper.")
        return WatchRunResult(
            watch_id=watch.id,
            watch_name=watch.name,
            checked_at=checked_at,
            sources_checked=watch.sources,
            new_discovered=0,
            pdfs_downloaded_count=0,
            extracted_count=0,
            queued_abstract_only_count=0,
            queued_for_extraction_count=0,
            pending_screening_count=0,
            screened_out_count=0,
            superseded_count=0,
            failed_count=0,
            source_errors=[],
            new_items=[],
        )

    max_rounds = 1 if (resume_only or not effective_target) else max(1, min(max_pages, 10))
    page_states: dict[str, dict[str, Any]] | None = (
        {src: {"has_more": True} for src in watch.sources} if (effective_target and not resume_only) else None
    )

    for page_round in range(1, max_rounds + 1):
        round_label = f"[Page {page_round}] " if effective_target and not resume_only else ""
        pass_items, pass_counts, pass_errors = await _run_watch_pass(
            watch,
            store,
            settings,
            tracker=tracker,
            resumed_candidates=resumed_candidates if page_round == 1 else [],
            resume_only=resume_only,
            page_states=page_states,
            round_label=round_label,
        )
        all_new_items.extend(pass_items)
        all_source_errors.extend(pass_errors)
        for k, v in pass_counts.items():
            totals[k] += v

        if not effective_target or resume_only:
            break
        if is_watch_cancelled(watch.id) or pass_counts["pending_screening"] > 0:
            break
        cur_rel = _count_relevant()
        tracker.update(log=f"Page {page_round} complete: {cur_rel}/{effective_target} relevant trial(s) so far.")
        if cur_rel >= effective_target:
            tracker.update(log=f"Reached target of {effective_target} relevant trial(s)!")
            break
        if page_states is None or not any(
            page_states[s].get("has_more") for s in watch.sources if s != "local_folder"
        ):
            tracker.update(log="All configured sources exhausted before hitting target count.")
            break

    latest_flags = store.recompute_latest_readouts(watch.id)
    all_new_items = [
        item.model_copy(update={"is_latest_readout": latest_flags.get(item.id, item.is_latest_readout)})
        for item in all_new_items
    ]

    store.mark_checked(watch.id, checked_at)

    if watch.out_dir and totals["extracted"] > 0:
        _write_watch_exports(
            watch.out_dir,
            store.list_discovered(watch.id, status="extracted"),
            latest_only=(watch.readout_policy == "latest_only"),
        )

    pending_note = (
        f", {totals['pending_screening']} paused pending screening (switch models & click Resume Screening)"
        if totals["pending_screening"]
        else ""
    )
    target_note = f" ({_count_relevant()}/{effective_target} target relevant)" if effective_target else ""
    tracker.finish(
        f"Done{target_note}: {totals['extracted']} extracted, {totals['queued_extract']} queued, "
        f"{totals['queued_abstract']} paywalled, {totals['screened_out']} blocked, {totals['failed']} failed{pending_note}."
    )

    return WatchRunResult(
        watch_id=watch.id,
        watch_name=watch.name,
        checked_at=checked_at,
        sources_checked=watch.sources,
        new_discovered=len(all_new_items),
        pdfs_downloaded_count=totals["pdfs_downloaded"],
        extracted_count=totals["extracted"],
        queued_abstract_only_count=totals["queued_abstract"],
        queued_for_extraction_count=totals["queued_extract"],
        pending_screening_count=totals["pending_screening"],
        screened_out_count=totals["screened_out"],
        superseded_count=totals["superseded"],
        failed_count=totals["failed"],
        source_errors=all_source_errors,
        new_items=all_new_items,
    )


async def extract_queued_watch_studies(
    watch_id: str,
    store: StudyWatchStore,
    settings: Settings,
    latest_only: bool = False,
    include_abstract_only: bool = False,
    fallback_to_ctgov: bool = True,
) -> WatchRunResult:
    """Download OA PDFs (if missing) and run full extraction on queued (and optionally paywalled) studies in a watch."""
    watch = store.get_watch(watch_id)
    if not watch:
        raise ValueError(f"Watch '{watch_id}' not found")

    checked_at = _utc_now()
    op_label = "Backfill Paywalled via CT.gov" if include_abstract_only else "Extract Queued Trials"
    tracker = _WatchProgressTracker(watch.id, op_label)
    queued = store.list_discovered(watch.id, status="queued_for_extraction")
    if include_abstract_only:
        queued.extend(store.list_discovered(watch.id, status="queued_abstract_only"))
    else:
        # Also automatically retry studies that previously failed (e.g., transient API 429/timeout)
        queued.extend(store.list_discovered(watch.id, status="failed"))
    if latest_only:
        queued = [r for r in queued if r.is_latest_readout is True]
    tracker.update(
        phase="Preparing extraction plan",
        current_step=0,
        total_steps=len(queued),
        log=f"Queued {len(queued)} study/studies for extraction.",
    )

    # Track NCT IDs already extracted in this watch so CT.gov fallback doesn't duplicate an already-extracted trial
    already_extracted_ncts: set[str] = {
        r.nct_id.upper()
        for r in store.list_discovered(watch.id, status="extracted")
        if r.nct_id
    }

    source_errors: list[str] = []
    shared_plan: ExtractionPlan | None = watch.extraction_plan
    if queued and not shared_plan and watch.extraction_question:
        try:
            shared_plan = await generate_extraction_plan(watch.extraction_question, settings)
            store.set_watch_plan(watch.id, shared_plan)
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            source_errors.append(f"plan_generation: {exc}")

    pdf_dest_dir = (
        Path(watch.pdf_dir).expanduser()
        if watch.pdf_dir
        else (
            Path(watch.out_dir).expanduser() / "pdfs"
            if watch.out_dir
            else Path(settings.watcher_db_path).parent / "pdfs" / watch.id
        )
    )

    processed: list[DiscoveredStudyRecord] = []
    pdfs_downloaded_count = 0
    extracted_count = 0
    queued_abstract_count = 0
    failed_count = 0

    for pos, rec in enumerate(queued, start=1):
        if is_watch_cancelled(watch.id):
            tracker.update(log="Stopped early by user request (already-extracted trials are saved).")
            break
        study_label = f"{rec.trial_name or rec.nct_id or rec.external_id}: {(rec.title or '')[:70]}"
        tracker.update(
            phase=f"Extracting trials ({pos}/{len(queued)})",
            current_step=pos,
            total_steps=len(queued),
            current_item=study_label,
            log=f"[{pos}/{len(queued)}] Fetching full text for {rec.trial_name or rec.external_id}…",
        )
        pmcid: str | None = None
        if rec.url and "/PMC/" in rec.url:
            pmcid = rec.url.rstrip("/").split("/")[-1]
        elif rec.external_id.upper().startswith("PMC"):
            pmcid = rec.external_id.upper()
        doi = rec.doi
        epmc_pdf_urls: list[str] = []
        if not pmcid and rec.source in {"pubmed", "europe_pmc"} and rec.external_id.isdigit():
            pmcid, found_doi, epmc_pdf_urls = await lookup_epmc_article_meta(rec.external_id)
            doi = doi or found_doi

        saved_pdf_path = rec.pdf_path
        downloaded_pdf_url = rec.pdf_url
        if watch.download_pdfs and not saved_pdf_path and rec.source in {"pubmed", "europe_pmc"}:
            cand_stub = _CandidateStudy(
                dedup_key=rec.dedup_key,
                source=rec.source,
                external_id=rec.external_id,
                title=rec.title,
                doi=doi,
                nct_id=rec.nct_id,
                trial_name=rec.trial_name,
                pmcid=pmcid,
                pdf_urls=epmc_pdf_urls,
                readout_type=rec.readout_type,
            )
            saved_pdf_path, downloaded_pdf_url = await download_oa_pdf(cand_stub, pdf_dest_dir)
            if saved_pdf_path:
                pdfs_downloaded_count += 1

        markdown: str | None = None
        used_ctgov_fallback = False
        error_msg: str | None = None
        try:
            if rec.source == "clinicaltrials" and rec.nct_id:
                markdown = await fetch_clinicaltrials_study_markdown(rec.nct_id)
            if markdown is None and pmcid:
                markdown = await fetch_europe_pmc_fulltext_markdown(pmcid)
            if markdown is None and saved_pdf_path:
                pdf_file = Path(saved_pdf_path)
                markdown = await parse_pdf_cached(pdf_file.read_bytes(), pdf_file.name, settings)
            # Sanctioned NIH/NLM fallback: extract from ClinicalTrials.gov resultsSection when paper is paywalled
            if (
                markdown is None
                and fallback_to_ctgov
                and rec.source in {"pubmed", "europe_pmc"}
                and rec.nct_id
                and rec.nct_id.upper() not in already_extracted_ncts
            ):
                ct_md = await fetch_clinicaltrials_study_markdown(rec.nct_id)
                if ct_md and len(ct_md.strip()) >= 80:
                    markdown = ct_md
                    used_ctgov_fallback = True
        except (httpx.HTTPError, ET.ParseError, OSError, ValueError, RuntimeError) as exc:
            error_msg = f"Full-text retrieval failed: {exc}"

        if error_msg:
            updated = rec.model_copy(
                update={
                    "doi": doi,
                    "pdf_path": saved_pdf_path,
                    "pdf_url": downloaded_pdf_url,
                    "status": "failed",
                    "error_message": error_msg,
                }
            )
            store.save_discovered(updated)
            processed.append(updated)
            failed_count += 1
            continue

        if not markdown or len(markdown.strip()) < 80:
            updated = rec.model_copy(
                update={
                    "doi": doi,
                    "pdf_path": saved_pdf_path,
                    "pdf_url": downloaded_pdf_url,
                    "is_open_access": False,
                    "status": "queued_abstract_only",
                }
            )
            store.save_discovered(updated)
            processed.append(updated)
            queued_abstract_count += 1
            tracker.update(log=f"Paywalled (no OA full text / CT.gov results): {rec.trial_name or rec.external_id}")
            continue

        thread_id = str(uuid.uuid4())
        try:
            graph_result = await extraction_graph.ainvoke(
                {
                    "source_id": Path(saved_pdf_path).name if saved_pdf_path else rec.external_id,
                    "markdown": markdown,
                    "question": None if shared_plan else watch.extraction_question,
                    "extraction_plan": shared_plan.model_dump() if shared_plan else None,
                    "auto_plan": watch.auto_plan if (not shared_plan and not watch.extraction_question) else False,
                    "include_ae": watch.include_ae,
                    "max_chunks": 5,
                    "enable_gap_fill": True,
                    "gap_fill_attempts": 0,
                    "max_gap_fill_attempts": 1,
                    "retry_targets": ["metadata", "baseline", "endpoints", "ae"]
                    if watch.include_ae
                    else ["metadata", "baseline", "endpoints"],
                },
                config={"configurable": {"thread_id": thread_id, "settings": settings}},
            )
            study_obj = HarmonizedStudy.model_validate(graph_result["study"])
            cohort_fus = [
                c.endpoints.median_followup_months
                for c in study_obj.cohorts
                if c.endpoints.median_followup_months is not None
            ]
            resolved_fu = max(cohort_fus) if cohort_fus else rec.median_followup_months
            resolved_readout_type = (
                study_obj.metadata.readout_type
                if study_obj.metadata.readout_type and study_obj.metadata.readout_type != "unspecified"
                else rec.readout_type
            )
            warnings = list(graph_result.get("warnings", []))
            if used_ctgov_fallback and rec.nct_id:
                warnings.insert(
                    0,
                    f"Extracted via ClinicalTrials.gov resultsSection fallback for {rec.nct_id} (journal article paywalled).",
                )
            resolved_nct = rec.nct_id or study_obj.metadata.nct_id
            if resolved_nct:
                already_extracted_ncts.add(resolved_nct.upper())
            updated = rec.model_copy(
                update={
                    "doi": doi,
                    "nct_id": resolved_nct,
                    "trial_name": _clean_optional_str(study_obj.metadata.trial_name) or rec.trial_name,
                    "pdf_path": saved_pdf_path,
                    "pdf_url": downloaded_pdf_url,
                    "is_open_access": not used_ctgov_fallback,
                    "status": "extracted",
                    "readout_type": resolved_readout_type,
                    "readout_label": _clean_optional_str(study_obj.metadata.readout_label) or rec.readout_label,
                    "median_followup_months": resolved_fu,
                    "thread_id": thread_id,
                    "warnings": warnings,
                    "error_message": None,
                    "study": study_obj,
                    "extracted_at": _utc_now(),
                }
            )
            store.save_discovered(updated)
            processed.append(updated)
            extracted_count += 1
            src_note = " via CT.gov fallback" if used_ctgov_fallback else ""
            tracker.update(
                log=f"Extracted {updated.trial_name or updated.external_id}{src_note} ({len(study_obj.cohorts)} cohort row(s)).",
            )
        except Exception as exc:  # noqa: BLE001
            updated = rec.model_copy(
                update={
                    "doi": doi,
                    "pdf_path": saved_pdf_path,
                    "pdf_url": downloaded_pdf_url,
                    "status": "failed",
                    "error_message": str(exc),
                }
            )
            store.save_discovered(updated)
            processed.append(updated)
            failed_count += 1
            tracker.update(log=f"Failed {rec.trial_name or rec.external_id}: {exc}")

    latest_flags = store.recompute_latest_readouts(watch.id)
    processed = [
        item.model_copy(update={"is_latest_readout": latest_flags.get(item.id, item.is_latest_readout)})
        for item in processed
    ]
    if watch.out_dir and extracted_count > 0:
        _write_watch_exports(
            watch.out_dir,
            store.list_discovered(watch.id, status="extracted"),
            latest_only=(watch.readout_policy == "latest_only"),
        )

    tracker.finish(
        f"Extraction finished: {extracted_count} extracted, {queued_abstract_count} paywalled, {failed_count} failed."
    )

    return WatchRunResult(
        watch_id=watch.id,
        watch_name=watch.name,
        checked_at=checked_at,
        sources_checked=watch.sources,
        new_discovered=len(processed),
        pdfs_downloaded_count=pdfs_downloaded_count,
        extracted_count=extracted_count,
        queued_abstract_only_count=queued_abstract_count,
        queued_for_extraction_count=0,
        failed_count=failed_count,
        source_errors=source_errors,
        new_items=processed,
    )


async def extract_uploaded_pdf_for_watch(
    watch_id: str,
    pdf_bytes: bytes,
    filename: str,
    store: StudyWatchStore,
    settings: Settings,
    target_study_id: str | None = None,
) -> DiscoveredStudyRecord:
    """Attach an uploaded PDF (e.g., institutional paywalled paper) to a watch or existing study and extract it."""
    watch = store.get_watch(watch_id)
    if not watch:
        raise ValueError(f"Watch '{watch_id}' not found")

    existing_rec: DiscoveredStudyRecord | None = None
    if target_study_id:
        existing_rec = store.get_discovered(watch_id, target_study_id)
        if not existing_rec:
            raise ValueError(f"Study '{target_study_id}' not found in watch '{watch_id}'")

    pdf_dest_dir = (
        Path(watch.pdf_dir).expanduser()
        if watch.pdf_dir
        else (
            Path(watch.out_dir).expanduser() / "pdfs"
            if watch.out_dir
            else Path(settings.watcher_db_path).parent / "pdfs" / watch.id
        )
    )
    pdf_dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(filename or "uploaded_study.pdf").name).strip("_")
    if not safe_name.lower().endswith(".pdf"):
        safe_name = f"{safe_name}.pdf"
    saved_path = (pdf_dest_dir / safe_name).resolve()
    saved_path.write_bytes(pdf_bytes)

    shared_plan: ExtractionPlan | None = watch.extraction_plan
    if not shared_plan and watch.extraction_question:
        shared_plan = await generate_extraction_plan(watch.extraction_question, settings)
        store.set_watch_plan(watch.id, shared_plan)

    markdown = await parse_pdf_cached(pdf_bytes, saved_path.name, settings)
    thread_id = str(uuid.uuid4())
    graph_result = await extraction_graph.ainvoke(
        {
            "source_id": saved_path.name,
            "markdown": markdown,
            "question": None if shared_plan else watch.extraction_question,
            "extraction_plan": shared_plan.model_dump() if shared_plan else None,
            "auto_plan": watch.auto_plan if (not shared_plan and not watch.extraction_question) else False,
            "include_ae": watch.include_ae,
            "max_chunks": 5,
            "enable_gap_fill": True,
            "gap_fill_attempts": 0,
            "max_gap_fill_attempts": 1,
            "retry_targets": ["metadata", "baseline", "endpoints", "ae"]
            if watch.include_ae
            else ["metadata", "baseline", "endpoints"],
        },
        config={"configurable": {"thread_id": thread_id, "settings": settings}},
    )
    study_obj = HarmonizedStudy.model_validate(graph_result["study"])
    cohort_fus = [
        c.endpoints.median_followup_months
        for c in study_obj.cohorts
        if c.endpoints.median_followup_months is not None
    ]
    resolved_fu = max(cohort_fus) if cohort_fus else (existing_rec.median_followup_months if existing_rec else None)
    now = _utc_now()

    if existing_rec:
        resolved_readout = (
            study_obj.metadata.readout_type
            if study_obj.metadata.readout_type and study_obj.metadata.readout_type != "unspecified"
            else existing_rec.readout_type
        )
        rec = existing_rec.model_copy(
            update={
                "nct_id": existing_rec.nct_id or study_obj.metadata.nct_id,
                "trial_name": _clean_optional_str(study_obj.metadata.trial_name) or existing_rec.trial_name,
                "pdf_path": str(saved_path),
                "is_open_access": True,
                "status": "extracted",
                "readout_type": resolved_readout,
                "readout_label": _clean_optional_str(study_obj.metadata.readout_label) or existing_rec.readout_label,
                "median_followup_months": resolved_fu,
                "thread_id": thread_id,
                "warnings": graph_result.get("warnings", []),
                "error_message": None,
                "study": study_obj,
                "extracted_at": now,
            }
        )
    else:
        digest = hashlib.sha256(pdf_bytes).hexdigest()
        rec = DiscoveredStudyRecord(
            id=str(uuid.uuid4()),
            watch_id=watch.id,
            dedup_key=f"file:{digest}",
            source="local_folder",
            external_id=saved_path.name,
            title=study_obj.metadata.trial_name or saved_path.stem.replace("_", " "),
            journal="Uploaded PDF",
            pub_date=str(study_obj.metadata.publication_year) if study_obj.metadata.publication_year else now[:10],
            nct_id=study_obj.metadata.nct_id,
            trial_name=_clean_optional_str(study_obj.metadata.trial_name),
            url=str(saved_path),
            pdf_path=str(saved_path),
            is_open_access=True,
            status="extracted",
            readout_type=study_obj.metadata.readout_type,
            readout_label=_clean_optional_str(study_obj.metadata.readout_label),
            median_followup_months=resolved_fu,
            thread_id=thread_id,
            warnings=graph_result.get("warnings", []),
            study=study_obj,
            discovered_at=now,
            extracted_at=now,
        )

    store.save_discovered(rec)
    latest_flags = store.recompute_latest_readouts(watch.id)
    rec = rec.model_copy(update={"is_latest_readout": latest_flags.get(rec.id, rec.is_latest_readout)})
    if watch.out_dir:
        _write_watch_exports(
            watch.out_dir,
            store.list_discovered(watch.id, status="extracted"),
            latest_only=(watch.readout_policy == "latest_only"),
        )
    return rec
