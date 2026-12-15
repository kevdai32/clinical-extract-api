from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Callable

import httpx

from app.config import Settings
from app.watcher.models import (
    GeneratedWatchQuery,
    JudgeVote,
    ScreeningConsensus,
    StudyCategory,
    StudyScreeningDecision,
    _CandidateStudy,
    _clean_optional_str,
    _extract_nct_id,
)

logger = logging.getLogger("clinical_extract_api")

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
                import app.watcher as _watcher_pkg
                dec = await _watcher_pkg.screen_candidate_study(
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

