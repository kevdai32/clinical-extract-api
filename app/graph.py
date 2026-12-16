import asyncio
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.config import Settings
from app.harmonizer import METADATA_PROMPT, _call_ollama_structured
from app.ocr import (
    build_chunk_outline,
    chunk_markdown,
    search_chunks_by_terms,
    select_chunk_indices,
)
from app.planner import (
    IndicationPlanCache,
    build_ae_prompt,
    build_baseline_prompt_and_schema,
    build_endpoints_prompt_and_schema,
    build_gap_fill_covariate_schema,
    build_gap_fill_endpoint_schema,
    build_retrieval_queries,
    extract_custom_dict,
    generate_extraction_plan,
    get_or_create_plan_for_triage,
    triage_paper,
)
from app.schemas import (
    AEArmExtraction,
    BaselineArmExtraction,
    BranchName,
    ChunkLookupDecision,
    CohortRecord,
    EndpointCohortExtraction,
    ExtractionPlan,
    HarmonizedStudy,
    PaperTriage,
    PlannedField,
    StudyAEExtraction,
    StudyBaselineExtraction,
    StudyMetadata,
    StudyMetadataExtraction,
)
from app.semantic_router import route_indication_plan

logger = logging.getLogger("clinical_extract_api")

GAP_FILL_NAVIGATOR_PROMPT = """\
You are a clinical paper navigation agent. Some requested fields were NOT found in the initially read chunks.
Review the list of missing fields and the outline of UNREAD document chunks below.
Pick up to 3 unread chunk indices most likely to contain the missing tables, footnotes, or prose,
and provide short exact search terms to scan across unread chunks.

Rules:
- ONLY choose indices that appear in the UNREAD CHUNKS list.
- Prefer chunks marked [TABLE] or whose headings match baseline characteristics, subgroups, or safety/adverse events.
- Keep `reasoning` strictly concise: 1-2 short sentences (under 200 characters total). Do NOT write step-by-step essays or repeat the prompt.
- If no unread chunk looks relevant, return an empty selected_chunk_indices list.
"""

_ARM_STOPWORDS = {
    "arm",
    "group",
    "cohort",
    "patients",
    "patient",
    "plus",
    "and",
    "with",
    "combination",
    "regimen",
    "therapy",
    "treatment",
    "overall",
    "itt",
    "safety",
    "population",
    "total",
    "treated",
    "full",
    "analysis",
    "set",
    "subgroup",
    "subgroups",
    "n",
    "all",
    "the",
    "of",
}

_SUBGROUP_QUALIFIER_WORDS = frozenset(
    {
        "prior",
        "pretreated",
        "naive",
        "positive",
        "negative",
        "visceral",
        "nonvisceral",
        "yes",
        "no",
        "age",
        "elderly",
        "ecog",
    }
)

_OVERALL_POP_RE = re.compile(
    r"\b(?:overall|itt|intent[\s-]*to[\s-]*treat|all\s+patients?|all\s+treated|total|full\s+analysis|safety\s+population)\b",
    re.IGNORECASE,
)


class ExtractionState(TypedDict, total=False):
    source_id: str
    markdown: str
    query: str | None
    question: str | None
    auto_plan: bool
    triage: dict | None
    extraction_plan: dict | None
    include_ae: bool
    max_chunks: int
    enable_gap_fill: bool
    gap_fill_attempts: int
    max_gap_fill_attempts: int
    seen_chunks: dict[str, list[int]]
    retry_targets: list[BranchName]
    user_feedback: str | None
    metadata_res: dict | None
    baseline_res: dict | None
    endpoints_res: dict | None
    ae_res: dict | None
    missing_custom_covariates: list[str]
    missing_custom_endpoints: list[str]
    missing_aes_of_interest: list[str]
    gap_fill_notes: list[str]
    study: dict | None
    warnings: list[str]
    approved: bool


def _get_plan(state: ExtractionState) -> ExtractionPlan | None:
    raw = state.get("extraction_plan")
    if not raw:
        return None
    return ExtractionPlan.model_validate(raw)


def _get_triage(state: ExtractionState) -> PaperTriage | None:
    raw = state.get("triage")
    if not raw:
        return None
    return PaperTriage.model_validate(raw)


def _merge_indices(existing: list[int] | None, new_indices: list[int]) -> list[int]:
    return sorted({*(existing or []), *new_indices})


def _join_chunks(chunks: list[str], indices: list[int]) -> str:
    valid = sorted({i for i in indices if 0 <= i < len(chunks)})
    return "\n\n---\n\n".join(chunks[i] for i in valid)


_FEEDBACK_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "also", "please", "extract",
        "check", "fix", "add", "update", "include", "missing", "wrong", "value", "values",
        "should", "instead", "more", "data", "rate", "rates", "patients", "study", "trial",
    }
)


def _extract_feedback_search_terms(feedback: str | None) -> list[str]:
    """Pull salient clinical/table/figure keywords from user HITL feedback to guide chunk retrieval."""
    if not feedback or not feedback.strip():
        return []
    terms: list[str] = []
    # Preserve explicit Table / Figure references like "Figure 2", "Table S3", "Table 1"
    for ref in re.findall(r"\b(?:figure|fig\.?|table|appendix|supplement(?:ary)?)\s*[a-z0-9.-]*", feedback, re.IGNORECASE):
        cleaned = ref.strip()
        if cleaned and cleaned not in terms:
            terms.append(cleaned)
    # Extract domain tokens (biomarkers, endpoints, AEs, subgroup labels)
    for tok in re.findall(r"[A-Za-z0-9]+(?:[+-][A-Za-z0-9]+)*[+-]?", feedback):
        low = tok.lower()
        if len(low) >= 3 and low not in _FEEDBACK_STOPWORDS and tok not in terms:
            terms.append(tok)
    return terms[:12]


def _compact_previous_study_summary(study_raw: dict | None) -> str:
    """Build a short, token-friendly snapshot of the prior extraction so HITL retries preserve accurate fields."""
    if not study_raw:
        return ""
    try:
        study = HarmonizedStudy.model_validate(study_raw)
    except ValueError:
        return ""
    compact_cohorts: list[dict[str, Any]] = []
    for c in study.cohorts[:8]:
        ep = c.endpoints
        compact_cohorts.append(
            {
                "arm_name": c.arm_name,
                "is_subgroup": c.is_subgroup,
                "n_enrolled": c.covariates.n_enrolled,
                "median_age": c.covariates.median_age_years,
                "orr": ep.orr_pct.value if ep.orr_pct else None,
                "median_pfs": ep.median_pfs_months.value if ep.median_pfs_months else None,
                "pfs_hr": ep.pfs_hr.hr if ep.pfs_hr else None,
                "median_os": ep.median_os_months.value if ep.median_os_months else None,
                "os_hr": ep.os_hr.hr if ep.os_hr else None,
                "n_ae_terms": len(c.safety.events) if c.safety else 0,
            }
        )
    summary = {
        "trial_name": study.metadata.trial_name,
        "nct_id": study.metadata.nct_id,
        "readout_type": study.metadata.readout_type,
        "cohorts": compact_cohorts,
    }
    return json.dumps(summary, separators=(",", ":"))[:1600]


def _workflow_snapshot_path(thread_id: str, settings: Settings) -> Path:
    safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", thread_id)
    base_dir = Path(settings.plan_cache_dir).expanduser().parent / "workflows"
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / f"{safe_id}.json"


def save_workflow_snapshot(thread_id: str, state: dict[str, Any], settings: Settings) -> None:
    """Persist extraction workflow state to disk so HITL feedback survives approvals and server restarts."""
    snapshot = {
        "thread_id": thread_id,
        "source_id": state.get("source_id"),
        "markdown": state.get("markdown"),
        "query": state.get("query"),
        "question": state.get("question"),
        "auto_plan": state.get("auto_plan", False),
        "triage": state.get("triage"),
        "extraction_plan": state.get("extraction_plan"),
        "include_ae": state.get("include_ae", True),
        "max_chunks": state.get("max_chunks", 5),
        "enable_gap_fill": state.get("enable_gap_fill", True),
        "seen_chunks": state.get("seen_chunks") or {},
        "study": state.get("study"),
        "warnings": state.get("warnings") or [],
        "gap_fill_notes": state.get("gap_fill_notes") or [],
    }
    try:
        _workflow_snapshot_path(thread_id, settings).write_text(json.dumps(snapshot), encoding="utf-8")
    except OSError as exc:
        logger.debug("Could not persist workflow snapshot %s: %s", thread_id, exc)


def load_workflow_snapshot(thread_id: str, settings: Settings) -> dict[str, Any] | None:
    path = _workflow_snapshot_path(thread_id, settings)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _arm_tokens(text: str | None) -> set[str]:
    if not text:
        return set()
    cleaned = re.sub(r"\(n\s*=\s*\d+\)", " ", text.lower())
    raw_tokens = re.findall(r"[a-z0-9]+", cleaned)
    return {t for t in raw_tokens if len(t) > 1 and not t.isdigit() and t not in _ARM_STOPWORDS}


def _token_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    hits = 0.0
    for ta in a:
        if ta in b:
            hits += 1.0
        elif any(
            (len(ta) >= 4 and len(tb) >= 4 and (ta.startswith(tb[:4]) or tb.startswith(ta[:4])))
            for tb in b
        ):
            hits += 0.6
    denom = max(len(a), len(b))
    return hits / denom if denom else 0.0


def _is_generic_overall_candidate(arm_name: str, population: str) -> bool:
    """True for Table 1 'All patients' / 'Overall' columns with no distinguishing drug/subgroup tokens."""
    combined_tok = _arm_tokens(arm_name) | _arm_tokens(population)
    return not combined_tok and bool(_OVERALL_POP_RE.search(f"{arm_name} {population}"))


def _polarity_conflict(tok_a: set[str], tok_b: set[str]) -> bool:
    """Return True when two arm/subgroup labels have opposite clinical polarity (e.g., positive vs negative, yes vs no)."""
    if ("positive" in tok_a and "negative" in tok_b) or ("negative" in tok_a and "positive" in tok_b):
        return True
    if ("yes" in tok_a and "no" in tok_b) or ("no" in tok_a and "yes" in tok_b):
        return True
    # "No prior trastuzumab" vs "Prior trastuzumab" (or "Non-visceral" vs "Visceral")
    if ("prior" in tok_a and "prior" in tok_b) and (("no" in tok_a) != ("no" in tok_b)):
        return True
    return ("visceral" in tok_a and "visceral" in tok_b) and (("non" in tok_a) != ("non" in tok_b))


def _match_arm_index(
    target_arm: str,
    target_pop: str,
    candidates: list[tuple[str, str]],
    fallback_pos: int | None = None,
    *,
    target_is_subgroup: bool = False,
) -> int | None:
    """Fuzzy-match a cohort (arm_name, population) against candidate arm records."""
    if not candidates:
        return None
    if len(candidates) == 1 and not target_is_subgroup:
        return 0

    t_arm_low = target_arm.strip().lower()
    t_pop_low = target_pop.strip().lower()

    # 1. Exact (arm, pop) match
    for idx, (c_arm, c_pop) in enumerate(candidates):
        if c_arm.strip().lower() == t_arm_low and c_pop.strip().lower() == t_pop_low:
            return idx

    # 2. Exact arm name match (only when non-subgroup or population also compatible)
    exact_arm_matches = [idx for idx, (c_arm, _) in enumerate(candidates) if c_arm.strip().lower() == t_arm_low]
    if len(exact_arm_matches) == 1 and not target_is_subgroup:
        return exact_arm_matches[0]

    # 3. Token similarity combining arm_name + population (with overall/ITT & polarity protection)
    t_arm_tok = _arm_tokens(target_arm)
    t_pop_tok = _arm_tokens(target_pop)
    t_all_tok = t_arm_tok | t_pop_tok
    target_wants_overall = (not target_is_subgroup) and (
        bool(_OVERALL_POP_RE.search(target_pop)) or not t_pop_tok
    )

    best_idx: int | None = None
    best_score = 0.0
    for idx, (c_arm, c_pop) in enumerate(candidates):
        c_arm_tok = _arm_tokens(c_arm)
        c_pop_tok = _arm_tokens(c_pop)
        c_all_tok = c_arm_tok | c_pop_tok
        c_is_generic_overall = _is_generic_overall_candidate(c_arm, c_pop)

        if target_is_subgroup:
            # Never match a subgroup to an overall/ITT baseline column (whether named "All patients" or drug arm)
            c_is_overall_pop = bool(_OVERALL_POP_RE.search(c_pop)) and not c_pop_tok
            if c_is_generic_overall or c_is_overall_pop or not c_all_tok:
                continue
            if _polarity_conflict(t_all_tok, c_all_tok):
                continue
            # Match when candidate's distinguishing subgroup tokens are contained in target
            # (e.g., Table 1 column "Docetaxel" / "HR Positive" / "Prior trastuzumab Yes"
            # vs cohort "Pertuzumab + Trastuzumab + Docetaxel" / "HR Positive").
            c_dist = c_all_tok - {"yes"}
            t_dist = t_all_tok - {"yes"}
            if not c_dist or not t_dist:
                continue
            overlap_c = len(c_dist & t_dist) / len(c_dist)
            sim_pop = _token_similarity(t_pop_tok, c_pop_tok) if (t_pop_tok and c_pop_tok) else 0.0
            sim_arm_pop = _token_similarity(t_pop_tok, c_arm_tok) if (t_pop_tok and c_arm_tok) else 0.0
            score = max(overlap_c, sim_pop, sim_arm_pop)
            if score > best_score:
                best_score = score
                best_idx = idx
            continue

        if _polarity_conflict(t_all_tok, c_all_tok):
            continue

        if target_wants_overall and c_is_generic_overall:
            # Generic "All patients (overall / ITT)" column in a single-arm trial table
            score = 1.2
        else:
            score = (
                1.0 * _token_similarity(t_arm_tok, c_arm_tok)
                + 0.6 * _token_similarity(t_pop_tok, c_pop_tok)
                + 0.4 * _token_similarity(t_all_tok, c_all_tok)
            )
            # Penalize subgroup-qualified candidates (e.g., "Prior trastuzumab Yes") when matching an overall arm
            extra_sub_quals = (c_all_tok & _SUBGROUP_QUALIFIER_WORDS) - t_all_tok
            if target_wants_overall and extra_sub_quals:
                score *= 0.25

        if score > best_score:
            best_score = score
            best_idx = idx

    min_threshold = 0.75 if target_is_subgroup else 0.35
    if best_idx is not None and best_score >= min_threshold:
        return best_idx

    if (not target_is_subgroup) and fallback_pos is not None and 0 <= fallback_pos < len(candidates):
        return fallback_pos
    return None


async def plan_node(state: ExtractionState, config: RunnableConfig) -> ExtractionState:
    """Resolve an ExtractionPlan via explicit plan, user question, or auto-triage + plan cache."""
    if state.get("extraction_plan"):
        return {}

    settings: Settings = config["configurable"]["settings"]
    chunks = chunk_markdown(state["markdown"], max_chars=4500)
    # Include up to first 3 chunks (capped at 6000 chars) so journal cover/author blocks never hide the title/abstract
    sample_text = "\n\n".join(chunks[:3])[:6000] if chunks else ""

    if state.get("question"):
        plan = await generate_extraction_plan(state["question"], settings, sample_text=sample_text or None)
        logger.info("Auto-generated ExtractionPlan for question: %s", plan.question)
        return {"extraction_plan": plan.model_dump()}

    if state.get("auto_plan") and sample_text:
        # Fast-path semantic routing against cached IndicationPlans before calling LLM triage
        if settings.enable_semantic_router:
            cache = IndicationPlanCache(settings.plan_cache_dir)
            cached_plans = cache.list_plans()
            if cached_plans:
                routed_key, routed_score, router_backend = await route_indication_plan(
                    sample_text, cached_plans, settings
                )
                if routed_key and routed_key in cached_plans:
                    plan = cached_plans[routed_key]
                    triage = PaperTriage(
                        indication_key=routed_key,
                        indication_label=plan.indication_context or routed_key,
                        trial_design="other",
                        suggested_question=plan.question,
                    )
                    logger.info(
                        "Semantic-routed study to cached indication '%s' (score=%.3f, backend=%s)",
                        routed_key,
                        routed_score,
                        router_backend,
                    )
                    return {
                        "triage": triage.model_dump(),
                        "extraction_plan": plan.model_dump(),
                    }

        triage = await triage_paper(sample_text, settings)
        plan, cache_hit = await get_or_create_plan_for_triage(triage, settings, sample_text=sample_text)
        logger.info(
            "Auto-triaged study as '%s' (%s; plan cache_hit=%s)",
            triage.indication_key,
            triage.trial_design,
            cache_hit,
        )
        return {
            "triage": triage.model_dump(),
            "extraction_plan": plan.model_dump(),
        }

    return {}


async def extract_node(state: ExtractionState, config: RunnableConfig) -> ExtractionState:
    settings: Settings = config["configurable"]["settings"]
    chunks = chunk_markdown(state["markdown"], max_chars=4500)
    if not chunks:
        raise ValueError("No chunks produced from markdown")

    max_chunks = state.get("max_chunks", 5)
    plan = _get_plan(state)
    triage = _get_triage(state)
    queries = build_retrieval_queries(plan, fallback_query=state.get("query"))

    targets = set(state.get("retry_targets", ["metadata", "baseline", "endpoints"]))
    if state.get("include_ae") and "ae_res" not in state:
        targets.add("ae")

    user_feedback = (state.get("user_feedback") or "").strip()
    feedback_terms = _extract_feedback_search_terms(user_feedback)
    feedback_hit_indices = (
        search_chunks_by_terms(chunks, feedback_terms, max_hits=3) if feedback_terms else []
    )
    prev_summary = _compact_previous_study_summary(state.get("study")) if user_feedback else ""
    feedback_block = ""
    if user_feedback:
        feedback_block = (
            f"\nUSER CORRECTION FEEDBACK (HIGHEST PRIORITY — apply every requested correction/addition):\n"
            f"{user_feedback}\n"
        )
        if prev_summary:
            feedback_block += (
                f"PREVIOUS EXTRACTION SUMMARY (preserve accurate values and fix/add what the user requested):\n"
                f"{prev_summary}\n"
            )
    arm_hint = (
        f"\nEXPECTED TREATMENT ARMS/COHORTS FROM ABSTRACT: {', '.join(triage.expected_arms)}\n"
        if triage and triage.expected_arms
        else ""
    )

    seen: dict[str, list[int]] = dict(state.get("seen_chunks") or {})
    tasks: dict[str, asyncio.Task[Any]] = {}

    def _branch_indices(branch: str) -> list[int]:
        q = f"{queries[branch]} {user_feedback}".strip() if user_feedback else queries[branch]
        base = select_chunk_indices(chunks, q, max(2, max_chunks - 2))
        merged = _merge_indices([0], base)
        if feedback_hit_indices:
            merged = _merge_indices(merged, feedback_hit_indices)
        return merged

    if "metadata" in targets:
        m_idx = _branch_indices("metadata")
        seen["metadata"] = _merge_indices(seen.get("metadata"), m_idx)
        m_ctx = _join_chunks(chunks, m_idx)
        tasks["metadata"] = asyncio.create_task(
            _call_ollama_structured(
                METADATA_PROMPT,
                f"{feedback_block}Extract trial metadata and dosing regimen:\n\n{m_ctx}",
                StudyMetadataExtraction,
                settings,
            )
        )

    if "baseline" in targets:
        b_idx = _branch_indices("baseline")
        seen["baseline"] = _merge_indices(seen.get("baseline"), b_idx)
        b_ctx = _join_chunks(chunks, b_idx)
        baseline_prompt, baseline_schema = build_baseline_prompt_and_schema(plan)
        tasks["baseline"] = asyncio.create_task(
            _call_ollama_structured(
                baseline_prompt,
                f"{arm_hint}{feedback_block}Extract study metadata and baseline covariates for EVERY treatment arm/cohort:\n\n{b_ctx}",
                baseline_schema,
                settings,
            )
        )

    if "endpoints" in targets:
        e_idx = _branch_indices("endpoints")
        seen["endpoints"] = _merge_indices(seen.get("endpoints"), e_idx)
        e_ctx = _join_chunks(chunks, e_idx)
        endpoints_prompt, endpoints_schema = build_endpoints_prompt_and_schema(plan)
        q_block = f"USER FOCUS QUERY: {state['query']}\n\n" if state.get("query") else ""
        tasks["endpoints"] = asyncio.create_task(
            _call_ollama_structured(
                endpoints_prompt,
                f"{q_block}{arm_hint}{feedback_block}Extract efficacy endpoints and hazard ratios per arm/cohort:\n\n{e_ctx}",
                endpoints_schema,
                settings,
            )
        )

    if "ae" in targets:
        ae_idx = _branch_indices("ae")
        seen["ae"] = _merge_indices(seen.get("ae"), ae_idx)
        ae_ctx = _join_chunks(chunks, ae_idx)
        ae_prompt = build_ae_prompt(plan)
        tasks["ae"] = asyncio.create_task(
            _call_ollama_structured(
                ae_prompt,
                f"{arm_hint}{feedback_block}Extract safety summary and adverse events for EVERY treatment arm:\n\n{ae_ctx}",
                StudyAEExtraction,
                settings,
            )
        )

    task_keys = list(tasks.keys())
    raw_results = await asyncio.gather(*tasks.values(), return_exceptions=True)
    results: dict[str, Any] = {}
    for key, outcome in zip(task_keys, raw_results, strict=True):
        if isinstance(outcome, BaseException):
            if key == "ae":
                logger.warning(
                    "AE extraction branch failed after retry (%s); preserving metadata/baseline/endpoints.",
                    outcome,
                )
                results["ae"] = StudyAEExtraction(arms=[])
                continue
            raise outcome
        results[key] = outcome

    updates: ExtractionState = {"seen_chunks": seen}
    if "metadata" in results:
        updates["metadata_res"] = results["metadata"].model_dump()
    if "baseline" in results:
        b_res = results["baseline"]
        arm_dicts: list[dict[str, Any]] = []
        raw_arms = getattr(b_res, "arms", None)
        if raw_arms is not None:
            for arm in raw_arms:
                arm_dump = arm.model_dump()
                custom_covs = extract_custom_dict(getattr(arm, "custom_covariates", None))
                arm_dump["custom_covariates"] = {k: v.model_dump() for k, v in custom_covs.items()}
                arm_dicts.append(arm_dump)
        else:
            # Fallback if a mock or legacy schema returned top-level fields
            b_dump = b_res.model_dump()
            custom_covs = extract_custom_dict(getattr(b_res, "custom_covariates", None))
            arm_dicts.append(
                {
                    "arm_name": b_dump.get("arm_name") or "Primary Arm",
                    "population": b_dump.get("population") or "overall / ITT",
                    "covariates": b_dump.get("covariates") or {},
                    "custom_covariates": {k: v.model_dump() for k, v in custom_covs.items()},
                }
            )
        updates["baseline_res"] = {
            "drug_name": getattr(b_res, "drug_name", None),
            "indication": getattr(b_res, "indication", None),
            "phase": getattr(b_res, "phase", None),
            "arms": arm_dicts,
        }
    if "endpoints" in results:
        e_res = results["endpoints"]
        cohort_dicts: list[dict[str, Any]] = []
        for c in e_res.cohorts:
            c_dump = c.model_dump()
            custom_eps = extract_custom_dict(getattr(c, "custom_endpoints", None))
            c_dump["custom_endpoints"] = {k: v.model_dump() for k, v in custom_eps.items()}
            cohort_dicts.append(c_dump)
        updates["endpoints_res"] = {"cohorts": cohort_dicts}
    if "ae" in results:
        updates["ae_res"] = results["ae"].model_dump()
    return updates


def _normalize_baseline_arms(baseline_raw: dict[str, Any]) -> list[tuple[BaselineArmExtraction, dict[str, Any]]]:
    """Return list of (BaselineArmExtraction, custom_covariates_dict) from normalized or legacy state."""
    if not baseline_raw:
        return []
    raw_arms = baseline_raw.get("arms")
    if isinstance(raw_arms, list):
        out: list[tuple[BaselineArmExtraction, dict[str, Any]]] = []
        for raw_arm in raw_arms:
            parsed = BaselineArmExtraction.model_validate(raw_arm)
            custom = extract_custom_dict(raw_arm.get("custom_covariates"))
            out.append((parsed, custom))
        return out
    # Legacy single-arm dict fallback
    parsed = BaselineArmExtraction(
        arm_name=baseline_raw.get("arm_name") or "Primary Arm",
        population=baseline_raw.get("population") or "overall / ITT",
        covariates=baseline_raw.get("covariates") or {},
    )
    custom = extract_custom_dict(baseline_raw.get("custom_covariates"))
    return [(parsed, custom)]


_N_IN_LABEL_RE = re.compile(r"\bn\s*[=¼\[]\s*(\d[\d,]*)\b", re.IGNORECASE)


def _extract_n_from_label(text: str | None) -> int | None:
    if not text:
        return None
    m = _N_IN_LABEL_RE.search(text)
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", ""))
    except ValueError:
        return None


def _infer_cohort_n(cohort: CohortRecord, explicit_n: int | None = None) -> int | None:
    """Resolve cohort/subgroup sample size N from explicit n_patients, label '(n=...)', or endpoint total_n."""
    if explicit_n is not None:
        return explicit_n
    for label in (cohort.population, cohort.arm_name):
        parsed = _extract_n_from_label(label)
        if parsed is not None:
            return parsed
    totals: list[int] = []
    ep = cohort.endpoints
    for field in ("orr_pct", "cr_pct", "median_pfs_months", "median_os_months", "median_dfs_or_efs_months"):
        metric = getattr(ep, field, None)
        if metric and metric.total_n is not None:
            totals.append(metric.total_n)
    for metric in cohort.custom_endpoints.values():
        if metric.total_n is not None:
            totals.append(metric.total_n)
    return max(totals) if totals else None


def _build_cohorts_from_state(
    meta: StudyMetadataExtraction | None,
    baseline_raw: dict[str, Any],
    endpoints_raw: dict[str, Any],
    ae: StudyAEExtraction | None,
) -> list[CohortRecord]:
    baseline_arms = _normalize_baseline_arms(baseline_raw)
    ae_arms: list[AEArmExtraction] = list(ae.arms) if ae else []

    cohorts: list[CohortRecord] = []
    explicit_ns: list[int | None] = []
    for raw_c in endpoints_raw.get("cohorts", []):
        parsed_c = EndpointCohortExtraction.model_validate(raw_c)
        custom_eps = extract_custom_dict(raw_c.get("custom_endpoints"))
        cohorts.append(
            CohortRecord(
                arm_name=parsed_c.arm_name,
                population=parsed_c.population,
                assessment_type=parsed_c.assessment_type,
                is_subgroup=parsed_c.is_subgroup,
                endpoints=parsed_c.endpoints,
                custom_endpoints=custom_eps,
            )
        )
        explicit_ns.append(parsed_c.n_patients)

    b_candidates = [(arm.arm_name, arm.population) for arm, _ in baseline_arms]
    ae_candidates = [(arm.arm_name, arm.population) for arm in ae_arms]

    if cohorts:
        primary_idx = 0
        used_ae_indices: set[int] = set()
        for cohort, exp_n in zip(cohorts, explicit_ns):
            if "historical" in cohort.arm_name.lower():
                inferred_n = _infer_cohort_n(cohort, explicit_n=exp_n)
                if inferred_n is not None and cohort.covariates.n_enrolled is None:
                    cohort.covariates.n_enrolled = inferred_n
                continue
            if cohort.is_subgroup:
                sub_b_idx = _match_arm_index(
                    cohort.arm_name,
                    cohort.population,
                    b_candidates,
                    fallback_pos=None,
                    target_is_subgroup=True,
                )
                if sub_b_idx is not None:
                    matched_b, matched_custom = baseline_arms[sub_b_idx]
                    cohort.covariates = matched_b.covariates.model_copy()
                    cohort.custom_covariates = dict(matched_custom)
                if cohort.covariates.n_enrolled is None:
                    inferred_n = _infer_cohort_n(cohort, explicit_n=exp_n)
                    if inferred_n is not None:
                        cohort.covariates.n_enrolled = inferred_n
                continue
            b_idx = _match_arm_index(cohort.arm_name, cohort.population, b_candidates, fallback_pos=primary_idx)
            if b_idx is not None:
                matched_b, matched_custom = baseline_arms[b_idx]
                cohort.covariates = matched_b.covariates.model_copy()
                cohort.custom_covariates = dict(matched_custom)
            if cohort.covariates.n_enrolled is None:
                inferred_n = _infer_cohort_n(cohort, explicit_n=exp_n)
                if inferred_n is not None:
                    cohort.covariates.n_enrolled = inferred_n
            if meta and (primary_idx == 0 or len(baseline_arms) <= 1):
                cohort.regimen = meta.regimen

            if ae_arms:
                ae_idx = _match_arm_index(cohort.arm_name, cohort.population, ae_candidates, fallback_pos=primary_idx)
                if ae_idx is not None and (len(ae_arms) > 1 or ae_idx not in used_ae_indices):
                    cohort.safety = ae_arms[ae_idx].safety
                    used_ae_indices.add(ae_idx)
            primary_idx += 1
    elif baseline_arms:
        for idx, (b_arm, b_custom) in enumerate(baseline_arms):
            ae_idx = _match_arm_index(b_arm.arm_name, b_arm.population, ae_candidates, fallback_pos=idx)
            cohorts.append(
                CohortRecord(
                    arm_name=b_arm.arm_name,
                    population=b_arm.population,
                    covariates=b_arm.covariates,
                    custom_covariates=dict(b_custom),
                    regimen=meta.regimen if (meta and idx == 0) else None,
                    safety=ae_arms[ae_idx].safety if ae_idx is not None else None,
                )
            )
    else:
        cohorts = [
            CohortRecord(
                arm_name="Primary Arm",
                population="overall / ITT",
                regimen=meta.regimen if meta else None,
                safety=ae_arms[0].safety if ae_arms else None,
            )
        ]

    return cohorts


def _has_any_efficacy(cohort: CohortRecord) -> bool:
    ep = cohort.endpoints
    if any(
        getattr(ep, field) is not None
        for field in (
            "orr_pct",
            "cr_pct",
            "median_pfs_months",
            "pfs_hr",
            "median_os_months",
            "os_hr",
            "median_dor_months",
            "median_dfs_or_efs_months",
            "dfs_or_efs_hr",
        )
    ):
        return True
    return any(v.value is not None for v in cohort.custom_endpoints.values())


def _detect_missing_targets(
    plan: ExtractionPlan | None,
    cohorts: list[CohortRecord],
    include_ae: bool,
) -> tuple[list[str], list[str], list[str]]:
    if not plan or not cohorts:
        return [], [], []

    primary_cohorts = [c for c in cohorts if not c.is_subgroup and "historical" not in c.arm_name.lower()]
    if not primary_cohorts:
        primary_cohorts = [cohorts[0]]

    # A required custom covariate is considered missing if ANY primary arm is missing it
    missing_covs = [
        f.name
        for f in plan.custom_covariates
        if f.required
        and any(
            f.name not in c.custom_covariates or c.custom_covariates[f.name].value is None
            for c in primary_cohorts
        )
    ]

    found_ep_keys: set[str] = set()
    for c in cohorts:
        for k, v in c.custom_endpoints.items():
            if v.value is not None:
                found_ep_keys.add(k)
    missing_eps = [f.name for f in plan.custom_endpoints if f.required and f.name not in found_ep_keys]

    missing_aes: list[str] = []
    if include_ae and plan.aes_of_interest:
        extracted_terms = [
            ev.term.lower()
            for c in cohorts
            if c.safety
            for ev in c.safety.events
            if ev.term
        ]
        for target_ae in plan.aes_of_interest:
            needle = target_ae.lower()
            if not any(needle in term for term in extracted_terms):
                missing_aes.append(target_ae)

    return missing_covs, missing_eps, missing_aes


def merge_and_verify_node(state: ExtractionState) -> ExtractionState:
    plan = _get_plan(state)
    triage = _get_triage(state)
    meta = StudyMetadataExtraction.model_validate(state["metadata_res"]) if state.get("metadata_res") else None
    baseline_raw = state["baseline_res"] or {}
    baseline = StudyBaselineExtraction.model_validate(baseline_raw)
    endpoints_raw = state["endpoints_res"] or {"cohorts": []}
    ae = StudyAEExtraction.model_validate(state["ae_res"]) if state.get("ae_res") else None

    cohorts = _build_cohorts_from_state(meta, baseline_raw, endpoints_raw, ae)

    study = HarmonizedStudy(
        drug_name=baseline.drug_name or (meta.regimen.drug_name if meta else None),
        indication=baseline.indication
        or (meta.metadata.indication if meta else None)
        or (triage.indication_label if triage else None),
        phase=baseline.phase or (meta.metadata.phase if meta else None),
        metadata=meta.metadata if meta else StudyMetadata(),
        cohorts=cohorts,
        triage=triage,
        plan=plan,
    )

    missing_covs, missing_eps, missing_aes = _detect_missing_targets(
        plan, cohorts, include_ae=bool(state.get("include_ae"))
    )

    warnings: list[str] = []
    primary = next((c for c in cohorts if not c.is_subgroup), cohorts[0])
    if primary.covariates.n_enrolled is None:
        warnings.append("Baseline n_enrolled is null.")
    if not any(_has_any_efficacy(c) for c in cohorts):
        warnings.append("No primary efficacy endpoints (ORR/CR/PFS/OS/DFS/HR or custom) were extracted.")
    if state.get("include_ae") and not any(c.safety and c.safety.events for c in cohorts):
        warnings.append("AE extraction was requested but no adverse events were extracted.")
    if state.get("query") and "appendix" in state["markdown"].lower() and not endpoints_raw.get("cohorts"):
        warnings.append("No cohorts matched query; data may be in the supplementary appendix.")
    if missing_covs:
        warnings.append(f"Planned custom covariates still null: {', '.join(missing_covs)}.")
    if missing_eps:
        warnings.append(f"Planned custom endpoints still null: {', '.join(missing_eps)}.")
    if missing_aes:
        warnings.append(f"Planned AEs of interest not found: {', '.join(missing_aes)}.")

    return {
        "study": study.model_dump(),
        "warnings": warnings,
        "missing_custom_covariates": missing_covs,
        "missing_custom_endpoints": missing_eps,
        "missing_aes_of_interest": missing_aes,
    }


def route_after_verify(state: ExtractionState) -> Literal["gap_fill", "human_review"]:
    """Decide whether to run a bounded agentic gap-fill pass before human review."""
    if not state.get("enable_gap_fill", True):
        return "human_review"

    attempts = state.get("gap_fill_attempts", 0)
    max_attempts = state.get("max_gap_fill_attempts", 1)
    if attempts >= max_attempts:
        return "human_review"

    missing_covs = state.get("missing_custom_covariates") or []
    missing_eps = state.get("missing_custom_endpoints") or []
    missing_aes = state.get("missing_aes_of_interest") or []
    if not (missing_covs or missing_eps or missing_aes):
        return "human_review"

    chunks = chunk_markdown(state["markdown"], max_chars=4500)
    all_indices = set(range(len(chunks)))
    seen = state.get("seen_chunks") or {}

    has_unread = False
    if missing_covs and (all_indices - set(seen.get("baseline", []))):
        has_unread = True
    if missing_eps and (all_indices - set(seen.get("endpoints", []))):
        has_unread = True
    if missing_aes and (all_indices - set(seen.get("ae", []))):
        has_unread = True

    return "gap_fill" if has_unread else "human_review"


async def gap_fill_node(state: ExtractionState, config: RunnableConfig) -> ExtractionState:
    """Bounded agentic navigator: inspects unread chunk outlines and targets missing planned fields."""
    settings: Settings = config["configurable"]["settings"]
    plan = _get_plan(state)
    attempts = state.get("gap_fill_attempts", 0) + 1
    notes = list(state.get("gap_fill_notes") or [])

    if not plan:
        return {"gap_fill_attempts": attempts, "gap_fill_notes": notes}

    chunks = chunk_markdown(state["markdown"], max_chars=4500)
    seen: dict[str, list[int]] = {k: list(v) for k, v in (state.get("seen_chunks") or {}).items()}
    missing_cov_names = state.get("missing_custom_covariates") or []
    missing_ep_names = state.get("missing_custom_endpoints") or []
    missing_aes = state.get("missing_aes_of_interest") or []

    cov_map = {f.name: f for f in plan.custom_covariates}
    ep_map = {f.name: f for f in plan.custom_endpoints}
    missing_cov_fields: list[PlannedField] = [cov_map[n] for n in missing_cov_names if n in cov_map]
    missing_ep_fields: list[PlannedField] = [ep_map[n] for n in missing_ep_names if n in ep_map]

    # Build unread pool across any branch that still has gaps
    relevant_seen: set[int] = set(range(len(chunks)))
    if missing_cov_fields:
        relevant_seen &= set(seen.get("baseline", []))
    if missing_ep_fields:
        relevant_seen &= set(seen.get("endpoints", []))
    if missing_aes:
        relevant_seen &= set(seen.get("ae", []))

    outline = build_chunk_outline(chunks, exclude_indices=relevant_seen)
    if not outline.strip():
        notes.append(f"Gap-fill pass {attempts}: no unread chunks available.")
        return {"gap_fill_attempts": attempts, "gap_fill_notes": notes}

    missing_summary_lines: list[str] = []
    if missing_cov_fields:
        missing_summary_lines.append(
            "Missing baseline covariates: "
            + "; ".join(f"{f.name} ({f.label}; synonyms={f.synonyms})" for f in missing_cov_fields)
        )
    if missing_ep_fields:
        missing_summary_lines.append(
            "Missing endpoints: "
            + "; ".join(f"{f.name} ({f.label}; synonyms={f.synonyms})" for f in missing_ep_fields)
        )
    if missing_aes:
        missing_summary_lines.append("Missing adverse events of interest: " + ", ".join(missing_aes))

    nav_prompt = (
        "\n".join(missing_summary_lines)
        + "\n\nUNREAD CHUNKS:\n"
        + outline
        + "\n\nSelect up to 3 unread chunk indices and exact search terms to recover the missing data."
    )
    decision = await _call_ollama_structured(
        GAP_FILL_NAVIGATOR_PROMPT,
        nav_prompt,
        ChunkLookupDecision,
        settings,
    )

    valid_unread = set(range(len(chunks))) - relevant_seen
    llm_picks = [i for i in decision.selected_chunk_indices if i in valid_unread][:3]

    # Deterministic backup: scan unread chunks using LLM search_terms + planned synonyms
    all_search_terms = list(decision.search_terms)
    for f in [*missing_cov_fields, *missing_ep_fields]:
        all_search_terms.append(f.label)
        all_search_terms.extend(f.synonyms)
    all_search_terms.extend(missing_aes)

    term_hits = search_chunks_by_terms(chunks, all_search_terms, exclude_indices=relevant_seen, max_hits=3)
    ordered_candidates: list[int] = []
    for idx in [*llm_picks, *term_hits]:
        if idx not in ordered_candidates:
            ordered_candidates.append(idx)
    candidate_indices = sorted(ordered_candidates[:3])

    if not candidate_indices:
        notes.append(f"Gap-fill pass {attempts}: navigator found no candidate unread chunks ({decision.reasoning}).")
        return {"gap_fill_attempts": attempts, "gap_fill_notes": notes}

    tasks: dict[str, asyncio.Task[Any]] = {}
    existing_baseline_arms = [
        a.get("arm_name", "Primary Arm") for a in (state.get("baseline_res") or {}).get("arms", [])
    ]

    if missing_cov_fields:
        unread_b = [i for i in candidate_indices if i not in set(seen.get("baseline", []))]
        if unread_b:
            seen["baseline"] = _merge_indices(seen.get("baseline"), unread_b)
            cov_schema = build_gap_fill_covariate_schema(missing_cov_fields)
            field_desc = "\n".join(
                f"- `{f.name}` ({f.label}, unit={f.unit}): {f.description} (synonyms: {', '.join(f.synonyms)})"
                for f in missing_cov_fields
            )
            arm_list_note = (
                f"\nKnown treatment arms: {', '.join(existing_baseline_arms)}. Populate one entry per arm in `arms`.\n"
                if existing_baseline_arms
                else ""
            )
            cov_sys = (
                "You are a clinical data gap-filler. Extract ONLY the requested missing baseline covariates "
                "for EACH treatment arm from the provided additional paper chunks. Return percentages as 0-100 floats, "
                "include a short verbatim source_quote, and leave any truly absent field null."
                + arm_list_note
                + "\nMissing fields:\n"
                + field_desc
            )
            tasks["baseline"] = asyncio.create_task(
                _call_ollama_structured(
                    cov_sys,
                    f"Search these additional chunks for the missing baseline covariates:\n\n{_join_chunks(chunks, unread_b)}",
                    cov_schema,
                    settings,
                )
            )

    if missing_ep_fields:
        unread_e = [i for i in candidate_indices if i not in set(seen.get("endpoints", []))]
        if unread_e:
            seen["endpoints"] = _merge_indices(seen.get("endpoints"), unread_e)
            ep_schema = build_gap_fill_endpoint_schema(missing_ep_fields)
            field_desc = "\n".join(
                f"- `{f.name}` ({f.label}, unit={f.unit}): {f.description} (synonyms: {', '.join(f.synonyms)})"
                for f in missing_ep_fields
            )
            ep_sys = (
                "You are a clinical data gap-filler. Extract ONLY the requested missing efficacy endpoints "
                "for the primary cohort from the provided additional paper chunks. Include value, unit, 95% CI if reported, "
                "and a short verbatim source_quote. Leave genuinely absent fields null.\n\nMissing endpoints:\n"
                + field_desc
            )
            tasks["endpoints"] = asyncio.create_task(
                _call_ollama_structured(
                    ep_sys,
                    f"Search these additional chunks for the missing endpoints:\n\n{_join_chunks(chunks, unread_e)}",
                    ep_schema,
                    settings,
                )
            )

    if missing_aes:
        unread_ae = [i for i in candidate_indices if i not in set(seen.get("ae", []))]
        if unread_ae:
            seen["ae"] = _merge_indices(seen.get("ae"), unread_ae)
            ae_sys = build_ae_prompt(plan) + (
                f"\nGAP-FILL TARGET: Focus specifically on locating these missing adverse events across all arms: {', '.join(missing_aes)}."
            )
            tasks["ae"] = asyncio.create_task(
                _call_ollama_structured(
                    ae_sys,
                    f"Search these additional chunks for the missing adverse events ({', '.join(missing_aes)}):\n\n{_join_chunks(chunks, unread_ae)}",
                    StudyAEExtraction,
                    settings,
                )
            )

    if not tasks:
        notes.append(f"Gap-fill pass {attempts}: candidate chunks {candidate_indices} were already read.")
        return {"gap_fill_attempts": attempts, "gap_fill_notes": notes, "seen_chunks": seen}

    task_keys = list(tasks.keys())
    raw_results = await asyncio.gather(*tasks.values(), return_exceptions=True)
    results: dict[str, Any] = {}
    for key, outcome in zip(task_keys, raw_results, strict=True):
        if isinstance(outcome, BaseException):
            logger.warning(
                "Gap-fill branch '%s' failed after retry (%s); keeping initial extraction results.",
                key,
                outcome,
            )
            continue
        results[key] = outcome
    updates: ExtractionState = {
        "gap_fill_attempts": attempts,
        "seen_chunks": seen,
    }
    recovered_summary: list[str] = []

    if "baseline" in results:
        b_res = dict(state.get("baseline_res") or {})
        b_arms = [dict(a) for a in b_res.get("arms", [])]
        if not b_arms:
            b_arms = [{"arm_name": "Primary Arm", "population": "overall / ITT", "covariates": {}, "custom_covariates": {}}]
        b_candidates = [(a.get("arm_name", "Primary Arm"), a.get("population", "overall / ITT")) for a in b_arms]

        gf_res = results["baseline"]
        gf_arms = getattr(gf_res, "arms", None)
        recovered_covs: list[str] = []
        if gf_arms is not None:
            for gf_idx, gf_arm in enumerate(gf_arms):
                target_idx = _match_arm_index(
                    getattr(gf_arm, "arm_name", "Primary Arm"),
                    "overall / ITT",
                    b_candidates,
                    fallback_pos=gf_idx if gf_idx < len(b_arms) else 0,
                )
                if target_idx is None:
                    target_idx = 0
                existing_covs = dict(b_arms[target_idx].get("custom_covariates") or {})
                new_covs = extract_custom_dict(getattr(gf_arm, "custom_covariates", None))
                for k, v in new_covs.items():
                    if v.value is not None and (k not in existing_covs or existing_covs[k].get("value") is None):
                        existing_covs[k] = v.model_dump()
                        if k not in recovered_covs:
                            recovered_covs.append(k)
                b_arms[target_idx]["custom_covariates"] = existing_covs
        else:
            # Fallback for flat gap-fill result
            existing_covs = dict(b_arms[0].get("custom_covariates") or {})
            new_covs = extract_custom_dict(gf_res)
            for k, v in new_covs.items():
                if v.value is not None and (k not in existing_covs or existing_covs[k].get("value") is None):
                    existing_covs[k] = v.model_dump()
                    recovered_covs.append(k)
            b_arms[0]["custom_covariates"] = existing_covs

        b_res["arms"] = b_arms
        updates["baseline_res"] = b_res
        if recovered_covs:
            recovered_summary.append(f"covariates={recovered_covs}")

    if "endpoints" in results:
        e_res = dict(state.get("endpoints_res") or {"cohorts": []})
        cohorts_list = [dict(c) for c in e_res.get("cohorts", [])]
        new_eps = extract_custom_dict(results["endpoints"])
        recovered_eps: list[str] = []
        if new_eps:
            if not cohorts_list:
                b_arms = (state.get("baseline_res") or {}).get("arms", [])
                first_arm = b_arms[0] if b_arms else {}
                cohorts_list = [
                    {
                        "arm_name": first_arm.get("arm_name") or "Primary Arm",
                        "population": first_arm.get("population") or "overall / ITT",
                        "assessment_type": "Unspecified",
                        "is_subgroup": False,
                        "endpoints": {},
                        "custom_endpoints": {},
                    }
                ]
            target_cohort = next(
                (c for c in cohorts_list if not c.get("is_subgroup")),
                cohorts_list[0],
            )
            existing_eps = dict(target_cohort.get("custom_endpoints") or {})
            for k, v in new_eps.items():
                if v.value is not None and (k not in existing_eps or existing_eps[k].get("value") is None):
                    existing_eps[k] = v.model_dump()
                    recovered_eps.append(k)
            target_cohort["custom_endpoints"] = existing_eps
            e_res["cohorts"] = cohorts_list
            updates["endpoints_res"] = e_res
        if recovered_eps:
            recovered_summary.append(f"endpoints={recovered_eps}")

    if "ae" in results:
        ae_existing = StudyAEExtraction.model_validate(state["ae_res"]) if state.get("ae_res") else StudyAEExtraction()
        ae_new: StudyAEExtraction = results["ae"]
        added_aes: list[str] = []
        ae_candidates = [(a.arm_name, a.population) for a in ae_existing.arms]
        for new_idx, new_arm in enumerate(ae_new.arms):
            if not ae_existing.arms:
                ae_existing.arms.append(new_arm)
                ae_candidates = [(a.arm_name, a.population) for a in ae_existing.arms]
                added_aes.extend(ev.term for ev in new_arm.safety.events)
                continue
            target_idx = _match_arm_index(
                new_arm.arm_name,
                new_arm.population,
                ae_candidates,
                fallback_pos=new_idx if new_idx < len(ae_existing.arms) else 0,
            )
            if target_idx is None:
                ae_existing.arms.append(new_arm)
                ae_candidates.append((new_arm.arm_name, new_arm.population))
                added_aes.extend(ev.term for ev in new_arm.safety.events)
                continue
            target_arm = ae_existing.arms[target_idx]
            existing_terms = {ev.term.lower() for ev in target_arm.safety.events}
            for ev in new_arm.safety.events:
                if ev.term.lower() not in existing_terms:
                    target_arm.safety.events.append(ev)
                    existing_terms.add(ev.term.lower())
                    if ev.term not in added_aes:
                        added_aes.append(ev.term)
        updates["ae_res"] = ae_existing.model_dump()
        if added_aes:
            recovered_summary.append(f"aes={added_aes}")

    rec_text = ", ".join(recovered_summary) if recovered_summary else "none found in selected chunks"
    short_reason = " ".join(decision.reasoning.split())
    if len(short_reason) > 220:
        short_reason = short_reason[:217] + "..."
    notes.append(
        f"Gap-fill pass {attempts} inspected chunks {candidate_indices} ({short_reason}); recovered: {rec_text}."
    )
    updates["gap_fill_notes"] = notes
    return updates


def human_review_node(state: ExtractionState) -> Command[Literal["extract", "__end__"]]:
    decision = interrupt(
        {
            "study": state["study"],
            "warnings": state.get("warnings", []),
            "gap_fill_notes": state.get("gap_fill_notes", []),
        }
    )

    if decision.get("approved", False):
        return Command(goto=END, update={"approved": True})

    return Command(
        goto="extract",
        update={
            "approved": False,
            "user_feedback": decision.get("feedback"),
            "retry_targets": decision.get("retry_targets", ["metadata", "baseline", "endpoints"]),
            "max_chunks": state.get("max_chunks", 5) + 2,
            "gap_fill_attempts": 0,
        },
    )


def build_extraction_graph():
    builder = StateGraph(ExtractionState)
    builder.add_node("plan", plan_node)
    builder.add_node("extract", extract_node)
    builder.add_node("merge_and_verify", merge_and_verify_node)
    builder.add_node("gap_fill", gap_fill_node)
    builder.add_node("human_review", human_review_node)

    builder.add_edge(START, "plan")
    builder.add_edge("plan", "extract")
    builder.add_edge("extract", "merge_and_verify")
    builder.add_conditional_edges(
        "merge_and_verify",
        route_after_verify,
        {
            "gap_fill": "gap_fill",
            "human_review": "human_review",
        },
    )
    builder.add_edge("gap_fill", "merge_and_verify")
    return builder.compile(checkpointer=MemorySaver())


extraction_graph = build_extraction_graph()


async def resume_or_replay_review(
    thread_id: str,
    decision: dict[str, Any],
    settings: Settings,
) -> tuple[dict[str, Any], bool]:
    """Resume a paused HITL thread, or seamlessly replay from persisted snapshot after approval/restart.

    Returns `(result_state, is_paused_for_review)`.
    Raises `KeyError` if `thread_id` is unknown in both memory and persisted disk snapshots.
    """
    config = {"configurable": {"thread_id": thread_id, "settings": settings}}
    live_state = await extraction_graph.aget_state(config)
    has_live_interrupt = bool(live_state and live_state.next)

    if has_live_interrupt:
        result = await extraction_graph.ainvoke(Command(resume=decision), config=config)
        # Persist updated state snapshot so future retries/exports survive approval or restarts
        merged_snapshot = dict(live_state.values or {})
        merged_snapshot.update(result)
        if merged_snapshot.get("markdown"):
            save_workflow_snapshot(thread_id, merged_snapshot, settings)
        return result, ("__interrupt__" in result)

    # Not paused in MemorySaver (either already approved/exported earlier, or process restarted):
    # fall back to the persisted disk snapshot (or completed MemorySaver state).
    snapshot = load_workflow_snapshot(thread_id, settings) or (
        dict(live_state.values) if (live_state and live_state.values and live_state.values.get("study")) else None
    )
    if not snapshot:
        raise KeyError(f"Extraction session '{thread_id}' not found")

    if decision.get("approved", False):
        return snapshot, False

    # Re-run extraction cleanly with the user's feedback using the persisted markdown & plan
    if not snapshot.get("markdown"):
        raise KeyError(f"Extraction session '{thread_id}' has no saved document text for retry")

    replay_tid = f"{thread_id}:retry:{uuid.uuid4().hex[:8]}"
    replay_targets = decision.get("retry_targets") or (
        ["metadata", "baseline", "endpoints", "ae"]
        if snapshot.get("include_ae", True)
        else ["metadata", "baseline", "endpoints"]
    )
    replay_input: ExtractionState = {
        "source_id": snapshot["source_id"],
        "markdown": snapshot["markdown"],
        "query": snapshot.get("query"),
        "question": snapshot.get("question"),
        "auto_plan": False if snapshot.get("extraction_plan") else bool(snapshot.get("auto_plan", False)),
        "triage": snapshot.get("triage"),
        "extraction_plan": snapshot.get("extraction_plan"),
        "include_ae": bool(snapshot.get("include_ae", True)),
        "max_chunks": int(snapshot.get("max_chunks", 5)) + 2,
        "enable_gap_fill": bool(snapshot.get("enable_gap_fill", True)),
        "gap_fill_attempts": 0,
        "max_gap_fill_attempts": 1,
        "retry_targets": replay_targets,
        "user_feedback": decision.get("feedback"),
        "study": snapshot.get("study"),
    }
    result = await extraction_graph.ainvoke(
        replay_input,
        config={"configurable": {"thread_id": replay_tid, "settings": settings}},
    )
    merged_snapshot = {**snapshot, **result, "max_chunks": replay_input["max_chunks"]}
    save_workflow_snapshot(thread_id, merged_snapshot, settings)
    return merged_snapshot, True
