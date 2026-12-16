from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError, create_model

from app.config import Settings
from app.harmonizer import (
    AE_PROMPT,
    BASELINE_PROMPT,
    ENDPOINTS_PROMPT,
    _call_ollama_structured,
)
from app.schemas import (
    BaselineArmExtraction,
    BaselineCovariates,
    CustomFieldValue,
    EfficacyEndpoints,
    EndpointCohortExtraction,
    ExtractionPlan,
    PaperTriage,
    PlannedField,
    StudyBaselineExtraction,
    StudyEndpointsExtraction,
)

logger = logging.getLogger("clinical_extract_api")

CORE_BASELINE_FIELDS = set(BaselineCovariates.model_fields.keys())
CORE_ENDPOINT_FIELDS = set(EfficacyEndpoints.model_fields.keys())

DEFAULT_METADATA_QUERY = (
    "NCT clinicaltrials recruitment enrolled between cutoff funded sponsor "
    "methods procedures intravenous subcutaneous oral dose cycle schedule step-up"
)
DEFAULT_BASELINE_QUERY = (
    "baseline characteristics demographics table 1 age male female white asian black "
    "ethnicity ECOG performance status stage prior lines"
)
DEFAULT_ENDPOINTS_QUERY = (
    "complete response objective response progression-free survival disease-free survival "
    "event-free survival duration of response overall survival hazard ratio median follow-up efficacy primary endpoint"
)
DEFAULT_AE_QUERY = (
    "adverse events safety grade 1-2 grade 3 grade 4 serious adverse events "
    "discontinuation treatment-related toxicity table"
)

PLANNER_PROMPT = """\
You are a clinical trial extraction architect designing a reusable, harmonized data-extraction plan
for a batch of clinical trial papers based on a researcher's question.

The system ALREADY extracts these CORE fields automatically — DO NOT duplicate them in custom_covariates or custom_endpoints:
- Core metadata: nct_id, trial_name, study_design, phase, indication, line_of_therapy, dates, sponsor, dosing regimen.
- Core baseline covariates: n_enrolled, median_age_years, age_iqr_low/high, pct_age_gte_65, pct_male, pct_female, pct_white, pct_asian, pct_black, pct_other_or_unknown_race, pct_ecog_0, pct_ecog_1, pct_ecog_0_1, pct_ecog_2_plus, pct_stage_3_4, pct_bulky_disease, median_prior_lines, pct_pod24, pct_double_refractory.
- Core efficacy endpoints: median_followup_months, orr_pct, cr_pct, median_pfs_months, pfs_hr, median_os_months, os_hr, median_dor_months, median_dfs_or_efs_months, dfs_or_efs_hr.
- Core safety: overall AE rates, SAEs, discontinuations, grade 5, and the AE table across all treatment arms.

Your job is to produce an ExtractionPlan JSON with ONLY the additional indication- or question-specific fields,
adverse events of interest, retrieval keywords, and extraction rules needed to answer the user's question consistently across many papers.

Rules:
- Set `required: true` for EVERY covariate and endpoint explicitly mentioned or requested in the user's question (so the agentic gap-filler actively searches unread chunks when missing). Use `required: false` ONLY for helpful bonus fields you added beyond what the user explicitly asked for.
- Keep custom_covariates concise and high-signal (typically 2-8 fields). Use clean snake_case names prefixed with pct_, median_, mean_, or n_ where appropriate (e.g., pct_never_smoker, pct_current_or_former_smoker, pct_pdl1_gte_50, pct_baseline_hypertension).
- Keep custom_endpoints concise (0-5 fields) and ONLY for endpoints not covered by core ORR/CR/mPFS/mOS/mDoR/mDFS-EFS/HRs (e.g., pcr_pct, mpr_pct, pfs_12m_pct, os_24m_pct, pfs2_months, psa50_pct, mrd_negativity_pct, sbp_change_mmhg).
- List specific toxicities or drug-class AEs in aes_of_interest (lowercase canonical terms like "hypertension", "pneumonitis", "proteinuria").
- Provide rich, paper-realistic retrieval keywords in baseline_keywords, endpoint_keywords, and ae_keywords so table/section retrieval finds the right chunks.
- Write crisp, unambiguous rules in extra_*_instructions (e.g., how to sum categories or handle reporting variants).

Example 1:
User question: "Compare 1L NSCLC IO trials focusing on smoking status, PD-L1 expression, histology, and immune-mediated pneumonitis."
Example JSON output:
{
  "question": "Compare 1L NSCLC IO trials focusing on smoking status, PD-L1 expression, histology, and immune-mediated pneumonitis.",
  "indication_context": "1L non-small-cell lung cancer (NSCLC) immunotherapy",
  "custom_covariates": [
    {
      "name": "pct_never_smoker",
      "label": "Never smokers (%)",
      "description": "Percentage of patients who are never smokers (0-100 float).",
      "value_type": "pct",
      "unit": "%",
      "synonyms": ["never smoker", "non-smoker", "smoking status", "tobacco"],
      "required": true
    },
    {
      "name": "pct_current_or_former_smoker",
      "label": "Current or former smokers (%)",
      "description": "Percentage of patients who are current or former smokers (0-100 float). Sum current + former if listed separately.",
      "value_type": "pct",
      "unit": "%",
      "synonyms": ["current smoker", "former smoker", "ever smoker", "smoking history"],
      "required": true
    },
    {
      "name": "pct_squamous",
      "label": "Squamous histology (%)",
      "description": "Percentage of patients with squamous NSCLC histology (0-100 float).",
      "value_type": "pct",
      "unit": "%",
      "synonyms": ["squamous", "histology", "non-squamous", "adenocarcinoma"],
      "required": true
    },
    {
      "name": "pct_pdl1_gte_50",
      "label": "PD-L1 TPS >=50% (%)",
      "description": "Percentage of patients with PD-L1 tumor proportion score >=50% (0-100 float).",
      "value_type": "pct",
      "unit": "%",
      "synonyms": ["PD-L1", "TPS >=50%", "PD-L1 >=50%", "programmed death-ligand 1"],
      "required": true
    },
    {
      "name": "pct_brain_metastases",
      "label": "Baseline brain/CNS metastases (%)",
      "description": "Percentage of patients with baseline brain or CNS metastases (0-100 float).",
      "value_type": "pct",
      "unit": "%",
      "synonyms": ["brain metastases", "CNS metastases", "brain mets"],
      "required": false
    }
  ],
  "custom_endpoints": [],
  "aes_of_interest": ["pneumonitis", "hypothyroidism", "colitis", "rash"],
  "endpoint_focus": "Include overall ITT and PD-L1 >=50% subgroup if reported.",
  "baseline_keywords": ["smoking", "smoker", "PD-L1", "TPS", "histology", "squamous", "adenocarcinoma", "brain metastases", "EGFR", "ALK"],
  "endpoint_keywords": ["PD-L1", "progression-free survival", "overall survival", "hazard ratio", "RECIST", "subgroup"],
  "ae_keywords": ["pneumonitis", "immune-mediated", "immune-related", "interstitial lung disease", "hypothyroidism", "colitis"],
  "extra_baseline_instructions": [
    "If current smokers and former smokers are reported on separate rows, sum their percentages for pct_current_or_former_smoker.",
    "Distinguish PD-L1 >=50% from PD-L1 >=1% — only populate pct_pdl1_gte_50 for the >=50% threshold."
  ],
  "extra_endpoint_instructions": [
    "Extract PD-L1 >=50% subgroup endpoints as a separate CohortRecord with is_subgroup=true if reported."
  ],
  "extra_ae_instructions": [
    "Always search both the main AE table and immune-mediated/immune-related AE tables or prose for pneumonitis."
  ]
}

Example 2:
User question: "Evaluate VEGF TKI trials with focus on baseline hypertension, prior anti-angiogenic therapy, and grade 3/4 hypertension and proteinuria."
Example JSON output:
{
  "question": "Evaluate VEGF TKI trials with focus on baseline hypertension, prior anti-angiogenic therapy, and grade 3/4 hypertension and proteinuria.",
  "indication_context": "VEGF TKI clinical trials",
  "custom_covariates": [
    {
      "name": "pct_baseline_hypertension",
      "label": "Baseline hypertension (%)",
      "description": "Percentage of patients with pre-existing/baseline hypertension at enrollment (0-100 float).",
      "value_type": "pct",
      "unit": "%",
      "synonyms": ["hypertension", "history of hypertension", "antihypertensive", "blood pressure"],
      "required": true
    },
    {
      "name": "pct_prior_vegf_therapy",
      "label": "Prior VEGF/anti-angiogenic therapy (%)",
      "description": "Percentage of patients with prior VEGF or anti-angiogenic therapy (0-100 float).",
      "value_type": "pct",
      "unit": "%",
      "synonyms": ["prior VEGF", "anti-angiogenic", "prior TKI", "bevacizumab", "sunitinib"],
      "required": false
    }
  ],
  "custom_endpoints": [],
  "aes_of_interest": ["hypertension", "proteinuria", "hand-foot syndrome", "palmar-plantar erythrodysaesthesia", "diarrhoea"],
  "endpoint_focus": null,
  "baseline_keywords": ["hypertension", "comorbidities", "cardiovascular", "prior VEGF", "anti-angiogenic", "TKI"],
  "endpoint_keywords": ["objective response", "progression-free survival", "overall survival", "disease control"],
  "ae_keywords": ["hypertension", "proteinuria", "palmar-plantar", "hand-foot", "blood pressure", "dose reduction"],
  "extra_baseline_instructions": [
    "Do not confuse treatment-emergent hypertension (an adverse event) with baseline/pre-existing hypertension."
  ],
  "extra_endpoint_instructions": [],
  "extra_ae_instructions": [
    "Always extract hypertension and proteinuria (including Grade 3-4 rates) even if mentioned only in safety prose."
  ]
}
"""


TRIAGE_PROMPT = """\
You are a clinical trial triage specialist. Given the title and abstract/first section of a clinical study paper,
classify the study into a reusable canonical indication/modality bucket and synthesize a crisp, generalizable
extraction question so similar trials share the exact same extracted columns.

Rules for `indication_key` (use short, reusable snake_case buckets — NOT trial-specific names):
- Base `indication_key` STRICTLY on the actual cancer type/disease and therapy stated in the paper text below. NEVER default to an example bucket like `nsclc_io` if the paper is breast cancer or another disease!
- Group trials of the same disease + major modality together so their columns harmonize across papers:
  - NSCLC immunotherapy / chemo-IO -> `nsclc_io`
  - EGFR/ALK/oncogene-driven NSCLC TKI -> `nsclc_targeted`
  - HER2-positive breast cancer -> `her2_breast`
  - Triple-negative breast cancer -> `tnbc`
  - HR+ breast cancer -> `hr_positive_breast`
  - Ovarian cancer -> `ovarian_cancer`
  - Endometrial cancer -> `endometrial_cancer`
  - Prostate cancer / mCRPC -> `prostate_cancer`
  - Colorectal cancer -> `colorectal_cancer`
  - Pancreatic cancer -> `pancreatic_cancer`
  - Follicular lymphoma / indolent NHL -> `follicular_lymphoma`
  - Acute myeloid leukemia -> `aml`
  - For other therapeutic areas (cardiology, nephrology, immunology, neurology, infectious disease, etc.), use a clean reusable bucket like `hypertension`, `heart_failure`, `rheumatoid_arthritis`, `type2_diabetes`.
- Set `trial_design` accurately: `single_arm`, `multi_arm_rct`, `multi_cohort_rct` (e.g., dMMR & pMMR cohorts each randomized), or `other`.
- List all treatment arms/cohorts mentioned in `expected_arms`.
- Write `suggested_question` so it asks for the 3-6 most clinically important indication-specific baseline biomarkers/covariates, any non-standard key endpoints (e.g., pCR, landmark PFS/OS, PFS2, PSA50, MRD negativity), and drug-class adverse events of special interest.
"""


class CustomCovariateExtraction(BaseModel):
    """Compact per-field extraction shape for dynamic baseline covariates."""

    value: float | int | str | bool | None = None
    unit: str | None = None
    source_quote: str | None = None


class IndicationPlanCache:
    """Lightweight JSON cache mapping canonical `indication_key` -> ExtractionPlan."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)

    def _path(self, indication_key: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_]+", "_", indication_key.strip().lower()).strip("_") or "general"
        return self.cache_dir / f"{safe}.json"

    def get(self, indication_key: str) -> ExtractionPlan | None:
        p = self._path(indication_key)
        if not p.exists():
            return None
        return sanitize_plan(ExtractionPlan.model_validate_json(p.read_text(encoding="utf-8")))

    def save(self, indication_key: str, plan: ExtractionPlan) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        normalized = sanitize_plan(plan.model_copy(update={"indication_key": indication_key}))
        p = self._path(indication_key)
        p.write_text(normalized.model_dump_json(indent=2), encoding="utf-8")
        return p

    def list_plans(self) -> dict[str, ExtractionPlan]:
        if not self.cache_dir.exists():
            return {}
        out: dict[str, ExtractionPlan] = {}
        for p in sorted(self.cache_dir.glob("*.json")):
            try:
                out[p.stem] = sanitize_plan(ExtractionPlan.model_validate_json(p.read_text(encoding="utf-8")))
            except (OSError, ValidationError) as exc:
                logger.warning("Skipping invalid cached plan %s: %s", p, exc)
        return out

    def delete(self, indication_key: str) -> bool:
        p = self._path(indication_key)
        if p.exists():
            p.unlink()
            return True
        return False


async def triage_paper(
    abstract_text: str,
    settings: Settings,
) -> PaperTriage:
    """Classify a paper's indication, modality, and trial design from its abstract/opening chunk."""
    user_prompt = f"Classify this clinical study and suggest a reusable indication-level extraction question:\n\n{abstract_text[:6000]}"
    return await _call_ollama_structured(TRIAGE_PROMPT, user_prompt, PaperTriage, settings)


async def get_or_create_plan_for_triage(
    triage: PaperTriage,
    settings: Settings,
    sample_text: str | None = None,
    cache: IndicationPlanCache | None = None,
) -> tuple[ExtractionPlan, bool]:
    """Return (ExtractionPlan, cache_hit) for a triaged indication bucket."""
    plan_cache = cache or IndicationPlanCache(settings.plan_cache_dir)
    cached = plan_cache.get(triage.indication_key)
    if cached is not None:
        return cached, True

    plan = await generate_extraction_plan(
        question=triage.suggested_question,
        settings=settings,
        sample_text=sample_text,
    )
    plan = plan.model_copy(
        update={
            "indication_key": triage.indication_key,
            "indication_context": plan.indication_context or triage.indication_label,
        }
    )
    plan_cache.save(triage.indication_key, plan)
    return plan, False


def sanitize_plan(plan: ExtractionPlan) -> ExtractionPlan:
    """Remove duplicates or collisions with core schema fields while preserving order."""
    seen_cov: set[str] = set()
    clean_covs: list[PlannedField] = []
    for f in plan.custom_covariates:
        if f.name in CORE_BASELINE_FIELDS or f.name in seen_cov:
            continue
        seen_cov.add(f.name)
        clean_covs.append(f)

    seen_ep: set[str] = set()
    clean_eps: list[PlannedField] = []
    for f in plan.custom_endpoints:
        if f.name in CORE_ENDPOINT_FIELDS or f.name in seen_ep:
            continue
        seen_ep.add(f.name)
        clean_eps.append(f)

    seen_ae: set[str] = set()
    clean_aes: list[str] = []
    for ae in plan.aes_of_interest:
        norm = ae.strip()
        if norm and norm.lower() not in seen_ae:
            seen_ae.add(norm.lower())
            clean_aes.append(norm)

    return plan.model_copy(
        update={
            "custom_covariates": clean_covs,
            "custom_endpoints": clean_eps,
            "aes_of_interest": clean_aes,
        }
    )


async def generate_extraction_plan(
    question: str,
    settings: Settings,
    sample_text: str | None = None,
) -> ExtractionPlan:
    """Use the LLM to synthesize a reusable ExtractionPlan from a user's research question."""
    user_parts = [f"User research question:\n{question.strip()}"]
    if sample_text:
        user_parts.append(
            f"\nOptional sample excerpt from a representative paper (use to align terminology, not to hardcode one paper):\n{sample_text[:6000]}"
        )
    user_prompt = "\n".join(user_parts)
    plan = await _call_ollama_structured(PLANNER_PROMPT, user_prompt, ExtractionPlan, settings)
    if not plan.question:
        plan.question = question.strip()
    return sanitize_plan(plan)


def _format_planned_fields_block(title: str, fields: list[PlannedField], extra_rules: list[str]) -> str:
    lines: list[str] = [f"\n{title}:"]
    for f in fields:
        syn = f" | Synonyms/labels: {', '.join(f.synonyms)}" if f.synonyms else ""
        unit = f" | Unit: {f.unit}" if f.unit else ""
        lines.append(
            f"- `{f.name}` ({f.label}; type={f.value_type}{unit}): {f.description}{syn}"
        )
    if extra_rules:
        lines.append("\nAdditional question-specific rules:")
        for rule in extra_rules:
            lines.append(f"- {rule}")
    lines.append(
        "- For each custom field, populate `value`, `unit` (if known), and a short verbatim `source_quote`. Leave null if genuinely absent."
    )
    return "\n".join(lines)


def build_baseline_prompt_and_schema(
    plan: ExtractionPlan | None,
) -> tuple[str, type[BaseModel]]:
    """Compile the multi-arm baseline system prompt and typed Pydantic schema for a given ExtractionPlan."""
    if not plan or (not plan.custom_covariates and not plan.extra_baseline_instructions):
        return BASELINE_PROMPT, StudyBaselineExtraction

    prompt = BASELINE_PROMPT
    if plan.indication_context:
        prompt += f"\nIndication/question context: {plan.indication_context}\n"
    if plan.custom_covariates:
        prompt += _format_planned_fields_block(
            "QUESTION-SPECIFIC CUSTOM BASELINE COVARIATES (populate under EACH arm's `custom_covariates`)",
            plan.custom_covariates,
            plan.extra_baseline_instructions,
        )
        field_defs: dict[str, Any] = {
            f.name: (
                CustomCovariateExtraction | None,
                Field(default=None, description=f"{f.label}: {f.description}"),
            )
            for f in plan.custom_covariates
        }
        DynamicCustomCovs = create_model("DynamicCustomCovariates", **field_defs)
        DynamicBaselineArm = create_model(
            "DynamicBaselineArmExtraction",
            __base__=BaselineArmExtraction,
            custom_covariates=(DynamicCustomCovs, Field(default_factory=DynamicCustomCovs)),
        )
        DynamicBaseline = create_model(
            "DynamicStudyBaselineExtraction",
            drug_name=(str | None, None),
            indication=(str | None, None),
            phase=(str | None, None),
            arms=(list[DynamicBaselineArm], Field(default_factory=list)),
        )
        return prompt, DynamicBaseline

    # Only extra instructions, no extra schema fields
    prompt += "\nAdditional question-specific rules:\n" + "\n".join(
        f"- {r}" for r in plan.extra_baseline_instructions
    )
    return prompt, StudyBaselineExtraction


def build_endpoints_prompt_and_schema(
    plan: ExtractionPlan | None,
) -> tuple[str, type[BaseModel]]:
    """Compile the endpoints system prompt and typed Pydantic schema for a given ExtractionPlan."""
    if not plan or (
        not plan.custom_endpoints
        and not plan.extra_endpoint_instructions
        and not plan.endpoint_focus
    ):
        return ENDPOINTS_PROMPT, StudyEndpointsExtraction

    prompt = ENDPOINTS_PROMPT
    if plan.indication_context:
        prompt += f"\nIndication/question context: {plan.indication_context}\n"
    if plan.endpoint_focus:
        prompt += f"\nENDPOINT FOCUS GUIDANCE: {plan.endpoint_focus}\n"

    if plan.custom_endpoints:
        prompt += _format_planned_fields_block(
            "QUESTION-SPECIFIC CUSTOM ENDPOINTS (populate under each cohort's `custom_endpoints`)",
            plan.custom_endpoints,
            plan.extra_endpoint_instructions,
        )
        ep_field_defs: dict[str, Any] = {
            f.name: (
                CustomFieldValue | None,
                Field(default=None, description=f"{f.label}: {f.description}"),
            )
            for f in plan.custom_endpoints
        }
        DynamicCustomEps = create_model("DynamicCustomEndpoints", **ep_field_defs)
        DynamicCohort = create_model(
            "DynamicEndpointCohortExtraction",
            __base__=EndpointCohortExtraction,
            custom_endpoints=(DynamicCustomEps, Field(default_factory=DynamicCustomEps)),
        )
        DynamicEndpoints = create_model(
            "DynamicStudyEndpointsExtraction",
            cohorts=(list[DynamicCohort], Field(default_factory=list)),
        )
        return prompt, DynamicEndpoints

    if plan.extra_endpoint_instructions:
        prompt += "\nAdditional question-specific rules:\n" + "\n".join(
            f"- {r}" for r in plan.extra_endpoint_instructions
        )
    return prompt, StudyEndpointsExtraction


def build_ae_prompt(plan: ExtractionPlan | None) -> str:
    """Compile the AE extraction system prompt with any planned AEs of interest."""
    if not plan or (not plan.aes_of_interest and not plan.extra_ae_instructions):
        return AE_PROMPT

    prompt = AE_PROMPT
    if plan.indication_context:
        prompt += f"\nIndication/question context: {plan.indication_context}\n"
    if plan.aes_of_interest:
        ae_list = ", ".join(plan.aes_of_interest)
        prompt += (
            f"\nADVERSE EVENTS OF SPECIAL INTEREST: {ae_list}\n"
            "- Explicitly search both tables and safety prose for these terms (and clinical synonyms).\n"
            "- Include them in `events` whenever mentioned, even if reported only in prose or with 0% incidence.\n"
        )
    if plan.extra_ae_instructions:
        prompt += "\nAdditional safety rules:\n" + "\n".join(
            f"- {r}" for r in plan.extra_ae_instructions
        )
    return prompt


def build_gap_fill_covariate_schema(fields: list[PlannedField]) -> type[BaseModel]:
    """Build a minimal per-arm typed schema targeting ONLY specific missing custom covariates."""
    field_defs: dict[str, Any] = {
        f.name: (
            CustomCovariateExtraction | None,
            Field(default=None, description=f"{f.label}: {f.description}"),
        )
        for f in fields
    }
    DynamicCovs = create_model("GapFillCovariateFields", **field_defs)
    GapFillArm = create_model(
        "GapFillBaselineArm",
        arm_name=(str, Field(default="Primary Arm")),
        custom_covariates=(DynamicCovs, Field(default_factory=DynamicCovs)),
    )
    return create_model(
        "GapFillCustomCovariates",
        arms=(list[GapFillArm], Field(default_factory=list)),
    )


def build_gap_fill_endpoint_schema(fields: list[PlannedField]) -> type[BaseModel]:
    """Build a minimal typed schema targeting ONLY specific missing custom endpoints."""
    field_defs: dict[str, Any] = {
        f.name: (
            CustomFieldValue | None,
            Field(default=None, description=f"{f.label}: {f.description}"),
        )
        for f in fields
    }
    return create_model("GapFillCustomEndpoints", **field_defs)


def extract_custom_dict(raw_obj: Any) -> dict[str, CustomFieldValue]:
    """Normalize a dynamically-typed Pydantic model or dict into dict[str, CustomFieldValue]."""
    if raw_obj is None:
        return {}
    data = raw_obj.model_dump() if isinstance(raw_obj, BaseModel) else dict(raw_obj)
    out: dict[str, CustomFieldValue] = {}
    for k, v in data.items():
        if v is None:
            continue
        parsed = v if isinstance(v, CustomFieldValue) else CustomFieldValue.model_validate(v)
        if parsed.value is not None or parsed.source_quote is not None:
            out[k] = parsed
    return out


def build_retrieval_queries(
    plan: ExtractionPlan | None,
    fallback_query: str | None = None,
) -> dict[str, str]:
    """Build per-branch chunk-retrieval queries dynamically enriched by the ExtractionPlan."""
    baseline_terms = [DEFAULT_BASELINE_QUERY]
    endpoint_terms = [fallback_query] if fallback_query else [DEFAULT_ENDPOINTS_QUERY]
    ae_terms = [DEFAULT_AE_QUERY]

    if plan:
        if plan.baseline_keywords:
            baseline_terms.extend(plan.baseline_keywords)
        for f in plan.custom_covariates:
            baseline_terms.append(f.label)
            baseline_terms.extend(f.synonyms)

        if plan.endpoint_keywords:
            endpoint_terms.extend(plan.endpoint_keywords)
        if plan.endpoint_focus:
            endpoint_terms.append(plan.endpoint_focus)
        for f in plan.custom_endpoints:
            endpoint_terms.append(f.label)
            endpoint_terms.extend(f.synonyms)

        if plan.ae_keywords:
            ae_terms.extend(plan.ae_keywords)
        if plan.aes_of_interest:
            ae_terms.extend(plan.aes_of_interest)

    return {
        "metadata": DEFAULT_METADATA_QUERY,
        "baseline": " ".join(baseline_terms),
        "endpoints": " ".join(endpoint_terms),
        "ae": " ".join(ae_terms),
    }
