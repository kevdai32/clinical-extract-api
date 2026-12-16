import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

AssessmentType = Literal["IRC", "Investigator", "Unspecified"]
ChunkType = Literal["table", "covariates", "endpoints", "general"]
ExportFormat = Literal["json", "csv", "xlsx"]
BranchName = Literal["metadata", "baseline", "endpoints", "ae"]
FieldValueType = Literal["pct", "number", "count", "text", "boolean"]
TrialDesignType = Literal["single_arm", "multi_arm_rct", "multi_cohort_rct", "other"]
ReadoutType = Literal[
    "primary_analysis",
    "interim_analysis",
    "updated_followup",
    "final_os_analysis",
    "end_of_study",
    "subgroup_or_exploratory",
    "unspecified",
]


def _sanitize_field_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", raw.strip().lower()).strip("_")
    if not cleaned:
        return "custom_field"
    if cleaned[0].isdigit():
        cleaned = f"f_{cleaned}"
    return cleaned


class PlannedField(BaseModel):
    """Specification for a question- or indication-specific field to extract."""

    name: str = Field(
        ...,
        description="Canonical snake_case column name (e.g., 'pct_never_smoker', 'pct_baseline_hypertension').",
    )
    label: str = Field(
        ...,
        description="Human-readable label (e.g., 'Never smokers (%)').",
    )
    description: str = Field(
        ...,
        description="Exact extraction rule, units, and edge-case handling.",
    )
    value_type: FieldValueType = Field(
        default="pct",
        description="Expected value representation: 'pct' (0-100 float), 'number', 'count', 'text', or 'boolean'.",
    )
    unit: str | None = Field(
        default=None,
        description="Unit of measurement if applicable (e.g., '%', 'months', 'mmHg').",
    )
    synonyms: list[str] = Field(
        default_factory=list,
        description="Alternative terms or table row labels to look for in papers.",
    )
    required: bool = Field(
        default=True,
        description="If true, the gap-filler will search unread chunks when this field is null.",
    )

    @field_validator("name")
    @classmethod
    def _normalize_name(cls, v: str) -> str:
        return _sanitize_field_name(v)


class ExtractionPlan(BaseModel):
    """LLM-generated (or user-edited) extraction specification shared across a study or batch."""

    question: str = Field(..., description="User research question or extraction objective.")
    indication_key: str | None = Field(
        default=None,
        description="Optional canonical snake_case indication/modality bucket key used for plan caching.",
    )
    indication_context: str | None = Field(
        default=None,
        description="Detected indication, drug class, or clinical setting (e.g., '1L NSCLC', 'VEGF TKI').",
    )
    custom_covariates: list[PlannedField] = Field(
        default_factory=list,
        description="Additional indication- or question-specific baseline covariates beyond the core schema.",
    )
    custom_endpoints: list[PlannedField] = Field(
        default_factory=list,
        description="Additional efficacy or pharmacodynamic endpoints beyond core ORR/CR/PFS/OS/DoR.",
    )
    aes_of_interest: list[str] = Field(
        default_factory=list,
        description="Specific adverse events to explicitly search for (e.g., 'hypertension', 'pneumonitis').",
    )
    endpoint_focus: str | None = Field(
        default=None,
        description="Optional subgroup or assessment guidance for endpoint extraction.",
    )
    baseline_keywords: list[str] = Field(
        default_factory=list,
        description="Extra retrieval keywords to locate baseline tables/text for this question.",
    )
    endpoint_keywords: list[str] = Field(
        default_factory=list,
        description="Extra retrieval keywords to locate efficacy/outcome tables/text for this question.",
    )
    ae_keywords: list[str] = Field(
        default_factory=list,
        description="Extra retrieval keywords to locate safety/toxicity tables/text for this question.",
    )
    extra_baseline_instructions: list[str] = Field(
        default_factory=list,
        description="Additional extraction rules appended to the baseline prompt.",
    )
    extra_endpoint_instructions: list[str] = Field(
        default_factory=list,
        description="Additional extraction rules appended to the endpoints prompt.",
    )
    extra_ae_instructions: list[str] = Field(
        default_factory=list,
        description="Additional extraction rules appended to the AE prompt.",
    )


class CustomFieldValue(BaseModel):
    """Extracted value and provenance for a planned dynamic covariate or endpoint."""

    value: float | int | str | bool | None = None
    unit: str | None = None
    n: int | None = None
    total_n: int | None = None
    ci_95_low: float | None = None
    ci_95_high: float | None = None
    source_quote: str | None = None


class ChunkLookupDecision(BaseModel):
    """Structured decision produced by the bounded agentic gap-filler node."""

    reasoning: str = Field(
        ...,
        description="1-2 concise sentences (under 200 chars) explaining why these unread chunks likely contain the missing fields.",
    )
    selected_chunk_indices: list[int] = Field(
        default_factory=list,
        description="Up to 3 chunk indices from the unread document outline to inspect.",
    )
    search_terms: list[str] = Field(
        default_factory=list,
        description="Short exact terms/phrases to scan for across unread chunks.",
    )


class PlanRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        max_length=2000,
        description="Research question or extraction goal (e.g., 'For NSCLC trials, extract smoking history, PD-L1 >=50%, and pneumonitis').",
    )
    sample_text: str | None = Field(
        default=None,
        max_length=12_000,
        description="Optional sample abstract or Table 1 excerpt to ground the generated plan.",
    )


class PlanResponse(BaseModel):
    model_name: str
    latency_ms: int
    plan: ExtractionPlan


class PaperTriage(BaseModel):
    """Fast abstract-level classification used to auto-route diverse papers to an indication plan."""

    indication_key: str = Field(
        ...,
        description="Canonical snake_case disease/modality bucket (e.g., 'nsclc_io', 'nsclc_egfr', 'her2_breast', 'tnbc_io', 'ovarian_parp', 'mcrpc_radioligand', 'crc_msih', 'pdac', 'follicular_lymphoma', 'aml', 'endometrial_io').",
    )
    indication_label: str = Field(
        ...,
        description="Human-readable indication and setting (e.g., '1L metastatic nonsquamous NSCLC').",
    )
    modality_or_drug_class: str | None = Field(
        default=None,
        description="Primary drug class or modality (e.g., 'PD-1/PD-L1 checkpoint inhibitor', 'HER2 antibody', 'EGFR TKI', 'PARP inhibitor', 'radioligand').",
    )
    trial_design: TrialDesignType = Field(
        default="other",
        description="High-level study design: 'single_arm', 'multi_arm_rct', 'multi_cohort_rct', or 'other'.",
    )
    expected_arms: list[str] = Field(
        default_factory=list,
        description="Treatment arm or cohort labels mentioned in the abstract.",
    )
    suggested_question: str = Field(
        ...,
        description="Reusable indication-tailored extraction question covering the key biomarkers, covariates, endpoints, and drug-class AEs for this clinical setting.",
    )

    @field_validator("indication_key")
    @classmethod
    def _normalize_indication_key(cls, v: str) -> str:
        return _sanitize_field_name(v)


class ExtractRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=20,
        max_length=50_000,
        description="OCR-extracted text or Markdown table chunk from a clinical paper.",
    )
    chunk_type: ChunkType = Field(
        default="general",
        description="Routed section type so the extractor selects the right prompt/examples.",
    )
    source_id: str | None = Field(
        default=None,
        description="PDF filename or paper identifier (e.g., 'destiny_breast03.pdf').",
    )
    page_number: int | None = Field(
        default=None,
        ge=1,
        description="Page number from the OCR output, if available.",
    )
    query: str | None = Field(
        default=None,
        max_length=500,
        description="Optional focus query to target a specific population, subgroup, or metric (e.g., 'POD24 subgroup complete response rate').",
    )


class CharInterval(BaseModel):
    start_pos: int
    end_pos: int


class GroundedExtraction(BaseModel):
    extraction_class: str = Field(
        ...,
        description="Entity type (e.g., 'covariate', 'endpoint', 'arm_sample_size').",
    )
    extraction_text: str = Field(
        ...,
        description="Exact verbatim text span matched in the source chunk.",
    )
    attributes: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured fields attached to the entity (e.g., value, unit, arm, CI).",
    )
    char_interval: CharInterval | None = Field(
        default=None,
        description="Character offsets in the input text for auditability.",
    )


class ExtractResponse(BaseModel):
    request_id: str
    source_id: str | None = None
    page_number: int | None = None
    chunk_type: ChunkType
    model_name: str
    latency_ms: int
    extractions: list[GroundedExtraction]


class DosingRegimen(BaseModel):
    drug_name: str | None = None
    route: str | None = None  # e.g., "IV", "SC", "PO"
    dose_amount: str | None = None  # e.g., "1/2/60/30 mg step-up", "5.4 mg/kg"
    schedule: str | None = None  # e.g., "21-day cycles (Q3W)"
    cycle_length_days: int | None = None
    is_step_up_dosing: bool | None = None
    treatment_duration: str | None = None  # e.g., "8 cycles (up to 17 if PR/SD)", "until progression"
    source_quote: str | None = None


class StudyMetadata(BaseModel):
    nct_id: str | None = None  # e.g., "NCT02500407"
    trial_name: str | None = None  # e.g., "GO29781", "DESTINY-Breast03"
    study_design: str | None = None  # e.g., "single-arm, multicentre, open-label"
    phase: str | None = None
    indication: str | None = None
    line_of_therapy: str | None = None  # e.g., "3L+ (>=2 prior therapies)", "1L"
    recruitment_start_date: str | None = None  # YYYY-MM-DD or YYYY-MM
    recruitment_end_date: str | None = None  # YYYY-MM-DD or YYYY-MM
    data_cutoff_date: str | None = None  # YYYY-MM-DD or YYYY-MM
    sponsor: str | None = None
    readout_type: ReadoutType | None = None
    readout_label: str | None = None  # e.g., "Primary PFS analysis", "Final OS analysis (50-mo follow-up)"
    publication_year: int | None = None


class StudyMetadataExtraction(BaseModel):
    """Internal schema for Call 0 (trial metadata + dosing regimen)."""

    metadata: StudyMetadata = Field(default_factory=StudyMetadata)
    regimen: DosingRegimen = Field(default_factory=DosingRegimen)


class BaselineCovariates(BaseModel):
    """Flat, analysis-ready baseline features (percentages as 0-100 floats)."""

    n_enrolled: int | None = None
    median_age_years: float | None = None
    age_iqr_low: float | None = None
    age_iqr_high: float | None = None
    pct_age_gte_65: float | None = Field(
        default=None,
        description="Percentage of patients aged >=65 or >65 years (0-100 float; if only <65 or <=65 is reported, 100 - pct_under_65).",
    )
    pct_male: float | None = None
    pct_female: float | None = None
    pct_white: float | None = None
    pct_asian: float | None = None
    pct_black: float | None = None
    pct_other_or_unknown_race: float | None = None
    pct_ecog_0: float | None = None
    pct_ecog_1: float | None = None
    pct_ecog_0_1: float | None = None  # Use ONLY when paper collapses ECOG 0 and 1 together
    pct_ecog_2_plus: float | None = None
    pct_stage_3_4: float | None = None
    pct_bulky_disease: float | None = None
    median_prior_lines: float | None = None
    pct_pod24: float | None = None
    pct_double_refractory: float | None = None

    @model_validator(mode="after")
    def _validate_ecog_collapse(self) -> "BaselineCovariates":
        # Catch if the model duplicated a collapsed ECOG 0-1 value (>50%) into both split fields
        if (
            self.pct_ecog_0 is not None
            and self.pct_ecog_1 is not None
            and self.pct_ecog_0 == self.pct_ecog_1
            and (self.pct_ecog_0 + self.pct_ecog_1) > 100.0
        ):
            self.pct_ecog_0_1 = self.pct_ecog_0
            self.pct_ecog_0 = None
            self.pct_ecog_1 = None

        # Keep split vs collapsed mutually exclusive
        if self.pct_ecog_0 is not None or self.pct_ecog_1 is not None:
            self.pct_ecog_0_1 = None
        return self


class EndpointMetric(BaseModel):
    value: float | None = None
    n: int | None = None
    total_n: int | None = None
    ci_95_low: float | None = None
    ci_95_high: float | None = None
    source_quote: str | None = None


class HazardRatioMetric(BaseModel):
    """Comparative time-to-event treatment effect (HR vs control/comparator arm)."""

    hr: float | None = None
    ci_95_low: float | None = None
    ci_95_high: float | None = None
    p_value: float | None = None
    comparator_arm: str | None = None
    source_quote: str | None = None


class EfficacyEndpoints(BaseModel):
    median_followup_months: float | None = None
    orr_pct: EndpointMetric | None = None
    cr_pct: EndpointMetric | None = None
    median_pfs_months: EndpointMetric | None = None
    pfs_hr: HazardRatioMetric | None = None
    median_os_months: EndpointMetric | None = None
    os_hr: HazardRatioMetric | None = None
    median_dor_months: EndpointMetric | None = None
    median_dfs_or_efs_months: EndpointMetric | None = None
    dfs_or_efs_hr: HazardRatioMetric | None = None


class AdverseEventRecord(BaseModel):
    term: str
    n_any_grade: int | None = None
    pct_any_grade: float | None = None
    pct_grade_1_2: float | None = None
    pct_grade_3_4: float | None = None
    source_quote: str | None = None


class SafetySummary(BaseModel):
    n_safety_evaluable: int | None = None
    pct_any_grade_ae: float | None = None
    pct_grade_3_4_ae: float | None = None
    pct_sae: float | None = None
    pct_ae_leading_to_discontinuation: float | None = None
    n_treatment_related_grade_5: int | None = None
    events: list[AdverseEventRecord] = Field(default_factory=list)


class CohortRecord(BaseModel):
    arm_name: str
    population: str = Field(default="overall / ITT")
    assessment_type: AssessmentType = Field(default="Unspecified")
    is_subgroup: bool = False
    covariates: BaselineCovariates = Field(default_factory=BaselineCovariates)
    endpoints: EfficacyEndpoints = Field(default_factory=EfficacyEndpoints)
    regimen: DosingRegimen | None = None
    safety: SafetySummary | None = None
    custom_covariates: dict[str, CustomFieldValue] = Field(default_factory=dict)
    custom_endpoints: dict[str, CustomFieldValue] = Field(default_factory=dict)


class EndpointCohortExtraction(BaseModel):
    """Focused per-cohort schema for Call 2 (efficacy endpoints only)."""

    arm_name: str
    population: str = Field(default="overall / ITT")
    n_patients: int | None = Field(
        default=None,
        description="Sample size N for this treatment arm or subgroup (e.g., 918 for 'HR Positive (n=918)').",
    )
    assessment_type: AssessmentType = Field(default="Unspecified")
    is_subgroup: bool = False
    endpoints: EfficacyEndpoints = Field(default_factory=EfficacyEndpoints)


class BaselineArmExtraction(BaseModel):
    """Baseline covariates for a single treatment arm or study cohort."""

    arm_name: str = Field(default="Primary Arm")
    population: str = Field(default="overall / ITT")
    covariates: BaselineCovariates = Field(default_factory=BaselineCovariates)


class StudyBaselineExtraction(BaseModel):
    """Internal schema for Call 1 (study header + baseline table across all arms/cohorts)."""

    drug_name: str | None = None
    indication: str | None = None
    phase: str | None = None
    arms: list[BaselineArmExtraction] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_single_arm(cls, data: Any) -> Any:
        """Accept legacy single-arm payloads ({arm_name, covariates}) and wrap them into `arms`."""
        if isinstance(data, dict) and "arms" not in data and (
            "covariates" in data or "arm_name" in data or "custom_covariates" in data
        ):
            arm: dict[str, Any] = {
                "arm_name": data.get("arm_name") or "Primary Arm",
                "population": data.get("population") or "overall / ITT",
                "covariates": data.get("covariates") or {},
            }
            if "custom_covariates" in data:
                arm["custom_covariates"] = data["custom_covariates"]
            return {
                "drug_name": data.get("drug_name"),
                "indication": data.get("indication"),
                "phase": data.get("phase"),
                "arms": [arm],
            }
        return data


class StudyEndpointsExtraction(BaseModel):
    """Internal schema for Call 2 (efficacy cohorts/arms)."""

    cohorts: list[EndpointCohortExtraction] = Field(default_factory=list)


class AEArmExtraction(BaseModel):
    """Safety summary and AE list for a single treatment arm or safety cohort."""

    arm_name: str = Field(default="Primary Arm")
    population: str = Field(default="safety population")
    safety: SafetySummary = Field(default_factory=SafetySummary)


class StudyAEExtraction(BaseModel):
    """Internal schema for Call 3 (safety summary + AE table across all arms)."""

    arms: list[AEArmExtraction] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_single_arm(cls, data: Any) -> Any:
        """Accept legacy single-arm payloads ({arm_name, safety}) and wrap them into `arms`."""
        if isinstance(data, dict) and "arms" not in data and ("safety" in data or "arm_name" in data):
            return {
                "arms": [
                    {
                        "arm_name": data.get("arm_name") or "Primary Arm",
                        "population": data.get("population") or "safety population",
                        "safety": data.get("safety") or {},
                    }
                ]
            }
        return data


class HarmonizedStudy(BaseModel):
    drug_name: str | None = None
    indication: str | None = None
    phase: str | None = None
    metadata: StudyMetadata = Field(default_factory=StudyMetadata)
    cohorts: list[CohortRecord] = Field(default_factory=list)
    triage: PaperTriage | None = None
    plan: ExtractionPlan | None = None


class StudyExtractResponse(BaseModel):
    request_id: str
    source_id: str
    model_name: str
    latency_ms: int
    study: HarmonizedStudy


class ReviewRequest(BaseModel):
    approved: bool
    feedback: str | None = Field(
        default=None,
        description="Targeted correction instructions if approved=False.",
    )
    retry_targets: list[BranchName] = Field(
        default_factory=lambda: ["metadata", "baseline", "endpoints"],
        description="Branches to re-run when approved=False.",
    )
    export_format: ExportFormat = Field(
        default="json",
        description="Output format returned when approved=True ('json', 'csv', or 'xlsx').",
    )


class WorkflowResponse(BaseModel):
    thread_id: str
    source_id: str
    status: Literal["needs_review", "approved"]
    warnings: list[str] = Field(default_factory=list)
    gap_fill_notes: list[str] = Field(default_factory=list)
    study: HarmonizedStudy