from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

AssessmentType = Literal["IRC", "Investigator", "Unspecified"]
ChunkType = Literal["table", "covariates", "endpoints", "general"]
ExportFormat = Literal["json", "csv", "xlsx"]
BranchName = Literal["baseline", "endpoints", "ae"]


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


class BaselineCovariates(BaseModel):
    """Flat, analysis-ready baseline features (percentages as 0-100 floats)."""

    n_enrolled: int | None = None
    median_age_years: float | None = None
    age_iqr_low: float | None = None
    age_iqr_high: float | None = None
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


class EfficacyEndpoints(BaseModel):
    median_followup_months: float | None = None
    orr_pct: EndpointMetric | None = None
    cr_pct: EndpointMetric | None = None
    median_pfs_months: EndpointMetric | None = None
    median_os_months: EndpointMetric | None = None
    median_dor_months: EndpointMetric | None = None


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
    safety: SafetySummary | None = None


class StudyBaselineExtraction(BaseModel):
    """Internal schema for Call 1 (metadata + baseline table)."""

    drug_name: str | None = None
    indication: str | None = None
    phase: str | None = None
    arm_name: str = Field(default="Primary Arm")
    population: str = Field(default="overall / ITT")
    covariates: BaselineCovariates = Field(default_factory=BaselineCovariates)


class StudyEndpointsExtraction(BaseModel):
    """Internal schema for Call 2 (efficacy cohorts/arms)."""

    cohorts: list[CohortRecord] = Field(default_factory=list)


class StudyAEExtraction(BaseModel):
    """Internal schema for Call 3 (safety summary + AE table)."""

    arm_name: str = Field(default="Primary Arm")
    safety: SafetySummary = Field(default_factory=SafetySummary)


class HarmonizedStudy(BaseModel):
    drug_name: str | None = None
    indication: str | None = None
    phase: str | None = None
    cohorts: list[CohortRecord] = Field(default_factory=list)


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
        default_factory=lambda: ["baseline", "endpoints"],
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
    study: HarmonizedStudy