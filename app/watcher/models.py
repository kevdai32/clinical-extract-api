from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas import ExtractionPlan, HarmonizedStudy, ReadoutType

WatchSource = Literal["pubmed", "europe_pmc", "clinicaltrials", "local_folder"]
ReadoutPolicy = Literal["all", "latest_only", "primary_only"]
ScreeningConsensus = Literal["majority", "unanimous", "any"]
JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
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

_NCT_RE = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)
_PLACEHOLDER_STRINGS = frozenset({"unknown", "none", "n/a", "na", "null", "unspecified", "(none)", "(not provided)"})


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


class GeneratedWatchQuery(BaseModel):
    literature_query: str
    ctgov_condition: str
    ctgov_intervention: str | None = None
    extraction_question: str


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


class WatchJobRecord(BaseModel):
    """Persistent SQLite record for an async watch discovery/screening/extraction job."""

    id: str
    watch_id: str
    operation: str
    status: JobStatus = "queued"
    phase: str = ""
    current_step: int = 0
    total_steps: int = 0
    current_item: str | None = None
    logs: list[str] = Field(default_factory=list)
    result: WatchRunResult | None = None
    error_message: str | None = None
    cancel_requested: bool = False
    started_at: str
    updated_at: str
    finished_at: str | None = None


class WatchJobAccepted(BaseModel):
    """Immediate HTTP 202 response returned when a watch job is enqueued in the background."""

    job_id: str
    watch_id: str
    operation: str
    status: JobStatus = "queued"
    poll_url: str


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

