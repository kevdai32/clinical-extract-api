from typing import Any, Literal

from pydantic import BaseModel, Field

ChunkType = Literal["table", "covariates", "endpoints", "general"]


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