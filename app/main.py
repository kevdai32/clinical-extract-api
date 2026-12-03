import json
import logging
import time
import uuid
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile

from app.config import Settings, get_settings
from app.extractor import extract_chunk
from app.ocr import chunk_markdown, parse_pdf_to_markdown, select_chunks
from app.schemas import (
    ChunkType,
    ExtractRequest,
    ExtractResponse,
    GroundedExtraction,
    StudyExtractResponse,
)
from app.harmonizer import harmonize_study
from fastapi.responses import Response
from langgraph.types import Command

from app.exporter import flatten_study, to_csv_bytes, to_xlsx_bytes
from app.graph import extraction_graph
from app.ocr import parse_pdf_cached
from app.schemas import HarmonizedStudy, ReviewRequest, WorkflowResponse

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("clinical_extract_api")

app = FastAPI(title="Clinical Extraction API", version="0.1.0")


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz")
async def readyz(settings: Annotated[Settings, Depends(get_settings)]) -> dict[str, str]:
    ollama_url = settings.llm_base_url.removesuffix("/v1").rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{ollama_url}/api/tags")
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=f"Ollama backend unreachable: {exc}") from exc
    return {"status": "ready", "model": settings.model_name}


@app.post("/v1/extract", response_model=ExtractResponse)
async def extract_endpoint(
    payload: ExtractRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> ExtractResponse:
    request_id = str(uuid.uuid4())
    start = time.perf_counter()

    try:
        extractions = await extract_chunk(payload.text, payload.chunk_type, settings)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Extraction failed: {exc}") from exc

    latency_ms = int((time.perf_counter() - start) * 1000)
    logger.info(
        json.dumps(
            {
                "event": "extract_success",
                "request_id": request_id,
                "source_id": payload.source_id,
                "chunk_type": payload.chunk_type,
                "extractions_count": len(extractions),
                "latency_ms": latency_ms,
            }
        )
    )
    return ExtractResponse(
        request_id=request_id,
        source_id=payload.source_id,
        page_number=payload.page_number,
        chunk_type=payload.chunk_type,
        model_name=settings.model_name,
        latency_ms=latency_ms,
        extractions=extractions,
    )


@app.post("/v1/extract/study/start", response_model=WorkflowResponse)
async def start_study_extraction(
    settings: Annotated[Settings, Depends(get_settings)],
    file: Annotated[UploadFile, File(...)],
    query: Annotated[str | None, Form()] = None,
    include_ae: Annotated[bool, Form()] = False,
    max_chunks: Annotated[int, Form(ge=1, le=20)] = 5,
) -> WorkflowResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported")

    thread_id = str(uuid.uuid4())
    try:
        pdf_bytes = await file.read()
        markdown = await parse_pdf_cached(pdf_bytes, file.filename, settings)
        result = await extraction_graph.ainvoke(
            {
                "source_id": file.filename,
                "markdown": markdown,
                "query": query,
                "include_ae": include_ae,
                "max_chunks": max_chunks,
                "retry_targets": ["baseline", "endpoints", "ae"] if include_ae else ["baseline", "endpoints"],
            },
            config={"configurable": {"thread_id": thread_id, "settings": settings}},
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Workflow start failed: {exc}") from exc

    return WorkflowResponse(
        thread_id=thread_id,
        source_id=file.filename,
        status="needs_review",
        warnings=result.get("warnings", []),
        study=HarmonizedStudy.model_validate(result["study"]),
    )


@app.post("/v1/extract/study/{thread_id}/review")
async def review_study_extraction(
    thread_id: str,
    body: ReviewRequest,
    settings: Annotated[Settings, Depends(get_settings)],
):
    try:
        result = await extraction_graph.ainvoke(
            Command(resume=body.model_dump()),
            config={"configurable": {"thread_id": thread_id, "settings": settings}},
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Workflow review failed: {exc}") from exc

    study = HarmonizedStudy.model_validate(result["study"])
    source_id = result["source_id"]

    # Still paused after a retry -> return updated draft for review
    if "__interrupt__" in result:
        return WorkflowResponse(
            thread_id=thread_id,
            source_id=source_id,
            status="needs_review",
            warnings=result.get("warnings", []),
            study=study,
        )

    # Approved -> export in requested format
    if body.export_format == "csv":
        cohort_rows, _ = flatten_study(source_id, study)
        return Response(
            content=to_csv_bytes(cohort_rows),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{thread_id}_cohorts.csv"'},
        )

    if body.export_format == "xlsx":
        cohort_rows, ae_rows = flatten_study(source_id, study)
        return Response(
            content=to_xlsx_bytes(cohort_rows, ae_rows),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{thread_id}_study.xlsx"'},
        )

    return WorkflowResponse(
        thread_id=thread_id,
        source_id=source_id,
        status="approved",
        warnings=result.get("warnings", []),
        study=study,
    )