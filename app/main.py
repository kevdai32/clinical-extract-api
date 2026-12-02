import json
import logging
import time
import uuid
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, HTTPException

from app.config import Settings, get_settings
from app.extractor import extract_chunk
from app.schemas import ExtractRequest, ExtractResponse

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
        extractions = await extract_chunk(
            text=payload.text,
            chunk_type=payload.chunk_type,
            settings=settings,
        )
    except Exception as exc:
        logger.error(json.dumps({"request_id": request_id, "status": "error", "error": str(exc)}))
        raise HTTPException(status_code=502, detail=f"Extraction failed: {exc}") from exc

    latency_ms = int((time.perf_counter() - start) * 1000)
    logger.info(
        json.dumps(
            {
                "request_id": request_id,
                "source_id": payload.source_id,
                "chunk_type": payload.chunk_type,
                "model_name": settings.model_name,
                "extractions_count": len(extractions),
                "latency_ms": latency_ms,
                "status": "ok",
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