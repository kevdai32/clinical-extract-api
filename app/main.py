import asyncio
import json
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.config import (
    LLMConfigUpdateRequest,
    RuntimeLLMConfig,
    Settings,
    canonicalize_model_spec,
    get_settings,
    load_runtime_llm_config,
    mask_api_key,
    parse_model_spec,
    save_runtime_llm_config,
)
from app.exporter import flatten_study, to_csv_bytes, to_xlsx_bytes
from app.extractor import extract_chunk
from app.graph import extraction_graph, resume_or_replay_review, save_workflow_snapshot
from app.harmonizer import clear_model_discovery_cache, discover_provider_models
from app.mcp_server import handle_mcp_message
from app.ocr import parse_pdf_cached
from app.planner import IndicationPlanCache, generate_extraction_plan, sanitize_plan
from app.schemas import (
    ExtractionPlan,
    ExtractRequest,
    ExtractResponse,
    HarmonizedStudy,
    PlanRequest,
    PlanResponse,
    ReviewRequest,
    WorkflowResponse,
)
from app.watcher import (
    DiscoveredStatus,
    DiscoveredStudyRecord,
    StudyWatchStore,
    WatchCreateRequest,
    WatchJobAccepted,
    WatchJobRecord,
    WatchProgressState,
    WatchRunResult,
    WatchSubscription,
    WatchUpdateRequest,
    build_watch_export_rows,
    extract_queued_watch_studies,
    extract_uploaded_pdf_for_watch,
    generate_watch_query_from_indication,
    get_watch_progress,
    request_watch_cancel,
    review_watch_study_with_feedback,
    run_watch_cycle,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("clinical_extract_api")

_BACKGROUND_JOB_TASKS: set[asyncio.Task] = set()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    try:
        recovered = StudyWatchStore(get_settings().watcher_db_path).recover_interrupted_jobs()
        if recovered:
            logger.info("Recovered %d interrupted watch job(s) from prior run.", recovered)
    except Exception:
        logger.debug("Skipping startup job recovery check.", exc_info=True)
    yield


app = FastAPI(title="Clinical Extraction API", version="0.2.0", lifespan=_lifespan)

_STATIC_DIR = Path(__file__).parent / "static"
if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@app.middleware("http")
async def _enforce_optional_api_auth(request, call_next):
    """Enforce Bearer / X-API-Key auth on /v1/* and /mcp when API_AUTH_TOKEN is configured."""
    path = request.url.path
    if path.startswith("/v1/") or path == "/mcp":
        settings_provider = app.dependency_overrides.get(get_settings, get_settings)
        expected = (settings_provider().api_auth_token or "").strip()
        if expected:
            auth_header = (request.headers.get("authorization") or "").strip()
            api_key_header = (request.headers.get("x-api-key") or "").strip()
            supplied = ""
            if auth_header.lower().startswith("bearer "):
                supplied = auth_header[7:].strip()
            elif api_key_header:
                supplied = api_key_header
            if not supplied or not secrets.compare_digest(supplied, expected):
                return Response(
                    content=json.dumps({"detail": "Unauthorized: missing or invalid API bearer token"}),
                    status_code=401,
                    media_type="application/json",
                    headers={"WWW-Authenticate": "Bearer"},
                )
    return await call_next(request)


@app.middleware("http")
async def _no_cache_static_assets(request, call_next):
    resp = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return resp


@app.get("/", include_in_schema=False)
async def serve_web_ui():
    index_file = _STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Web UI assets not found")
    html = index_file.read_text(encoding="utf-8")
    js_ver = int((_STATIC_DIR / "app.js").stat().st_mtime) if (_STATIC_DIR / "app.js").exists() else 1
    css_ver = int((_STATIC_DIR / "styles.css").stat().st_mtime) if (_STATIC_DIR / "styles.css").exists() else 1
    html = html.replace('href="/static/styles.css"', f'href="/static/styles.css?v={css_ver}"')
    html = html.replace('src="/static/app.js"', f'src="/static/app.js?v={js_ver}"')
    return Response(content=html, media_type="text/html", headers={"Cache-Control": "no-store"})


@app.post("/mcp")
async def mcp_http_endpoint(
    payload: Annotated[dict, Body(...)],
    settings: Annotated[Settings, Depends(get_settings)],
):
    """Streamable HTTP JSON-RPC 2.0 MCP endpoint for Claude Desktop, Cursor, Antigravity, etc."""
    reply = await handle_mcp_message(payload, settings=settings)
    if reply is None:
        return Response(status_code=204)
    return reply


def _llm_config_summary(settings: Settings) -> dict:
    rt = load_runtime_llm_config(settings.llm_config_path)
    prov, raw_model = parse_model_spec(settings.model_name, settings)
    prefix = "custom" if prov == "openai_compatible" else prov
    active_spec = raw_model if prov == "ollama" else f"{prefix}/{raw_model}"
    return {
        "provider": prov,
        "model_name": raw_model,
        "active_model_spec": active_spec,
        "saved_models": list(rt.saved_models) if rt else [],
        "providers": {
            "ollama": {"configured": True, "base_url": settings.llm_base_url},
            "gemini": {"configured": bool(settings.gemini_api_key), "masked_key": mask_api_key(settings.gemini_api_key)},
            "openai": {"configured": bool(settings.openai_api_key), "masked_key": mask_api_key(settings.openai_api_key)},
            "anthropic": {
                "configured": bool(settings.anthropic_api_key),
                "masked_key": mask_api_key(settings.anthropic_api_key),
            },
            "openai_compatible": {
                "configured": bool(settings.custom_openai_base_url),
                "base_url": settings.custom_openai_base_url,
                "masked_key": mask_api_key(settings.custom_openai_api_key),
                "custom_model_name": rt.custom_model_name if rt else None,
            },
        },
    }


@app.get("/v1/llm-config")
async def get_llm_config(
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict:
    """Return active provider/model and masked API key status (never returns plaintext keys)."""
    return _llm_config_summary(settings)


@app.post("/v1/llm-config")
async def update_llm_config(
    payload: LLMConfigUpdateRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict:
    """Persist runtime LLM provider, active model, and optional cloud API keys from the Web UI."""
    existing = load_runtime_llm_config(settings.llm_config_path) or RuntimeLLMConfig(
        provider=settings.llm_provider,
        model_name=settings.model_name,
        gemini_api_key=settings.gemini_api_key,
        openai_api_key=settings.openai_api_key,
        anthropic_api_key=settings.anthropic_api_key,
        custom_openai_base_url=settings.custom_openai_base_url,
        custom_openai_api_key=settings.custom_openai_api_key,
    )
    patch = payload.model_dump(exclude_unset=True)

    # If model_name carries a provider prefix like 'gemini/gemini-2.5-flash', auto-sync provider
    if patch.get("model_name"):
        parsed_prov, parsed_model = parse_model_spec(patch["model_name"], settings)
        if any(
            patch["model_name"].lower().startswith(p)
            for p in ("gemini/", "openai/", "anthropic/", "custom/", "openai_compatible/", "ollama/")
        ):
            patch["provider"] = parsed_prov
            patch["model_name"] = parsed_model

    # Empty string clears an API key/URL; None (omitted) preserves existing value
    for key_field in (
        "gemini_api_key",
        "openai_api_key",
        "anthropic_api_key",
        "custom_openai_base_url",
        "custom_openai_api_key",
        "custom_model_name",
    ):
        if key_field in patch and patch[key_field] is not None:
            patch[key_field] = patch[key_field].strip() or None

    # Normalize & deduplicate user-specified saved_models
    explicit_saved = "saved_models" in patch and patch["saved_models"] is not None
    raw_saved = list(patch["saved_models"]) if explicit_saved else list(existing.saved_models or [])
    normalized_saved: list[str] = []
    seen_saved: set[str] = set()
    for item in raw_saved:
        spec = canonicalize_model_spec(item, default_provider=patch.get("provider") or existing.provider)
        if spec and spec.lower() not in seen_saved:
            seen_saved.add(spec.lower())
            normalized_saved.append(spec)

    # Auto-remember a user-specified non-Ollama active model unless caller explicitly pruned saved_models
    next_provider = patch.get("provider") or existing.provider
    next_model = patch.get("model_name") or existing.model_name
    if not explicit_saved and next_provider != "ollama" and next_model:
        active_spec = canonicalize_model_spec(next_model, default_provider=next_provider)
        if active_spec and active_spec.lower() not in seen_saved:
            normalized_saved.append(active_spec)
    patch["saved_models"] = normalized_saved

    updated_rt = existing.model_copy(update=patch)
    save_runtime_llm_config(settings.llm_config_path, updated_rt)
    clear_model_discovery_cache()
    refreshed = settings.model_copy(
        update={
            "llm_provider": updated_rt.provider,
            "model_name": updated_rt.model_name or settings.model_name,
            "gemini_api_key": updated_rt.gemini_api_key,
            "openai_api_key": updated_rt.openai_api_key,
            "anthropic_api_key": updated_rt.anthropic_api_key,
            "custom_openai_base_url": updated_rt.custom_openai_base_url,
            "custom_openai_api_key": updated_rt.custom_openai_api_key,
        }
    )
    return _llm_config_summary(refreshed)


@app.get("/v1/models")
async def list_ollama_models(
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict:
    """List local Ollama models + dynamically discovered cloud API & user-specified models."""
    ollama_url = settings.llm_base_url.removesuffix("/v1").rstrip("/")
    models: list[dict] = []
    error: str | None = None
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{ollama_url}/api/tags")
            resp.raise_for_status()
            for item in resp.json().get("models") or []:
                name = item.get("name")
                if name:
                    size_bytes = item.get("size") or 0
                    models.append(
                        {
                            "name": name,
                            "id": f"ollama/{name}",
                            "provider": "ollama",
                            "size_gb": round(float(size_bytes) / (1024**3), 1) if size_bytes else None,
                        }
                    )
    except Exception as exc:  # noqa: BLE001
        error = str(exc)

    provider_models, provider_errors = await discover_provider_models(settings)
    cfg_summary = _llm_config_summary(settings)
    return {
        "default_model": settings.model_name,
        "active_provider": cfg_summary["provider"],
        "active_model": cfg_summary["model_name"],
        "active_model_spec": cfg_summary["active_model_spec"],
        "models": models,
        "provider_models": provider_models,
        "saved_models": cfg_summary["saved_models"],
        "providers": cfg_summary["providers"],
        "provider_errors": provider_errors,
        "error": error,
    }


def _get_watch_store(settings: Settings) -> StudyWatchStore:
    return StudyWatchStore(settings.watcher_db_path)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz")
async def readyz(settings: Annotated[Settings, Depends(get_settings)]) -> dict[str, str]:
    prov, raw_model = parse_model_spec(settings.model_name, settings)
    if prov != "ollama":
        return {"status": "ready", "provider": prov, "model": f"{prov}/{raw_model}"}
    ollama_url = settings.llm_base_url.removesuffix("/v1").rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{ollama_url}/api/tags")
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=f"Ollama backend unreachable: {exc}") from exc
    return {"status": "ready", "provider": "ollama", "model": raw_model}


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


@app.post("/v1/extract/plan", response_model=PlanResponse)
async def create_extraction_plan(
    payload: PlanRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> PlanResponse:
    start = time.perf_counter()
    try:
        plan = await generate_extraction_plan(
            question=payload.question,
            settings=settings,
            sample_text=payload.sample_text,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Plan generation failed: {exc}") from exc

    latency_ms = int((time.perf_counter() - start) * 1000)
    return PlanResponse(
        model_name=settings.model_name,
        latency_ms=latency_ms,
        plan=plan,
    )


@app.get("/v1/plans", response_model=dict[str, ExtractionPlan])
async def list_cached_plans(
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, ExtractionPlan]:
    return IndicationPlanCache(settings.plan_cache_dir).list_plans()


@app.delete("/v1/plans/{indication_key}")
async def delete_cached_plan(
    indication_key: str,
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, str]:
    deleted = IndicationPlanCache(settings.plan_cache_dir).delete(indication_key)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"No cached plan for '{indication_key}'")
    return {"status": "deleted", "indication_key": indication_key}


@app.post("/v1/extract/study/start", response_model=WorkflowResponse)
async def start_study_extraction(
    settings: Annotated[Settings, Depends(get_settings)],
    file: Annotated[UploadFile, File(...)],
    query: Annotated[str | None, Form()] = None,
    question: Annotated[str | None, Form()] = None,
    extraction_plan: Annotated[str | None, Form()] = None,
    auto_plan: Annotated[bool, Form()] = False,
    include_ae: Annotated[bool, Form()] = False,
    max_chunks: Annotated[int, Form(ge=1, le=20)] = 5,
    enable_gap_fill: Annotated[bool, Form()] = True,
) -> WorkflowResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported")

    parsed_plan: dict | None = None
    if extraction_plan:
        try:
            plan_obj = sanitize_plan(ExtractionPlan.model_validate_json(extraction_plan))
            parsed_plan = plan_obj.model_dump()
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid extraction_plan JSON: {exc}") from exc

    thread_id = str(uuid.uuid4())
    try:
        pdf_bytes = await file.read()
        markdown = await parse_pdf_cached(pdf_bytes, file.filename, settings)
        initial_state = {
            "source_id": file.filename,
            "markdown": markdown,
            "query": query,
            "question": question,
            "extraction_plan": parsed_plan,
            "auto_plan": auto_plan,
            "include_ae": include_ae,
            "max_chunks": max_chunks,
            "enable_gap_fill": enable_gap_fill,
            "gap_fill_attempts": 0,
            "max_gap_fill_attempts": 1,
            "retry_targets": ["metadata", "baseline", "endpoints", "ae"]
            if include_ae
            else ["metadata", "baseline", "endpoints"],
        }
        result = await extraction_graph.ainvoke(
            initial_state,
            config={"configurable": {"thread_id": thread_id, "settings": settings}},
        )
        save_workflow_snapshot(thread_id, {**initial_state, **result}, settings)
    except Exception as exc:
        logger.exception("Workflow start failed for %s", file.filename)
        raise HTTPException(
            status_code=502,
            detail=f"Workflow start failed ({type(exc).__name__}): {exc}",
        ) from exc

    return WorkflowResponse(
        thread_id=thread_id,
        source_id=file.filename,
        status="needs_review",
        warnings=result.get("warnings", []),
        gap_fill_notes=result.get("gap_fill_notes", []),
        study=HarmonizedStudy.model_validate(result["study"]),
    )


@app.post("/v1/extract/study/{thread_id}/review")
async def review_study_extraction(
    thread_id: str,
    body: ReviewRequest,
    settings: Annotated[Settings, Depends(get_settings)],
):
    try:
        result, is_paused = await resume_or_replay_review(thread_id, body.model_dump(), settings)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Extraction session '{thread_id}' not found (re-upload the PDF to start a new review session).",
        ) from exc
    except Exception as exc:
        logger.exception("Workflow review failed for thread %s", thread_id)
        raise HTTPException(status_code=502, detail=f"Workflow review failed: {exc}") from exc

    study = HarmonizedStudy.model_validate(result["study"])
    source_id = result["source_id"]

    # Still paused after a retry -> return updated draft for review
    if is_paused:
        return WorkflowResponse(
            thread_id=thread_id,
            source_id=source_id,
            status="needs_review",
            warnings=result.get("warnings", []),
            gap_fill_notes=result.get("gap_fill_notes", []),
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
        gap_fill_notes=result.get("gap_fill_notes", []),
        study=study,
    )


# ---------------------------------------------------------------------------
# Opt-in Study Watcher API (PubMed, Europe PMC, ClinicalTrials.gov, local inbox)
# ---------------------------------------------------------------------------


@app.post("/v1/watches", response_model=WatchSubscription, status_code=201)
async def create_watch(
    payload: WatchCreateRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> WatchSubscription:
    resolved = payload
    # If the user gave a plain-English indication (e.g., "first-line HER2+ breast cancer")
    # without manual query/condition, auto-synthesize search queries + extraction question via LLM.
    if payload.indication and not payload.query:
        try:
            gen = (
                await generate_watch_query_from_indication(
                    payload.indication,
                    settings,
                    search_instructions=payload.search_instructions,
                )
                if payload.search_instructions
                else await generate_watch_query_from_indication(payload.indication, settings)
            )
            resolved = payload.model_copy(
                update={
                    "query": gen.literature_query,
                    "condition": payload.condition or gen.ctgov_condition,
                    "intervention": payload.intervention or gen.ctgov_intervention,
                    "extraction_question": payload.extraction_question or gen.extraction_question,
                }
            )
        except Exception as exc:
            logger.exception("Watch indication query synthesis failed for %s", payload.indication)
            raise HTTPException(
                status_code=502,
                detail=f"Failed to build watch queries from indication ({type(exc).__name__}): {exc}",
            ) from exc

    store = _get_watch_store(settings)
    return store.create_watch(resolved)


@app.get("/v1/watches", response_model=list[WatchSubscription])
async def list_watches(
    settings: Annotated[Settings, Depends(get_settings)],
) -> list[WatchSubscription]:
    return _get_watch_store(settings).list_watches()


@app.get("/v1/watches/{watch_id}", response_model=WatchSubscription)
async def get_watch(
    watch_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
) -> WatchSubscription:
    watch = _get_watch_store(settings).get_watch(watch_id)
    if not watch:
        raise HTTPException(status_code=404, detail=f"Watch '{watch_id}' not found")
    return watch


@app.patch("/v1/watches/{watch_id}", response_model=WatchSubscription)
async def update_watch(
    watch_id: str,
    payload: WatchUpdateRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> WatchSubscription:
    updated = _get_watch_store(settings).update_watch(watch_id, payload)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Watch '{watch_id}' not found")
    return updated


@app.delete("/v1/watches/{watch_id}")
async def delete_watch(
    watch_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, str]:
    deleted = _get_watch_store(settings).delete_watch(watch_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Watch '{watch_id}' not found")
    return {"status": "deleted", "watch_id": watch_id}


def _spawn_background_job(coro, store: StudyWatchStore, job_id: str) -> None:
    """Schedule a background watch job coroutine and guarantee exceptions are persisted to SQLite."""

    async def _runner() -> None:
        try:
            await coro
        except Exception as exc:
            logger.exception("Background watch job %s failed", job_id)
            now = store.get_job(job_id)
            logs = list(now.logs) if now else []
            logs.append(f"Failed ({type(exc).__name__}): {exc}")
            store.update_job(
                job_id,
                status="failed",
                phase="Failed",
                current_item=None,
                logs=logs,
                error_message=f"{type(exc).__name__}: {exc}",
                finished_at=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
            )

    task = asyncio.create_task(_runner())
    _BACKGROUND_JOB_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_JOB_TASKS.discard)


@app.get("/v1/jobs", response_model=list[WatchJobRecord])
async def list_jobs(
    settings: Annotated[Settings, Depends(get_settings)],
    watch_id: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> list[WatchJobRecord]:
    """List persistent background watch jobs from SQLite."""
    return _get_watch_store(settings).list_jobs(watch_id=watch_id, limit=limit)


@app.get("/v1/jobs/{job_id}", response_model=WatchJobRecord)
async def get_job_status(
    job_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
) -> WatchJobRecord:
    """Poll status, progress logs, and final result of an async background job."""
    job = _get_watch_store(settings).get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job


@app.get("/v1/watches/{watch_id}/progress", response_model=WatchProgressState)
async def watch_progress(
    watch_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
) -> WatchProgressState:
    store = _get_watch_store(settings)
    if not store.get_watch(watch_id):
        raise HTTPException(status_code=404, detail=f"Watch '{watch_id}' not found")
    return get_watch_progress(watch_id, store=store)


@app.post("/v1/watches/{watch_id}/cancel", response_model=WatchProgressState)
async def cancel_watch_run(
    watch_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
) -> WatchProgressState:
    store = _get_watch_store(settings)
    if not store.get_watch(watch_id):
        raise HTTPException(status_code=404, detail=f"Watch '{watch_id}' not found")
    return request_watch_cancel(watch_id, store=store)


@app.post(
    "/v1/watches/{watch_id}/run",
    status_code=202,
    response_model=WatchJobAccepted | WatchRunResult,
)
async def trigger_watch_run(
    watch_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
    resume_only: Annotated[bool, Query()] = False,
    target_relevant_count: Annotated[int | None, Query(ge=1, le=200)] = None,
    wait: Annotated[bool, Query(description="Set true to wait synchronously and return WatchRunResult (200).")] = False,
):
    store = _get_watch_store(settings)
    watch = store.get_watch(watch_id)
    if not watch:
        raise HTTPException(status_code=404, detail=f"Watch '{watch_id}' not found")
    op_label = "Resume Screening" if resume_only else "Discover & Screen"
    job = store.create_job(watch_id, op_label)

    if not wait:
        _spawn_background_job(
            run_watch_cycle(
                watch_id,
                store,
                settings,
                resume_only=resume_only,
                target_relevant_count=target_relevant_count,
                job_id=job.id,
            ),
            store,
            job.id,
        )
        accepted = WatchJobAccepted(
            job_id=job.id,
            watch_id=watch_id,
            operation=op_label,
            status="queued",
            poll_url=f"/v1/jobs/{job.id}",
        )
        return JSONResponse(status_code=202, content=accepted.model_dump())

    try:
        res = await run_watch_cycle(
            watch_id,
            store,
            settings,
            resume_only=resume_only,
            target_relevant_count=target_relevant_count,
            job_id=job.id,
        )
        return JSONResponse(status_code=200, content=res.model_dump())
    except Exception as exc:
        store.update_job(
            job.id,
            status="failed",
            phase="Failed",
            error_message=f"{type(exc).__name__}: {exc}",
            finished_at=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        )
        logger.exception("Watch run failed for %s", watch_id)
        raise HTTPException(
            status_code=502,
            detail=f"Watch run failed ({type(exc).__name__}): {exc}",
        ) from exc


@app.post(
    "/v1/watches/{watch_id}/extract",
    status_code=202,
    response_model=WatchJobAccepted | WatchRunResult,
)
async def trigger_watch_extract(
    watch_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
    latest_only: Annotated[bool, Query()] = False,
    include_abstract_only: Annotated[bool, Query()] = False,
    fallback_to_ctgov: Annotated[bool, Query()] = True,
    wait: Annotated[bool, Query(description="Set true to wait synchronously and return WatchRunResult (200).")] = False,
):
    store = _get_watch_store(settings)
    if not store.get_watch(watch_id):
        raise HTTPException(status_code=404, detail=f"Watch '{watch_id}' not found")
    op_label = "Backfill Paywalled via CT.gov" if include_abstract_only else "Extract Queued Trials"
    job = store.create_job(watch_id, op_label)

    if not wait:
        _spawn_background_job(
            extract_queued_watch_studies(
                watch_id,
                store,
                settings,
                latest_only=latest_only,
                include_abstract_only=include_abstract_only,
                fallback_to_ctgov=fallback_to_ctgov,
                job_id=job.id,
            ),
            store,
            job.id,
        )
        accepted = WatchJobAccepted(
            job_id=job.id,
            watch_id=watch_id,
            operation=op_label,
            status="queued",
            poll_url=f"/v1/jobs/{job.id}",
        )
        return JSONResponse(status_code=202, content=accepted.model_dump())

    try:
        res = await extract_queued_watch_studies(
            watch_id,
            store,
            settings,
            latest_only=latest_only,
            include_abstract_only=include_abstract_only,
            fallback_to_ctgov=fallback_to_ctgov,
            job_id=job.id,
        )
        return JSONResponse(status_code=200, content=res.model_dump())
    except Exception as exc:
        store.update_job(
            job.id,
            status="failed",
            phase="Failed",
            error_message=f"{type(exc).__name__}: {exc}",
            finished_at=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        )
        logger.exception("Watch queued extraction failed for %s", watch_id)
        raise HTTPException(
            status_code=502,
            detail=f"Watch extraction failed ({type(exc).__name__}): {exc}",
        ) from exc


@app.post("/v1/watches/{watch_id}/upload-pdf", response_model=DiscoveredStudyRecord)
async def upload_watch_pdf(
    watch_id: str,
    file: Annotated[UploadFile, File(...)],
    settings: Annotated[Settings, Depends(get_settings)],
    target_study_id: Annotated[str | None, Form()] = None,
) -> DiscoveredStudyRecord:
    store = _get_watch_store(settings)
    if not store.get_watch(watch_id):
        raise HTTPException(status_code=404, detail=f"Watch '{watch_id}' not found")
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    pdf_bytes = await file.read()
    if len(pdf_bytes) < 100:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty or invalid")
    try:
        return await extract_uploaded_pdf_for_watch(
            watch_id=watch_id,
            pdf_bytes=pdf_bytes,
            filename=file.filename,
            store=store,
            settings=settings,
            target_study_id=target_study_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Uploaded PDF extraction failed for watch %s", watch_id)
        raise HTTPException(
            status_code=502,
            detail=f"PDF extraction failed ({type(exc).__name__}): {exc}",
        ) from exc


@app.get("/v1/watches/{watch_id}/studies", response_model=list[DiscoveredStudyRecord])
async def list_watch_studies(
    watch_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
    status: Annotated[DiscoveredStatus | None, Query()] = None,
    latest_only: Annotated[bool, Query()] = False,
) -> list[DiscoveredStudyRecord]:
    store = _get_watch_store(settings)
    if not store.get_watch(watch_id):
        raise HTTPException(status_code=404, detail=f"Watch '{watch_id}' not found")
    items = store.list_discovered(watch_id, status=status)
    if latest_only:
        items = [it for it in items if it.is_latest_readout is True]
    return items


@app.patch("/v1/watches/{watch_id}/studies/{study_id}", response_model=DiscoveredStudyRecord)
async def update_watch_study_status(
    watch_id: str,
    study_id: str,
    payload: Annotated[dict, Body(...)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> DiscoveredStudyRecord:
    """Manually dismiss a false positive (status='screened_out') or restore a screened-out study."""
    store = _get_watch_store(settings)
    if not store.get_watch(watch_id):
        raise HTTPException(status_code=404, detail=f"Watch '{watch_id}' not found")
    rec = store.get_discovered(watch_id, study_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Study '{study_id}' not found in watch '{watch_id}'")
    new_status = payload.get("status")
    if new_status not in {"screened_out", "queued_for_extraction"}:
        raise HTTPException(status_code=422, detail="status must be 'screened_out' or 'queued_for_extraction'")
    updates: dict = {"status": new_status}
    if new_status == "screened_out":
        updates["rejection_reason"] = (payload.get("rejection_reason") or "").strip() or "Manually dismissed by user"
        updates["is_latest_readout"] = None
    else:
        updates["rejection_reason"] = None
    updated = rec.model_copy(update=updates)
    store.save_discovered(updated)
    latest_flags = store.recompute_latest_readouts(watch_id)
    return updated.model_copy(update={"is_latest_readout": latest_flags.get(updated.id, updated.is_latest_readout)})


@app.post("/v1/watches/{watch_id}/studies/{study_id}/review", response_model=DiscoveredStudyRecord)
async def review_watch_study(
    watch_id: str,
    study_id: str,
    body: ReviewRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> DiscoveredStudyRecord:
    """Human-in-the-loop re-extraction with correction feedback for a watch study."""
    if not body.feedback or not body.feedback.strip():
        raise HTTPException(status_code=422, detail="feedback is required to re-run extraction")
    store = _get_watch_store(settings)
    try:
        return await review_watch_study_with_feedback(
            watch_id=watch_id,
            study_id=study_id,
            feedback=body.feedback,
            retry_targets=body.retry_targets,
            store=store,
            settings=settings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Watch study HITL review failed for %s/%s", watch_id, study_id)
        raise HTTPException(status_code=502, detail=f"Watch study review failed: {exc}") from exc


@app.delete("/v1/watches/{watch_id}/studies")
async def clear_watch_studies(
    watch_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, int | str]:
    store = _get_watch_store(settings)
    if not store.get_watch(watch_id):
        raise HTTPException(status_code=404, detail=f"Watch '{watch_id}' not found")
    cleared = store.clear_discovered(watch_id)
    return {"status": "cleared", "watch_id": watch_id, "cleared_count": cleared}


@app.get("/v1/watches/{watch_id}/studies/{study_id}/pdf")
async def download_watch_study_pdf(
    watch_id: str,
    study_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
):
    store = _get_watch_store(settings)
    rec = store.get_discovered(watch_id, study_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Study '{study_id}' not found in watch '{watch_id}'")
    if not rec.pdf_path:
        raise HTTPException(status_code=404, detail="No downloaded PDF available for this study")
    pdf_file = Path(rec.pdf_path)
    if not pdf_file.exists():
        raise HTTPException(status_code=404, detail="Downloaded PDF file no longer exists on disk")
    return FileResponse(
        path=pdf_file,
        media_type="application/pdf",
        filename=pdf_file.name,
    )


@app.get("/v1/watches/{watch_id}/export")
async def export_watch_studies(
    watch_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
    export_format: Annotated[str, Query(pattern="^(csv|xlsx)$")] = "xlsx",
    latest_only: Annotated[bool | None, Query()] = None,
):
    store = _get_watch_store(settings)
    watch = store.get_watch(watch_id)
    if not watch:
        raise HTTPException(status_code=404, detail=f"Watch '{watch_id}' not found")

    extracted = store.list_discovered(watch_id, status="extracted")
    use_latest = latest_only if latest_only is not None else (watch.readout_policy == "latest_only")
    cohort_rows, ae_rows = build_watch_export_rows(extracted, latest_only=use_latest)

    if export_format == "csv":
        return Response(
            content=to_csv_bytes(cohort_rows),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="watch_{watch_id}_cohorts.csv"'},
        )

    return Response(
        content=to_xlsx_bytes(cohort_rows, ae_rows, group_by_indication=True),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="watch_{watch_id}_studies.xlsx"'},
    )
