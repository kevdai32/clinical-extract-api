"""Model Context Protocol (MCP) server for Clinical Extract Studio.

Supports two transports with zero extra dependencies:
1. Streamable HTTP JSON-RPC endpoint mounted at `POST /mcp` on the FastAPI app.
2. Stdio JSON-RPC server via `uv run python -m app.mcp_server` (for Claude Desktop, Cursor, Antigravity).
   Set `CLINICAL_EXTRACT_API_URL=http://localhost:8000` to proxy stdio tool calls to a running Docker API.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import httpx

from app.config import Settings, get_settings, load_runtime_llm_config, parse_model_spec
from app.exporter import flatten_study
from app.graph import extraction_graph
from app.harmonizer import discover_provider_models
from app.ocr import parse_pdf_cached
from app.schemas import HarmonizedStudy
from app.watcher import (
    StudyWatchStore,
    WatchCreateRequest,
    build_watch_export_rows,
    extract_queued_watch_studies,
    generate_watch_query_from_indication,
    run_watch_cycle,
)

MCP_PROTOCOL_VERSION = "2024-11-05"
MCP_SERVER_INFO = {"name": "clinical-extract-studio", "version": "0.2.0"}

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_models",
        "description": "List available local Ollama models, configured cloud API providers (Gemini, OpenAI, Anthropic), and the active model.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_watches",
        "description": "List all saved clinical trial study watches (indication, date window, sources, judge models, last checked).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "create_watch",
        "description": (
            "Create a new clinical trial study watch from a plain-English indication. Automatically builds "
            "PubMed, Europe PMC, and ClinicalTrials.gov queries and an extraction schema."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Short human-readable watch name."},
                "indication": {
                    "type": "string",
                    "description": "Plain-English target indication (e.g., 'first-line HER2-positive metastatic breast cancer').",
                },
                "search_instructions": {
                    "type": "string",
                    "description": "Optional inclusion/exclusion prompt guiding search and LLM screening judges (e.g., 'Focus on Phase 3 RCTs; exclude biosimilars').",
                },
                "extraction_question": {
                    "type": "string",
                    "description": "Optional prompt specifying custom covariates, subgroups, endpoints, and AEs to extract.",
                },
                "sources": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["europe_pmc", "pubmed", "clinicaltrials"]},
                    "default": ["europe_pmc", "pubmed", "clinicaltrials"],
                },
                "start_date": {"type": "string", "description": "Optional start date YYYY-MM-DD."},
                "end_date": {"type": "string", "description": "Optional cutoff date YYYY-MM-DD."},
                "max_results_per_source": {"type": "integer", "default": 20},
                "readout_policy": {"type": "string", "enum": ["all", "latest_only", "primary_only"], "default": "all"},
                "screening_models": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of judge models (e.g., ['qwen3.6:35b-a3b', 'gemma4:31b'] or ['gemini/gemini-2.5-flash']).",
                },
                "auto_extract": {"type": "boolean", "default": False},
            },
            "required": ["name", "indication"],
        },
    },
    {
        "name": "run_watch",
        "description": "Run literature discovery, Stage-0 TF-IDF pre-filtering, and LLM judge screening for a study watch.",
        "inputSchema": {
            "type": "object",
            "properties": {"watch_id": {"type": "string", "description": "Watch UUID."}},
            "required": ["watch_id"],
        },
    },
    {
        "name": "list_watch_studies",
        "description": "List discovered, screened, paywalled, or extracted trials in a watch with readout tags (LATEST, primary/final OS) and judge vote tallies.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "watch_id": {"type": "string"},
                "status": {
                    "type": "string",
                    "enum": [
                        "extracted",
                        "queued_for_extraction",
                        "queued_abstract_only",
                        "screened_out",
                        "superseded_readout",
                        "failed",
                    ],
                },
                "latest_only": {"type": "boolean", "default": False},
                "include_screened_out": {"type": "boolean", "default": False},
            },
            "required": ["watch_id"],
        },
    },
    {
        "name": "extract_watch_studies",
        "description": (
            "Run full multi-arm clinical data extraction on queued studies in a watch (from Europe PMC JATS XML, "
            "open-access PDFs, or ClinicalTrials.gov resultsSection fallback for paywalled papers with NCT IDs)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "watch_id": {"type": "string"},
                "latest_only": {"type": "boolean", "default": False},
                "include_abstract_only": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, also retry paywalled papers via ClinicalTrials.gov resultsSection fallback.",
                },
                "fallback_to_ctgov": {"type": "boolean", "default": True},
            },
            "required": ["watch_id"],
        },
    },
    {
        "name": "get_extracted_trial_table",
        "description": (
            "Return the flattened, analysis-ready table of extracted clinical trials (multi-arm baseline covariates, "
            "ORR/PFS/OS + Hazard Ratios, readout type/label, is_latest_readout, and adverse event summaries) for a watch."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "watch_id": {"type": "string"},
                "latest_only": {"type": "boolean", "default": True},
                "include_adverse_events": {"type": "boolean", "default": False},
            },
            "required": ["watch_id"],
        },
    },
    {
        "name": "extract_pdf_file",
        "description": "Extract structured clinical trial data (metadata, readout, baseline covariates, efficacy + HRs, AEs) from a local PDF file path.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pdf_path": {"type": "string", "description": "Absolute path to a clinical trial PDF file."},
                "question": {
                    "type": "string",
                    "description": "Optional plain-English extraction prompt specifying custom fields to extract.",
                },
                "auto_plan": {"type": "boolean", "default": True},
                "include_ae": {"type": "boolean", "default": True},
            },
            "required": ["pdf_path"],
        },
    },
]


def resolve_safe_pdf_path(raw_path: str, settings: Settings) -> Path:
    """Resolve and confine an MCP `extract_pdf_file` path to allowed directories and `.pdf` files only."""
    if not raw_path or not str(raw_path).strip():
        raise ValueError("pdf_path is required")
    candidate = Path(raw_path).expanduser()
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"PDF file not found: {candidate}") from exc

    if not resolved.is_file():
        raise ValueError(f"PDF file not found: {candidate}")
    if resolved.suffix.lower() != ".pdf":
        raise PermissionError(f"Refused non-PDF file path: {resolved.name} (only .pdf files are allowed)")

    allowed_roots: list[Path] = []
    if settings.allowed_pdf_dirs and settings.allowed_pdf_dirs.strip():
        for entry in settings.allowed_pdf_dirs.split(","):
            cleaned = entry.strip()
            if cleaned:
                allowed_roots.append(Path(cleaned).expanduser().resolve())
    else:
        allowed_roots.append(Path(settings.watcher_db_path).expanduser().resolve().parent)
        allowed_roots.append(Path.cwd().resolve())

    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        roots_txt = ", ".join(str(r) for r in allowed_roots)
        raise PermissionError(
            f"Access denied: '{resolved}' is outside ALLOWED_PDF_DIRS ({roots_txt}). "
            "Set ALLOWED_PDF_DIRS in .env to grant access to additional PDF directories."
        )
    return resolved


async def _execute_tool_direct(name: str, args: dict[str, Any], settings: Settings) -> Any:
    store = StudyWatchStore(settings.watcher_db_path)

    if name == "list_models":
        prov, raw_model = parse_model_spec(settings.model_name, settings)
        ollama_models: list[str] = []
        try:
            ollama_url = settings.llm_base_url.removesuffix("/v1").rstrip("/")
            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.get(f"{ollama_url}/api/tags")
                if resp.status_code == 200:
                    ollama_models = [m["name"] for m in (resp.json().get("models") or []) if m.get("name")]
        except httpx.HTTPError:
            pass
        provider_models, _ = await discover_provider_models(settings)
        rt = load_runtime_llm_config(settings.llm_config_path)
        return {
            "active_provider": prov,
            "active_model": raw_model,
            "ollama_models": ollama_models,
            "provider_models": provider_models,
            "saved_models": list(rt.saved_models) if rt else [],
            "configured_cloud_providers": [
                p
                for p, key in (
                    ("gemini", settings.gemini_api_key),
                    ("openai", settings.openai_api_key),
                    ("anthropic", settings.anthropic_api_key),
                    ("openai_compatible", settings.custom_openai_base_url),
                )
                if key
            ],
        }

    if name == "list_watches":
        return [
            {
                "id": w.id,
                "name": w.name,
                "indication": w.indication,
                "search_instructions": w.search_instructions,
                "sources": w.sources,
                "start_date": w.start_date,
                "end_date": w.end_date,
                "readout_policy": w.readout_policy,
                "screening_models": w.screening_models,
                "last_checked_at": w.last_checked_at,
            }
            for w in store.list_watches()
        ]

    if name == "create_watch":
        req = WatchCreateRequest(
            name=args["name"],
            indication=args["indication"],
            search_instructions=args.get("search_instructions"),
            extraction_question=args.get("extraction_question"),
            sources=args.get("sources") or ["europe_pmc", "pubmed", "clinicaltrials"],
            start_date=args.get("start_date"),
            end_date=args.get("end_date"),
            max_results_per_source=int(args.get("max_results_per_source", 20)),
            readout_policy=args.get("readout_policy", "all"),
            screening_models=args.get("screening_models") or [],
            auto_extract=bool(args.get("auto_extract", False)),
        )
        gen = await generate_watch_query_from_indication(
            req.indication or req.name,
            settings,
            search_instructions=req.search_instructions,
        )
        resolved = req.model_copy(
            update={
                "query": gen.literature_query,
                "condition": gen.ctgov_condition,
                "intervention": gen.ctgov_intervention,
                "extraction_question": req.extraction_question or gen.extraction_question,
            }
        )
        created = store.create_watch(resolved)
        return created.model_dump()

    if name == "run_watch":
        res = await run_watch_cycle(args["watch_id"], store, settings)
        return {
            "watch_id": res.watch_id,
            "watch_name": res.watch_name,
            "new_discovered": res.new_discovered,
            "extracted_count": res.extracted_count,
            "queued_for_extraction_count": res.queued_for_extraction_count,
            "queued_abstract_only_count": res.queued_abstract_only_count,
            "screened_out_count": res.screened_out_count,
            "superseded_count": res.superseded_count,
            "failed_count": res.failed_count,
            "source_errors": res.source_errors,
        }

    if name == "list_watch_studies":
        watch_id = args["watch_id"]
        if not store.get_watch(watch_id):
            raise ValueError(f"Watch '{watch_id}' not found")
        status_filter = args.get("status")
        items = store.list_discovered(watch_id, status=status_filter)
        if not status_filter and not args.get("include_screened_out", False):
            items = [it for it in items if it.status != "screened_out"]
        if args.get("latest_only", False):
            items = [it for it in items if it.is_latest_readout is True]
        return [
            {
                "id": it.id,
                "source": it.source,
                "external_id": it.external_id,
                "trial_name": it.trial_name,
                "nct_id": it.nct_id,
                "title": it.title,
                "journal": it.journal,
                "pub_date": it.pub_date,
                "status": it.status,
                "readout_type": it.readout_type,
                "readout_label": it.readout_label,
                "is_latest_readout": it.is_latest_readout,
                "tfidf_score": it.tfidf_score,
                "judge_votes": [v.model_dump() for v in it.judge_votes],
                "rejection_reason": it.rejection_reason,
                "url": it.url,
                "warnings": it.warnings,
            }
            for it in items
        ]

    if name == "extract_watch_studies":
        res = await extract_queued_watch_studies(
            watch_id=args["watch_id"],
            store=store,
            settings=settings,
            latest_only=bool(args.get("latest_only", False)),
            include_abstract_only=bool(args.get("include_abstract_only", False)),
            fallback_to_ctgov=bool(args.get("fallback_to_ctgov", True)),
        )
        return {
            "watch_id": res.watch_id,
            "processed": res.new_discovered,
            "extracted_count": res.extracted_count,
            "queued_abstract_only_count": res.queued_abstract_only_count,
            "failed_count": res.failed_count,
            "source_errors": res.source_errors,
        }

    if name == "get_extracted_trial_table":
        watch_id = args["watch_id"]
        if not store.get_watch(watch_id):
            raise ValueError(f"Watch '{watch_id}' not found")
        extracted = store.list_discovered(watch_id, status="extracted")
        cohorts, aes = build_watch_export_rows(extracted, latest_only=bool(args.get("latest_only", True)))
        out: dict[str, Any] = {
            "watch_id": watch_id,
            "n_cohort_rows": len(cohorts),
            "cohorts": cohorts,
        }
        if args.get("include_adverse_events", False):
            out["n_ae_rows"] = len(aes)
            out["adverse_events"] = aes
        return out

    if name == "extract_pdf_file":
        pdf_file = resolve_safe_pdf_path(args["pdf_path"], settings)
        pdf_bytes = pdf_file.read_bytes()
        markdown = await parse_pdf_cached(pdf_bytes, pdf_file.name, settings)
        include_ae = bool(args.get("include_ae", True))
        question = args.get("question")
        auto_plan = bool(args.get("auto_plan", True)) and not question
        result = await extraction_graph.ainvoke(
            {
                "source_id": pdf_file.name,
                "markdown": markdown,
                "question": question,
                "auto_plan": auto_plan,
                "include_ae": include_ae,
                "max_chunks": 5,
                "enable_gap_fill": True,
                "gap_fill_attempts": 0,
                "max_gap_fill_attempts": 1,
                "retry_targets": ["metadata", "baseline", "endpoints", "ae"]
                if include_ae
                else ["metadata", "baseline", "endpoints"],
            },
            config={"configurable": {"thread_id": str(uuid.uuid4()), "settings": settings}},
        )
        study_obj = HarmonizedStudy.model_validate(result["study"])
        cohorts, aes = flatten_study(pdf_file.name, study_obj)
        return {
            "source_id": pdf_file.name,
            "warnings": result.get("warnings", []),
            "cohorts": cohorts,
            "n_ae_rows": len(aes),
        }

    raise ValueError(f"Unknown MCP tool: {name}")


async def _execute_tool_remote(name: str, args: dict[str, Any], api_url: str) -> Any:
    """Proxy an MCP tool call to a running Clinical Extract API server (e.g., Docker on localhost:8000)."""
    base = api_url.rstrip("/")
    headers: dict[str, str] = {}
    token = (os.environ.get("API_AUTH_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    async with httpx.AsyncClient(timeout=900.0, headers=headers) as client:
        if name == "list_models":
            r = await client.get(f"{base}/v1/models")
            r.raise_for_status()
            return r.json()
        if name == "list_watches":
            r = await client.get(f"{base}/v1/watches")
            r.raise_for_status()
            return r.json()
        if name == "create_watch":
            r = await client.post(f"{base}/v1/watches", json=args)
            r.raise_for_status()
            return r.json()
        if name == "run_watch":
            r = await client.post(f"{base}/v1/watches/{args['watch_id']}/run", params={"wait": "true"})
            r.raise_for_status()
            return r.json()
        if name == "list_watch_studies":
            params: dict[str, str] = {}
            if args.get("status"):
                params["status"] = args["status"]
            if args.get("latest_only"):
                params["latest_only"] = "true"
            r = await client.get(f"{base}/v1/watches/{args['watch_id']}/studies", params=params)
            r.raise_for_status()
            items = r.json()
            if not args.get("status") and not args.get("include_screened_out", False):
                items = [it for it in items if it.get("status") != "screened_out"]
            return items
        if name == "extract_watch_studies":
            params = {
                "latest_only": str(bool(args.get("latest_only", False))).lower(),
                "include_abstract_only": str(bool(args.get("include_abstract_only", False))).lower(),
                "fallback_to_ctgov": str(bool(args.get("fallback_to_ctgov", True))).lower(),
                "wait": "true",
            }
            r = await client.post(f"{base}/v1/watches/{args['watch_id']}/extract", params=params)
            r.raise_for_status()
            return r.json()
        if name == "get_extracted_trial_table":
            r = await client.get(f"{base}/v1/watches/{args['watch_id']}/studies", params={"status": "extracted"})
            r.raise_for_status()
            from app.watcher import DiscoveredStudyRecord

            recs = [DiscoveredStudyRecord.model_validate(item) for item in r.json()]
            cohorts, aes = build_watch_export_rows(recs, latest_only=bool(args.get("latest_only", True)))
            out: dict[str, Any] = {"watch_id": args["watch_id"], "n_cohort_rows": len(cohorts), "cohorts": cohorts}
            if args.get("include_adverse_events", False):
                out["adverse_events"] = aes
            return out
        if name == "extract_pdf_file":
            pdf_file = resolve_safe_pdf_path(args["pdf_path"], get_settings())
            form: dict[str, str] = {
                "include_ae": str(bool(args.get("include_ae", True))).lower(),
                "auto_plan": str(bool(args.get("auto_plan", True)) and not args.get("question")).lower(),
            }
            if args.get("question"):
                form["question"] = str(args["question"])
            r = await client.post(
                f"{base}/v1/extract/study/start",
                files={"file": (pdf_file.name, pdf_file.read_bytes(), "application/pdf")},
                data=form,
            )
            r.raise_for_status()
            return r.json()
        raise ValueError(f"Unknown MCP tool: {name}")


async def handle_mcp_message(
    message: dict[str, Any],
    settings: Settings | None = None,
    api_url: str | None = None,
) -> dict[str, Any] | None:
    """Process one MCP JSON-RPC 2.0 request and return a JSON-RPC response (or None for notifications)."""
    req_id = message.get("id")
    method = message.get("method")
    params = message.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": MCP_SERVER_INFO,
            },
        }

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": MCP_TOOLS},
        }

    if method == "tools/call":
        tool_name = params.get("name")
        tool_args = params.get("arguments") or {}
        if not tool_name:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Missing tool 'name'"},
            }
        try:
            if api_url:
                result_data = await _execute_tool_remote(tool_name, tool_args, api_url)
            else:
                result_data = await _execute_tool_direct(tool_name, tool_args, settings or get_settings())
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result_data, indent=2, default=str)}],
                    "isError": False,
                },
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error ({type(exc).__name__}): {exc}"}],
                    "isError": True,
                },
            }

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


async def _run_stdio_server() -> None:
    api_url = os.environ.get("CLINICAL_EXTRACT_API_URL") or None
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue

        reply = await handle_mcp_message(msg, api_url=api_url)
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()


def main() -> None:
    asyncio.run(_run_stdio_server())


if __name__ == "__main__":
    main()
