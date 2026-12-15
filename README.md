# Clinical Extract Studio

An agentic clinical trial discovery, multi-LLM screening, and structured data extraction platform for oncology and clinical research.

Built with **FastAPI + LangGraph**, it turns plain-English clinical indications (or dropped trial PDFs) into analysis-ready multi-arm datasets (**baseline covariates, efficacy endpoints, comparative Hazard Ratios, adverse events, and trial readout maturity tracking**) via:

- **Web Studio (`http://127.0.0.1:8000`)** — zero-code interface with dynamic local/cloud model discovery, ordered multi-judge dropdowns, async background jobs with live progress, 1-click false-positive dismissal, and Excel/CSV export.
- **MCP Server (`POST /mcp` & stdio)** — connect Claude Desktop, Cursor, or Antigravity directly to your clinical trial database (with directory-confined PDF access).
- **REST API (`/docs`) & CLI Scripts** — automate large historical sweeps and batch PDF extraction.

<!-- Demo walkthrough: drop a 60-second screen capture at docs/demo.gif and uncomment below -->
<!-- ![Clinical Extract Studio Demo](docs/demo.gif) -->

---

## System Architecture & Agentic Pipeline

```mermaid
flowchart TD
    subgraph Interfaces["User & Agent Interfaces (127.0.0.1 + Optional Bearer Auth)"]
        UI["Web Studio UI (http://127.0.0.1:8000)"]
        MCP["MCP Server (POST /mcp & stdio, Confined PDF Paths)"]
        CLI["CLI Scripts & REST API (/docs)"]
    end

    subgraph Jobs["Async Job Worker & Persistence"]
        API202["POST /run & /extract -> 202 Accepted (job_id)"]
        SQLITE["SQLite (watches, discovered_studies, watch_jobs)"]
    end

    subgraph Discovery["1. Paginated Literature & Registry Discovery"]
        EPMC["Europe PMC (cursorMark, TITLE_ABS)"]
        PM["PubMed E-utilities (retstart, Clinical Trial filters)"]
        CTG["ClinicalTrials.gov v2 (pageToken + RESULT PMIDs)"]
        DEDUP["Deduplication & Preprint Collapse"]
    end

    subgraph Stage0["2. Stage-0 Fast Pre-Filter (Zero LLM Calls, ~5 ms)"]
        RULES["Indication-Agnostic Guards (Biomarker Polarity, Early vs Metastatic Stage, Supportive Care, CEA, Reviews)"]
        TFIDF["TF-IDF Cosine Similarity & Ranking"]
        SROUTER["Semantic Router (Ollama nomic-embed-text / Cloud Embeddings / N-gram Fallback)"]
    end

    subgraph Stage1["3. Stage-1 Resumable Multi-LLM Judge Panel"]
        CP["Per-Vote Checkpoints (pending_screening)"]
        J1["Judge 1 (Primary)"]
        J2["Judge 2 (Dual-Screen)"]
        J3["Judge 3 (Conditional Tie-Breaker)"]
        READOUT["Readout Maturity Classifier & LATEST Tagging"]
    end

    subgraph Retrieval["4. Full-Text & Results Retrieval"]
        JATS["Europe PMC Open-Access JATS XML"]
        OCR["Open-Access / Uploaded PDF (Marker OCR -> pypdf Fallback)"]
        CTG_FB["ClinicalTrials.gov resultsSection Fallback (Paywalled Trials)"]
    end

    subgraph Extraction["5. LangGraph Agentic Extraction"]
        PLAN["Auto-Plan & Semantic Indication Router (Cached Schemas)"]
        B_META["Metadata & Readout Branch"]
        B_BASE["Dynamic Baseline Covariates Branch"]
        B_EFF["Dynamic Efficacy & HR Branch"]
        B_AE["Adverse Events Branch"]
        REPAIR["JSON Repair + Auto-Retry + 429 Cooldown"]
        VAL["Deterministic Cross-Field Validator"]
        GAP["Agentic Gap-Fill on Unread Chunks"]
        EXPORT["Aligned Multi-Arm Exports (XLSX / CSV / JSON)"]
    end

    UI & MCP & CLI --> API202
    API202 --> SQLITE
    API202 --> Discovery
    UI --> Extraction

    EPMC & PM & CTG --> DEDUP
    DEDUP --> RULES --> TFIDF --> SROUTER
    SROUTER -->|"Eligible Candidates"| CP
    CP --> J1 --> J2
    J2 -->|"Disagreement Only"| J3
    J2 -->|"Consensus Reached"| READOUT
    J3 --> READOUT

    READOUT -->|"Target Not Met (Auto-Paginate)"| Discovery
    READOUT -->|"Approved Trials"| Retrieval

    JATS & OCR & CTG_FB --> PLAN
    PLAN --> B_META & B_BASE & B_EFF & B_AE
    B_META & B_BASE & B_EFF & B_AE --> REPAIR --> VAL
    VAL -->|"Missing Planned Fields"| GAP --> VAL
    VAL -->|"Validated"| EXPORT
```

---

## Key Features

- **Async `202 Accepted` Background Jobs + SQLite Progress:** Long multi-judge sweeps and batch extractions return `202 Accepted` with a `job_id`, execute in a background worker, persist live phase/step/log state in SQLite (`watch_jobs`), survive refreshes/restarts (`recover_interrupted_jobs`), and expose `GET /v1/jobs/{job_id}` (with `?wait=true` available for synchronous CLI/MCP calls).
- **Dynamic Multi-Provider LLM Support (Zero Hardcoded Presets):** Automatically discovers installed **Local Ollama** models (`/api/tags`) and queries live `/models` endpoints for any configured cloud key (**Google Gemini**, **OpenAI**, **Anthropic Claude**, or any **OpenAI-compatible API** such as Groq / OpenRouter / vLLM), plus lets you specify any exact model ID directly in the UI.
- **Auto-Paginated Deep Search (`target_relevant_count`):** Set a target (e.g., **15, 25, 50, or 100 relevant trials**) and the watcher automatically paginates Europe PMC (`cursorMark`), PubMed (`retstart`), and ClinicalTrials.gov (`pageToken`) until the target count is reached.
- **Indication-Agnostic 3-Stage Screening Funnel:**
  1. **Source-level filters** (`TITLE_ABS`, PubMed `[pt]`, CT.gov interventional Phase 2–4, preprint exclusion, and following CT.gov `RESULT` PMIDs to surface landmark trials).
  2. **Zero-LLM Stage-0 pre-filter**: Dynamic biomarker polarity parser (`extract_biomarker_polarities` — handles `HER2+/-`, `EGFR mutant/WT`, `MSI-H/dMMR vs MSS/pMMR`, `ALK+/-`, `HR+/-`, `TNBC`, plus arbitrary `<MARKER>-positive/-negative` tokens parsed directly from the target indication), early-vs-metastatic stage guard, supportive-care/CEA/review/xenograft title rules, TF-IDF cosine ranking, and a dense **Semantic Router** (`nomic-embed-text` / Gemini / OpenAI embeddings with lexical n-gram fallback).
  3. **Resumable Multi-LLM Judge Panel**: PRISMA-style sequential dual screening + conditional 3rd tie-breaker via ordered dropdowns, automatically unloading each local Ollama model (`keep_alive: 0`) between batches and checkpointing every vote to SQLite so you can stop, swap a model, and click **Resume Screening**.
- **Readout Maturity Tracking:** Classifies `primary_analysis`, `interim_analysis`, `updated_followup`, `final_os_analysis`, `end_of_study`, and `subgroup_or_exploratory`, links readouts by `nct_id` / `trial_name`, and flags `is_latest_readout`.
- **Resilient LangGraph Extraction:** Auto-triages or semantically routes each trial to a cached `ExtractionPlan`, dynamically compiles Pydantic schemas for custom covariates/endpoints/AEs, runs deterministic JSON repair + retry + cloud `429` cooldown backoff, validates cross-field consistency, and runs bounded agentic gap-fill on unread chunks.
- **Zero-Dependency PDF & Paywall Handling:** Uses Marker OCR when available with automatic built-in `pypdf` fallback; pulls structured ClinicalTrials.gov `resultsSection` data for paywalled papers with an NCT ID, or lets you upload institutional PDFs right onto any paywalled row in the Web UI.

---

## Evaluation & Benchmarks (`evals/`)

The `evals/` package ships a hand-checked benchmark dataset for **1L HER2+ Metastatic Breast Cancer** (`evals/datasets/her2_1l_screening.jsonl`: **22 published landmark trials** + **18 hard negatives** across HER2-negative, adjuvant/neoadjuvant, supportive care, 2L/3L+, gastric HER2+, translational, CEA, review, and protocol papers; `evals/datasets/her2_1l_extraction.jsonl`: **10 landmark trial summaries** covering **115 gold fields** with numeric tolerances and null-field hallucination checks).

CI runs `uv run python -m evals.run_evals --mode offline` on every push to enforce regression gates on the real Stage-0 pipeline and cached reference snapshot.

### 1. Stage-0 Screening Funnel (Measured Live in CI — Zero LLM Calls)
| Stage | Dataset | Recall | Precision | F1 | Negatives Blocked | Avg. Latency |
|---|---|---|---|---|---|---|
| **Stage-0 Only** (Biomarker/Stage Guards + TF-IDF + Lexical Semantic Router) | 40 items (22 pos / 18 hard neg) | **100.0%** (`22/22`) | **81.5%** | **89.8%** | **72.2%** (`13/18`) | **5.2 ms** |

*(The 5 hard negatives intentionally passed to Stage-1 LLM judges are genuinely nuanced cases: 2L/3L+ HER2+ trials like DESTINY-Breast03 / HER2CLIMB / EMILIA, non-breast HER2+ gastric ToGA, and a HER2-negative abstract whose title omits HER2 status.)*

### 2. Live Model Benchmarks (Stage-1 Judges & Field-Level Extraction)
Run the live benchmark against your local Ollama models or cloud API keys to measure real end-to-end screening F1, field-level tolerance accuracy (`±0.2 mo` PFS/OS, `±0.02` HR, `±0.5%` ORR/age, exact `n_enrolled`), hallucination rate, latency/trial, and cost:

```bash
# Offline CI regression gate (runs real Stage-0 + cached reference snapshot)
uv run python -m evals.run_evals --mode offline

# Live local Ollama benchmark
uv run python -m evals.run_evals --mode live --model ollama/qwen3.6:35b-a3b \
  --save-snapshot evals/cached_predictions/qwen36_live.json

# Live cloud API benchmark (requires GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY)
uv run python -m evals.run_evals --mode live --model gemini/gemini-2.5-flash \
  --save-snapshot evals/cached_predictions/gemini25_live.json
```

| Model Configuration | Screening F1 | Extraction Tolerance Match | Completeness | Hallucination Rate | Avg. Latency / Trial | Est. Cost / 25 Trials |
|---|---|---|---|---|---|---|
| Local Ollama (`qwen3.6:35b-a3b` live run) | *Run `--mode live`* | *Run `--mode live`* | *Run `--mode live`* | *Run `--mode live`* | *Run `--mode live`* | `$0.00` |
| Cloud API (`gemini/gemini-2.5-flash` live run) | *Run `--mode live`* | *Run `--mode live`* | *Run `--mode live`* | *Run `--mode live`* | *Run `--mode live`* | *Run `--mode live`* |

---

## Security & Deployment

- **Localhost-only by default:** `docker-compose.yml` binds strictly to `127.0.0.1:8000:8000` so the app and stored API keys (`0600` file permissions) are never exposed to LAN interfaces by default.
- **Optional Bearer Auth (`API_AUTH_TOKEN`):** Set `API_AUTH_TOKEN` in `.env` to require `Authorization: Bearer <token>` (or `X-API-Key`) on all `/v1/*` and `/mcp` endpoints using constant-time comparison.
- **MCP PDF Path Confinement (`ALLOWED_PDF_DIRS`):** The MCP `extract_pdf_file` tool rejects non-`.pdf` files and refuses paths resolving outside `ALLOWED_PDF_DIRS` (defaulting to the watch cache directory and workspace root).

---

## Quickstart (Docker — Recommended)

### 1. Clone and start
```bash
git clone https://github.com/kevdai32/clinical-extract-api.git
cd clinical-extract-api
docker compose up -d --build
```

### 2. Open the Web Studio
Navigate to **http://127.0.0.1:8000** in your browser.

- **Using a Cloud API (Gemini / OpenAI / Claude / Custom OpenAI-compatible):** Click **Models & Keys** in the top-right bar, paste your API key, and pick any auto-discovered model (or specify an exact model ID) from the dropdown.
- **Using Local Ollama:** Start Ollama on your host (`OLLAMA_HOST=0.0.0.0:11434 ollama serve`), pull your preferred models (e.g., `ollama pull qwen3.6:35b-a3b` and optionally `ollama pull nomic-embed-text` for dense semantic routing), and select them from the dropdowns.
- **Optional High-Accuracy Table OCR (Marker):** If you run a Marker OCR server on port `8001` (`OCR_BASE_URL`), PDF uploads automatically use it; otherwise the built-in `pypdf` parser handles PDFs automatically.

---

## Using the MCP Server (Claude Desktop / Cursor / Antigravity)

### Option A: Streamable HTTP MCP (with Docker running)
```text
http://127.0.0.1:8000/mcp
```

### Option B: Stdio MCP (Claude Desktop / Cursor / Antigravity)
```json
{
  "mcpServers": {
    "clinical-extract": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "/ABSOLUTE/PATH/TO/clinical-extract-api",
        "python",
        "-m",
        "app.mcp_server"
      ],
      "env": {
        "CLINICAL_EXTRACT_API_URL": "http://127.0.0.1:8000"
      }
    }
  }
}
```

### Available MCP Tools
| Tool | Purpose |
|---|---|
| `list_models` | List local Ollama models, dynamically discovered cloud models, and active model |
| `list_watches` | List all configured clinical trial watches |
| `create_watch` | Create a watch from plain-English indication + search/extraction prompts |
| `run_watch` | Discover trials, run Stage-0 filters & multi-LLM screening |
| `list_watch_studies` | Inspect trials, readout labels (`LATEST`), and judge votes |
| `extract_watch_studies` | Extract queued trials (with CT.gov `resultsSection` fallback for paywalled papers) |
| `get_extracted_trial_table` | Return flattened multi-arm covariates, PFS/OS/HRs, and AEs as JSON |
| `extract_pdf_file` | Extract structured data from an allowed local `.pdf` path |

---

## Project Structure

```text
app/
├── main.py             # FastAPI endpoints, 202 async job workers, optional Bearer auth, Web UI & /mcp
├── config.py           # Settings, model spec routing, and runtime API key persistence
├── watcher/            # Modular clinical trial watcher package
│   ├── models.py       # Pydantic watch, discovered study, vote, and async job schemas
│   ├── sources.py      # Paginated PubMed, Europe PMC, ClinicalTrials.gov, OA PDF & JATS/CT.gov parsers
│   ├── screening.py    # Indication-agnostic biomarker/stage guards, TF-IDF, and resumable multi-LLM judges
│   ├── store.py        # SQLite persistence (watches, discovered_studies, watch_jobs, readout ranking)
│   └── runner.py       # Decomposed pass helpers, paginated deep-search loop, extraction & upload orchestration
├── semantic_router.py  # Dense/n-gram semantic router for study types & cached indication plans
├── graph.py            # LangGraph multi-branch extraction, validator, gap-fill & HITL review
├── harmonizer.py       # Multi-provider LLM client, 429 retry/cooldown, JSON repair & model discovery
├── planner.py          # Indication triage, dynamic Pydantic schema compiler, and plan cache
├── ocr.py              # Marker OCR client with automatic built-in pypdf fallback & markdown chunking
├── exporter.py         # Flattened multi-arm CSV/XLSX exporter & readout maturity ranking
├── mcp_server.py       # Zero-dependency MCP JSON-RPC 2.0 server (HTTP + stdio) with PDF path confinement
├── schemas.py          # Core Pydantic clinical data schemas
└── static/             # Vanilla HTML/CSS/JS Web Studio UI
evals/
├── scoring.py          # Screening P/R/F1, numeric-tolerance field accuracy, hallucination & cost scoring
├── run_evals.py        # Offline CI gate & live local/cloud model benchmark runner
├── datasets/           # Hand-checked 1L HER2+ screening (40 items) & extraction (10 trials / 115 fields)
└── cached_predictions/ # Offline CI reference snapshot
scripts/
├── watch_studies.py    # Study watcher CLI
└── batch_extract.py    # Batch PDF extraction CLI
tests/
├── test_api.py
├── test_dynamic_extraction.py
├── test_evals.py
└── test_watcher.py
```

---

## Local Development & Tests

```bash
uv sync
uv run ruff check .
uv run pytest -v
uv run python -m evals.run_evals --mode offline
```
