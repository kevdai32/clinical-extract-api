# Clinical Extract Studio

An agentic clinical trial discovery, multi-LLM screening, and structured data extraction platform for oncology and clinical research.

Built with **FastAPI + LangGraph**, it turns plain-English clinical indications (or dropped trial PDFs) into analysis-ready multi-arm datasets (**baseline covariates, efficacy endpoints, comparative Hazard Ratios, adverse events, and trial readout maturity tracking**) via:

- **Web Studio (`http://localhost:8000`)** — zero-code interface with dynamic local/cloud model discovery, ordered multi-judge dropdowns, live pipeline progress, 1-click false-positive dismissal, and Excel/CSV export.
- **MCP Server (`POST /mcp` & stdio)** — connect Claude Desktop, Cursor, or Antigravity directly to your clinical trial database.
- **REST API (`/docs`) & CLI Scripts** — automate large historical sweeps and batch PDF extraction.

---

## System Architecture & Agentic Pipeline

```mermaid
flowchart TD
    subgraph Interfaces["User & Agent Interfaces"]
        UI["Web Studio UI (http://localhost:8000)"]
        MCP["MCP Server (POST /mcp & stdio)"]
        CLI["CLI Scripts & REST API (/docs)"]
    end

    subgraph Discovery["1. Paginated Literature & Registry Discovery"]
        EPMC["Europe PMC (cursorMark, TITLE_ABS)"]
        PM["PubMed E-utilities (retstart, Clinical Trial filters)"]
        CTG["ClinicalTrials.gov v2 (pageToken + RESULT PMIDs)"]
        DEDUP["Deduplication & Preprint Collapse"]
    end

    subgraph Stage0["2. Stage-0 Fast Pre-Filter (Zero LLM Calls)"]
        RULES["Deterministic Rules (Biomarker Polarity, Stage/Setting, Supportive Care, CEA, Reviews)"]
        TFIDF["TF-IDF Cosine Similarity & Ranking"]
        SROUTER["Semantic Router (Ollama nomic-embed-text / Cloud Embeddings / N-gram Fallback)"]
    end

    subgraph Stage1["3. Stage-1 Resumable Multi-LLM Judge Panel"]
        CP["SQLite Per-Vote Checkpoints (pending_screening)"]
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

    UI --> Discovery
    MCP --> Discovery
    CLI --> Discovery
    UI --> Extraction

    EPMC --> DEDUP
    PM --> DEDUP
    CTG --> DEDUP

    DEDUP --> RULES --> TFIDF --> SROUTER
    SROUTER -->|"Eligible Candidates"| CP
    CP --> J1 --> J2
    J2 -->|"Disagreement Only"| J3
    J2 -->|"Consensus Reached"| READOUT
    J3 --> READOUT

    READOUT -->|"Target Not Met (Auto-Paginate)"| Discovery
    READOUT -->|"Approved Trials"| Retrieval

    JATS --> PLAN
    OCR --> PLAN
    CTG_FB --> PLAN

    PLAN --> B_META & B_BASE & B_EFF & B_AE
    B_META & B_BASE & B_EFF & B_AE --> REPAIR --> VAL
    VAL -->|"Missing Planned Fields"| GAP --> VAL
    VAL -->|"Validated"| EXPORT
```

---

## Key Features

- **Dynamic Multi-Provider LLM Support (Zero Hardcoded Presets):** Automatically discovers installed **Local Ollama** models (`/api/tags`) and queries live `/models` endpoints for any configured cloud key (**Google Gemini**, **OpenAI**, **Anthropic Claude**, or any **OpenAI-compatible API** such as Groq / OpenRouter / vLLM), plus lets you specify any exact model ID directly in the UI.
- **Auto-Paginated Deep Search (`target_relevant_count`):** Set a target (e.g., **15, 25, 50, or 100 relevant trials**) and the watcher automatically paginates Europe PMC (`cursorMark`), PubMed (`retstart`), and ClinicalTrials.gov (`pageToken`) across pages until your target count is reached.
- **3-Stage False-Positive Screening Funnel:**
  1. **Source-level filters** (`TITLE_ABS`, PubMed `[pt]`, CT.gov interventional Phase 2–4, preprint exclusion, and following CT.gov `RESULT` PMIDs to surface landmark trials like CLEOPATRA, PERUSE, MARIANNE, and DESTINY-Breast09).
  2. **Zero-LLM Stage-0 pre-filter**: Biomarker polarity guards (e.g., blocks HER2-negative/TNBC when targeting HER2-positive), disease-stage guards (blocks adjuvant/neoadjuvant/early-stage when targeting 1L/metastatic), supportive-care/CEA/review/xenograft rules, TF-IDF cosine ranking, and a dense **Semantic Router** (`nomic-embed-text` / Gemini / OpenAI embeddings with lexical n-gram fallback).
  3. **Sequential Multi-LLM Judge Panel**: PRISMA-style dual screening + conditional 3rd tie-breaker via ordered dropdowns, automatically unloading each local Ollama model (`keep_alive: 0`) between batches.
- **Per-Vote Checkpointing, Model Switching & Resume:** Every judge vote is checkpointed to SQLite immediately. If you stop a run or hit a cloud rate limit (`429`), you can swap any judge model in the dropdown and click **Resume Screening** without re-running completed judges.
- **Readout Maturity Tracking:** Classifies `primary_analysis`, `interim_analysis`, `updated_followup`, `final_os_analysis`, `end_of_study`, and `subgroup_or_exploratory`, links readouts by `nct_id` / `trial_name`, and flags `is_latest_readout` so you can export all readouts or `--latest-only`.
- **Resilient LangGraph Extraction:** Auto-triages or semantically routes each trial to a cached `ExtractionPlan`, dynamically compiles Pydantic schemas for custom covariates/endpoints/AEs, extracts all 4 branches with deterministic JSON repair + retry + cloud `429` cooldown backoff, validates outputs, and runs bounded agentic gap-fill on unread document chunks.
- **Zero-Dependency PDF & Paywall Handling:** Uses Marker OCR when available for complex tables with automatic built-in `pypdf` fallback; pulls structured ClinicalTrials.gov `resultsSection` data for paywalled papers with an NCT ID, or lets you upload institutional PDFs right onto any paywalled row in the Web UI.

---

## Benchmarking & Accuracy

> *Evaluation benchmarks are currently being compiled — placeholder tables below will be populated with ground-truth clinical trial evaluation metrics.*

### 1. Screening Funnel Precision & Recall (Stage-0 + Multi-Judge Panel)
| Indication Benchmark | Raw Candidates | Stage-0 Blocked | Judge Panel Precision | Judge Panel Recall | False Positive Rate | Notes |
|---|---|---|---|---|---|---|
| 1L HER2+ Metastatic Breast Cancer | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *e.g., CLEOPATRA, DESTINY-Breast09, HER2CLIMB-05, PERUSE, MARIANNE* |
| *Additional Indication 2* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

### 2. Structured Extraction Accuracy by Field Category
| Field Category | Exact / Tolerance Match (%) | Completeness (%) | Hallucination Rate (%) | Notes |
|---|---|---|---|---|
| Study Metadata & Readout Type | *TBD* | *TBD* | *TBD* | *NCT ID, phase, readout maturity, data cutoff* |
| Baseline Covariates (Table 1) | *TBD* | *TBD* | *TBD* | *N, age, sex, ECOG, indication-specific biomarkers* |
| Efficacy Endpoints (ORR, PFS, OS, HR) | *TBD* | *TBD* | *TBD* | *Point estimates, 95% CIs, p-values, multi-arm alignment* |
| Adverse Events (Any Grade / Grade 3–4) | *TBD* | *TBD* | *TBD* | *Drug-class AEs of interest & overall safety summary* |

### 3. Model & Runtime Comparison (Local Ollama vs Cloud APIs)
| Model / Judge Configuration | Screening Accuracy | Extraction Accuracy | Avg. Latency / Trial | Estimated Cost / 25 Trials |
|---|---|---|---|---|
| Local Ollama (`gemma4:31b` / `qwen3.6:35b-a3b`) | *TBD* | *TBD* | *TBD* | `$0.00` (local) |
| Cloud API (Gemini / OpenAI / Claude) | *TBD* | *TBD* | *TBD* | *TBD* |

---

## Quickstart (Docker — Recommended)

### 1. Clone and start
```bash
git clone https://github.com/kevdai32/clinical-extract-api.git
cd clinical-extract-api
docker compose up -d --build
```

### 2. Open the Web Studio
Navigate to **http://localhost:8000** in your browser.

- **Using a Cloud API (Gemini / OpenAI / Claude / Custom OpenAI-compatible):** Click **Models & Keys** in the top-right bar, paste your API key (saved locally with `0600` permissions), and pick any auto-discovered model (or specify an exact model ID) from the dropdown. No GPU or local Ollama needed.
- **Using Local Ollama:** Start Ollama on your host (`OLLAMA_HOST=0.0.0.0:11434 ollama serve`), pull your preferred models (e.g., `ollama pull qwen3.6:35b-a3b` and optionally `ollama pull nomic-embed-text` for dense semantic routing), and select them from the dropdowns.
- **Optional High-Accuracy Table OCR (Marker):** If you run a Marker OCR server on port `8001` (`OCR_BASE_URL`), PDF uploads automatically use it; otherwise the built-in `pypdf` parser handles PDFs automatically.

---

## Using the MCP Server (Claude Desktop / Cursor / Antigravity)

Expose watches, multi-judge screening, PDF extraction, and analysis-ready trial tables directly inside your AI coding/research client.

### Option A: Streamable HTTP MCP (with Docker running)
Point any HTTP-capable MCP client to:
```text
http://localhost:8000/mcp
```

### Option B: Stdio MCP (Claude Desktop / Cursor / Antigravity)
Add to your MCP config (e.g., `claude_desktop_config.json` or `~/.gemini/antigravity/mcp_config.json`):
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
        "CLINICAL_EXTRACT_API_URL": "http://localhost:8000"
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
| `extract_pdf_file` | Extract structured data from a local PDF path |

---

## CLI Usage

### Study Watcher CLI
```bash
uv run python scripts/watch_studies.py create \
  --name "1L HER2+ BC" \
  --indication "first-line HER2-positive metastatic breast cancer" \
  --sources europe_pmc pubmed clinicaltrials \
  --end-date 2025-12-31 \
  --judge-models qwen3.6:35b-a3b gpt-oss:20b gemma4:31b \
  --digest-only \
  --max-results 25

uv run python scripts/watch_studies.py run --watch-id <WATCH_ID>
uv run python scripts/watch_studies.py extract --watch-id <WATCH_ID> --retry-paywalled
uv run python scripts/watch_studies.py export --watch-id <WATCH_ID> --latest-only --out her2_1l.xlsx
```

### Batch PDF Extraction CLI
```bash
uv run python scripts/batch_extract.py \
  --pdf-dir ~/papers \
  --out-dir batch_output \
  --auto-plan
```

---

## Project Structure

```text
app/
├── main.py             # FastAPI REST endpoints, Web UI hosting, and /mcp mount
├── config.py           # Settings, model spec routing, and runtime API key persistence
├── watcher.py          # Paginated source fetchers, Stage-0 guards, resumable multi-judge panel, SQLite store
├── semantic_router.py  # Dense/n-gram semantic router for study types & cached indication plans
├── graph.py            # LangGraph multi-branch extraction, validator, gap-fill & HITL review
├── harmonizer.py       # Multi-provider LLM client (Ollama/Gemini/OpenAI/Anthropic), 429 retry, JSON repair
├── planner.py          # Indication triage, dynamic Pydantic schema compiler, and plan cache
├── ocr.py              # Marker OCR client with automatic built-in pypdf fallback & markdown chunking
├── exporter.py         # Flattened multi-arm CSV/XLSX exporter & readout maturity ranking
├── mcp_server.py       # Zero-dependency MCP JSON-RPC 2.0 server (HTTP + stdio)
├── schemas.py          # Core Pydantic clinical data schemas
└── static/             # Vanilla HTML/CSS/JS Web Studio UI
scripts/
├── watch_studies.py    # Study watcher CLI
└── batch_extract.py    # Batch PDF extraction CLI
tests/
├── test_api.py
├── test_dynamic_extraction.py
└── test_watcher.py
```

---

## Local Development & Tests

```bash
uv sync
uv run pytest -v
uv run ruff check .
```
