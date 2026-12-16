import asyncio
import hashlib
import json
import logging
import re
import time

import httpx
from pydantic import BaseModel, ValidationError

from app.config import (
    Settings,
    canonicalize_model_spec,
    load_runtime_llm_config,
    parse_model_spec,
)
from app.ocr import chunk_markdown, select_chunks
from app.schemas import (
    CohortRecord,
    HarmonizedStudy,
    StudyBaselineExtraction,
    StudyEndpointsExtraction,
)

logger = logging.getLogger("clinical_extract_api")

_OLLAMA_SEMAPHORES: dict[tuple[int, int], asyncio.Semaphore] = {}
_CLOUD_SEMAPHORES: dict[tuple[int, str], asyncio.Semaphore] = {}
_CLOUD_COOLDOWN_UNTIL: dict[str, float] = {}
_CLOUD_NEXT_SLOT_AT: dict[str, float] = {}
_CLOUD_PACING_SECONDS: dict[str, float] = {}
_CLOUD_RETRY_STATUSES = {429, 503, 529}


def _get_ollama_semaphore(max_concurrency: int) -> asyncio.Semaphore:
    """Return a per-event-loop semaphore so queued Ollama requests don't burn read timeouts."""
    loop_id = id(asyncio.get_running_loop())
    limit = max(1, max_concurrency)
    key = (loop_id, limit)
    sem = _OLLAMA_SEMAPHORES.get(key)
    if sem is None:
        sem = asyncio.Semaphore(limit)
        _OLLAMA_SEMAPHORES[key] = sem
    return sem


def _get_cloud_semaphore(provider: str, limit: int = 2) -> asyncio.Semaphore:
    """Cap per-provider concurrent cloud calls to avoid 4-way burst 429s on free-tier RPM limits."""
    loop_id = id(asyncio.get_running_loop())
    key = (loop_id, provider)
    sem = _CLOUD_SEMAPHORES.get(key)
    if sem is None:
        sem = asyncio.Semaphore(limit)
        _CLOUD_SEMAPHORES[key] = sem
    return sem


def _is_daily_quota_exhausted(resp: httpx.Response) -> bool:
    """Detect non-recoverable daily quota exhaustion vs transient per-minute RPM throttling."""
    text = (resp.text or "").lower()
    return any(
        marker in text
        for marker in (
            "generaterequestsperday",
            "requestsperday",
            "daily limit",
            "quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests",
            "per day",
        )
    ) and "per minute" not in text and "perminute" not in text


def _parse_retry_delay_seconds(resp: httpx.Response, attempt: int) -> float:
    """Extract wait duration from Retry-After header, Gemini RetryInfo JSON, or exponential backoff."""
    retry_after = (resp.headers.get("retry-after") or "").strip()
    if retry_after:
        try:
            return max(1.0, min(65.0, float(retry_after)))
        except ValueError:
            pass

    # Gemini returns {"error": {"details": [{"@type": "...RetryInfo", "retryDelay": "18s"}], "message": "Please retry in 18.4s"}}
    try:
        body = resp.json()
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict):
            for detail in err.get("details") or []:
                if isinstance(detail, dict) and detail.get("retryDelay"):
                    m = re.search(r"(\d+(?:\.\d+)?)", str(detail["retryDelay"]))
                    if m:
                        return max(1.0, min(65.0, float(m.group(1)) + 0.5))
            msg = str(err.get("message") or "")
            m = re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)\s*s", msg, re.IGNORECASE)
            if m:
                return max(1.0, min(65.0, float(m.group(1)) + 0.5))
    except ValueError:
        pass

    return min(60.0, 4.0 * (2**attempt))


async def _post_cloud_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    json_payload: dict,
    provider: str,
    max_retries: int = 5,
) -> httpx.Response:
    """POST to a cloud LLM API with per-provider concurrency cap, shared 429 cooldown, and adaptive pacing."""
    sem = _get_cloud_semaphore(provider)
    last_resp: httpx.Response | None = None

    for attempt in range(max_retries + 1):
        # Honor shared provider cooldown before even acquiring a slot
        now = time.monotonic()
        cooldown_wait = _CLOUD_COOLDOWN_UNTIL.get(provider, 0.0) - now
        if cooldown_wait > 0:
            await asyncio.sleep(cooldown_wait)

        async with sem:
            # Adaptive pacing once a provider has signaled 429 rate limits in this session
            pacing = _CLOUD_PACING_SECONDS.get(provider, 0.0)
            if pacing > 0:
                now2 = time.monotonic()
                slot_wait = _CLOUD_NEXT_SLOT_AT.get(provider, 0.0) - now2
                if slot_wait > 0:
                    await asyncio.sleep(slot_wait)
                _CLOUD_NEXT_SLOT_AT[provider] = time.monotonic() + pacing

            resp = await client.post(url, headers=headers, json=json_payload)
            last_resp = resp
            if resp.status_code not in _CLOUD_RETRY_STATUSES:
                return resp

            if resp.status_code == 429 and _is_daily_quota_exhausted(resp):
                raise RuntimeError(
                    f"{provider.upper()} daily free-tier quota exhausted (HTTP 429). "
                    "Switch to another model/provider or local Ollama in the top bar."
                )

            if attempt >= max_retries:
                return resp

            delay = _parse_retry_delay_seconds(resp, attempt)
            _CLOUD_COOLDOWN_UNTIL[provider] = max(_CLOUD_COOLDOWN_UNTIL.get(provider, 0.0), time.monotonic() + delay)
            # Enable gentle adaptive spacing (3s) so subsequent calls stay under free-tier RPM limits
            _CLOUD_PACING_SECONDS[provider] = max(_CLOUD_PACING_SECONDS.get(provider, 0.0), 3.0)
            logger.warning(
                "Cloud API %s rate-limited (HTTP %s); backing off %.1fs (retry %d/%d)",
                provider,
                resp.status_code,
                delay,
                attempt + 1,
                max_retries,
            )

    assert last_resp is not None
    return last_resp

BASELINE_PROMPT = """\
You are a clinical trial data extraction engine building an ML/statistical dataset.
Extract study metadata and ALL reported baseline demographic and clinical covariates for EVERY treatment arm or distinct study cohort reported in Table 1 / baseline text into the `arms` list.

Rules:
- Create ONE entry in `arms` for EACH treatment arm or study cohort column in Table 1 (e.g., Experimental Arm and Control/Placebo Arm in a 2-arm RCT; or all 4 columns such as "dMMR Pembrolizumab", "dMMR Placebo", "pMMR Pembrolizumab", "pMMR Placebo" in a multi-cohort RCT). For single-arm studies with an "All patients" / "Overall" column plus subgroup columns (e.g., by taxane, HR status, or prior therapy), ALWAYS include the "All patients" / "Overall" column FIRST with `population: "overall / ITT"`, and also include the subgroup columns with their exact subgroup names in `population`.
- Report all percentages as 0-100 floats (e.g., 55 (61%) -> 61.0, or `269 (19)` in an `n (%)` row -> 19.0; `<1` -> 0.5).
- For Age formatted as "median (IQR)" or "median (range)" like "60 (53-67)", extract median_age_years=60.0, age_iqr_low=53.0, age_iqr_high=67.0.
- Categorical age threshold (`pct_age_gte_65`): ALWAYS extract `pct_age_gte_65` whenever Table 1 or baseline text reports `Age >=65`, `Age >65`, `>=65 years`, or `>65, n (%)` (e.g., `>65, n (%): 269 (19)` -> `pct_age_gte_65: 19.0`). If a paper ONLY reports `<65` or `<=65` (e.g., `<65 years: 81%`) with no other age bins, compute `pct_age_gte_65 = round(100 - pct_under_65, 1)`.
- For the overall / ITT arm, if a requested covariate (such as HR-positive % or prior trastuzumab %) is reported either in the abstract/text OR as Table 1 subgroup column headers (e.g., `All patients (n=1436)`, `HR Positive (n=918)` -> 63.9%, `Prior trastuzumab Yes (n=400)` -> 27.9%), extract that overall percentage for the overall arm!
- If Stage III and Stage IV are listed separately, sum their percentages for pct_stage_3_4.
- Indented rows belong to the header row directly above them (e.g., 0 and 1 under ECOG are pct_ecog_0 and pct_ecog_1; `>65` under Age is `pct_age_gte_65`).
- Normalize Lancet/NEJM middle dots (60·0 -> 60.0) and OCR artifacts (`n ¼ 775` or `n [ 1436` means `n = 775` / `n = 1436`).
- Leave a field null ONLY if it is genuinely absent from the text.
- ECOG rule: If ECOG 0 and ECOG 1 are reported separately, fill pct_ecog_0 and pct_ecog_1 and leave pct_ecog_0_1 null. If the paper ONLY reports a combined "ECOG 0-1" or "0 or 1" row, fill pct_ecog_0_1 and leave pct_ecog_0 and pct_ecog_1 null. NEVER copy a combined value into both pct_ecog_0 and pct_ecog_1.

Example input snippet:
Title: Phase 3 trial of DrugX plus Chemo vs Placebo plus Chemo in 1L NSCLC
| Characteristic | DrugX + Chemo (n=200) | Placebo + Chemo (n=100) |
| Age, years | | |
| Median (range) | 63 (55-70) | 62 (54-69) |
| >=65, n (%) | 84 (42) | 38 (38) |
| Sex: Male | 120 (60%) | 58 (58%) |
| Female | 80 (40%) | 42 (42%) |
| ECOG performance status | | |
| 0 | 90 (45%) | 42 (42%) |
| 1 | 110 (55%) | 58 (58%) |

Example JSON output:
{
  "drug_name": "DrugX",
  "indication": "1L NSCLC",
  "phase": "phase 3",
  "arms": [
    {
      "arm_name": "DrugX + Chemo",
      "population": "overall / ITT",
      "covariates": {
        "n_enrolled": 200,
        "median_age_years": 63.0,
        "age_iqr_low": 55.0,
        "age_iqr_high": 70.0,
        "pct_age_gte_65": 42.0,
        "pct_male": 60.0,
        "pct_female": 40.0,
        "pct_ecog_0": 45.0,
        "pct_ecog_1": 55.0
      }
    },
    {
      "arm_name": "Placebo + Chemo",
      "population": "overall / ITT",
      "covariates": {
        "n_enrolled": 100,
        "median_age_years": 62.0,
        "age_iqr_low": 54.0,
        "age_iqr_high": 69.0,
        "pct_age_gte_65": 38.0,
        "pct_male": 58.0,
        "pct_female": 42.0,
        "pct_ecog_0": 42.0,
        "pct_ecog_1": 58.0
      }
    }
  ]
}
"""

ENDPOINTS_PROMPT = """\
You are a clinical trial data extraction engine building an ML/statistical dataset.
Extract quantitative efficacy endpoints per treatment arm, assessment type, or explicitly reported subgroup.

Rules:
- Create ONE CohortRecord per treatment arm (e.g., Experimental Arm AND Control/Placebo Arm in RCTs), plus separate entries with `is_subgroup=true` for explicitly requested or key biomarker subgroups.
- Always populate `n_patients` with the cohort/subgroup sample size N whenever reported in the table header, subgroup label, or text (e.g., "HR Positive (n=918)" -> n_patients=918).
- Tag assessment_type as "IRC", "Investigator", or "Unspecified" for every CohortRecord.
- If a USER FOCUS QUERY specifies "Investigator" or "IRC" (or a specific subgroup), extract ONLY cohorts matching that query.
- If no query is given and both IRC and Investigator are reported, default to the primary assessment (usually IRC) unless distinct cohorts are needed.
- Always populate median_followup_months, orr_pct, cr_pct, median_pfs_months, median_os_months, median_dor_months, and median_dfs_or_efs_months (for DFS, EFS, or rPFS trials) whenever reported.
- For randomized trials, ALWAYS extract comparative Hazard Ratios (`pfs_hr`, `os_hr`, `dfs_or_efs_hr`) with hr, ci_95_low, ci_95_high, p_value, comparator_arm, and source_quote on the experimental/active arm.
- Do NOT extract adverse events or toxicities.

Example JSON output:
{
  "cohorts": [
    {
      "arm_name": "DrugX + Chemo",
      "population": "overall / ITT",
      "n_patients": 200,
      "assessment_type": "IRC",
      "is_subgroup": false,
      "endpoints": {
        "median_followup_months": 18.3,
        "orr_pct": {"value": 60.0, "n": 120, "total_n": 200, "ci_95_low": 52.9, "ci_95_high": 66.8, "source_quote": "ORR was 60.0% (120/200)"},
        "cr_pct": null,
        "median_pfs_months": {"value": 9.0, "n": null, "total_n": 200, "ci_95_low": 8.1, "ci_95_high": 10.4, "source_quote": "median PFS was 9.0 months"},
        "pfs_hr": {"hr": 0.52, "ci_95_low": 0.43, "ci_95_high": 0.64, "p_value": 0.001, "comparator_arm": "Placebo + Chemo", "source_quote": "HR 0.52 (95% CI, 0.43 to 0.64; P<0.001)"},
        "median_os_months": {"value": 22.0, "n": null, "total_n": 200, "ci_95_low": 19.5, "ci_95_high": 25.2, "source_quote": "median OS was 22.0 months"},
        "os_hr": {"hr": 0.56, "ci_95_low": 0.45, "ci_95_high": 0.70, "p_value": 0.001, "comparator_arm": "Placebo + Chemo", "source_quote": "HR for death, 0.56; 95% CI, 0.45 to 0.70"},
        "median_dor_months": null,
        "median_dfs_or_efs_months": null,
        "dfs_or_efs_hr": null
      }
    },
    {
      "arm_name": "Placebo + Chemo",
      "population": "overall / ITT",
      "n_patients": 100,
      "assessment_type": "IRC",
      "is_subgroup": false,
      "endpoints": {
        "median_followup_months": 18.3,
        "orr_pct": {"value": 30.0, "n": 30, "total_n": 100, "ci_95_low": 21.2, "ci_95_high": 40.0, "source_quote": "ORR was 30.0% (30/100)"},
        "median_pfs_months": {"value": 4.9, "n": null, "total_n": 100, "ci_95_low": 4.7, "ci_95_high": 5.5, "source_quote": "median PFS was 4.9 months"},
        "median_os_months": {"value": 10.7, "n": null, "total_n": 100, "ci_95_low": 8.7, "ci_95_high": 13.6, "source_quote": "median OS was 10.7 months"}
      }
    }
  ]
}
"""
AE_PROMPT = """\
You are a clinical oncology safety extraction engine building an ML/statistical dataset.
Extract study-level safety summary metrics and individual treatment-emergent adverse events (TEAEs) for EVERY treatment arm or safety cohort into the `arms` list.

Rules:
- Create ONE entry in `arms` for EACH treatment arm in the safety table (e.g., Experimental Arm and Control/Placebo Arm in RCTs; or 1 entry for single-arm trials).
- Report all percentages as 0-100 floats (e.g., 42% -> 42.0). Use 0.0 when a table explicitly reports 0; use null ONLY if not reported.
- If Grade 3 and Grade 4 (or Grade 3-5) are in separate columns, SUM Grade 3 + Grade 4 percentages into pct_grade_3_4 (or use Grade >=3 if only Grade >=3 is reported).
- If an "Any grade" column is not shown, sum counts across Grade 1-2, Grade 3, and Grade 4 for n_any_grade, and compute/extract pct_any_grade from the text or table.
- Merge wrapped OCR row names (e.g., "Neutropenia or decreased" + "neutrophil count" -> "Neutropenia or decreased neutrophil count").
- Extract arm-level summary metrics (SAEs, discontinuations, treatment-related grade 5) from the safety prose or table header.
- Populate source_quote with a short verbatim snippet from the table row or prose.

Example JSON output:
{
  "arms": [
    {
      "arm_name": "DrugX",
      "population": "safety population",
      "safety": {
        "n_safety_evaluable": 100,
        "pct_any_grade_ae": 98.0,
        "pct_grade_3_4_ae": 52.0,
        "pct_sae": 45.0,
        "pct_ae_leading_to_discontinuation": 5.0,
        "n_treatment_related_grade_5": 0,
        "events": [
          {
            "term": "Fatigue",
            "n_any_grade": 35,
            "pct_any_grade": 35.0,
            "pct_grade_1_2": 35.0,
            "pct_grade_3_4": 0.0,
            "source_quote": "Fatigue | 35 (35%) | 0 | 0"
          }
        ]
      }
    }
  ]
}
"""
METADATA_PROMPT = """\
You are a clinical trial metadata and dosing extraction engine building an ML/pharmacometrics dataset.
Extract trial identifiers, recruitment/cutoff dates, line of therapy, study design, readout maturity/type, and dosing regimen details.

Rules:
- Format dates as YYYY-MM-DD when the day is given, or YYYY-MM if only month and year are given.
- Extract the ClinicalTrials.gov identifier exactly as "NCT########" (e.g., "NCT02500407").
- Classify `readout_type` as one of:
  - "primary_analysis": primary endpoint analysis (e.g., primary PFS or primary ORR readout)
  - "interim_analysis": planned interim analysis (e.g., first/second interim OS or interim PFS)
  - "updated_followup": updated efficacy/safety follow-up (e.g., 3-year or 5-year update)
  - "final_os_analysis": prespecified final overall survival analysis
  - "end_of_study": end-of-study / long-term final closeout analysis (e.g., 8-year end-of-study follow-up)
  - "subgroup_or_exploratory": post-hoc, biomarker, regional, or subpopulation analysis rather than the main trial readout
  - "unspecified": cannot be determined from the text
- Populate `readout_label` with a concise label describing the readout (e.g., "Primary PFS analysis", "Final OS analysis (50-mo median follow-up)", "End-of-study 8-year analysis").
- Extract `publication_year` as a 4-digit integer if stated in the header/citation.
- Normalize route to standard abbreviations ("IV", "SC", "PO", "IV/SC") when possible.
- For step-up dosing, set is_step_up_dosing = true and capture the full step-up sequence in dose_amount.
- Leave any unreported field as null. Do NOT guess.

Example input snippet:
Published 2022. In this single-arm, multicentre, phase 2 study (NCT01234567; TRIAL-01), we report the primary analysis in adults with relapsed/refractory DLBCL after >=2 prior lines of therapy enrolled between May 1, 2019 and Sept 30, 2020 (data cutoff Aug 27, 2021). Funded by Acme Pharma. Intravenous DrugX was given in 21-day cycles with cycle 1 step-up dosing (1 mg day 1, 2 mg day 8, 60 mg day 15), 60 mg on cycle 2 day 1, and 30 mg on day 1 of cycle 3 onwards for 8 cycles (or up to 17 cycles if PR/SD).

Example JSON output:
{
  "metadata": {
    "nct_id": "NCT01234567",
    "trial_name": "TRIAL-01",
    "study_design": "single-arm, multicentre",
    "phase": "phase 2",
    "indication": "relapsed or refractory DLBCL",
    "line_of_therapy": "3L+ (>=2 prior lines)",
    "recruitment_start_date": "2019-05-01",
    "recruitment_end_date": "2020-09-30",
    "data_cutoff_date": "2021-08-27",
    "sponsor": "Acme Pharma",
    "readout_type": "primary_analysis",
    "readout_label": "Primary analysis",
    "publication_year": 2022
  },
  "regimen": {
    "drug_name": "DrugX",
    "route": "IV",
    "dose_amount": "1 mg (C1D1), 2 mg (C1D8), 60 mg (C1D15, C2D1), 30 mg (C3+ D1)",
    "schedule": "21-day cycles (Q3W)",
    "cycle_length_days": 21,
    "is_step_up_dosing": true,
    "treatment_duration": "8 cycles (up to 17 cycles if PR/SD)",
    "source_quote": "Intravenous DrugX was given in 21-day cycles with cycle 1 step-up dosing (1 mg day 1, 2 mg day 8, 60 mg day 15)..."
  }
}
"""

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    m = _JSON_FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    if text and not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return text


def _escape_control_chars_in_json_strings(text: str) -> str:
    """Escape raw newlines/tabs inside double-quoted JSON strings so json.loads succeeds."""
    out: list[str] = []
    in_str = False
    escaped = False
    for ch in text:
        if in_str:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    return "".join(out)


def _repair_json_text(raw: str) -> str:
    """Apply safe deterministic repairs for common LLM JSON syntax glitches."""
    text = _strip_json_fences(raw)
    text = _escape_control_chars_in_json_strings(text)
    # Remove trailing commas before closing } or ]
    text = re.sub(r",\s*([}\]])", r"\1", text)
    # Insert missing commas between adjacent objects/arrays (e.g. `}{` or `][`)
    text = re.sub(r"}\s*{", "},{", text)
    text = re.sub(r"]\s*\[", "],[", text)

    # Iteratively fix localized syntax errors (missing comma between fields or unescaped inner quote)
    for _ in range(8):
        try:
            json.loads(text)
            return text
        except json.JSONDecodeError as exc:
            pos = exc.pos
            if pos <= 0 or pos >= len(text):
                break
            if "Expecting ',' delimiter" in exc.msg:
                # Case 1: missing comma right before `"next_key":` after a primitive/string/closing bracket
                before = text[:pos].rstrip()
                after = text[pos:].lstrip()
                if before and before[-1] in ('"', "}", "]", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "e", "l"):
                    if after.startswith('"') and re.match(r'^"[^"\n]{1,80}"\s*:', after):
                        text = text[:pos] + "," + text[pos:]
                        continue
                    # Case 2: unescaped double quote inside a string value — escape the preceding `"`
                    prev_q = text.rfind('"', 0, pos)
                    if prev_q > 0 and text[prev_q - 1] != "\\":
                        text = text[:prev_q] + '\\"' + text[prev_q + 1 :]
                        continue
            elif "Extra data" in exc.msg:
                text = text[:pos].rstrip()
                continue
            break

    # If unbalanced trailing `}` or `]` remains, trim extras until balanced
    while text and text[-1] in ("}", "]"):
        try:
            json.loads(text)
            return text
        except json.JSONDecodeError:
            candidate = text[:-1].rstrip()
            if not candidate:
                break
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                text = candidate
    return text


def _validate_structured_json[T: BaseModel](content: str, schema_cls: type[T]) -> T:
    """Validate LLM output against `schema_cls`, applying deterministic JSON repair if needed."""
    cleaned = _strip_json_fences(content)
    try:
        return schema_cls.model_validate_json(cleaned)
    except ValidationError:
        repaired = _repair_json_text(cleaned)
        if repaired != cleaned:
            return schema_cls.model_validate_json(repaired)
        raise


def _schema_system_prompt(system_prompt: str, schema_cls: type[BaseModel]) -> str:
    schema_str = json.dumps(schema_cls.model_json_schema(), separators=(",", ":"))
    return (
        f"{system_prompt.rstrip()}\n\n"
        "OUTPUT FORMAT REQUIREMENT:\n"
        "Return ONLY a single valid JSON object (no markdown fences, no commentary) matching this exact JSON Schema:\n"
        f"{schema_str}"
    )


async def _fetch_llm_json_text(
    system_prompt: str,
    user_prompt: str,
    schema_cls: type[BaseModel],
    settings: Settings,
    *,
    provider: str,
    target_model: str,
    keep_alive: str | int | None = None,
    num_ctx: int = 16384,
    num_predict: int | None = None,
) -> str:
    timeout = httpx.Timeout(settings.llm_timeout_seconds, connect=15.0)

    if provider == "gemini":
        api_key = (settings.gemini_api_key or "").strip()
        if not api_key:
            raise RuntimeError("Gemini API key is not configured. Add your Gemini API key in Model & API Settings.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": _schema_system_prompt(system_prompt, schema_cls)}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
            },
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await _post_cloud_with_retry(
                client,
                url,
                headers={"x-goog-api-key": api_key},
                json_payload=payload,
                provider="gemini",
            )
            resp.raise_for_status()
            data = resp.json()
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        answer_parts = [str(p.get("text") or "") for p in parts if not p.get("thought")]
        return "".join(answer_parts) if answer_parts else "".join(str(p.get("text") or "") for p in parts)

    if provider in {"openai", "openai_compatible"}:
        if provider == "openai":
            base_url = "https://api.openai.com/v1"
            api_key = (settings.openai_api_key or "").strip()
            if not api_key:
                raise RuntimeError("OpenAI API key is not configured. Add your OpenAI API key in Model & API Settings.")
        else:
            base_url = (settings.custom_openai_base_url or "").strip().rstrip("/")
            api_key = (settings.custom_openai_api_key or "").strip()
            if not base_url:
                raise RuntimeError("Custom OpenAI-compatible Base URL is not configured in Model & API Settings.")
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": target_model,
            "messages": [
                {"role": "system", "content": _schema_system_prompt(system_prompt, schema_cls)},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0,
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await _post_cloud_with_retry(
                client,
                f"{base_url}/chat/completions",
                headers=headers,
                json_payload=payload,
                provider=provider,
            )
            if resp.status_code == 400 and "temperature" in resp.text.lower():
                payload_no_temp = {k: v for k, v in payload.items() if k != "temperature"}
                resp = await _post_cloud_with_retry(
                    client,
                    f"{base_url}/chat/completions",
                    headers=headers,
                    json_payload=payload_no_temp,
                    provider=provider,
                )
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"] or "")

    if provider == "anthropic":
        api_key = (settings.anthropic_api_key or "").strip()
        if not api_key:
            raise RuntimeError("Anthropic API key is not configured. Add your Anthropic API key in Model & API Settings.")
        payload = {
            "model": target_model,
            "max_tokens": 8192,
            "temperature": 0,
            "system": _schema_system_prompt(system_prompt, schema_cls),
            "messages": [{"role": "user", "content": user_prompt}],
        }
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await _post_cloud_with_retry(
                client,
                "https://api.anthropic.com/v1/messages",
                headers=headers,
                json_payload=payload,
                provider="anthropic",
            )
            resp.raise_for_status()
            blocks = resp.json().get("content") or []
            return "".join(str(b.get("text") or "") for b in blocks if b.get("type") == "text")

    # Default: local Ollama
    ollama_url = settings.llm_base_url.removesuffix("/v1").rstrip("/")
    options: dict = {"temperature": 0, "num_ctx": num_ctx}
    if num_predict is not None:
        options["num_predict"] = num_predict
    payload = {
        "model": target_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "format": schema_cls.model_json_schema(),
        "stream": False,
        "think": False,
        "options": options,
    }
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive
    sem = _get_ollama_semaphore(settings.llm_max_concurrency)
    try:
        async with sem, httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{ollama_url}/api/chat", json=payload)
            if resp.status_code == 400 and "think" in resp.text.lower():
                # Models like gpt-oss expect "low" rather than boolean false; try "low" before omitting "think"
                payload_low = {**payload, "think": "low"}
                resp = await client.post(f"{ollama_url}/api/chat", json=payload_low)
                if resp.status_code == 400 and "think" in resp.text.lower():
                    payload_no_think = {k: v for k, v in payload.items() if k != "think"}
                    resp = await client.post(f"{ollama_url}/api/chat", json=payload_no_think)
            resp.raise_for_status()
            return str(resp.json()["message"]["content"] or "")
    except httpx.ConnectError as exc:
        raise RuntimeError(f"Cannot connect to Ollama at {ollama_url} — is Ollama running?") from exc


async def _call_ollama_structured[T: BaseModel](
    system_prompt: str,
    user_prompt: str,
    schema_cls: type[T],
    settings: Settings,
    model_name: str | None = None,
    keep_alive: str | int | None = None,
    num_ctx: int = 16384,
    num_predict: int | None = None,
) -> T:
    """Invoke the active (or specified) LLM provider, repair minor JSON glitches, and retry once on invalid JSON."""
    provider, target_model = parse_model_spec(model_name, settings)
    current_prompt = user_prompt

    for attempt in range(2):
        content = await _fetch_llm_json_text(
            system_prompt,
            current_prompt,
            schema_cls,
            settings,
            provider=provider,
            target_model=target_model,
            keep_alive=keep_alive,
            num_ctx=num_ctx,
            num_predict=num_predict,
        )
        try:
            return _validate_structured_json(content, schema_cls)
        except ValidationError as exc:
            if attempt == 1:
                raise
            logger.warning(
                "Malformed JSON for %s from %s/%s (%s); retrying once with strict JSON reminder.",
                schema_cls.__name__,
                provider,
                target_model,
                str(exc).splitlines()[0][:140],
            )
            current_prompt = (
                f"{user_prompt}\n\n"
                "CRITICAL JSON REMINDER: Your previous output had a JSON syntax error. "
                "Return ONE strictly valid JSON object matching the schema. "
                "Escape any double quotes inside string values, keep `source_quote` concise (<= 100 chars), "
                "and do not emit trailing commas or extra closing braces."
            )

    raise RuntimeError(f"Failed to produce valid JSON for {schema_cls.__name__}")


async def unload_ollama_model(model_name: str, settings: Settings) -> None:
    """Explicitly unload an Ollama model from memory (keep_alive=0) before loading the next judge."""
    provider, target_model = parse_model_spec(model_name, settings)
    if provider != "ollama":
        return
    ollama_url = settings.llm_base_url.removesuffix("/v1").rstrip("/")
    payload = {"model": target_model, "messages": [], "keep_alive": 0}
    sem = _get_ollama_semaphore(settings.llm_max_concurrency)
    try:
        async with sem, httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
            await client.post(f"{ollama_url}/api/chat", json=payload)
    except httpx.HTTPError as exc:
        logger.debug("Ignoring non-fatal Ollama unload error for %s: %s", target_model, exc)


async def harmonize_study(
    markdown: str,
    settings: Settings,
    query: str | None = None,
    max_chunks: int = 5,
) -> HarmonizedStudy:
    chunks = chunk_markdown(markdown, max_chars=4500)
    if not chunks:
        raise ValueError("No chunks produced from markdown")

    # Bucket 1: Title/Summary + Table 1 (Baseline demographics & disease characteristics)
    baseline_hits = select_chunks(
        chunks,
        query="baseline characteristics age male female white asian black ethnicity ECOG Ann Arbor stage bulky POD24 refractory previous lines",
        max_chunks=max(2, max_chunks - 2),
    )
    baseline_selected = [c for c in chunks if c in {chunks[0], *baseline_hits}]

    # Bucket 2: Summary + Efficacy results
    efficacy_hits = select_chunks(
        chunks,
        query=query
        or "complete response objective response progression-free survival duration of response overall survival median follow-up",
        max_chunks=max(2, max_chunks - 2),
    )
    efficacy_selected = [c for c in chunks if c in {chunks[0], *efficacy_hits}]

    logger.info(
        "Baseline chunks: %s | Efficacy chunks: %s",
        [c.splitlines()[0][:40] for c in baseline_selected],
        [c.splitlines()[0][:40] for c in efficacy_selected],
    )

    baseline_prompt = "Extract study metadata and baseline covariates:\n\n" + "\n\n---\n\n".join(baseline_selected)
    efficacy_prompt = "Extract efficacy endpoints:\n\n" + "\n\n---\n\n".join(efficacy_selected)
    if query:
        efficacy_prompt = f"USER FOCUS QUERY: {query}\n\n" + efficacy_prompt

    baseline_res, endpoints_res = await asyncio.gather(
        _call_ollama_structured(BASELINE_PROMPT, baseline_prompt, StudyBaselineExtraction, settings),
        _call_ollama_structured(ENDPOINTS_PROMPT, efficacy_prompt, StudyEndpointsExtraction, settings),
    )

    cohorts = [
        CohortRecord(
            arm_name=c.arm_name,
            population=c.population,
            assessment_type=c.assessment_type,
            is_subgroup=c.is_subgroup,
            endpoints=c.endpoints,
        )
        for c in endpoints_res.cohorts
    ]
    if cohorts:
        # Attach overall baseline covariates to matching non-subgroup cohorts
        for i, cohort in enumerate(cohorts):
            if not cohort.is_subgroup and "historical" not in cohort.arm_name.lower() and baseline_res.arms:
                matched = next(
                    (a for a in baseline_res.arms if a.arm_name.lower() == cohort.arm_name.lower()),
                    baseline_res.arms[i] if i < len(baseline_res.arms) else baseline_res.arms[0],
                )
                cohort.covariates = matched.covariates
    else:
        cohorts = [
            CohortRecord(
                arm_name=arm.arm_name,
                population=arm.population,
                covariates=arm.covariates,
            )
            for arm in baseline_res.arms
        ]

    return HarmonizedStudy(
        drug_name=baseline_res.drug_name,
        indication=baseline_res.indication,
        phase=baseline_res.phase,
        cohorts=cohorts,
    )


_MODEL_DISCOVERY_CACHE: dict[tuple[str, str], tuple[float, list[dict[str, str]]]] = {}
_MODEL_DISCOVERY_TTL_SECONDS = 60.0
_OPENAI_NON_CHAT_PREFIXES = (
    "text-embedding",
    "whisper",
    "tts-",
    "dall-e",
    "omni-moderation",
    "text-moderation",
    "babbage",
    "davinci",
    "gpt-image",
    "sora",
)


def clear_model_discovery_cache() -> None:
    """Clear cached cloud provider model lists and rate-limit cooldowns (called when API keys change)."""
    _MODEL_DISCOVERY_CACHE.clear()
    _CLOUD_COOLDOWN_UNTIL.clear()
    _CLOUD_NEXT_SLOT_AT.clear()
    _CLOUD_PACING_SECONDS.clear()


def _cache_fingerprint(secret: str | None, extra: str = "") -> str:
    raw = f"{(secret or '').strip()}|{extra.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


async def _fetch_cloud_provider_models(provider: str, settings: Settings) -> tuple[list[dict[str, str]], str | None]:
    """Query a configured cloud provider's live /models endpoint (no hardcoded presets)."""
    now = time.monotonic()

    if provider == "gemini":
        api_key = (settings.gemini_api_key or "").strip()
        if not api_key:
            return [], None
        cache_key = ("gemini", _cache_fingerprint(api_key))
        cached = _MODEL_DISCOVERY_CACHE.get(cache_key)
        if cached and now - cached[0] < _MODEL_DISCOVERY_TTL_SECONDS:
            return list(cached[1]), None
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    "https://generativelanguage.googleapis.com/v1beta/models?pageSize=100",
                    headers={"x-goog-api-key": api_key},
                )
                resp.raise_for_status()
                items: list[dict[str, str]] = []
                for m in resp.json().get("models") or []:
                    methods = m.get("supportedGenerationMethods") or []
                    if "generateContent" not in methods:
                        continue
                    mid = str(m.get("name") or "").removeprefix("models/").strip()
                    if not mid:
                        continue
                    display = str(m.get("displayName") or "").strip()
                    label = f"{display} ({mid})" if display and display.lower() != mid.lower() else mid
                    items.append({"id": f"gemini/{mid}", "label": label, "provider": "gemini", "source": "api"})
                _MODEL_DISCOVERY_CACHE[cache_key] = (now, items)
                return list(items), None
        except Exception as exc:  # noqa: BLE001
            return [], f"{type(exc).__name__}: {exc}"

    if provider == "openai":
        api_key = (settings.openai_api_key or "").strip()
        if not api_key:
            return [], None
        cache_key = ("openai", _cache_fingerprint(api_key))
        cached = _MODEL_DISCOVERY_CACHE.get(cache_key)
        if cached and now - cached[0] < _MODEL_DISCOVERY_TTL_SECONDS:
            return list(cached[1]), None
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    "https://api.openai.com/v1/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                resp.raise_for_status()
                items = []
                for m in sorted(
                    resp.json().get("data") or [],
                    key=lambda x: int(x.get("created") or 0),
                    reverse=True,
                ):
                    mid = str(m.get("id") or "").strip()
                    if not mid or mid.lower().startswith(_OPENAI_NON_CHAT_PREFIXES):
                        continue
                    items.append({"id": f"openai/{mid}", "label": mid, "provider": "openai", "source": "api"})
                _MODEL_DISCOVERY_CACHE[cache_key] = (now, items)
                return list(items), None
        except Exception as exc:  # noqa: BLE001
            return [], f"{type(exc).__name__}: {exc}"

    if provider == "anthropic":
        api_key = (settings.anthropic_api_key or "").strip()
        if not api_key:
            return [], None
        cache_key = ("anthropic", _cache_fingerprint(api_key))
        cached = _MODEL_DISCOVERY_CACHE.get(cache_key)
        if cached and now - cached[0] < _MODEL_DISCOVERY_TTL_SECONDS:
            return list(cached[1]), None
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    "https://api.anthropic.com/v1/models?limit=100",
                    headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                )
                resp.raise_for_status()
                items = []
                for m in resp.json().get("data") or []:
                    mid = str(m.get("id") or "").strip()
                    if not mid:
                        continue
                    display = str(m.get("display_name") or "").strip()
                    label = f"{display} ({mid})" if display and display.lower() != mid.lower() else mid
                    items.append({"id": f"anthropic/{mid}", "label": label, "provider": "anthropic", "source": "api"})
                _MODEL_DISCOVERY_CACHE[cache_key] = (now, items)
                return list(items), None
        except Exception as exc:  # noqa: BLE001
            return [], f"{type(exc).__name__}: {exc}"

    if provider == "openai_compatible":
        base_url = (settings.custom_openai_base_url or "").strip().rstrip("/")
        if not base_url:
            return [], None
        api_key = (settings.custom_openai_api_key or "").strip()
        cache_key = ("openai_compatible", _cache_fingerprint(api_key, base_url))
        cached = _MODEL_DISCOVERY_CACHE.get(cache_key)
        if cached and now - cached[0] < _MODEL_DISCOVERY_TTL_SECONDS:
            return list(cached[1]), None
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{base_url}/models", headers=headers)
                resp.raise_for_status()
                items = []
                for m in resp.json().get("data") or []:
                    mid = str(m.get("id") or "").strip()
                    if not mid:
                        continue
                    items.append(
                        {"id": f"custom/{mid}", "label": mid, "provider": "openai_compatible", "source": "api"}
                    )
                _MODEL_DISCOVERY_CACHE[cache_key] = (now, items)
                return list(items), None
        except Exception as exc:  # noqa: BLE001
            return [], f"{type(exc).__name__}: {exc}"

    return [], None


async def discover_provider_models(settings: Settings) -> tuple[dict[str, list[dict[str, str]]], dict[str, str]]:
    """Dynamically fetch models from configured cloud APIs and merge user-specified saved models."""
    providers = ("gemini", "openai", "anthropic", "openai_compatible")
    results = await asyncio.gather(*(_fetch_cloud_provider_models(p, settings) for p in providers))

    discovered: dict[str, list[dict[str, str]]] = {}
    errors: dict[str, str] = {}
    for prov, (items, err) in zip(providers, results, strict=True):
        if items:
            discovered[prov] = items
        if err:
            errors[prov] = err

    # Merge user-specified models (saved_models, legacy custom_model_name, active cloud model) at the top
    rt = load_runtime_llm_config(settings.llm_config_path)
    user_specs: list[str] = []
    if rt:
        user_specs.extend(rt.saved_models or [])
        if rt.custom_model_name:
            user_specs.append(f"custom/{rt.custom_model_name}")
    active_prov, active_raw = parse_model_spec(settings.model_name, settings)
    if active_prov != "ollama" and active_raw:
        prefix = "custom" if active_prov == "openai_compatible" else active_prov
        user_specs.append(f"{prefix}/{active_raw}")

    for raw_spec in user_specs:
        spec = canonicalize_model_spec(raw_spec, default_provider=settings.llm_provider)
        if not spec:
            continue
        prov, raw_name = parse_model_spec(spec, settings)
        if prov == "ollama":
            continue
        bucket = discovered.setdefault(prov, [])
        if not any(it["id"].lower() == spec.lower() for it in bucket):
            bucket.insert(0, {"id": spec, "label": raw_name, "provider": prov, "source": "user"})

    return discovered, errors
