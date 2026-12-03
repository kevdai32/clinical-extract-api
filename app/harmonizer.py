import asyncio
import logging
from typing import TypeVar

import httpx
from pydantic import BaseModel

from app.config import Settings
from app.ocr import chunk_markdown, select_chunks
from app.schemas import (
    CohortRecord,
    HarmonizedStudy,
    StudyBaselineExtraction,
    StudyEndpointsExtraction,
)

logger = logging.getLogger("clinical_extract_api")
T = TypeVar("T", bound=BaseModel)

BASELINE_PROMPT = """\
You are a clinical trial data extraction engine building an ML/statistical dataset.
Extract study metadata and ALL reported baseline demographic and clinical covariates into the JSON schema.

Rules:
- Report all percentages as 0-100 floats (e.g., 55 (61%) -> 61.0).
- For Age formatted as "median (IQR)" like "60 (53-67)", extract median_age_years=60.0, age_iqr_low=53.0, age_iqr_high=67.0.
- If Stage III and Stage IV are listed separately, sum their percentages for pct_stage_3_4.
- Indented rows belong to the header row directly above them (e.g., 0 and 1 under ECOG are pct_ecog_0 and pct_ecog_1).
- Normalize Lancet middle dots (60·0 -> 60.0).
- Leave a field null ONLY if it is genuinely absent from the text.
- ECOG rule: If ECOG 0 and ECOG 1 are reported separately, fill pct_ecog_0 and pct_ecog_1 and leave pct_ecog_0_1 null. If the paper ONLY reports a combined "ECOG 0-1" row, fill pct_ecog_0_1 and leave pct_ecog_0 and pct_ecog_1 null. NEVER copy a combined value into both pct_ecog_0 and pct_ecog_1.

Example input snippet:
Title: Phase 2 study of DrugX in relapsed follicular lymphoma
| Characteristic | All patients (n=100) |
| Age, years | 62 (54-70) |
| Sex | |
| Male | 58 (58%) |
| Female | 42 (42%) |
| Ethnicity | |
| White | 80 (80%) |
| Asian | 10 (10%) |
| ECOG performance status | |
| 0 | 60 (60%) |
| 1 | 40 (40%) |
| Ann Arbor stage | |
| III | 30 (30%) |
| IV | 45 (45%) |
| Bulky disease | 35 (35%) |
| Number of previous lines | 3 (2-4) |
| POD24 | 50 (50%) |

Example JSON output:
{
  "drug_name": "DrugX",
  "indication": "relapsed follicular lymphoma",
  "phase": "phase 2",
  "arm_name": "DrugX",
  "population": "overall / ITT",
  "covariates": {
    "n_enrolled": 100,
    "median_age_years": 62.0,
    "age_iqr_low": 54.0,
    "age_iqr_high": 70.0,
    "pct_male": 58.0,
    "pct_female": 42.0,
    "pct_white": 80.0,
    "pct_asian": 10.0,
    "pct_black": null,
    "pct_other_or_unknown_race": null,
    "pct_ecog_0": 60.0,
    "pct_ecog_1": 40.0,
    "pct_ecog_2_plus": null,
    "pct_stage_3_4": 75.0,
    "pct_bulky_disease": 35.0,
    "median_prior_lines": 3.0,
    "pct_pod24": 50.0,
    "pct_double_refractory": null
  }
}
"""

ENDPOINTS_PROMPT = """\
You are a clinical trial data extraction engine building an ML/statistical dataset.
Extract quantitative efficacy endpoints per treatment arm, assessment type, or explicitly reported subgroup.

Rules:
- Tag assessment_type as "IRC", "Investigator", or "Unspecified" for every CohortRecord.
- If a USER FOCUS QUERY specifies "Investigator" or "IRC" (or a specific subgroup), extract ONLY cohorts matching that query.
- If no query is given and both IRC and Investigator are reported, default to the primary assessment (usually IRC) unless distinct cohorts are needed.
- Always populate median_followup_months, orr_pct, cr_pct, median_pfs_months, median_os_months, and median_dor_months whenever reported.
- Do NOT extract adverse events or toxicities. Leave covariates as default nulls.

Example JSON output:
{
  "cohorts": [
    {
      "arm_name": "DrugX",
      "population": "overall / ITT",
      "assessment_type": "IRC",
      "is_subgroup": false,
      "endpoints": {
        "median_followup_months": 18.3,
        "orr_pct": {"value": 80.0, "n": 72, "total_n": 90, "ci_95_low": 70.3, "ci_95_high": 87.7, "source_quote": "objective response was 80.0% (72/90)"},
        "cr_pct": {"value": 60.0, "n": 54, "total_n": 90, "ci_95_low": 49.1, "ci_95_high": 70.2, "source_quote": "complete response was 60.0% (54/90)"},
        "median_pfs_months": {"value": 17.9, "n": null, "total_n": 90, "ci_95_low": 10.1, "ci_95_high": null, "source_quote": "median PFS was 17.9 months"},
        "median_os_months": null,
        "median_dor_months": {"value": 22.8, "n": null, "total_n": 72, "ci_95_low": 9.7, "ci_95_high": null, "source_quote": "median DoR was 22.8 months"}
      }
    }
  ]
}
"""
AE_PROMPT = """\
You are a clinical oncology safety extraction engine building an ML/statistical dataset.
Extract study-level safety summary metrics and individual treatment-emergent adverse events (TEAEs) into the JSON schema.

Rules:
- Report all percentages as 0-100 floats (e.g., 42% -> 42.0). Use 0.0 when a table explicitly reports 0; use null ONLY if not reported.
- If Grade 3 and Grade 4 are in separate columns, SUM their percentages into pct_grade_3_4 (e.g., Grade 3: 13% + Grade 4: 13% -> pct_grade_3_4 = 26.0).
- If an "Any grade" column is not shown, sum the counts across Grade 1-2, Grade 3, and Grade 4 for n_any_grade, and compute/extract pct_any_grade from the text or table.
- Merge wrapped OCR row names (e.g., "Neutropenia or decreased" + "neutrophil count" -> "Neutropenia or decreased neutrophil count").
- Extract study-level summary metrics (SAEs, discontinuations, treatment-related grade 5) from the Findings/Results prose.
- Populate source_quote with a short verbatim snippet from the table row or prose.

Example input snippet:
Safety was assessed in all 100 patients. Serious adverse events occurred in 45 (45%) patients. Adverse events led to treatment discontinuation in 5 (5%) patients. No treatment-related grade 5 adverse events occurred.
| Adverse event | Grade 1-2 | Grade 3 | Grade 4 |
| Cytokine release syndrome | 40 (40%) | 2 (2%) | 1 (1%) |
| Fatigue | 35 (35%) | 0 | 0 |
| Neutropenia or decreased | 4 (4%) | 12 (12%) | 10 (10%) |
| neutrophil count | | | |

Example JSON output:
{
  "arm_name": "DrugX",
  "safety": {
    "n_safety_evaluable": 100,
    "pct_any_grade_ae": null,
    "pct_grade_3_4_ae": null,
    "pct_sae": 45.0,
    "pct_ae_leading_to_discontinuation": 5.0,
    "n_treatment_related_grade_5": 0,
    "events": [
      {
        "term": "Cytokine release syndrome",
        "n_any_grade": 43,
        "pct_any_grade": 43.0,
        "pct_grade_1_2": 40.0,
        "pct_grade_3_4": 3.0,
        "source_quote": "Cytokine release syndrome | 40 (40%) | 2 (2%) | 1 (1%)"
      },
      {
        "term": "Fatigue",
        "n_any_grade": 35,
        "pct_any_grade": 35.0,
        "pct_grade_1_2": 35.0,
        "pct_grade_3_4": 0.0,
        "source_quote": "Fatigue | 35 (35%) | 0 | 0"
      },
      {
        "term": "Neutropenia or decreased neutrophil count",
        "n_any_grade": 26,
        "pct_any_grade": 26.0,
        "pct_grade_1_2": 4.0,
        "pct_grade_3_4": 22.0,
        "source_quote": "Neutropenia or decreased neutrophil count | 4 (4%) | 12 (12%) | 10 (10%)"
      }
    ]
  }
}
"""

async def _call_ollama_structured(
    system_prompt: str,
    user_prompt: str,
    schema_cls: type[T],
    settings: Settings,
) -> T:
    ollama_url = settings.llm_base_url.removesuffix("/v1").rstrip("/")
    payload = {
        "model": settings.model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "format": schema_cls.model_json_schema(),
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 16384},
    }
    async with httpx.AsyncClient(timeout=300.0) as client:
        resp = await client.post(f"{ollama_url}/api/chat", json=payload)
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
    return schema_cls.model_validate_json(content)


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

    # Ae
    ae_hits = select_chunks(
        chunks,
        query="adverse events grade 1-2 grade 3 grade 4 cytokine release syndrome neutropenia serious adverse events discontinuation table 3",
        max_chunks=max(2, max_chunks - 2),
    )
    ae_selected = [c for c in chunks if c in {chunks[0], *ae_hits}]    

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

    cohorts = endpoints_res.cohorts
    if cohorts:
        # Attach overall baseline covariates to the primary (non-subgroup, non-historical) cohort
        for cohort in cohorts:
            if not cohort.is_subgroup and "historical" not in cohort.arm_name.lower():
                cohort.covariates = baseline_res.covariates
                break
    else:
        cohorts = [
            CohortRecord(
                arm_name=baseline_res.arm_name,
                population=baseline_res.population,
                covariates=baseline_res.covariates,
            )
        ]

    return HarmonizedStudy(
        drug_name=baseline_res.drug_name,
        indication=baseline_res.indication,
        phase=baseline_res.phase,
        cohorts=cohorts,
    )