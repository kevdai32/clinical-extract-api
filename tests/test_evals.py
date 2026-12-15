"""Unit tests for the Clinical Extract Studio evaluation harness and offline Stage-0 benchmark."""

from __future__ import annotations

import asyncio

from evals.run_evals import (
    DEFAULT_CACHE_PATH,
    DEFAULT_EXTRACTION_PATH,
    DEFAULT_SCREENING_PATH,
    format_markdown_report,
    load_jsonl,
    run_offline_benchmark,
)
from evals.scoring import (
    estimate_cost_usd,
    score_extraction_dataset,
    score_screening,
    values_match,
)


def test_numeric_tolerance_and_hallucination_scoring():
    assert values_match("median_pfs_months", 18.7, 18.8) is True
    assert values_match("median_pfs_months", 18.7, 19.5) is False
    assert values_match("pfs_hr", 0.68, 0.69) is True
    assert values_match("pfs_hr", 0.68, 0.75) is False
    assert values_match("n_enrolled", 402, 402) is True
    assert values_match("n_enrolled", 402, 403) is False
    assert values_match("nct_id", "NCT00567190", "nct00567190") is True

    gold = [
        {
            "id": "T1",
            "source_markdown": "Enrolled 402 patients. Median PFS was 18.7 months (HR 0.68). OS was immature.",
            "gold_fields": {
                "n_enrolled": 402,
                "median_pfs_months": 18.7,
                "pfs_hr": 0.68,
                "median_os_months": None,
            },
        }
    ]
    preds = {
        "T1": {
            "n_enrolled": 402,
            "median_pfs_months": 18.8,  # within +-0.2 tolerance
            "pfs_hr": 0.99,  # ungrounded hallucinated number
            "median_os_months": 55.0,  # hallucinated value for null gold field
        }
    }
    scored = score_extraction_dataset(gold, preds)
    assert scored["overall"]["matched"] == 2
    assert scored["overall"]["gold_non_null"] == 3
    assert scored["overall"]["hallucination_rate"] == 0.5  # 2 of 4 predicted non-null fields hallucinated

    assert estimate_cost_usd("ollama/qwen3.6:35b-a3b", 100_000, 10_000) == 0.0
    assert estimate_cost_usd("gemini/gemini-2.5-flash", 1_000_000, 1_000_000) == 0.75


def test_screening_metrics_calculation():
    gold = [
        {"id": "1", "expected_relevant": True},
        {"id": "2", "expected_relevant": True},
        {"id": "3", "expected_relevant": False},
        {"id": "4", "expected_relevant": False},
    ]
    m = score_screening(gold, {"1": True, "2": False, "3": True, "4": False})
    assert m.tp == 1 and m.fn == 1 and m.fp == 1 and m.tn == 1
    assert m.precision == 0.5 and m.recall == 0.5 and m.f1 == 0.5


def test_offline_her2_eval_benchmark_stage0_recall_and_cached_gate():
    """Verify real Stage-0 maintains 100% recall across all 22 published 1L HER2+ trials while blocking hard negatives."""
    screening_gold = load_jsonl(DEFAULT_SCREENING_PATH)
    extraction_gold = load_jsonl(DEFAULT_EXTRACTION_PATH)
    assert len(screening_gold) == 40
    assert sum(1 for r in screening_gold if r["expected_relevant"]) == 22
    assert len(extraction_gold) == 10

    report = asyncio.run(run_offline_benchmark(screening_gold, extraction_gold, DEFAULT_CACHE_PATH))
    # Stage-0 MUST keep 100% of all 22 real 1L HER2+ mBC trials (zero false drops!) while blocking >= 55% of hard negatives
    assert report["stage0_screening"]["recall"] == 1.0, f"Stage-0 missed: {report['stage0_screening']['missed_ids']}"
    assert report["stage0_screening"]["tn"] >= 10
    assert report["full_screening"]["f1"] >= 0.95
    assert report["extraction"]["overall"]["accuracy"] >= 0.95
    assert report["extraction"]["overall"]["hallucination_rate"] <= 0.05

    md = format_markdown_report(report)
    assert "Stage-0 Only" in md
    assert "Structured Extraction" in md
