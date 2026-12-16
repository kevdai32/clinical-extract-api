"""CLI evaluation runner for Clinical Extract Studio (offline CI regression gate + live model benchmarking).

Usage:
  Offline (CI / zero LLM calls, runs real Stage-0 + cached LLM snapshot):
    uv run python -m evals.run_evals --mode offline

  Live benchmark against local Ollama or cloud API:
    uv run python -m evals.run_evals --mode live --model ollama/qwen3.6:35b-a3b --save-snapshot evals/cached_predictions/qwen36_live.json
    uv run python -m evals.run_evals --mode live --model gemini/gemini-2.5-flash --save-snapshot evals/cached_predictions/gemini25_live.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.graph import extraction_graph
from app.schemas import HarmonizedStudy
from app.semantic_router import route_study_types
from app.watcher.models import _CandidateStudy
from app.watcher.screening import score_and_prefilter_candidates, screen_candidate_study
from evals.scoring import (
    estimate_cost_usd,
    score_extraction_dataset,
    score_screening,
)

EVALS_DIR = Path(__file__).parent
DEFAULT_SCREENING_PATH = EVALS_DIR / "datasets" / "her2_1l_screening.jsonl"
DEFAULT_EXTRACTION_PATH = EVALS_DIR / "datasets" / "her2_1l_extraction.jsonl"
DEFAULT_CACHE_PATH = EVALS_DIR / "cached_predictions" / "reference_run.json"
TARGET_INDICATION = "first-line HER2-positive metastatic breast cancer"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if cleaned:
            rows.append(json.loads(cleaned))
    return rows


def _to_candidate(item: dict[str, Any]) -> _CandidateStudy:
    return _CandidateStudy(
        dedup_key=f"eval:{item['id']}",
        source=item.get("source", "pubmed"),
        external_id=str(item["id"]),
        title=item.get("title"),
        pub_date=item.get("pub_date"),
        nct_id=item.get("nct_id"),
        trial_name=item.get("trial_name"),
        abstract=item.get("abstract"),
    )


async def evaluate_stage0_live(
    screening_gold: list[dict[str, Any]],
    settings: Settings,
) -> tuple[dict[str, bool], dict[str, Any]]:
    """Run the real Stage-0 pre-filter (biomarker/stage/supportive-care/TF-IDF + semantic router) offline."""
    cands = [_to_candidate(item) for item in screening_gold]
    t0 = time.perf_counter()
    survivors, rejected = score_and_prefilter_candidates(
        cands,
        target_indication=TARGET_INDICATION,
        clinical_trials_only=True,
        min_tfidf_score=0.05,
    )
    rejected_ids = {r.external_id for r in rejected}

    # Also run Stage-0b semantic study-type router (lexical fallback in offline CI, dense if Ollama/cloud configured)
    routable = [c for c in survivors if c.source in {"pubmed", "europe_pmc"} and not c.nct_id]
    router_backend = "skipped"
    if routable:
        texts = [f"{c.title or ''} {c.abstract or ''}"[:1500] for c in routable]
        decisions, router_backend = await route_study_types(texts, settings)
        for cand, dec in zip(routable, decisions, strict=True):
            if dec.should_reject:
                rejected_ids.add(cand.external_id)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    # Stage-0 prediction: True = passed to Stage-1 judges, False = blocked at Stage-0
    stage0_preds = {str(item["id"]): (str(item["id"]) not in rejected_ids) for item in screening_gold}
    metrics = score_screening(screening_gold, stage0_preds).to_dict()
    metrics["blocked_count"] = len(rejected_ids)
    metrics["sent_to_judges"] = len(screening_gold) - len(rejected_ids)
    metrics["router_backend"] = router_backend
    metrics["latency_ms"] = elapsed_ms
    return stage0_preds, metrics


def _study_to_eval_fields(study: HarmonizedStudy) -> dict[str, Any]:
    """Project a HarmonizedStudy onto the canonical flat benchmark fields (first primary arm)."""
    meta = study.metadata
    non_sub = [c for c in study.cohorts if not c.is_subgroup]
    primary = non_sub[0] if non_sub else (study.cohorts[0] if study.cohorts else None)

    ae_any: float | None = None
    ae_g34: float | None = None
    if primary and primary.safety and primary.safety.events:
        any_vals = [e.pct_any_grade for e in primary.safety.events if e.pct_any_grade is not None]
        g34_vals = [e.pct_grade_3_4 for e in primary.safety.events if e.pct_grade_3_4 is not None]
        ae_any = max(any_vals) if any_vals else None
        ae_g34 = max(g34_vals) if g34_vals else None
    if primary and primary.safety:
        if ae_any is None and primary.safety.pct_any_grade_ae is not None:
            ae_any = primary.safety.pct_any_grade_ae
        if ae_g34 is None and primary.safety.pct_grade_3_4_ae is not None:
            ae_g34 = primary.safety.pct_grade_3_4_ae

    return {
        "nct_id": meta.nct_id,
        "readout_type": meta.readout_type,
        "phase": meta.phase or study.phase,
        "n_enrolled": primary.covariates.n_enrolled if primary else None,
        "median_age_years": primary.covariates.median_age_years if primary else None,
        "orr_pct": primary.endpoints.orr_pct.value if (primary and primary.endpoints.orr_pct) else None,
        "median_pfs_months": primary.endpoints.median_pfs_months.value
        if (primary and primary.endpoints.median_pfs_months)
        else None,
        "median_os_months": primary.endpoints.median_os_months.value
        if (primary and primary.endpoints.median_os_months)
        else None,
        "pfs_hr": primary.endpoints.pfs_hr.hr if (primary and primary.endpoints.pfs_hr) else None,
        "os_hr": primary.endpoints.os_hr.hr if (primary and primary.endpoints.os_hr) else None,
        "median_followup_months": primary.endpoints.median_followup_months if primary else None,
        "ae_any_grade_pct": ae_any,
        "ae_grade_3_4_pct": ae_g34,
    }


async def run_live_benchmark(
    screening_gold: list[dict[str, Any]],
    extraction_gold: list[dict[str, Any]],
    model_spec: str,
    settings: Settings,
) -> dict[str, Any]:
    """Run live Stage-0 + Stage-1 screening and LangGraph extraction against a real model."""
    stage0_preds, stage0_metrics = await evaluate_stage0_live(screening_gold, settings)

    # Stage-1 LLM screening ONLY on Stage-0 survivors
    screen_preds: dict[str, bool] = {}
    t_screen_0 = time.perf_counter()
    screen_input_chars = 0
    for item in screening_gold:
        iid = str(item["id"])
        if not stage0_preds[iid]:
            screen_preds[iid] = False
            continue
        cand = _to_candidate(item)
        screen_input_chars += len(cand.title or "") + len(cand.abstract or "") + 1500
        dec = await screen_candidate_study(cand, TARGET_INDICATION, settings, model_name=model_spec)
        screen_preds[iid] = bool(dec.is_relevant)
    screen_elapsed = time.perf_counter() - t_screen_0

    # Full extraction on extraction gold trials
    ext_preds: dict[str, dict[str, Any]] = {}
    ext_latencies: list[float] = []
    ext_input_chars = 0
    for trial in extraction_gold:
        tid = str(trial["id"])
        md = str(trial["source_markdown"])
        ext_input_chars += len(md) * 4 + 4000
        t0 = time.perf_counter()
        res = await extraction_graph.ainvoke(
            {
                "source_id": tid,
                "markdown": md,
                "question": f"Extract {trial.get('arm_focus', 'primary arm')} baseline covariates, PFS/OS/ORR/HRs, and AEs.",
                "auto_plan": False,
                "include_ae": True,
                "max_chunks": 5,
                "enable_gap_fill": False,
                "gap_fill_attempts": 0,
                "max_gap_fill_attempts": 0,
                "retry_targets": ["metadata", "baseline", "endpoints", "ae"],
            },
            config={
                "configurable": {
                    "thread_id": str(uuid.uuid4()),
                    "settings": settings.model_copy(update={"model_name": model_spec}),
                }
            },
        )
        ext_latencies.append(time.perf_counter() - t0)
        study_obj = HarmonizedStudy.model_validate(res["study"])
        ext_preds[tid] = _study_to_eval_fields(study_obj)

    avg_latency = round(sum(ext_latencies) / len(ext_latencies), 2) if ext_latencies else 0.0
    approx_in_tokens = int((screen_input_chars + ext_input_chars) / 4)
    approx_out_tokens = len(screening_gold) * 180 + len(extraction_gold) * 1600
    est_cost_run = estimate_cost_usd(model_spec, approx_in_tokens, approx_out_tokens)
    est_cost_25 = round(est_cost_run * (25.0 / max(1, len(extraction_gold))), 4)

    return {
        "mode": "live",
        "model_spec": model_spec,
        "stage0_screening": stage0_metrics,
        "full_screening": score_screening(screening_gold, screen_preds).to_dict(),
        "extraction": score_extraction_dataset(extraction_gold, ext_preds),
        "avg_latency_sec_per_trial": avg_latency,
        "screening_elapsed_sec": round(screen_elapsed, 2),
        "estimated_cost_usd_per_25_trials": est_cost_25,
        "raw_snapshot": {
            "benchmark": "1L HER2+ Metastatic Breast Cancer (Live Eval Snapshot)",
            "model_spec": model_spec,
            "avg_latency_sec_per_trial": avg_latency,
            "estimated_cost_usd_per_25_trials": est_cost_25,
            "screening_predictions": screen_preds,
            "extraction_predictions": ext_preds,
        },
    }


async def run_offline_benchmark(
    screening_gold: list[dict[str, Any]],
    extraction_gold: list[dict[str, Any]],
    cache_path: Path,
) -> dict[str, Any]:
    """Run real Stage-0 pre-filter offline + score cached LLM reference snapshot for deterministic CI."""
    offline_settings = Settings(embedding_model="lexical", enable_semantic_router=True)
    _, stage0_metrics = await evaluate_stage0_live(screening_gold, offline_settings)

    cached = json.loads(cache_path.read_text(encoding="utf-8"))
    screen_metrics = score_screening(screening_gold, cached.get("screening_predictions") or {}).to_dict()
    ext_metrics = score_extraction_dataset(extraction_gold, cached.get("extraction_predictions") or {})

    return {
        "mode": "offline",
        "model_spec": cached.get("model_spec", "cached"),
        "stage0_screening": stage0_metrics,
        "full_screening": screen_metrics,
        "extraction": ext_metrics,
        "avg_latency_sec_per_trial": cached.get("avg_latency_sec_per_trial"),
        "estimated_cost_usd_per_25_trials": cached.get("estimated_cost_usd_per_25_trials"),
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    s0 = report["stage0_screening"]
    sf = report["full_screening"]
    ex = report["extraction"]
    ov = ex["overall"]
    cats = ex["by_category"]

    lines = [
        f"## Eval Report ({report['mode']} — `{report['model_spec']}`)",
        "",
        "### Screening Funnel (40 labeled candidates: 22 1L HER2+ trials + 18 hard negatives)",
        "| Stage | Recall | Precision | F1 | Blocked Negatives | False Positive Rate |",
        "|---|---|---|---|---|---|",
        f"| Stage-0 Only (Zero LLM, {s0['latency_ms']} ms) | {s0['recall']*100:.1f}% ({s0['tp']}/{s0['positives']}) | {s0['precision']*100:.1f}% | {s0['f1']*100:.1f}% | {s0['tn']}/{s0['negatives']} | {s0['false_positive_rate']*100:.1f}% |",
        f"| Stage-0 + LLM Judges | {sf['recall']*100:.1f}% ({sf['tp']}/{sf['positives']}) | {sf['precision']*100:.1f}% | {sf['f1']*100:.1f}% | {sf['tn']}/{sf['negatives']} | {sf['false_positive_rate']*100:.1f}% |",
        "",
        f"### Structured Extraction ({ex['n_trials']} landmark trials, {ov['gold_non_null']} gold fields)",
        "| Field Category | Tolerance Match (%) | Completeness (%) | Hallucination Rate (%) |",
        "|---|---|---|---|",
    ]
    for cat_key, label in (
        ("metadata", "Study Metadata & Readout Type"),
        ("baseline", "Baseline Covariates"),
        ("endpoints", "Efficacy Endpoints (ORR, PFS, OS, HR)"),
        ("adverse_events", "Adverse Events"),
    ):
        c = cats[cat_key]
        lines.append(
            f"| {label} | {c['accuracy']*100:.1f}% ({c['matched']}/{c['gold_non_null']}) | "
            f"{c['completeness']*100:.1f}% | {c['hallucination_rate']*100:.1f}% |"
        )
    lines.append(
        f"| **Overall** | **{ov['accuracy']*100:.1f}% ({ov['matched']}/{ov['gold_non_null']})** | "
        f"**{ov['completeness']*100:.1f}%** | **{ov['hallucination_rate']*100:.1f}%** |"
    )
    if report.get("avg_latency_sec_per_trial") is not None:
        lines.extend(
            [
                "",
                f"- **Avg Latency / Trial:** `{report['avg_latency_sec_per_trial']}s`",
                f"- **Estimated Cost / 25 Trials:** `${report.get('estimated_cost_usd_per_25_trials', 0.0):.4f}`",
            ]
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Clinical Extract Studio evaluation benchmarks.")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--model", default=None, help="Model spec for live mode (e.g. ollama/qwen3.6:35b-a3b or gemini/gemini-2.5-flash)")
    parser.add_argument("--screening-dataset", type=Path, default=DEFAULT_SCREENING_PATH)
    parser.add_argument("--extraction-dataset", type=Path, default=DEFAULT_EXTRACTION_PATH)
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--save-snapshot", type=Path, default=None, help="Save live predictions snapshot JSON")
    parser.add_argument("--json-out", type=Path, default=None, help="Write full JSON eval report to path")
    parser.add_argument("--fail-below-stage0-recall", type=float, default=0.95)
    parser.add_argument("--fail-below-f1", type=float, default=0.90)
    parser.add_argument("--fail-below-accuracy", type=float, default=0.90)
    parser.add_argument("--fail-above-hallucination", type=float, default=0.05)
    args = parser.parse_args()

    screening_gold = load_jsonl(args.screening_dataset)
    extraction_gold = load_jsonl(args.extraction_dataset)

    if args.mode == "offline":
        report = asyncio.run(run_offline_benchmark(screening_gold, extraction_gold, args.cache_path))
    else:
        settings = get_settings()
        model_spec = args.model or settings.model_name
        report = asyncio.run(run_live_benchmark(screening_gold, extraction_gold, model_spec, settings))
        if args.save_snapshot and "raw_snapshot" in report:
            args.save_snapshot.parent.mkdir(parents=True, exist_ok=True)
            args.save_snapshot.write_text(json.dumps(report["raw_snapshot"], indent=2), encoding="utf-8")

    print(format_markdown_report(report))

    if args.json_out:
        out_payload = {k: v for k, v in report.items() if k != "raw_snapshot"}
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    failures: list[str] = []
    if report["stage0_screening"]["recall"] < args.fail_below_stage0_recall:
        failures.append(
            f"Stage-0 recall {report['stage0_screening']['recall']:.3f} < {args.fail_below_stage0_recall:.3f} "
            f"(missed: {report['stage0_screening']['missed_ids']})"
        )
    if report["full_screening"]["f1"] < args.fail_below_f1:
        failures.append(f"Screening F1 {report['full_screening']['f1']:.3f} < {args.fail_below_f1:.3f}")
    if report["extraction"]["overall"]["accuracy"] < args.fail_below_accuracy:
        failures.append(
            f"Extraction accuracy {report['extraction']['overall']['accuracy']:.3f} < {args.fail_below_accuracy:.3f}"
        )
    if report["extraction"]["overall"]["hallucination_rate"] > args.fail_above_hallucination:
        failures.append(
            f"Hallucination rate {report['extraction']['overall']['hallucination_rate']:.3f} > {args.fail_above_hallucination:.3f}"
        )

    if failures:
        print("\nEVAL GATE FAILED:", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
