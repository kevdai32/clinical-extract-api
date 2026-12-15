"""Deterministic scoring utilities for clinical trial screening and structured extraction evals."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Default field-level tolerances: exact match for IDs/integers, tight clinical tolerances for continuous values
FIELD_TOLERANCES: dict[str, float | None] = {
    "nct_id": None,
    "readout_type": None,
    "phase": None,
    "n_enrolled": 0.0,
    "median_age_years": 0.5,
    "orr_pct": 0.5,
    "median_pfs_months": 0.2,
    "median_os_months": 0.2,
    "pfs_hr": 0.02,
    "os_hr": 0.02,
    "median_followup_months": 0.5,
    "ae_any_grade_pct": 1.0,
    "ae_grade_3_4_pct": 1.0,
}

# Approximate per-1M-token USD pricing for cost estimation (local Ollama models are always $0.00)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini/gemini-4-hydrogen": (0.0, 0.0),
    "gemini/gemini-2.5-flash": (0.15, 0.60),
    "gemini/gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini/gemini-2.5-pro": (1.25, 10.00),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "openai/gpt-4.1": (2.00, 8.00),
    "anthropic/claude-sonnet-4-5": (3.00, 15.00),
    "anthropic/claude-haiku-4-5": (0.80, 4.00),
}


@dataclass
class ScreeningMetrics:
    total: int
    positives: int
    negatives: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    specificity: float
    false_positive_rate: float
    missed_ids: list[str] = field(default_factory=list)
    false_positive_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "positives": self.positives,
            "negatives": self.negatives,
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "specificity": round(self.specificity, 4),
            "false_positive_rate": round(self.false_positive_rate, 4),
            "missed_ids": self.missed_ids,
            "false_positive_ids": self.false_positive_ids,
        }


@dataclass
class FieldCategoryScore:
    category: str
    gold_non_null: int = 0
    extracted_non_null: int = 0
    matched: int = 0
    gold_null_predicted_non_null: int = 0
    ungrounded_numbers: int = 0
    total_predicted_non_null: int = 0

    @property
    def accuracy(self) -> float:
        return self.matched / self.gold_non_null if self.gold_non_null else 1.0

    @property
    def completeness(self) -> float:
        return self.extracted_non_null / self.gold_non_null if self.gold_non_null else 1.0

    @property
    def hallucination_rate(self) -> float:
        hallucinated = self.gold_null_predicted_non_null + self.ungrounded_numbers
        return hallucinated / self.total_predicted_non_null if self.total_predicted_non_null else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "gold_non_null": self.gold_non_null,
            "extracted_non_null": self.extracted_non_null,
            "matched": self.matched,
            "accuracy": round(self.accuracy, 4),
            "completeness": round(self.completeness, 4),
            "hallucination_rate": round(self.hallucination_rate, 4),
            "gold_null_predicted_non_null": self.gold_null_predicted_non_null,
            "ungrounded_numbers": self.ungrounded_numbers,
        }


def score_screening(
    gold_items: list[dict[str, Any]],
    predictions: dict[str, bool],
) -> ScreeningMetrics:
    """Compute precision, recall, F1, specificity, and FPR against labeled screening records."""
    tp = fp = tn = fn = 0
    missed: list[str] = []
    false_pos: list[str] = []

    for item in gold_items:
        item_id = str(item["id"])
        expected = bool(item["expected_relevant"])
        predicted = bool(predictions.get(item_id, False))
        if expected and predicted:
            tp += 1
        elif expected and not predicted:
            fn += 1
            missed.append(item_id)
        elif not expected and predicted:
            fp += 1
            false_pos.append(item_id)
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (tn + fp) if (tn + fp) else 0.0

    return ScreeningMetrics(
        total=len(gold_items),
        positives=tp + fn,
        negatives=tn + fp,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        specificity=specificity,
        false_positive_rate=fpr,
        missed_ids=missed,
        false_positive_ids=false_pos,
    )


def _normalize_str(val: Any) -> str:
    return re.sub(r"\s+", " ", str(val).strip().lower())


def values_match(field_name: str, gold_val: Any, pred_val: Any, tolerances: dict[str, float | None] | None = None) -> bool:
    """Compare a predicted field value against ground truth using clinical numeric tolerances."""
    if gold_val is None or pred_val is None:
        return gold_val is None and pred_val is None

    tol_map = tolerances if tolerances is not None else FIELD_TOLERANCES
    tol = tol_map.get(field_name)
    if isinstance(gold_val, (int, float)) and not isinstance(gold_val, bool):
        try:
            p_num = float(pred_val)
            g_num = float(gold_val)
        except (TypeError, ValueError):
            return False
        effective_tol = 0.0 if tol is None else tol
        return abs(p_num - g_num) <= effective_tol + 1e-9

    return _normalize_str(gold_val) == _normalize_str(pred_val)


def _number_appears_in_source(val: float, source_text: str) -> bool:
    """Check whether a predicted numeric value (or its rounded integer/1-decimal form) is grounded in source text."""
    if not source_text:
        return True
    candidates = {
        str(val),
        f"{val:.1f}",
        f"{val:.2f}",
    }
    if float(val).is_integer():
        candidates.add(str(int(val)))
    else:
        candidates.add(str(round(val)))
    return any(re.search(rf"(?<!\d){re.escape(c)}(?!\d)", source_text) for c in candidates)


FIELD_TO_CATEGORY: dict[str, str] = {
    "nct_id": "metadata",
    "readout_type": "metadata",
    "phase": "metadata",
    "n_enrolled": "baseline",
    "median_age_years": "baseline",
    "orr_pct": "endpoints",
    "median_pfs_months": "endpoints",
    "median_os_months": "endpoints",
    "pfs_hr": "endpoints",
    "os_hr": "endpoints",
    "median_followup_months": "endpoints",
    "ae_any_grade_pct": "adverse_events",
    "ae_grade_3_4_pct": "adverse_events",
}


def score_extraction_dataset(
    gold_trials: list[dict[str, Any]],
    predicted_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Score field-level extraction accuracy, completeness, and hallucination rate across trials."""
    by_cat: dict[str, FieldCategoryScore] = {
        cat: FieldCategoryScore(category=cat)
        for cat in ("metadata", "baseline", "endpoints", "adverse_events")
    }
    mismatches: list[dict[str, Any]] = []

    for trial in gold_trials:
        tid = str(trial["id"])
        source_text = str(trial.get("source_markdown") or "")
        gold_fields: dict[str, Any] = trial.get("gold_fields") or {}
        pred_fields: dict[str, Any] = predicted_by_id.get(tid) or {}

        for fname, gval in gold_fields.items():
            cat = FIELD_TO_CATEGORY.get(fname, "endpoints")
            bucket = by_cat[cat]
            pval = pred_fields.get(fname)

            if pval is not None:
                bucket.total_predicted_non_null += 1

            if gval is None:
                if pval is not None:
                    bucket.gold_null_predicted_non_null += 1
                    mismatches.append(
                        {"trial_id": tid, "field": fname, "gold": None, "pred": pval, "error": "hallucinated_null_field"}
                    )
                continue

            bucket.gold_non_null += 1
            if pval is None:
                mismatches.append({"trial_id": tid, "field": fname, "gold": gval, "pred": None, "error": "missing"})
                continue

            bucket.extracted_non_null += 1
            if values_match(fname, gval, pval):
                bucket.matched += 1
            else:
                is_ungrounded = (
                    isinstance(pval, (int, float))
                    and not isinstance(pval, bool)
                    and not _number_appears_in_source(float(pval), source_text)
                )
                if is_ungrounded:
                    bucket.ungrounded_numbers += 1
                mismatches.append(
                    {
                        "trial_id": tid,
                        "field": fname,
                        "gold": gval,
                        "pred": pval,
                        "error": "ungrounded_number" if is_ungrounded else "value_mismatch",
                    }
                )

    total_gold = sum(b.gold_non_null for b in by_cat.values())
    total_extracted = sum(b.extracted_non_null for b in by_cat.values())
    total_matched = sum(b.matched for b in by_cat.values())
    total_pred_non_null = sum(b.total_predicted_non_null for b in by_cat.values())
    total_hallucinations = sum(b.gold_null_predicted_non_null + b.ungrounded_numbers for b in by_cat.values())

    return {
        "n_trials": len(gold_trials),
        "overall": {
            "gold_non_null": total_gold,
            "extracted_non_null": total_extracted,
            "matched": total_matched,
            "accuracy": round(total_matched / total_gold, 4) if total_gold else 1.0,
            "completeness": round(total_extracted / total_gold, 4) if total_gold else 1.0,
            "hallucination_rate": round(total_hallucinations / total_pred_non_null, 4) if total_pred_non_null else 0.0,
        },
        "by_category": {cat: b.to_dict() for cat, b in by_cat.items()},
        "mismatches": mismatches,
    }


def estimate_cost_usd(model_spec: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a model run (local Ollama models are always $0.00)."""
    norm = model_spec.strip().lower()
    if norm.startswith("ollama/") or ":" in norm:
        return 0.0
    in_price, out_price = MODEL_PRICING_USD_PER_1M.get(norm, (0.0, 0.0))
    return round((input_tokens / 1_000_000.0) * in_price + (output_tokens / 1_000_000.0) * out_price, 6)
