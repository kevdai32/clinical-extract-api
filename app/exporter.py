import csv
import io
from typing import Any

from openpyxl import Workbook

from app.schemas import HarmonizedStudy


def flatten_study(source_id: str, study: HarmonizedStudy) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cohort_rows: list[dict[str, Any]] = []
    ae_rows: list[dict[str, Any]] = []

    for cohort in study.cohorts:
        row: dict[str, Any] = {
            "source_id": source_id,
            "drug_name": study.drug_name,
            "indication": study.indication,
            "phase": study.phase,
            "arm_name": cohort.arm_name,
            "population": cohort.population,
            "assessment_type": cohort.assessment_type,
            "is_subgroup": cohort.is_subgroup,
        }
        row.update(cohort.covariates.model_dump())

        ep = cohort.endpoints
        row["median_followup_months"] = ep.median_followup_months
        for name in ("orr_pct", "cr_pct", "median_pfs_months", "median_os_months", "median_dor_months"):
            metric = getattr(ep, name)
            row[f"{name}_value"] = metric.value if metric else None
            row[f"{name}_n"] = metric.n if metric else None
            row[f"{name}_total_n"] = metric.total_n if metric else None
            row[f"{name}_ci_95_low"] = metric.ci_95_low if metric else None
            row[f"{name}_ci_95_high"] = metric.ci_95_high if metric else None
            row[f"{name}_quote"] = metric.source_quote if metric else None

        safety = cohort.safety
        row["n_safety_evaluable"] = safety.n_safety_evaluable if safety else None
        row["pct_any_grade_ae"] = safety.pct_any_grade_ae if safety else None
        row["pct_grade_3_4_ae"] = safety.pct_grade_3_4_ae if safety else None
        row["pct_sae"] = safety.pct_sae if safety else None
        row["pct_ae_leading_to_discontinuation"] = safety.pct_ae_leading_to_discontinuation if safety else None
        row["n_treatment_related_grade_5"] = safety.n_treatment_related_grade_5 if safety else None

        cohort_rows.append(row)

        if safety:
            for ev in safety.events:
                ae_rows.append(
                    {
                        "source_id": source_id,
                        "arm_name": cohort.arm_name,
                        "population": cohort.population,
                        **ev.model_dump(),
                    }
                )

    return cohort_rows, ae_rows


def to_csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    if rows:
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def to_xlsx_bytes(cohort_rows: list[dict[str, Any]], ae_rows: list[dict[str, Any]]) -> bytes:
    wb = Workbook()
    ws_cohorts = wb.active
    ws_cohorts.title = "cohorts"
    if cohort_rows:
        headers = list(cohort_rows[0].keys())
        ws_cohorts.append(headers)
        for r in cohort_rows:
            ws_cohorts.append([r.get(h) for h in headers])

    if ae_rows:
        ws_ae = wb.create_sheet("adverse_events")
        ae_headers = list(ae_rows[0].keys())
        ws_ae.append(ae_headers)
        for r in ae_rows:
            ws_ae.append([r.get(h) for h in ae_headers])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()