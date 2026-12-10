import csv
import io
import re
from typing import Any

from openpyxl import Workbook

from app.schemas import HarmonizedStudy

READOUT_MATURITY_RANK: dict[str, int] = {
    "end_of_study": 5,
    "final_os_analysis": 4,
    "updated_followup": 3,
    "primary_analysis": 2,
    "interim_analysis": 1,
    "unspecified": 0,
    "subgroup_or_exploratory": -1,
}

_MONTH_MAP: dict[str, str] = {
    "jan": "01",
    "feb": "02",
    "mar": "03",
    "apr": "04",
    "may": "05",
    "jun": "06",
    "jul": "07",
    "aug": "08",
    "sep": "09",
    "oct": "10",
    "nov": "11",
    "dec": "12",
}


def normalize_date_sort_key(raw: str | int | None) -> str:
    """Normalize YYYY, YYYY-MM, YYYY-Mon-DD, or YYYY-MM-DD into a comparable YYYY-MM-DD string."""
    if raw is None:
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    m = re.match(r"^(\d{4})(?:[-/\s]([A-Za-z]{3,9}|\d{1,2}))?(?:[-/\s](\d{1,2}))?", text)
    if not m:
        return ""
    year = m.group(1)
    raw_month = m.group(2)
    raw_day = m.group(3)
    if raw_month:
        month = (
            _MONTH_MAP.get(raw_month[:3].lower(), "00")
            if raw_month.isalpha()
            else f"{int(raw_month):02d}"
        )
    else:
        month = "00"
    day = f"{int(raw_day):02d}" if raw_day else "00"
    return f"{year}-{month}-{day}"


def trial_group_key(nct_id: str | None, trial_name: str | None, fallback_id: str) -> str:
    """Canonical grouping key that links multiple readout publications of the same clinical trial."""
    if nct_id and nct_id.strip():
        return f"nct:{nct_id.strip().upper()}"
    if trial_name and trial_name.strip():
        norm = re.sub(r"[^a-z0-9]+", "", trial_name.strip().lower())
        if len(norm) >= 3:
            return f"trial:{norm}"
    return f"single:{fallback_id}"


def readout_rank_key(
    readout_type: str | None = None,
    pub_date: str | None = None,
    publication_year: int | None = None,
    data_cutoff_date: str | None = None,
    median_followup_months: float | None = None,
) -> tuple[int, str, str, float, int]:
    """Deterministic maturity/recency sort key for ranking multiple readouts of the same trial."""
    is_main = 0 if readout_type == "subgroup_or_exploratory" else 1
    effective_pub = (
        normalize_date_sort_key(pub_date)
        or normalize_date_sort_key(publication_year)
        or normalize_date_sort_key(data_cutoff_date)
    )
    cutoff_norm = normalize_date_sort_key(data_cutoff_date)
    followup = float(median_followup_months) if median_followup_months is not None else -1.0
    maturity = READOUT_MATURITY_RANK.get(readout_type or "unspecified", 0)
    return (is_main, effective_pub, cutoff_norm, followup, maturity)


def annotate_latest_readouts(
    cohort_rows: list[dict[str, Any]],
    latest_only: bool = False,
) -> list[dict[str, Any]]:
    """Mark `is_latest_readout` across trial groups (by nct_id / trial_name), optionally filtering to latest only."""
    if not cohort_rows:
        return []

    # Group distinct papers (source_id) under each trial group
    group_papers: dict[str, dict[str, tuple[int, str, str, float, int]]] = {}
    row_groups: list[tuple[str, str]] = []
    for idx, row in enumerate(cohort_rows):
        sid = str(row.get("source_id") or f"row_{idx}")
        gkey = trial_group_key(row.get("nct_id"), row.get("trial_name"), sid)
        row_groups.append((gkey, sid))
        rank = readout_rank_key(
            readout_type=row.get("readout_type"),
            pub_date=row.get("pub_date"),
            publication_year=row.get("publication_year"),
            data_cutoff_date=row.get("data_cutoff_date"),
            median_followup_months=row.get("median_followup_months"),
        )
        papers = group_papers.setdefault(gkey, {})
        if sid not in papers or rank > papers[sid]:
            papers[sid] = rank

    winners: dict[str, str] = {
        gkey: max(papers.items(), key=lambda item: item[1])[0]
        for gkey, papers in group_papers.items()
    }

    annotated: list[dict[str, Any]] = []
    for row, (gkey, sid) in zip(cohort_rows, row_groups, strict=True):
        is_latest = winners[gkey] == sid
        enriched = {**row, "is_latest_readout": is_latest}
        if not latest_only or is_latest:
            annotated.append(enriched)
    return annotated


def _ordered_custom_keys(study: HarmonizedStudy) -> tuple[list[str], list[str]]:
    """Collect canonical ordered custom covariate and endpoint keys from plan + extracted cohorts."""
    cov_keys: list[str] = []
    ep_keys: list[str] = []
    if study.plan:
        cov_keys.extend(f.name for f in study.plan.custom_covariates)
        ep_keys.extend(f.name for f in study.plan.custom_endpoints)

    for cohort in study.cohorts:
        for k in cohort.custom_covariates:
            if k not in cov_keys:
                cov_keys.append(k)
        for k in cohort.custom_endpoints:
            if k not in ep_keys:
                ep_keys.append(k)
    return cov_keys, ep_keys


def _ordered_union_keys(rows: list[dict[str, Any]]) -> list[str]:
    headers: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                headers.append(key)
    return headers


def _safe_sheet_name(raw: str, used: set[str]) -> str:
    cleaned = re.sub(r"[\[\]:*?/\\]", "_", raw).strip() or "sheet"
    candidate = cleaned[:31]
    suffix = 2
    while candidate in used:
        tag = f"_{suffix}"
        candidate = f"{cleaned[: 31 - len(tag)]}{tag}"
        suffix += 1
    used.add(candidate)
    return candidate


def flatten_study(source_id: str, study: HarmonizedStudy) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cohort_rows: list[dict[str, Any]] = []
    ae_rows: list[dict[str, Any]] = []

    meta = study.metadata
    custom_cov_keys, custom_ep_keys = _ordered_custom_keys(study)
    aes_of_interest = [t.lower() for t in (study.plan.aes_of_interest if study.plan else [])]
    indication_key = (
        (study.triage.indication_key if study.triage else None)
        or (study.plan.indication_key if study.plan else None)
    )

    for cohort in study.cohorts:
        reg = cohort.regimen
        row: dict[str, Any] = {
            "source_id": source_id,
            "indication_key": indication_key,
            "drug_name": study.drug_name,
            "indication": study.indication,
            "phase": study.phase,
            "nct_id": meta.nct_id,
            "trial_name": meta.trial_name,
            "study_design": meta.study_design,
            "line_of_therapy": meta.line_of_therapy,
            "recruitment_start_date": meta.recruitment_start_date,
            "recruitment_end_date": meta.recruitment_end_date,
            "data_cutoff_date": meta.data_cutoff_date,
            "readout_type": meta.readout_type,
            "readout_label": meta.readout_label,
            "publication_year": meta.publication_year,
            "sponsor": meta.sponsor,
            "arm_name": cohort.arm_name,
            "population": cohort.population,
            "assessment_type": cohort.assessment_type,
            "is_subgroup": cohort.is_subgroup,
            "regimen_drug_name": reg.drug_name if reg else None,
            "regimen_route": reg.route if reg else None,
            "regimen_dose_amount": reg.dose_amount if reg else None,
            "regimen_schedule": reg.schedule if reg else None,
            "regimen_cycle_length_days": reg.cycle_length_days if reg else None,
            "regimen_is_step_up_dosing": reg.is_step_up_dosing if reg else None,
            "regimen_treatment_duration": reg.treatment_duration if reg else None,
            "regimen_source_quote": reg.source_quote if reg else None,
        }
        row.update(cohort.covariates.model_dump())

        for key in custom_cov_keys:
            item = cohort.custom_covariates.get(key)
            row[f"custom_{key}"] = item.value if item else None
            row[f"custom_{key}_quote"] = item.source_quote if item else None

        ep = cohort.endpoints
        row["median_followup_months"] = ep.median_followup_months
        for name in (
            "orr_pct",
            "cr_pct",
            "median_pfs_months",
            "median_os_months",
            "median_dor_months",
            "median_dfs_or_efs_months",
        ):
            metric = getattr(ep, name)
            row[f"{name}_value"] = metric.value if metric else None
            row[f"{name}_n"] = metric.n if metric else None
            row[f"{name}_total_n"] = metric.total_n if metric else None
            row[f"{name}_ci_95_low"] = metric.ci_95_low if metric else None
            row[f"{name}_ci_95_high"] = metric.ci_95_high if metric else None
            row[f"{name}_quote"] = metric.source_quote if metric else None

        for hr_name in ("pfs_hr", "os_hr", "dfs_or_efs_hr"):
            hr_metric = getattr(ep, hr_name)
            row[f"{hr_name}_value"] = hr_metric.hr if hr_metric else None
            row[f"{hr_name}_ci_95_low"] = hr_metric.ci_95_low if hr_metric else None
            row[f"{hr_name}_ci_95_high"] = hr_metric.ci_95_high if hr_metric else None
            row[f"{hr_name}_p_value"] = hr_metric.p_value if hr_metric else None
            row[f"{hr_name}_comparator"] = hr_metric.comparator_arm if hr_metric else None
            row[f"{hr_name}_quote"] = hr_metric.source_quote if hr_metric else None

        for key in custom_ep_keys:
            metric = cohort.custom_endpoints.get(key)
            row[f"custom_{key}_value"] = metric.value if metric else None
            row[f"custom_{key}_unit"] = metric.unit if metric else None
            row[f"custom_{key}_n"] = metric.n if metric else None
            row[f"custom_{key}_total_n"] = metric.total_n if metric else None
            row[f"custom_{key}_ci_95_low"] = metric.ci_95_low if metric else None
            row[f"custom_{key}_ci_95_high"] = metric.ci_95_high if metric else None
            row[f"custom_{key}_quote"] = metric.source_quote if metric else None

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
                ev_row: dict[str, Any] = {
                    "source_id": source_id,
                    "indication_key": indication_key,
                    "arm_name": cohort.arm_name,
                    "population": cohort.population,
                    **ev.model_dump(),
                }
                if aes_of_interest:
                    term_low = ev.term.lower()
                    ev_row["is_ae_of_interest"] = any(needle in term_low for needle in aes_of_interest)
                ae_rows.append(ev_row)

    return cohort_rows, ae_rows


def to_csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    if rows:
        fieldnames = _ordered_union_keys(rows)
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def to_xlsx_bytes(
    cohort_rows: list[dict[str, Any]],
    ae_rows: list[dict[str, Any]],
    group_by_indication: bool = False,
) -> bytes:
    wb = Workbook()
    used_names: set[str] = set()

    ws_cohorts = wb.active
    ws_cohorts.title = _safe_sheet_name("cohorts", used_names)
    if cohort_rows:
        headers = _ordered_union_keys(cohort_rows)
        ws_cohorts.append(headers)
        for r in cohort_rows:
            ws_cohorts.append([r.get(h) for h in headers])

    if ae_rows:
        ws_ae = wb.create_sheet(_safe_sheet_name("adverse_events", used_names))
        ae_headers = _ordered_union_keys(ae_rows)
        ws_ae.append(ae_headers)
        for r in ae_rows:
            ws_ae.append([r.get(h) for h in ae_headers])

    if group_by_indication and cohort_rows:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in cohort_rows:
            key = r.get("indication_key")
            if key:
                grouped.setdefault(str(key), []).append(r)

        for ind_key, ind_rows in grouped.items():
            ws_ind = wb.create_sheet(_safe_sheet_name(f"ind_{ind_key}", used_names))
            # Keep all non-custom core columns + custom columns present on rows in this indication
            ind_headers = _ordered_union_keys(ind_rows)
            ws_ind.append(ind_headers)
            for r in ind_rows:
                ws_ind.append([r.get(h) for h in ind_headers])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
