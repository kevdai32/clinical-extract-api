import argparse
import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path

import httpx
import pandas as pd


def wait_for_api(client: httpx.Client, api_url: str, timeout_s: float = 15.0) -> None:
    """Wait briefly for the API server to finish booting after a container restart."""
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            resp = client.get(f"{api_url}/healthz", timeout=2.0)
            if resp.status_code == 200:
                ready = client.get(f"{api_url}/readyz", timeout=5.0)
                if ready.status_code != 200:
                    raise RuntimeError(
                        f"API is up, but backend is not ready ({ready.status_code}): {ready.text}"
                    )
                return
        except httpx.HTTPError as exc:
            last_err = exc
        time.sleep(0.5)
    raise RuntimeError(
        f"API at {api_url}/healthz did not become ready within {timeout_s:.0f}s "
        f"(last error: {last_err}). Check `docker compose logs api`."
    )


def generate_plan(client: httpx.Client, api_url: str, question: str) -> dict:
    resp = client.post(
        f"{api_url}/v1/extract/plan",
        json={"question": question},
    )
    resp.raise_for_status()
    return resp.json()["plan"]


def print_plan_summary(plan: dict) -> None:
    label = plan.get("indication_key") or plan.get("indication_context") or "general"
    print(f"Extraction Plan ({label}):")
    print(f"  Question: {plan.get('question')}")
    covs = plan.get("custom_covariates") or []
    eps = plan.get("custom_endpoints") or []
    aes = plan.get("aes_of_interest") or []
    if covs:
        print("  Custom covariates:")
        for c in covs:
            req = "required" if c.get("required") else "optional"
            print(f"    - {c['name']} ({c['label']}, {req})")
    if eps:
        print("  Custom endpoints:")
        for e in eps:
            req = "required" if e.get("required") else "optional"
            print(f"    - {e['name']} ({e['label']}, {req})")
    if aes:
        print(f"  AEs of interest: {', '.join(aes)}")
    print()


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


def _compute_cache_key(
    pdf_path: Path,
    include_ae: bool,
    query: str | None,
    plan: dict | None,
    auto_plan: bool,
    enable_gap_fill: bool,
) -> str:
    pdf_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:16]
    opts_payload = json.dumps(
        {
            "include_ae": include_ae,
            "query": query,
            "plan": plan,
            "auto_plan": auto_plan,
            "enable_gap_fill": enable_gap_fill,
        },
        sort_keys=True,
    ).encode("utf-8")
    opts_hash = hashlib.sha256(opts_payload).hexdigest()[:12]
    return f"{pdf_hash}_{opts_hash}"


def _df_to_json_records(df: pd.DataFrame) -> list[dict]:
    if df.empty:
        return []
    # Convert NaN/NaT to None so JSON stays clean and pandas round-trips accurately
    return json.loads(df.to_json(orient="records"))


def _save_pdf_cache(
    cache_path: Path,
    *,
    filename: str,
    status: str,
    cohorts_df: pd.DataFrame,
    ae_df: pd.DataFrame,
    warnings: list[str],
    gap_fill_notes: list[str],
    triage: dict | None,
    resolved_plan: dict | None,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "file": filename,
        "status": status,
        "cohorts": _df_to_json_records(cohorts_df),
        "aes": _df_to_json_records(ae_df),
        "warnings": warnings,
        "gap_fill_notes": gap_fill_notes,
        "triage": triage,
        "plan": resolved_plan,
    }
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_pdf_cache(
    cache_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], dict | None, dict | None, str] | None:
    if not cache_path.exists():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        cohorts_df = pd.DataFrame(data.get("cohorts") or [])
        ae_df = pd.DataFrame(data.get("aes") or [])
        return (
            cohorts_df,
            ae_df,
            data.get("warnings") or [],
            data.get("gap_fill_notes") or [],
            data.get("triage"),
            data.get("plan"),
            data.get("status") or "OK",
        )
    except (OSError, json.JSONDecodeError):
        return None


def _seed_cache_from_output_dir(
    seed_dir: Path,
    cache_dir: Path,
    pdfs: list[Path],
    *,
    include_ae: bool,
    query: str | None,
    plan: dict | None,
    auto_plan: bool,
    enable_gap_fill: bool,
) -> int:
    """Import already-succeeded PDFs from a previous batch_output dir into `.pdf_cache/`."""
    audit_path = seed_dir / "batch_audit.json"
    cohorts_path = seed_dir / "combined_cohorts.csv"
    if not audit_path.exists() or not cohorts_path.exists():
        return 0

    audit_entries = json.loads(audit_path.read_text(encoding="utf-8"))
    by_file = {e["file"]: e for e in audit_entries if e.get("status") in {"OK", "WARN"}}
    if not by_file:
        return 0

    cohorts_all = pd.read_csv(cohorts_path)
    aes_path = seed_dir / "combined_adverse_events.csv"
    aes_all = pd.read_csv(aes_path) if aes_path.exists() and aes_path.stat().st_size > 0 else pd.DataFrame()
    plans_dir = seed_dir / "plans"

    seeded = 0
    for pdf_path in pdfs:
        entry = by_file.get(pdf_path.name)
        if not entry:
            continue
        cache_key = _compute_cache_key(pdf_path, include_ae, query, plan, auto_plan, enable_gap_fill)
        cache_path = cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            continue

        c_df = cohorts_all[cohorts_all["source_id"] == pdf_path.name].dropna(axis=1, how="all")
        if c_df.empty:
            continue
        a_df = (
            aes_all[aes_all["source_id"] == pdf_path.name].dropna(axis=1, how="all")
            if not aes_all.empty and "source_id" in aes_all.columns
            else pd.DataFrame()
        )
        ind_key = entry.get("indication_key")
        triage = (
            {"indication_key": ind_key, "trial_design": entry.get("trial_design")}
            if ind_key
            else None
        )
        resolved_plan = None
        if ind_key and (plans_dir / f"{ind_key}.json").exists():
            resolved_plan = json.loads((plans_dir / f"{ind_key}.json").read_text(encoding="utf-8"))

        _save_pdf_cache(
            cache_path,
            filename=pdf_path.name,
            status=entry["status"],
            cohorts_df=c_df,
            ae_df=a_df,
            warnings=entry.get("warnings") or [],
            gap_fill_notes=entry.get("gap_fill_notes") or [],
            triage=triage,
            resolved_plan=resolved_plan,
        )
        seeded += 1
    return seeded


def _matches_any(filename: str, patterns: list[str]) -> bool:
    low = filename.lower()
    return any(p.lower() in low for p in patterns)


def process_pdf(
    client: httpx.Client,
    api_url: str,
    pdf_path: Path,
    include_ae: bool = True,
    query: str | None = None,
    plan: dict | None = None,
    auto_plan: bool = False,
    enable_gap_fill: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], dict | None, dict | None]:
    form_data: dict[str, str] = {
        "include_ae": str(include_ae).lower(),
        "auto_plan": str(auto_plan).lower(),
        "enable_gap_fill": str(enable_gap_fill).lower(),
    }
    if query:
        form_data["query"] = query
    if plan:
        form_data["extraction_plan"] = json.dumps(plan)

    with pdf_path.open("rb") as f:
        start_resp = client.post(
            f"{api_url}/v1/extract/study/start",
            files={"file": (pdf_path.name, f, "application/pdf")},
            data=form_data,
        )
    start_resp.raise_for_status()
    payload = start_resp.json()
    thread_id = payload["thread_id"]
    warnings = payload.get("warnings", [])
    gap_fill_notes = payload.get("gap_fill_notes", [])
    study_payload = payload.get("study") or {}
    triage = study_payload.get("triage")
    resolved_plan = study_payload.get("plan")

    review_resp = client.post(
        f"{api_url}/v1/extract/study/{thread_id}/review",
        json={"approved": True, "export_format": "xlsx"},
    )
    review_resp.raise_for_status()

    xls = pd.ExcelFile(io.BytesIO(review_resp.content))
    cohorts_df = pd.read_excel(xls, sheet_name="cohorts")
    ae_df = pd.read_excel(xls, sheet_name="adverse_events") if "adverse_events" in xls.sheet_names else pd.DataFrame()
    return cohorts_df, ae_df, warnings, gap_fill_notes, triage, resolved_plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch extract clinical trial PDFs into combined CSV/XLSX.")
    parser.add_argument("--pdf-dir", type=Path, default=Path.home() / "papers")
    parser.add_argument("--out-dir", type=Path, default=Path("batch_output"))
    parser.add_argument("--api-url", type=str, default="http://localhost:8000")
    parser.add_argument("--no-ae", action="store_true", help="Skip adverse event extraction.")
    parser.add_argument("--query", type=str, default=None, help="Optional endpoint focus query.")
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Research question used to generate one shared ExtractionPlan for the entire batch.",
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=None,
        help="Path to a pre-generated/edited ExtractionPlan JSON file.",
    )
    parser.add_argument(
        "--auto-plan",
        action="store_true",
        help="Automatically triage each paper's indication/modality and reuse or generate an indication-specific ExtractionPlan (ideal for mixed-indication folders).",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Generate and save extraction_plan.json from --question, then exit before processing PDFs.",
    )
    parser.add_argument(
        "--no-gap-fill",
        action="store_true",
        help="Disable the bounded agentic gap-filler lookup pass.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore cached per-PDF results in <out-dir>/.pdf_cache and re-run all PDFs.",
    )
    parser.add_argument(
        "--rerun-warnings",
        action="store_true",
        help="Reuse cached OK runs, but re-extract any PDFs whose cached status was WARN.",
    )
    parser.add_argument(
        "--rerun-match",
        action="append",
        default=[],
        help="Force re-extraction of PDFs whose filename contains this substring (repeatable).",
    )
    parser.add_argument(
        "--seed-from",
        type=Path,
        default=None,
        help="Seed <out-dir>/.pdf_cache from an earlier batch_output directory (reusing its succeeded runs).",
    )
    args = parser.parse_args()

    mode_count = sum(bool(x) for x in (args.question, args.plan, args.auto_plan))
    if mode_count > 1:
        print("Specify at most one of --question, --plan, or --auto-plan.", file=sys.stderr)
        sys.exit(1)
    if args.plan_only and not args.question:
        print("--plan-only requires --question.", file=sys.stderr)
        sys.exit(1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / ".pdf_cache"
    api_url = args.api_url.rstrip("/")

    plan: dict | None = None
    with httpx.Client(timeout=900.0) as client:
        try:
            wait_for_api(client, api_url)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)

        if args.plan:
            plan = json.loads(args.plan.read_text(encoding="utf-8"))
            print(f"Loaded ExtractionPlan from {args.plan}\n")
            print_plan_summary(plan)
        elif args.question:
            print("Generating shared ExtractionPlan from question ... ", end="", flush=True)
            t_plan = time.perf_counter()
            plan = generate_plan(client, api_url, args.question)
            print(f"OK ({round(time.perf_counter() - t_plan, 1)}s)\n")
            plan_path = args.out_dir / "extraction_plan.json"
            plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
            print_plan_summary(plan)
            print(f"Saved plan to {plan_path.resolve()}\n")
            if args.plan_only:
                print("Exiting (--plan-only). Edit the plan JSON if desired and re-run with --plan.")
                return

        pdfs = sorted(args.pdf_dir.rglob("*.pdf"))
        if not pdfs:
            print(f"No PDFs found in {args.pdf_dir}", file=sys.stderr)
            sys.exit(1)

        if args.seed_from:
            seeded = _seed_cache_from_output_dir(
                args.seed_from,
                cache_dir,
                pdfs,
                include_ae=not args.no_ae,
                query=args.query,
                plan=plan,
                auto_plan=args.auto_plan,
                enable_gap_fill=not args.no_gap_fill,
            )
            if seeded:
                print(f"Seeded {seeded} previously succeeded PDF(s) from {args.seed_from}\n")

        all_cohorts: list[pd.DataFrame] = []
        by_indication: dict[str, list[pd.DataFrame]] = {}
        saved_plans: dict[str, dict] = {}
        all_aes: list[pd.DataFrame] = []
        audit_log: list[dict] = []

        mode_label = "auto-triage per indication" if args.auto_plan else ("shared plan" if plan else "core schema")
        print(f"Found {len(pdfs)} PDF(s) in {args.pdf_dir} (mode: {mode_label})\n")

        for i, pdf_path in enumerate(pdfs, 1):
            t0 = time.perf_counter()
            print(f"[{i}/{len(pdfs)}] {pdf_path.name} ... ", end="", flush=True)

            cache_key = _compute_cache_key(
                pdf_path,
                include_ae=not args.no_ae,
                query=args.query,
                plan=plan,
                auto_plan=args.auto_plan,
                enable_gap_fill=not args.no_gap_fill,
            )
            cache_path = cache_dir / f"{cache_key}.json"
            force_this = args.force or _matches_any(pdf_path.name, args.rerun_match)
            cached = None if force_this else _load_pdf_cache(cache_path)
            if cached is not None and args.rerun_warnings and cached[6] == "WARN":
                cached = None

            try:
                from_cache = cached is not None
                if cached is not None:
                    cohorts_df, ae_df, warnings, gap_fill_notes, triage, resolved_plan, status = cached
                else:
                    cohorts_df, ae_df, warnings, gap_fill_notes, triage, resolved_plan = process_pdf(
                        client,
                        api_url,
                        pdf_path,
                        include_ae=not args.no_ae,
                        query=args.query,
                        plan=plan,
                        auto_plan=args.auto_plan,
                        enable_gap_fill=not args.no_gap_fill,
                    )
                    status = "WARN" if warnings else "OK"
                    _save_pdf_cache(
                        cache_path,
                        filename=pdf_path.name,
                        status=status,
                        cohorts_df=cohorts_df,
                        ae_df=ae_df,
                        warnings=warnings,
                        gap_fill_notes=gap_fill_notes,
                        triage=triage,
                        resolved_plan=resolved_plan,
                    )

                elapsed = round(time.perf_counter() - t0, 1)
                all_cohorts.append(cohorts_df)
                if not ae_df.empty:
                    all_aes.append(ae_df)

                ind_key = None
                if triage and triage.get("indication_key"):
                    ind_key = triage["indication_key"]
                elif resolved_plan and resolved_plan.get("indication_key"):
                    ind_key = resolved_plan["indication_key"]

                if ind_key:
                    by_indication.setdefault(ind_key, []).append(cohorts_df)
                    if resolved_plan and ind_key not in saved_plans:
                        saved_plans[ind_key] = resolved_plan

                status_label = f"CACHED/{status}" if from_cache else status
                ind_tag = f"[{ind_key}] " if ind_key else ""
                print(f"{status_label} {ind_tag}({len(cohorts_df)} cohorts, {len(ae_df)} AEs, {elapsed}s)")
                if not from_cache:
                    for note in gap_fill_notes:
                        print(f"    * {note}")
                    for w in warnings:
                        print(f"    ! {w}")

                audit_log.append(
                    {
                        "file": pdf_path.name,
                        "status": status,
                        "cached": from_cache,
                        "indication_key": ind_key,
                        "trial_design": triage.get("trial_design") if triage else None,
                        "cohorts": len(cohorts_df),
                        "aes": len(ae_df),
                        "gap_fill_notes": gap_fill_notes,
                        "warnings": warnings,
                        "elapsed_s": elapsed,
                    }
                )
            except httpx.HTTPStatusError as exc:
                elapsed = round(time.perf_counter() - t0, 1)
                detail = exc.response.text
                print(f"FAILED ({elapsed}s): HTTP {exc.response.status_code}: {detail}")
                audit_log.append(
                    {
                        "file": pdf_path.name,
                        "status": "FAILED",
                        "cached": False,
                        "error": f"HTTP {exc.response.status_code}: {detail}",
                        "elapsed_s": elapsed,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                elapsed = round(time.perf_counter() - t0, 1)
                print(f"FAILED ({elapsed}s): {exc}")
                audit_log.append(
                    {
                        "file": pdf_path.name,
                        "status": "FAILED",
                        "cached": False,
                        "error": str(exc),
                        "elapsed_s": elapsed,
                    }
                )

    if saved_plans:
        plans_dir = args.out_dir / "plans"
        plans_dir.mkdir(parents=True, exist_ok=True)
        for ind_key, p_obj in saved_plans.items():
            (plans_dir / f"{ind_key}.json").write_text(json.dumps(p_obj, indent=2), encoding="utf-8")

    cohorts_combined = pd.concat(all_cohorts, ignore_index=True) if all_cohorts else pd.DataFrame()
    aes_combined = pd.concat(all_aes, ignore_index=True) if all_aes else pd.DataFrame()

    cohorts_combined.to_csv(args.out_dir / "combined_cohorts.csv", index=False)
    aes_combined.to_csv(args.out_dir / "combined_adverse_events.csv", index=False)

    used_sheets: set[str] = set()
    with pd.ExcelWriter(args.out_dir / "combined_studies.xlsx", engine="openpyxl") as writer:
        cohorts_combined.to_excel(writer, sheet_name=_safe_sheet_name("cohorts", used_sheets), index=False)
        aes_combined.to_excel(writer, sheet_name=_safe_sheet_name("adverse_events", used_sheets), index=False)
        for ind_key, dfs in sorted(by_indication.items()):
            ind_df = pd.concat(dfs, ignore_index=True)
            ind_df.to_excel(writer, sheet_name=_safe_sheet_name(f"ind_{ind_key}", used_sheets), index=False)

    (args.out_dir / "batch_audit.json").write_text(json.dumps(audit_log, indent=2), encoding="utf-8")

    ok = sum(1 for r in audit_log if r["status"] in {"OK", "WARN"})
    cached_n = sum(1 for r in audit_log if r.get("cached"))
    failed = sum(1 for r in audit_log if r["status"] == "FAILED")
    print(f"\nDone: {ok} succeeded ({cached_n} cached), {failed} failed.")
    if saved_plans:
        print(f"Indication plans saved ({len(saved_plans)}): {', '.join(sorted(saved_plans))}")
    print(f"Outputs written to {args.out_dir.resolve()}/")


if __name__ == "__main__":
    main()
