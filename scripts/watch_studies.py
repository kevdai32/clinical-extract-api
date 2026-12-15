import argparse
import sys
import time
from pathlib import Path

import httpx


def _api(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}{path}"


def cmd_create(args: argparse.Namespace) -> None:
    payload: dict = {
        "name": args.name,
        "enabled": not args.disabled,
        "indication": args.indication,
        "sources": args.sources,
        "query": args.query,
        "condition": args.condition,
        "intervention": args.intervention,
        "local_folder": str(args.local_folder.expanduser()) if args.local_folder else None,
        "extraction_question": args.question,
        "auto_plan": not args.no_auto_plan,
        "auto_extract": not args.digest_only,
        "download_pdfs": not args.no_download_pdfs,
        "open_access_only": args.open_access_only,
        "clinical_trials_only": not args.allow_non_trials,
        "screen_relevance": not args.no_screen,
        "screening_models": args.judge_models or [],
        "screening_consensus": args.judge_consensus,
        "min_tfidf_score": args.min_tfidf,
        "follow_ctgov_publications": not args.no_follow_ctgov,
        "readout_policy": args.readout_policy,
        "include_ae": not args.no_ae,
        "start_date": args.start_date,
        "end_date": args.end_date,
        "lookback_days": args.lookback_days,
        "max_results_per_source": args.max_results,
        "out_dir": str(args.out_dir.expanduser()) if args.out_dir else None,
    }
    with httpx.Client(timeout=180.0) as client:
        resp = client.post(_api(args.api_url, "/v1/watches"), json=payload)
        resp.raise_for_status()
        w = resp.json()
    print(f"Created watch '{w['name']}' (id={w['id']})")
    if w.get("indication"):
        print(f"  Indication: {w['indication']}")
    print(f"  Sources: {', '.join(w['sources'])}")
    if w.get("start_date") or w.get("end_date"):
        print(f"  Date window: {w.get('start_date') or 'all history'} -> {w.get('end_date') or 'present'}")
    elif w.get("lookback_days"):
        print(f"  Rolling lookback: last {w['lookback_days']} days")
    else:
        print("  Date window: all history -> present")
    if w.get("query"):
        print(f"  Query: {w['query']}")
    if w.get("condition"):
        print(f"  CT.gov condition: {w['condition']}")
    if w.get("extraction_question"):
        print(f"  Extraction question: {w['extraction_question']}")
    if w.get("local_folder"):
        print(f"  Local folder: {w['local_folder']}")
    print(
        f"  Download OA PDFs: {w['download_pdfs']} | OA only: {w['open_access_only']} "
        f"| Auto-extract: {w['auto_extract']} | Auto-plan: {w['auto_plan']}"
    )
    print(
        f"  Clinical trials only: {w.get('clinical_trials_only', True)} "
        f"| LLM screening: {w.get('screen_relevance', True)} "
        f"| CT.gov linked pubs: {w.get('follow_ctgov_publications', True)} "
        f"| Readout policy: {w.get('readout_policy', 'all')}"
    )
    judges = w.get("screening_models") or []
    if judges:
        print(
            f"  Judge panel ({w.get('screening_consensus', 'majority')}): {', '.join(judges)} "
            f"| Min TF-IDF: {w.get('min_tfidf_score', 0.05)}"
        )
    else:
        print(f"  Min TF-IDF: {w.get('min_tfidf_score', 0.05)}")


def cmd_update(args: argparse.Namespace) -> None:
    patch: dict = {}
    if args.start_date is not None:
        patch["start_date"] = args.start_date or None
    if args.end_date is not None:
        patch["end_date"] = args.end_date or None
    if args.lookback_days is not None:
        patch["lookback_days"] = args.lookback_days
    if args.max_results is not None:
        patch["max_results_per_source"] = args.max_results
    if args.query is not None:
        patch["query"] = args.query
    if args.condition is not None:
        patch["condition"] = args.condition
    if args.readout_policy is not None:
        patch["readout_policy"] = args.readout_policy
    if args.judge_models is not None:
        patch["screening_models"] = args.judge_models
    if args.judge_consensus is not None:
        patch["screening_consensus"] = args.judge_consensus
    if args.min_tfidf is not None:
        patch["min_tfidf_score"] = args.min_tfidf
    if args.enable:
        patch["enabled"] = True
    elif args.disable:
        patch["enabled"] = False
    if not patch:
        print("No fields specified to update.", file=sys.stderr)
        sys.exit(1)
    with httpx.Client(timeout=30.0) as client:
        resp = client.patch(_api(args.api_url, f"/v1/watches/{args.watch_id}"), json=patch)
        resp.raise_for_status()
        w = resp.json()
    print(
        f"Updated watch '{w['name']}' (id={w['id']}): "
        f"window={w.get('start_date') or 'all history'} -> {w.get('end_date') or 'present'}, "
        f"max_results={w['max_results_per_source']}, enabled={w['enabled']}"
    )


def cmd_list(args: argparse.Namespace) -> None:
    with httpx.Client(timeout=30.0) as client:
        resp = client.get(_api(args.api_url, "/v1/watches"))
        resp.raise_for_status()
        watches = resp.json()
    if not watches:
        print("No watches configured.")
        return
    for w in watches:
        state = "ENABLED" if w["enabled"] else "PAUSED"
        ind = f" | indication={w['indication']}" if w.get("indication") else ""
        print(
            f"[{state}] {w['id']} | {w['name']}{ind} | sources={','.join(w['sources'])} "
            f"| last_checked={w.get('last_checked_at') or 'never'}"
        )


def _run_once(client: httpx.Client, api_url: str, watch_ids: list[str] | None) -> None:
    if watch_ids:
        targets = watch_ids
    else:
        resp = client.get(_api(api_url, "/v1/watches"))
        resp.raise_for_status()
        targets = [w["id"] for w in resp.json() if w.get("enabled")]

    if not targets:
        print("No enabled watches to run.")
        return

    for wid in targets:
        t0 = time.perf_counter()
        resp = client.post(_api(api_url, f"/v1/watches/{wid}/run"), params={"wait": "true"})
        resp.raise_for_status()
        res = resp.json()
        elapsed = round(time.perf_counter() - t0, 1)
        print(
            f"[{res['checked_at']}] Watch '{res['watch_name']}': "
            f"{res['new_discovered']} new "
            f"(pdfs_downloaded={res.get('pdfs_downloaded_count', 0)}, "
            f"extracted={res['extracted_count']}, paywalled/abstract_only={res['queued_abstract_only_count']}, "
            f"queued={res['queued_for_extraction_count']}, screened_out={res.get('screened_out_count', 0)}, "
            f"superseded={res.get('superseded_count', 0)}, failed={res['failed_count']}) in {elapsed}s"
        )
        for err in res.get("source_errors") or []:
            print(f"  ! Source warning: {err}")
        for item in res.get("new_items") or []:
            tags = []
            if item.get("trial_name"):
                tags.append(item["trial_name"])
            if item.get("nct_id"):
                tags.append(item["nct_id"])
            if item.get("readout_type") and item["readout_type"] != "unspecified":
                tags.append(item["readout_type"])
            if item.get("is_latest_readout") is True:
                tags.append("LATEST")
            if item.get("tfidf_score") is not None:
                tags.append(f"tfidf={item['tfidf_score']:.2f}")
            votes = item.get("judge_votes") or []
            if len(votes) > 1:
                yes_n = sum(1 for v in votes if v.get("is_relevant"))
                tags.append(f"judges={yes_n}/{len(votes)}")
            tag_str = f" [{' | '.join(tags)}]" if tags else ""
            pdf_tag = " [PDF]" if item.get("pdf_path") else ""
            print(
                f"  - ({item['status']}){pdf_tag} [{item['source']}] {item['external_id']}{tag_str}: "
                f"{item.get('title') or '(untitled)'}"
            )
            if item.get("readout_label"):
                print(f"      Readout: {item['readout_label']}")
            if item.get("rejection_reason"):
                print(f"      Reason: {item['rejection_reason']}")
            if item["status"] == "queued_abstract_only" and item.get("url"):
                print(f"      URL: {item['url']} (paywalled — drop PDF into local_folder to auto-extract)")


def cmd_run(args: argparse.Namespace) -> None:
    watch_ids = [args.watch_id] if args.watch_id else None
    with httpx.Client(timeout=900.0) as client:
        if args.interval <= 0:
            _run_once(client, args.api_url, watch_ids)
            return

        print(f"Starting opt-in study watcher loop (every {args.interval}s). Press Ctrl+C to stop.")
        try:
            while True:
                _run_once(client, args.api_url, watch_ids)
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nWatcher stopped.")


def cmd_status(args: argparse.Namespace) -> None:
    params: dict = {}
    if args.status:
        params["status"] = args.status
    if args.latest_only:
        params["latest_only"] = "true"
    with httpx.Client(timeout=30.0) as client:
        resp = client.get(_api(args.api_url, f"/v1/watches/{args.watch_id}/studies"), params=params or None)
        resp.raise_for_status()
        items = resp.json()
    if not items:
        print("No discovered studies recorded for this watch.")
        return

    screened_out_hidden = 0
    if not args.status and not args.show_screened_out:
        visible = [it for it in items if it.get("status") != "screened_out"]
        screened_out_hidden = len(items) - len(visible)
        items = visible

    for it in items:
        tags = []
        if it.get("trial_name"):
            tags.append(it["trial_name"])
        if it.get("nct_id"):
            tags.append(it["nct_id"])
        if it.get("readout_type") and it["readout_type"] != "unspecified":
            tags.append(it["readout_type"])
        if it.get("is_latest_readout") is True:
            tags.append("LATEST")
        if it.get("tfidf_score") is not None:
            tags.append(f"tfidf={it['tfidf_score']:.2f}")
        votes = it.get("judge_votes") or []
        if len(votes) > 1:
            yes_n = sum(1 for v in votes if v.get("is_relevant"))
            tags.append(f"judges={yes_n}/{len(votes)}")
        tag_str = f" [{' | '.join(tags)}]" if tags else ""
        pdf_tag = " [PDF]" if it.get("pdf_path") else ""
        print(
            f"- [{it['status']}]{pdf_tag} ({it['source']}) {it['external_id']}{tag_str} "
            f"| {it.get('pub_date') or ''} | {it.get('title') or ''}"
        )
        if it.get("readout_label"):
            print(f"    Readout: {it['readout_label']}")
        if it.get("rejection_reason"):
            print(f"    Reason: {it['rejection_reason']}")
        if it.get("error_message"):
            print(f"    ERROR: {it['error_message']}")
        if it.get("warnings"):
            for w in it["warnings"]:
                print(f"    WARN: {w}")
    if screened_out_hidden:
        print(f"({screened_out_hidden} false-positive/screened-out item(s) hidden; pass --show-screened-out to inspect)")


def cmd_download_pdfs(args: argparse.Namespace) -> None:
    dest_dir = args.out_dir.expanduser()
    dest_dir.mkdir(parents=True, exist_ok=True)
    params = {"latest_only": "true"} if args.latest_only else None
    with httpx.Client(timeout=60.0) as client:
        resp = client.get(_api(args.api_url, f"/v1/watches/{args.watch_id}/studies"), params=params)
        resp.raise_for_status()
        items = [it for it in resp.json() if it.get("pdf_path")]

        if not items:
            print("No downloaded open-access PDFs available for this watch yet.")
            return

        saved = 0
        for it in items:
            pdf_resp = client.get(
                _api(args.api_url, f"/v1/watches/{args.watch_id}/studies/{it['id']}/pdf")
            )
            if pdf_resp.status_code != 200:
                print(f"  ! Skipped {it['external_id']}: HTTP {pdf_resp.status_code}")
                continue
            fname = Path(it["pdf_path"]).name
            out_path = dest_dir / fname
            out_path.write_bytes(pdf_resp.content)
            saved += 1
            print(f"  + Saved {out_path.name} ({len(pdf_resp.content) // 1024} KB)")

    print(f"Downloaded {saved} PDF(s) to {dest_dir.resolve()}")


def cmd_export(args: argparse.Namespace) -> None:
    params: dict = {"export_format": args.format}
    if args.latest_only:
        params["latest_only"] = "true"
    with httpx.Client(timeout=60.0) as client:
        resp = client.get(
            _api(args.api_url, f"/v1/watches/{args.watch_id}/export"),
            params=params,
        )
        resp.raise_for_status()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(resp.content)
    print(f"Exported watch studies to {args.out.resolve()}")


def cmd_reset(args: argparse.Namespace) -> None:
    with httpx.Client(timeout=30.0) as client:
        resp = client.delete(_api(args.api_url, f"/v1/watches/{args.watch_id}/studies"))
        resp.raise_for_status()
        res = resp.json()
    print(f"Cleared {res['cleared_count']} discovered study record(s) from watch {args.watch_id}.")


def cmd_extract(args: argparse.Namespace) -> None:
    params: dict[str, str] = {
        "latest_only": str(args.latest_only).lower(),
        "include_abstract_only": str(args.retry_paywalled).lower(),
        "fallback_to_ctgov": str(not args.no_ctgov_fallback).lower(),
    }
    t0 = time.perf_counter()
    with httpx.Client(timeout=1800.0) as client:
        params["wait"] = "true"
        resp = client.post(_api(args.api_url, f"/v1/watches/{args.watch_id}/extract"), params=params)
        resp.raise_for_status()
        res = resp.json()
    elapsed = round(time.perf_counter() - t0, 1)
    print(
        f"[{res['checked_at']}] Extracted watch '{res['watch_name']}': "
        f"{res['new_discovered']} processed "
        f"(pdfs_downloaded={res.get('pdfs_downloaded_count', 0)}, "
        f"extracted={res['extracted_count']}, paywalled/abstract_only={res['queued_abstract_only_count']}, "
        f"failed={res['failed_count']}) in {elapsed}s"
    )
    for err in res.get("source_errors") or []:
        print(f"  ! Warning: {err}")
    for item in res.get("new_items") or []:
        tags = []
        if item.get("trial_name"):
            tags.append(item["trial_name"])
        if item.get("nct_id"):
            tags.append(item["nct_id"])
        if item.get("readout_type") and item["readout_type"] != "unspecified":
            tags.append(item["readout_type"])
        if item.get("is_latest_readout") is True:
            tags.append("LATEST")
        tag_str = f" [{' | '.join(tags)}]" if tags else ""
        pdf_tag = " [PDF]" if item.get("pdf_path") else ""
        print(
            f"  - ({item['status']}){pdf_tag} [{item['source']}] {item['external_id']}{tag_str}: "
            f"{item.get('title') or '(untitled)'}"
        )
        if item["status"] == "queued_abstract_only" and item.get("url"):
            print(f"      URL: {item['url']} (paywalled — drop PDF into local_folder to extract)")
        if item.get("error_message"):
            print(f"      ERROR: {item['error_message']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Opt-in CLI for managing and running Clinical Extract API study watches."
    )
    parser.add_argument("--api-url", type=str, default="http://localhost:8000")
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser("create", help="Create a new opt-in watch subscription.")
    p_create.add_argument("--name", required=True, help="Human-readable watch name.")
    p_create.add_argument(
        "--indication",
        type=str,
        default=None,
        help="Plain-English clinical indication (e.g., 'first-line HER2-positive breast cancer'). Auto-generates queries and extraction question.",
    )
    p_create.add_argument(
        "--sources",
        nargs="+",
        choices=["pubmed", "europe_pmc", "clinicaltrials", "local_folder"],
        default=["europe_pmc", "clinicaltrials"],
        help="Sources to monitor.",
    )
    p_create.add_argument("--query", type=str, default=None, help="Manual literature / CT.gov search query.")
    p_create.add_argument("--condition", type=str, default=None, help="ClinicalTrials.gov condition filter.")
    p_create.add_argument("--intervention", type=str, default=None, help="ClinicalTrials.gov drug/intervention filter.")
    p_create.add_argument("--local-folder", type=Path, default=None, help="Local PDF inbox directory to watch.")
    p_create.add_argument("--question", type=str, default=None, help="Shared research question for ExtractionPlan.")
    p_create.add_argument("--out-dir", type=Path, default=None, help="Directory to update CSV/XLSX exports automatically.")
    p_create.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Optional historical start date (YYYY-MM-DD). Omit to pull from all history.",
    )
    p_create.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="Optional upper cutoff date (YYYY-MM-DD), e.g. 2025-12-31. Omit for up to today.",
    )
    p_create.add_argument(
        "--lookback-days",
        type=int,
        default=None,
        help="Optional rolling lookback window in days (ignored if --start-date or --end-date is set).",
    )
    p_create.add_argument("--max-results", type=int, default=10)
    p_create.add_argument("--open-access-only", action="store_true", help="Filter Europe PMC to open-access articles with downloadable full text/PDFs.")
    p_create.add_argument("--allow-non-trials", action="store_true", help="Disable strict API-level clinical trial filters (PubMed [pt], Europe PMC TITLE_ABS, CT.gov Phase 2/3).")
    p_create.add_argument("--no-screen", action="store_true", help="Skip Stage-0 TF-IDF and LLM abstract eligibility screening.")
    p_create.add_argument(
        "--judge-models",
        nargs="+",
        default=None,
        help="Optional Ollama judge models run sequentially (load -> score batch -> unload -> next), e.g. qwen3.6:35b-a3b gemma3:27b llama3.1:8b.",
    )
    p_create.add_argument(
        "--judge-consensus",
        choices=["majority", "unanimous", "any"],
        default="majority",
        help="Multi-judge consensus rule (default: majority; with 3 judges, Judge 3 only loads on disagreements).",
    )
    p_create.add_argument(
        "--min-tfidf",
        type=float,
        default=0.05,
        help="Stage-0 TF-IDF cosine similarity floor for unlinked literature abstracts (default: 0.05; 0.0 disables dropping).",
    )
    p_create.add_argument("--no-follow-ctgov", action="store_true", help="Do not follow ClinicalTrials.gov linked RESULT publication PMIDs.")
    p_create.add_argument(
        "--readout-policy",
        choices=["all", "latest_only", "primary_only"],
        default="all",
        help="How to handle multiple readouts of the same trial (default: all, tagged with is_latest_readout).",
    )
    p_create.add_argument("--no-download-pdfs", action="store_true", help="Do not download open-access PDFs.")
    p_create.add_argument("--no-auto-plan", action="store_true")
    p_create.add_argument("--digest-only", action="store_true", help="Discover/download OA PDFs without auto-extracting.")
    p_create.add_argument("--no-ae", action="store_true")
    p_create.add_argument("--disabled", action="store_true")
    p_create.set_defaults(func=cmd_create)

    p_update = sub.add_parser("update", help="Update date bounds, limits, query, or enabled status of a watch.")
    p_update.add_argument("--watch-id", required=True)
    p_update.add_argument("--start-date", type=str, default=None, help="Start date YYYY-MM-DD (or empty string to clear).")
    p_update.add_argument("--end-date", type=str, default=None, help="End date YYYY-MM-DD (or empty string to clear).")
    p_update.add_argument("--lookback-days", type=int, default=None)
    p_update.add_argument("--max-results", type=int, default=None)
    p_update.add_argument("--query", type=str, default=None)
    p_update.add_argument("--condition", type=str, default=None)
    p_update.add_argument("--readout-policy", choices=["all", "latest_only", "primary_only"], default=None)
    p_update.add_argument("--judge-models", nargs="*", default=None, help="Set sequential Ollama judge models (pass empty to reset to default).")
    p_update.add_argument("--judge-consensus", choices=["majority", "unanimous", "any"], default=None)
    p_update.add_argument("--min-tfidf", type=float, default=None)
    p_update.add_argument("--enable", action="store_true")
    p_update.add_argument("--disable", action="store_true")
    p_update.set_defaults(func=cmd_update)

    p_list = sub.add_parser("list", help="List saved watches.")
    p_list.set_defaults(func=cmd_list)

    p_run = sub.add_parser("run", help="Run watch checks once or on a recurring interval.")
    p_run.add_argument("--watch-id", type=str, default=None, help="Specific watch ID (omit to run all enabled watches).")
    p_run.add_argument(
        "--interval",
        type=int,
        default=0,
        help="Seconds between poll cycles (0 = run once and exit, ideal for cron/launchd).",
    )
    p_run.set_defaults(func=cmd_run)

    p_status = sub.add_parser("status", help="Inspect discovered/extracted studies for a watch.")
    p_status.add_argument("--watch-id", required=True)
    p_status.add_argument(
        "--status",
        choices=[
            "extracted",
            "queued_abstract_only",
            "queued_for_extraction",
            "screened_out",
            "superseded_readout",
            "failed",
        ],
        default=None,
    )
    p_status.add_argument("--latest-only", action="store_true", help="Show only the latest/most updated readout per trial.")
    p_status.add_argument("--show-screened-out", action="store_true", help="Include screened-out false positives in the listing.")
    p_status.set_defaults(func=cmd_status)

    p_dl = sub.add_parser("download-pdfs", help="Download all grabbed open-access PDFs for a watch to a local folder.")
    p_dl.add_argument("--watch-id", required=True)
    p_dl.add_argument("--out-dir", type=Path, default=Path("watch_pdfs"))
    p_dl.add_argument("--latest-only", action="store_true", help="Download only the latest/most updated readout PDF per trial.")
    p_dl.set_defaults(func=cmd_download_pdfs)

    p_export = sub.add_parser("export", help="Download extracted studies for a watch as XLSX or CSV.")
    p_export.add_argument("--watch-id", required=True)
    p_export.add_argument("--format", choices=["xlsx", "csv"], default="xlsx")
    p_export.add_argument("--out", type=Path, default=Path("watch_export.xlsx"))
    p_export.add_argument("--latest-only", action="store_true", help="Export only the latest/most updated readout per trial.")
    p_export.set_defaults(func=cmd_export)

    p_reset = sub.add_parser("reset", help="Clear discovered study history for a watch so the next run re-screens fresh.")
    p_reset.add_argument("--watch-id", required=True)
    p_reset.set_defaults(func=cmd_reset)

    p_extract = sub.add_parser("extract", help="Download OA PDFs and run full extraction on queued studies in a watch.")
    p_extract.add_argument("--watch-id", required=True)
    p_extract.add_argument("--latest-only", action="store_true", help="Extract only queued studies marked as the latest readout per trial.")
    p_extract.add_argument(
        "--retry-paywalled",
        action="store_true",
        help="Also retry paywalled/abstract-only studies (using ClinicalTrials.gov resultsSection fallback when an NCT ID is present).",
    )
    p_extract.add_argument(
        "--no-ctgov-fallback",
        action="store_true",
        help="Disable ClinicalTrials.gov resultsSection fallback for paywalled literature papers.",
    )
    p_extract.set_defaults(func=cmd_extract)

    args = parser.parse_args()
    try:
        args.func(args)
    except httpx.HTTPStatusError as exc:
        print(f"API error {exc.response.status_code}: {exc.response.text}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
