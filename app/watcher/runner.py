from __future__ import annotations

import hashlib
import inspect
import logging
import re
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

import app.watcher as _pkg
from app.config import Settings
from app.exporter import (
    annotate_latest_readouts,
    flatten_study,
    normalize_date_sort_key,
    to_csv_bytes,
    to_xlsx_bytes,
    trial_group_key,
)
from app.graph import resume_or_replay_review, save_workflow_snapshot
from app.schemas import ExtractionPlan, HarmonizedStudy
from app.watcher.models import (
    DiscoveredStudyRecord,
    JudgeVote,
    WatchProgressState,
    WatchRunResult,
    WatchSubscription,
    _CandidateStudy,
    _clean_optional_str,
    _extract_nct_id,
    _normalize_title_key,
    _utc_now,
)
from app.watcher.store import StudyWatchStore, _candidate_rank_key, _record_rank_key

logger = logging.getLogger("clinical_extract_api")

_WATCH_PROGRESS: dict[str, WatchProgressState] = {}
_WATCH_CANCEL_REQUESTED: set[str] = set()


def get_watch_progress(watch_id: str, store: StudyWatchStore | None = None) -> WatchProgressState:
    """Return latest progress snapshot for a watch (preferring persistent SQLite job state over memory)."""
    if store is not None:
        job = store.get_latest_job_for_watch(watch_id)
        if job is not None:
            return WatchProgressState(
                watch_id=watch_id,
                running=job.status in {"queued", "running"},
                operation=job.operation,
                phase=job.phase,
                current_step=job.current_step,
                total_steps=job.total_steps,
                current_item=job.current_item,
                started_at=job.started_at,
                updated_at=job.updated_at,
                logs=list(job.logs),
            )
    return _WATCH_PROGRESS.get(watch_id, WatchProgressState(watch_id=watch_id))


def request_watch_cancel(watch_id: str, store: StudyWatchStore | None = None) -> WatchProgressState:
    """Signal a running watch job to stop gracefully after its current LLM call completes."""
    _WATCH_CANCEL_REQUESTED.add(watch_id)
    if store is not None:
        store.request_job_cancel(watch_id)
    prog = get_watch_progress(watch_id, store=store)
    if prog.running and store is None:
        now = _utc_now()
        prog.phase = "Stopping after current item…"
        prog.updated_at = now
        prog.logs.append(f"[{now[11:19]}] Cancel requested — stopping cleanly after current step…")
    return prog


def is_watch_cancelled(watch_id: str, store: StudyWatchStore | None = None) -> bool:
    if watch_id in _WATCH_CANCEL_REQUESTED:
        return True
    if store is not None and store.has_cancel_requested(watch_id):
        _WATCH_CANCEL_REQUESTED.add(watch_id)
        return True
    return False


class _WatchProgressTracker:
    def __init__(
        self,
        watch_id: str,
        operation: str,
        *,
        store: StudyWatchStore | None = None,
        job_id: str | None = None,
    ) -> None:
        _WATCH_CANCEL_REQUESTED.discard(watch_id)
        now = _utc_now()
        self.store = store
        self.job_id = job_id
        if store is not None:
            if not self.job_id:
                created = store.create_job(watch_id, operation)
                self.job_id = created.id
            store.update_job(
                self.job_id,
                status="running",
                phase="Starting",
                logs=[f"[{now[11:19]}] Started: {operation}"],
            )
        self.state = WatchProgressState(
            watch_id=watch_id,
            running=True,
            operation=operation,
            phase="Starting",
            started_at=now,
            updated_at=now,
            logs=[f"[{now[11:19]}] Started: {operation}"],
        )
        _WATCH_PROGRESS[watch_id] = self.state

    def update(
        self,
        *,
        phase: str | None = None,
        current_step: int | None = None,
        total_steps: int | None = None,
        current_item: str | None = None,
        log: str | None = None,
    ) -> None:
        now = _utc_now()
        if phase is not None:
            self.state.phase = phase
        if current_step is not None:
            self.state.current_step = current_step
        if total_steps is not None:
            self.state.total_steps = total_steps
        if current_item is not None:
            self.state.current_item = current_item
        self.state.updated_at = now
        if log:
            self.state.logs.append(f"[{now[11:19]}] {log}")
            if len(self.state.logs) > 50:
                self.state.logs = self.state.logs[-50:]
        if self.store is not None and self.job_id:
            self.store.update_job(
                self.job_id,
                status="running",
                phase=self.state.phase,
                current_step=self.state.current_step,
                total_steps=self.state.total_steps,
                current_item=self.state.current_item,
                logs=self.state.logs,
            )

    def finish(self, summary: str, result: WatchRunResult | None = None, cancelled: bool = False) -> None:
        now = _utc_now()
        self.state.running = False
        self.state.phase = "Stopped" if cancelled else "Completed"
        self.state.current_item = None
        self.state.updated_at = now
        self.state.logs.append(f"[{now[11:19]}] {summary}")
        if len(self.state.logs) > 50:
            self.state.logs = self.state.logs[-50:]
        if self.store is not None and self.job_id:
            self.store.update_job(
                self.job_id,
                status="cancelled" if cancelled else "completed",
                phase=self.state.phase,
                current_step=self.state.current_step,
                total_steps=self.state.total_steps,
                current_item=None,
                logs=self.state.logs,
                result=result,
                finished_at=now,
            )

    def fail(self, error_message: str) -> None:
        now = _utc_now()
        self.state.running = False
        self.state.phase = "Failed"
        self.state.current_item = None
        self.state.updated_at = now
        self.state.logs.append(f"[{now[11:19]}] Failed: {error_message}")
        if len(self.state.logs) > 50:
            self.state.logs = self.state.logs[-50:]
        if self.store is not None and self.job_id:
            self.store.update_job(
                self.job_id,
                status="failed",
                phase="Failed",
                current_item=None,
                logs=self.state.logs,
                error_message=error_message,
                finished_at=now,
            )



def _merge_candidate(existing: _CandidateStudy, incoming: _CandidateStudy) -> _CandidateStudy:
    """Merge duplicate candidates (e.g., CT.gov linked PMID + Europe PMC OA record) preserving richest metadata."""
    merged_pdfs = list(dict.fromkeys([*existing.pdf_urls, *incoming.pdf_urls]))
    return existing.model_copy(
        update={
            "nct_id": existing.nct_id or incoming.nct_id,
            "trial_name": existing.trial_name or incoming.trial_name,
            "pmcid": existing.pmcid or incoming.pmcid,
            "doi": existing.doi or incoming.doi,
            "abstract": existing.abstract or incoming.abstract,
            "title": existing.title or incoming.title,
            "journal": existing.journal or incoming.journal,
            "pub_date": existing.pub_date or incoming.pub_date,
            "url": existing.url or incoming.url,
            "pdf_urls": merged_pdfs,
            "is_open_access": existing.is_open_access or incoming.is_open_access,
            "markdown": existing.markdown or incoming.markdown,
        }
    )


def build_watch_export_rows(
    records: list[DiscoveredStudyRecord],
    latest_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Flatten extracted watch records, annotate `is_latest_readout`, and optionally keep only latest readouts."""
    all_cohorts: list[dict[str, Any]] = []
    all_aes: list[dict[str, Any]] = []
    for rec in records:
        if rec.status == "extracted" and rec.study:
            c_rows, ae_rows = flatten_study(rec.external_id, rec.study)
            for row in c_rows:
                row["pub_date"] = rec.pub_date
                if not row.get("nct_id") and rec.nct_id:
                    row["nct_id"] = rec.nct_id
                if not row.get("trial_name") and rec.trial_name:
                    row["trial_name"] = rec.trial_name
                if not row.get("readout_type") and rec.readout_type:
                    row["readout_type"] = rec.readout_type
                if not row.get("readout_label") and rec.readout_label:
                    row["readout_label"] = rec.readout_label
            all_cohorts.extend(c_rows)
            all_aes.extend(ae_rows)

    annotated_cohorts = annotate_latest_readouts(all_cohorts, latest_only=latest_only)
    if latest_only and all_aes:
        kept_sources = {r.get("source_id") for r in annotated_cohorts}
        all_aes = [a for a in all_aes if a.get("source_id") in kept_sources]
    return annotated_cohorts, all_aes


def _write_watch_exports(
    out_dir: str,
    records: list[DiscoveredStudyRecord],
    latest_only: bool = False,
) -> None:
    all_cohorts, all_aes = build_watch_export_rows(records, latest_only=latest_only)
    if not all_cohorts:
        return
    dest = Path(out_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "watch_cohorts.csv").write_bytes(to_csv_bytes(all_cohorts))
    if all_aes:
        (dest / "watch_adverse_events.csv").write_bytes(to_csv_bytes(all_aes))
    (dest / "watch_studies.xlsx").write_bytes(
        to_xlsx_bytes(all_cohorts, all_aes, group_by_indication=True)
    )


def _record_to_candidate(rec: DiscoveredStudyRecord) -> _CandidateStudy:
    pmcid: str | None = None
    if rec.url and "/PMC/" in rec.url:
        pmcid = rec.url.rstrip("/").split("/")[-1]
    elif rec.external_id.upper().startswith("PMC"):
        pmcid = rec.external_id.upper()
    return _CandidateStudy(
        existing_record_id=rec.id,
        dedup_key=rec.dedup_key,
        source=rec.source,
        external_id=rec.external_id,
        title=rec.title,
        journal=rec.journal,
        pub_date=rec.pub_date,
        doi=rec.doi,
        nct_id=rec.nct_id,
        trial_name=rec.trial_name,
        pmcid=pmcid,
        url=rec.url,
        abstract=rec.abstract,
        is_open_access=rec.is_open_access,
        pdf_path=rec.pdf_path,
        study_category=rec.study_category,
        rejection_reason=rec.rejection_reason,
        readout_type=rec.readout_type,
        readout_label=rec.readout_label,
        median_followup_months=rec.median_followup_months,
        tfidf_score=rec.tfidf_score,
        judge_votes=list(rec.judge_votes or []),
    )


def _candidate_to_pending_record(
    watch_id: str,
    cand: _CandidateStudy,
    discovered_at: str,
    judge_votes: list[JudgeVote] | None = None,
) -> DiscoveredStudyRecord:
    return DiscoveredStudyRecord(
        id=cand.existing_record_id or str(uuid.uuid4()),
        watch_id=watch_id,
        dedup_key=cand.dedup_key,
        source=cand.source,
        external_id=cand.external_id,
        title=cand.title,
        journal=cand.journal,
        pub_date=cand.pub_date,
        doi=cand.doi,
        nct_id=cand.nct_id,
        trial_name=cand.trial_name,
        url=cand.url,
        pdf_path=cand.pdf_path,
        abstract=cand.abstract,
        is_open_access=cand.is_open_access,
        status="pending_screening",
        study_category=cand.study_category,
        readout_type=cand.readout_type,
        readout_label=cand.readout_label,
        median_followup_months=cand.median_followup_months,
        tfidf_score=cand.tfidf_score,
        judge_votes=list(judge_votes if judge_votes is not None else cand.judge_votes),
        discovered_at=discovered_at,
    )


async def _invoke_fetcher(fn: Callable[..., Any], *, page_state: dict[str, Any] | None, **kwargs: Any) -> Any:
    """Call a source fetcher, passing `page_state` only if accepted (preserves compatibility with mocks)."""
    if page_state is not None and "page_state" in inspect.signature(fn).parameters:
        kwargs["page_state"] = page_state
    res = await fn(**kwargs)
    if page_state is not None and "page_state" not in inspect.signature(fn).parameters:
        page_state["has_more"] = False
    return res


async def _fetch_and_deduplicate_candidates(
    watch: WatchSubscription,
    store: StudyWatchStore,
    *,
    tracker: _WatchProgressTracker,
    resumed_candidates: list[_CandidateStudy],
    resume_only: bool,
    page_states: dict[str, dict[str, Any]] | None,
    round_label: str = "",
) -> tuple[list[_CandidateStudy], list[str]]:
    """Fetch one page from configured sources and deduplicate unseen candidates."""
    candidates: list[_CandidateStudy] = []
    source_errors: list[str] = []

    if resume_only:
        tracker.update(
            phase="Resuming pending screening",
            current_step=0,
            total_steps=len(resumed_candidates),
            log=(
                f"Resuming {len(resumed_candidates)} pending candidate(s) with saved judge votes."
                if resumed_candidates
                else "No pending candidates to resume."
            ),
        )
    else:
        for src_idx, src in enumerate(watch.sources, start=1):
            src_state = page_states.get(src) if page_states is not None else None
            if src_state is not None and not src_state.get("has_more", True):
                continue
            tracker.update(
                phase=f"{round_label}Fetching sources ({src_idx}/{len(watch.sources)})",
                current_step=src_idx,
                total_steps=len(watch.sources),
                current_item=src,
                log=f"{round_label}Querying {src}…",
            )
            before_n = len(candidates)
            try:
                if src == "pubmed":
                    if not watch.query:
                        source_errors.append("pubmed skipped: no query configured")
                        if src_state is not None:
                            src_state["has_more"] = False
                        continue
                    candidates.extend(
                        await _invoke_fetcher(
                            _pkg.fetch_pubmed_candidates,
                            page_state=src_state,
                            query=watch.query,
                            start_date=watch.start_date,
                            end_date=watch.end_date,
                            lookback_days=watch.lookback_days,
                            max_results=watch.max_results_per_source,
                            clinical_trials_only=watch.clinical_trials_only,
                        )
                    )
                elif src == "europe_pmc":
                    if not watch.query:
                        source_errors.append("europe_pmc skipped: no query configured")
                        if src_state is not None:
                            src_state["has_more"] = False
                        continue
                    candidates.extend(
                        await _invoke_fetcher(
                            _pkg.fetch_europe_pmc_candidates,
                            page_state=src_state,
                            query=watch.query,
                            max_results=watch.max_results_per_source,
                            open_access_only=watch.open_access_only,
                            start_date=watch.start_date,
                            end_date=watch.end_date,
                            lookback_days=watch.lookback_days,
                            clinical_trials_only=watch.clinical_trials_only,
                        )
                    )
                elif src == "clinicaltrials":
                    if not (watch.query or watch.condition or watch.intervention):
                        source_errors.append("clinicaltrials skipped: no query/condition/intervention configured")
                        if src_state is not None:
                            src_state["has_more"] = False
                        continue
                    candidates.extend(
                        await _invoke_fetcher(
                            _pkg.fetch_clinicaltrials_candidates,
                            page_state=src_state,
                            query=watch.query,
                            condition=watch.condition,
                            intervention=watch.intervention,
                            start_date=watch.start_date,
                            end_date=watch.end_date,
                            lookback_days=watch.lookback_days,
                            max_results=watch.max_results_per_source,
                            clinical_trials_only=watch.clinical_trials_only,
                            follow_result_publications=watch.follow_ctgov_publications,
                            indication=watch.indication,
                        )
                    )
                elif src == "local_folder":
                    if src_state is not None:
                        src_state["has_more"] = False
                    if not watch.local_folder:
                        source_errors.append("local_folder skipped: no local_folder configured")
                        continue
                    candidates.extend(_pkg.scan_local_folder_candidates(watch.local_folder))
                tracker.update(log=f"{round_label}{src}: returned {len(candidates) - before_n} candidate(s)")
            except (httpx.HTTPError, ET.ParseError, OSError, ValueError) as exc:
                if src_state is not None:
                    src_state["has_more"] = False
                detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                logger.warning("Watcher source %s failed for watch %s: %s", src, watch.id, detail)
                source_errors.append(f"{src}: {detail}")
                tracker.update(log=f"{round_label}{src} warning: {detail}")

    # Deduplicate within this cycle (by dedup_key AND normalized title to collapse preprint/published duplicates)
    # and skip studies already persisted in this watch
    cycle_by_key: dict[str, _CandidateStudy] = {}
    key_by_title: dict[str, str] = {}
    for cand in candidates:
        if store.has_dedup_key(watch.id, cand.dedup_key):
            continue
        if cand.dedup_key in cycle_by_key:
            cycle_by_key[cand.dedup_key] = _merge_candidate(cycle_by_key[cand.dedup_key], cand)
            continue
        tkey = _normalize_title_key(cand.title) if cand.source in {"pubmed", "europe_pmc"} else None
        if tkey and tkey in key_by_title:
            existing_key = key_by_title[tkey]
            existing = cycle_by_key[existing_key]
            # Prefer peer-reviewed PMID record over preprint/EPMC record
            if cand.dedup_key.startswith("pmid:") and not existing_key.startswith("pmid:"):
                del cycle_by_key[existing_key]
                cycle_by_key[cand.dedup_key] = _merge_candidate(cand, existing)
                key_by_title[tkey] = cand.dedup_key
            else:
                cycle_by_key[existing_key] = _merge_candidate(existing, cand)
            continue
        cycle_by_key[cand.dedup_key] = cand
        if tkey:
            key_by_title[tkey] = cand.dedup_key
    fresh_candidates = list(cycle_by_key.values())
    if not resume_only:
        tracker.update(
            phase="Stage-0 TF-IDF pre-filter",
            current_step=0,
            total_steps=len(fresh_candidates),
            current_item=None,
            log=f"Found {len(fresh_candidates)} new deduplicated candidate(s) across {len(watch.sources)} source(s).",
        )


    return fresh_candidates, source_errors


async def _run_stage0_prefilter(
    watch: WatchSubscription,
    store: StudyWatchStore,
    settings: Settings,
    fresh_candidates: list[_CandidateStudy],
    resumed_candidates: list[_CandidateStudy],
    *,
    target_indication: str,
    resume_only: bool,
    tracker: _WatchProgressTracker,
) -> tuple[list[_CandidateStudy], list[DiscoveredStudyRecord], int]:
    """Run Stage-0 deterministic/biomarker/TF-IDF pre-filter and semantic study-type router."""
    new_items: list[DiscoveredStudyRecord] = []
    screened_out_count = 0
    # Stage 0: Fast deterministic + TF-IDF cosine pre-filter & ranking (zero LLM cost)
    target_indication = watch.indication or watch.condition or watch.query or watch.name
    if resume_only:
        stage0_survivors = list(resumed_candidates)
    elif watch.screen_relevance and fresh_candidates:
        stage0_survivors, stage0_rejected = _pkg.score_and_prefilter_candidates(
            fresh_candidates,
            target_indication=target_indication,
            clinical_trials_only=watch.clinical_trials_only,
            min_tfidf_score=watch.min_tfidf_score,
        )
        for rej in stage0_rejected:
            rec = DiscoveredStudyRecord(
                id=str(uuid.uuid4()),
                watch_id=watch.id,
                dedup_key=rej.dedup_key,
                source=rej.source,
                external_id=rej.external_id,
                title=rej.title,
                journal=rej.journal,
                pub_date=rej.pub_date,
                doi=rej.doi,
                nct_id=rej.nct_id,
                trial_name=rej.trial_name,
                url=rej.url,
                abstract=rej.abstract,
                is_open_access=rej.is_open_access,
                status="screened_out",
                study_category=rej.study_category,
                rejection_reason=rej.rejection_reason,
                tfidf_score=rej.tfidf_score,
                discovered_at=_utc_now(),
            )
            store.save_discovered(rec)
            new_items.append(rec)
            screened_out_count += 1
        tracker.update(
            log=f"Stage-0 TF-IDF & rules: {len(stage0_survivors)} kept, {len(stage0_rejected)} obvious false positives blocked.",
        )

        # Stage 0b: Semantic study-type router (fast dense/n-gram prototype routing before LLM judges)
        if settings.enable_semantic_router and watch.clinical_trials_only and stage0_survivors:
            routable_indices = [
                idx
                for idx, c in enumerate(stage0_survivors)
                if c.source in {"pubmed", "europe_pmc"} and not c.nct_id
            ]
            if routable_indices:
                tracker.update(
                    phase="Stage-0 semantic router",
                    current_step=0,
                    total_steps=len(routable_indices),
                    current_item=None,
                )
                route_texts = [
                    f"{stage0_survivors[i].title or ''} {stage0_survivors[i].abstract or ''}"[:1500]
                    for i in routable_indices
                ]
                route_decisions, router_backend = await _pkg.route_study_types(route_texts, settings)
                rejected_idx_set: set[int] = set()
                for idx, rdec in zip(routable_indices, route_decisions, strict=True):
                    if not rdec.should_reject:
                        continue
                    rej = stage0_survivors[idx]
                    rejected_idx_set.add(idx)
                    rec = DiscoveredStudyRecord(
                        id=str(uuid.uuid4()),
                        watch_id=watch.id,
                        dedup_key=rej.dedup_key,
                        source=rej.source,
                        external_id=rej.external_id,
                        title=rej.title,
                        journal=rej.journal,
                        pub_date=rej.pub_date,
                        doi=rej.doi,
                        nct_id=rej.nct_id,
                        trial_name=rej.trial_name,
                        url=rej.url,
                        abstract=rej.abstract,
                        is_open_access=rej.is_open_access,
                        status="screened_out",
                        study_category=rdec.route,
                        rejection_reason=(
                            f"[Stage-0 semantic router ({router_backend})] "
                            f"Routed as {rdec.route} ({rdec.score:.2f} vs trial {rdec.trial_score:.2f})"
                        ),
                        tfidf_score=rej.tfidf_score,
                        discovered_at=_utc_now(),
                    )
                    store.save_discovered(rec)
                    new_items.append(rec)
                    screened_out_count += 1
                if rejected_idx_set:
                    stage0_survivors = [c for i, c in enumerate(stage0_survivors) if i not in rejected_idx_set]
                tracker.update(
                    log=(
                        f"Stage-0 semantic router ({router_backend}): "
                        f"{len(rejected_idx_set)} non-trial false positive(s) routed out, {len(stage0_survivors)} sent to LLM judges."
                    ),
                )
    else:
        stage0_survivors = fresh_candidates

    # Include any previously paused pending_screening candidates alongside fresh Stage-0 survivors
    if not resume_only and resumed_candidates:
        resumed_keys = {rc.dedup_key for rc in resumed_candidates}
        stage0_survivors = [
            *resumed_candidates,
            *[c for c in stage0_survivors if c.dedup_key not in resumed_keys],
        ]
        tracker.update(log=f"Also resuming {len(resumed_candidates)} previously paused candidate(s).")

    return stage0_survivors, new_items, screened_out_count


async def _run_stage1_judge_screening(
    watch: WatchSubscription,
    store: StudyWatchStore,
    settings: Settings,
    stage0_survivors: list[_CandidateStudy],
    *,
    target_indication: str,
    tracker: _WatchProgressTracker,
) -> tuple[list[_CandidateStudy], list[DiscoveredStudyRecord], int, int, list[str]]:
    """Checkpoint Stage-0 survivors and run sequential multi-LLM judge screening."""
    new_items: list[DiscoveredStudyRecord] = []
    source_errors: list[str] = []
    pending_screening_count = 0
    screened_out_count = 0
    # Stage 1: Sequential single- or multi-LLM judge abstract eligibility & readout screening
    eligible_candidates: list[_CandidateStudy] = []
    if watch.screen_relevance and stage0_survivors:
        local_cands = [c for c in stage0_survivors if c.source == "local_folder"]
        to_screen = [c for c in stage0_survivors if c.source != "local_folder"]
        eligible_candidates.extend(local_cands)

        if to_screen:
            # Checkpoint every Stage-0 survivor to SQLite as pending_screening before LLM judges start,
            # so stopping/rate-limiting mid-run preserves exact progress and allows switching models & resuming.
            checkpoint_ts = _utc_now()
            checkpoint_records: list[DiscoveredStudyRecord] = []
            for idx, cand in enumerate(to_screen):
                rec_id = cand.existing_record_id or str(uuid.uuid4())
                if not cand.existing_record_id:
                    cand = cand.model_copy(update={"existing_record_id": rec_id})
                    to_screen[idx] = cand
                cp_rec = _candidate_to_pending_record(watch.id, cand, checkpoint_ts)
                store.save_discovered(cp_rec)
                checkpoint_records.append(cp_rec)

            def _persist_vote(cand_idx: int, vote_recs: list[JudgeVote]) -> None:
                updated_cp = checkpoint_records[cand_idx].model_copy(update={"judge_votes": vote_recs})
                checkpoint_records[cand_idx] = updated_cp
                store.save_discovered(updated_cp)

            judge_results, judge_errors = await _pkg.screen_candidates_with_judges(
                to_screen,
                target_indication=target_indication,
                settings=settings,
                models=watch.screening_models,
                consensus=watch.screening_consensus,
                search_instructions=watch.search_instructions,
                on_progress=lambda phase, cur, tot, item, log: tracker.update(
                    phase=phase,
                    current_step=cur,
                    total_steps=tot,
                    current_item=item,
                    log=log,
                ),
                on_vote_saved=_persist_vote,
                is_cancelled=lambda: is_watch_cancelled(watch.id),
            )
            source_errors.extend(judge_errors)
            for cand_idx, (cand, (decision, votes, is_final)) in enumerate(
                zip(to_screen, judge_results, strict=True)
            ):
                if not is_final:
                    # Keep undecided candidate safely in pending_screening with its partial judge_votes
                    pending_rec = checkpoint_records[cand_idx].model_copy(update={"judge_votes": votes})
                    store.save_discovered(pending_rec)
                    new_items.append(pending_rec)
                    pending_screening_count += 1
                    continue
                if decision is None:
                    eligible_candidates.append(cand.model_copy(update={"judge_votes": votes}))
                    continue
                if not decision.is_relevant:
                    rec = DiscoveredStudyRecord(
                        id=cand.existing_record_id or str(uuid.uuid4()),
                        watch_id=watch.id,
                        dedup_key=cand.dedup_key,
                        source=cand.source,
                        external_id=cand.external_id,
                        title=cand.title,
                        journal=cand.journal,
                        pub_date=cand.pub_date,
                        doi=cand.doi,
                        nct_id=_extract_nct_id(decision.nct_id) or cand.nct_id,
                        trial_name=decision.trial_name or cand.trial_name,
                        url=cand.url,
                        abstract=cand.abstract,
                        is_open_access=cand.is_open_access,
                        status="screened_out",
                        study_category=decision.study_category,
                        rejection_reason=decision.rejection_reason
                        or f"Screened out ({decision.study_category})",
                        readout_type=decision.readout_type,
                        readout_label=decision.readout_label,
                        median_followup_months=decision.median_followup_months,
                        tfidf_score=cand.tfidf_score,
                        judge_votes=votes,
                        discovered_at=_utc_now(),
                    )
                    store.save_discovered(rec)
                    new_items.append(rec)
                    screened_out_count += 1
                    continue

                eligible_candidates.append(
                    cand.model_copy(
                        update={
                            "study_category": decision.study_category,
                            "trial_name": decision.trial_name or cand.trial_name,
                            "nct_id": _extract_nct_id(decision.nct_id) or cand.nct_id,
                            "readout_type": decision.readout_type,
                            "readout_label": decision.readout_label,
                            "median_followup_months": decision.median_followup_months,
                            "judge_votes": votes,
                        }
                    )
                )
    else:
        eligible_candidates = stage0_survivors

    return eligible_candidates, new_items, pending_screening_count, screened_out_count, source_errors


def _apply_readout_policy(
    watch: WatchSubscription,
    store: StudyWatchStore,
    eligible_candidates: list[_CandidateStudy],
) -> tuple[list[_CandidateStudy], list[DiscoveredStudyRecord], int]:
    """Apply readout_policy ('all', 'latest_only', or 'primary_only') per trial group."""
    new_items: list[DiscoveredStudyRecord] = []
    superseded_count = 0
    # Stage 2: Apply readout_policy ('latest_only' or 'primary_only') across literature readouts per trial
    selected_candidates: list[_CandidateStudy] = []
    if watch.readout_policy in {"latest_only", "primary_only"} and eligible_candidates:
        existing_pubs = [
            r
            for r in store.list_discovered(watch.id)
            if r.status not in {"screened_out", "failed", "pending_screening"} and r.source in {"pubmed", "europe_pmc"}
        ]
        # Build per-trial pools containing both existing records ("rec:<id>") and fresh candidates ("cand:<dedup_key>")
        pub_groups: dict[str, list[tuple[str, tuple[int, str, str, float, int], str | None, str]]] = {}
        for r in existing_pubs:
            gkey = trial_group_key(r.nct_id, r.trial_name, r.dedup_key)
            pub_groups.setdefault(gkey, []).append(
                (f"rec:{r.id}", _record_rank_key(r), r.readout_type, normalize_date_sort_key(r.pub_date))
            )
        for cand in eligible_candidates:
            if cand.source not in {"pubmed", "europe_pmc"}:
                continue
            gkey = trial_group_key(cand.nct_id, cand.trial_name, cand.dedup_key)
            pub_groups.setdefault(gkey, []).append(
                (
                    f"cand:{cand.dedup_key}",
                    _candidate_rank_key(cand),
                    cand.readout_type,
                    normalize_date_sort_key(cand.pub_date),
                )
            )

        winning_keys: dict[str, str] = {}
        for gkey, entries in pub_groups.items():
            if watch.readout_policy == "latest_only":
                winning_keys[gkey] = max(entries, key=lambda e: e[1])[0]
            else:
                # primary_only: prefer explicit primary_analysis, else earliest main readout
                primaries = [e for e in entries if e[2] == "primary_analysis"]
                pool = primaries if primaries else [e for e in entries if e[1][0] == 1] or entries
                winning_keys[gkey] = min(pool, key=lambda e: (e[3] or "9999-99-99", e[1][3]))[0]

        for cand in eligible_candidates:
            if cand.source in {"pubmed", "europe_pmc"}:
                gkey = trial_group_key(cand.nct_id, cand.trial_name, cand.dedup_key)
                if winning_keys.get(gkey) != f"cand:{cand.dedup_key}":
                    reason = (
                        "Superseded by a more updated readout for this trial"
                        if watch.readout_policy == "latest_only"
                        else "Filtered out by primary_only readout policy"
                    )
                    rec = DiscoveredStudyRecord(
                        id=cand.existing_record_id or str(uuid.uuid4()),
                        watch_id=watch.id,
                        dedup_key=cand.dedup_key,
                        source=cand.source,
                        external_id=cand.external_id,
                        title=cand.title,
                        journal=cand.journal,
                        pub_date=cand.pub_date,
                        doi=cand.doi,
                        nct_id=cand.nct_id,
                        trial_name=cand.trial_name,
                        url=cand.url,
                        abstract=cand.abstract,
                        is_open_access=cand.is_open_access,
                        status="superseded_readout",
                        study_category=cand.study_category,
                        rejection_reason=reason,
                        readout_type=cand.readout_type,
                        readout_label=cand.readout_label,
                        median_followup_months=cand.median_followup_months,
                        is_latest_readout=False,
                        tfidf_score=cand.tfidf_score,
                        judge_votes=cand.judge_votes,
                        discovered_at=_utc_now(),
                    )
                    store.save_discovered(rec)
                    new_items.append(rec)
                    superseded_count += 1
                    continue
            selected_candidates.append(cand)
    else:
        selected_candidates = eligible_candidates

    return selected_candidates, new_items, superseded_count


async def _finalize_selected_candidates(
    watch: WatchSubscription,
    store: StudyWatchStore,
    settings: Settings,
    selected_candidates: list[_CandidateStudy],
    *,
    tracker: _WatchProgressTracker,
) -> tuple[list[DiscoveredStudyRecord], dict[str, int], list[str]]:
    """Download OA PDFs and either queue or run full LangGraph extraction on approved trials."""
    new_items: list[DiscoveredStudyRecord] = []
    source_errors: list[str] = []
    pdfs_downloaded_count = 0
    extracted_count = 0
    queued_abstract_count = 0
    queued_extract_count = 0
    failed_count = 0
    # Resolve shared plan once if watch has extraction_question and no pinned plan yet
    shared_plan: ExtractionPlan | None = watch.extraction_plan
    if selected_candidates and watch.auto_extract and not shared_plan and watch.extraction_question:
        try:
            shared_plan = await _pkg.generate_extraction_plan(watch.extraction_question, settings)
            store.set_watch_plan(watch.id, shared_plan)
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            source_errors.append(f"plan_generation: {exc}")

    pdf_dest_dir = (
        Path(watch.pdf_dir).expanduser()
        if watch.pdf_dir
        else (
            Path(watch.out_dir).expanduser() / "pdfs"
            if watch.out_dir
            else Path(settings.watcher_db_path).parent / "pdfs" / watch.id
        )
    )

    for cand_pos, cand in enumerate(selected_candidates, start=1):
        discovered_at = _utc_now()
        rec_id = cand.existing_record_id or str(uuid.uuid4())
        if is_watch_cancelled(watch.id):
            # Preserve already-approved relevant trials as queued_for_extraction so nothing is lost on stop!
            rec = DiscoveredStudyRecord(
                id=rec_id,
                watch_id=watch.id,
                dedup_key=cand.dedup_key,
                source=cand.source,
                external_id=cand.external_id,
                title=cand.title,
                journal=cand.journal,
                pub_date=cand.pub_date,
                doi=cand.doi,
                nct_id=cand.nct_id,
                trial_name=cand.trial_name,
                url=cand.url,
                pdf_path=cand.pdf_path,
                abstract=cand.abstract,
                is_open_access=cand.is_open_access,
                status="queued_for_extraction",
                study_category=cand.study_category,
                readout_type=cand.readout_type,
                readout_label=cand.readout_label,
                median_followup_months=cand.median_followup_months,
                tfidf_score=cand.tfidf_score,
                judge_votes=cand.judge_votes,
                discovered_at=discovered_at,
            )
            store.save_discovered(rec)
            new_items.append(rec)
            queued_extract_count += 1
            continue
        item_label = f"{cand.trial_name or cand.nct_id or cand.external_id}: {(cand.title or '')[:70]}"
        tracker.update(
            phase="Extracting trials" if watch.auto_extract else "Checking open-access PDFs",
            current_step=cand_pos,
            total_steps=len(selected_candidates),
            current_item=item_label,
        )

        # Attempt to download open-access PDF whenever enabled (for non-local sources)
        saved_pdf_path = cand.pdf_path
        downloaded_pdf_url: str | None = None
        if watch.download_pdfs and not saved_pdf_path and cand.source in {"europe_pmc", "pubmed"}:
            saved_pdf_path, downloaded_pdf_url = await _pkg.download_oa_pdf(cand, pdf_dest_dir)
            if saved_pdf_path:
                pdfs_downloaded_count += 1
                cand.is_open_access = True

        if not watch.auto_extract:
            rec = DiscoveredStudyRecord(
                id=rec_id,
                watch_id=watch.id,
                dedup_key=cand.dedup_key,
                source=cand.source,
                external_id=cand.external_id,
                title=cand.title,
                journal=cand.journal,
                pub_date=cand.pub_date,
                doi=cand.doi,
                nct_id=cand.nct_id,
                trial_name=cand.trial_name,
                url=cand.url,
                pdf_url=downloaded_pdf_url,
                pdf_path=saved_pdf_path,
                abstract=cand.abstract,
                is_open_access=cand.is_open_access,
                status="queued_for_extraction",
                study_category=cand.study_category,
                readout_type=cand.readout_type,
                readout_label=cand.readout_label,
                median_followup_months=cand.median_followup_months,
                tfidf_score=cand.tfidf_score,
                judge_votes=cand.judge_votes,
                discovered_at=discovered_at,
            )
            store.save_discovered(rec)
            new_items.append(rec)
            queued_extract_count += 1
            continue

        # Attempt to obtain full-text Markdown (prefer crisp JATS XML, fall back to Marker OCR on downloaded/local PDF)
        markdown = cand.markdown
        error_msg: str | None = None
        try:
            if markdown is None and cand.pmcid and cand.is_open_access:
                markdown = await _pkg.fetch_europe_pmc_fulltext_markdown(cand.pmcid)
            if markdown is None and saved_pdf_path:
                pdf_file = Path(saved_pdf_path)
                markdown = await _pkg.parse_pdf_cached(pdf_file.read_bytes(), pdf_file.name, settings)
        except (httpx.HTTPError, ET.ParseError, OSError, ValueError, RuntimeError) as exc:
            error_msg = f"Full-text retrieval failed: {exc}"

        if error_msg:
            rec = DiscoveredStudyRecord(
                id=rec_id,
                watch_id=watch.id,
                dedup_key=cand.dedup_key,
                source=cand.source,
                external_id=cand.external_id,
                title=cand.title,
                journal=cand.journal,
                pub_date=cand.pub_date,
                doi=cand.doi,
                nct_id=cand.nct_id,
                trial_name=cand.trial_name,
                url=cand.url,
                pdf_url=downloaded_pdf_url,
                pdf_path=saved_pdf_path,
                abstract=cand.abstract,
                is_open_access=cand.is_open_access,
                status="failed",
                study_category=cand.study_category,
                readout_type=cand.readout_type,
                readout_label=cand.readout_label,
                median_followup_months=cand.median_followup_months,
                tfidf_score=cand.tfidf_score,
                judge_votes=cand.judge_votes,
                error_message=error_msg,
                discovered_at=discovered_at,
            )
            store.save_discovered(rec)
            new_items.append(rec)
            failed_count += 1
            continue

        if not markdown or len(markdown.strip()) < 80:
            # Paywalled journal article or CT.gov trial without posted results -> queue digest entry
            rec = DiscoveredStudyRecord(
                id=rec_id,
                watch_id=watch.id,
                dedup_key=cand.dedup_key,
                source=cand.source,
                external_id=cand.external_id,
                title=cand.title,
                journal=cand.journal,
                pub_date=cand.pub_date,
                doi=cand.doi,
                nct_id=cand.nct_id,
                trial_name=cand.trial_name,
                url=cand.url,
                pdf_url=downloaded_pdf_url,
                pdf_path=saved_pdf_path,
                abstract=cand.abstract,
                is_open_access=False,
                status="queued_abstract_only",
                study_category=cand.study_category,
                readout_type=cand.readout_type,
                readout_label=cand.readout_label,
                median_followup_months=cand.median_followup_months,
                tfidf_score=cand.tfidf_score,
                judge_votes=cand.judge_votes,
                discovered_at=discovered_at,
            )
            store.save_discovered(rec)
            new_items.append(rec)
            queued_abstract_count += 1
            continue

        # Run LangGraph extraction workflow on the newly discovered full-text study
        thread_id = str(uuid.uuid4())
        try:
            graph_input = {
                "source_id": Path(saved_pdf_path).name if saved_pdf_path else cand.external_id,
                "markdown": markdown,
                "question": None if shared_plan else watch.extraction_question,
                "extraction_plan": shared_plan.model_dump() if shared_plan else None,
                "auto_plan": watch.auto_plan if (not shared_plan and not watch.extraction_question) else False,
                "include_ae": watch.include_ae,
                "max_chunks": 5,
                "enable_gap_fill": True,
                "gap_fill_attempts": 0,
                "max_gap_fill_attempts": 1,
                "retry_targets": ["metadata", "baseline", "endpoints", "ae"]
                if watch.include_ae
                else ["metadata", "baseline", "endpoints"],
            }
            graph_result = await _pkg.extraction_graph.ainvoke(
                graph_input,
                config={"configurable": {"thread_id": thread_id, "settings": settings}},
            )
            save_workflow_snapshot(thread_id, {**graph_input, **graph_result}, settings)
            study_obj = HarmonizedStudy.model_validate(graph_result["study"])
            cohort_fus = [
                c.endpoints.median_followup_months
                for c in study_obj.cohorts
                if c.endpoints.median_followup_months is not None
            ]
            resolved_fu = max(cohort_fus) if cohort_fus else cand.median_followup_months
            resolved_readout_type = (
                study_obj.metadata.readout_type
                if study_obj.metadata.readout_type and study_obj.metadata.readout_type != "unspecified"
                else cand.readout_type
            )
            rec = DiscoveredStudyRecord(
                id=rec_id,
                watch_id=watch.id,
                dedup_key=cand.dedup_key,
                source=cand.source,
                external_id=cand.external_id,
                title=cand.title,
                journal=cand.journal,
                pub_date=cand.pub_date,
                doi=cand.doi,
                nct_id=cand.nct_id or study_obj.metadata.nct_id,
                trial_name=study_obj.metadata.trial_name or cand.trial_name,
                url=cand.url,
                pdf_url=downloaded_pdf_url,
                pdf_path=saved_pdf_path,
                abstract=cand.abstract,
                is_open_access=True,
                status="extracted",
                study_category=cand.study_category,
                readout_type=resolved_readout_type,
                readout_label=study_obj.metadata.readout_label or cand.readout_label,
                median_followup_months=resolved_fu,
                tfidf_score=cand.tfidf_score,
                judge_votes=cand.judge_votes,
                thread_id=thread_id,
                warnings=graph_result.get("warnings", []),
                study=study_obj,
                discovered_at=discovered_at,
                extracted_at=_utc_now(),
            )
            store.save_discovered(rec)
            new_items.append(rec)
            extracted_count += 1
        except Exception as exc:  # noqa: BLE001
            rec = DiscoveredStudyRecord(
                id=rec_id,
                watch_id=watch.id,
                dedup_key=cand.dedup_key,
                source=cand.source,
                external_id=cand.external_id,
                title=cand.title,
                journal=cand.journal,
                pub_date=cand.pub_date,
                doi=cand.doi,
                nct_id=cand.nct_id,
                trial_name=cand.trial_name,
                url=cand.url,
                pdf_url=downloaded_pdf_url,
                pdf_path=saved_pdf_path,
                abstract=cand.abstract,
                is_open_access=cand.is_open_access,
                status="failed",
                study_category=cand.study_category,
                readout_type=cand.readout_type,
                readout_label=cand.readout_label,
                median_followup_months=cand.median_followup_months,
                tfidf_score=cand.tfidf_score,
                judge_votes=cand.judge_votes,
                error_message=str(exc),
                discovered_at=discovered_at,
            )
            store.save_discovered(rec)
            new_items.append(rec)
            failed_count += 1

    return (
        new_items,
        {
            "pdfs_downloaded": pdfs_downloaded_count,
            "extracted": extracted_count,
            "queued_abstract": queued_abstract_count,
            "queued_extract": queued_extract_count,
            "failed": failed_count,
        },
        source_errors,
    )


async def _run_watch_pass(
    watch: WatchSubscription,
    store: StudyWatchStore,
    settings: Settings,
    *,
    tracker: _WatchProgressTracker,
    resumed_candidates: list[_CandidateStudy],
    resume_only: bool,
    page_states: dict[str, dict[str, Any]] | None,
    round_label: str = "",
) -> tuple[list[DiscoveredStudyRecord], dict[str, int], list[str]]:
    """Execute one fetch -> Stage-0 -> Stage-1 -> Stage-2/3 pass."""
    target_indication = watch.indication or watch.condition or watch.query or watch.name

    fresh_candidates, source_errors = await _fetch_and_deduplicate_candidates(
        watch,
        store,
        tracker=tracker,
        resumed_candidates=resumed_candidates,
        resume_only=resume_only,
        page_states=page_states,
        round_label=round_label,
    )
    stage0_survivors, s0_items, s0_blocked = await _run_stage0_prefilter(
        watch,
        store,
        settings,
        fresh_candidates,
        resumed_candidates,
        target_indication=target_indication,
        resume_only=resume_only,
        tracker=tracker,
    )
    eligible, s1_items, pending_n, s1_blocked, s1_errors = await _run_stage1_judge_screening(
        watch,
        store,
        settings,
        stage0_survivors,
        target_indication=target_indication,
        tracker=tracker,
    )
    selected, s2_items, superseded_n = _apply_readout_policy(watch, store, eligible)
    s3_items, s3_counts, s3_errors = await _finalize_selected_candidates(
        watch,
        store,
        settings,
        selected,
        tracker=tracker,
    )

    return (
        [*s0_items, *s1_items, *s2_items, *s3_items],
        {
            "pdfs_downloaded": s3_counts["pdfs_downloaded"],
            "extracted": s3_counts["extracted"],
            "queued_abstract": s3_counts["queued_abstract"],
            "queued_extract": s3_counts["queued_extract"],
            "pending_screening": pending_n,
            "screened_out": s0_blocked + s1_blocked,
            "superseded": superseded_n,
            "failed": s3_counts["failed"],
        },
        [*source_errors, *s1_errors, *s3_errors],
    )


async def run_watch_cycle(
    watch_id: str,
    store: StudyWatchStore,
    settings: Settings,
    resume_only: bool = False,
    target_relevant_count: int | None = None,
    max_pages: int = 8,
    job_id: str | None = None,
) -> WatchRunResult:
    """Execute one or more paginated poll-and-screen cycles until `target_relevant_count` is reached (or resume paused screening)."""
    watch = store.get_watch(watch_id)
    if not watch:
        raise ValueError(f"Watch '{watch_id}' not found")

    checked_at = _utc_now()
    existing_pending_records = store.list_discovered(watch.id, status="pending_screening")
    resumed_candidates = [_record_to_candidate(r) for r in existing_pending_records]

    effective_target = target_relevant_count if target_relevant_count is not None else watch.target_relevant_count
    op_label = (
        "Resume Screening"
        if resume_only
        else (f"Discover & Screen (Target: {effective_target})" if effective_target else "Discover & Screen")
    )
    tracker = _WatchProgressTracker(watch.id, op_label, store=store, job_id=job_id)

    def _count_relevant() -> int:
        return sum(
            1
            for r in store.list_discovered(watch.id)
            if r.status not in {"screened_out", "pending_screening", "failed"}
        )

    all_new_items: list[DiscoveredStudyRecord] = []
    all_source_errors: list[str] = []
    totals = {
        "pdfs_downloaded": 0,
        "extracted": 0,
        "queued_abstract": 0,
        "queued_extract": 0,
        "pending_screening": 0,
        "screened_out": 0,
        "superseded": 0,
        "failed": 0,
    }

    if effective_target and not resume_only and not resumed_candidates and _count_relevant() >= effective_target:
        cur_rel = _count_relevant()
        early_res = WatchRunResult(
            watch_id=watch.id,
            watch_name=watch.name,
            checked_at=checked_at,
            sources_checked=watch.sources,
            new_discovered=0,
            pdfs_downloaded_count=0,
            extracted_count=0,
            queued_abstract_only_count=0,
            queued_for_extraction_count=0,
            pending_screening_count=0,
            screened_out_count=0,
            superseded_count=0,
            failed_count=0,
            source_errors=[],
            new_items=[],
        )
        tracker.finish(
            f"Already at {cur_rel}/{effective_target} relevant trials — raise Target to search deeper.",
            result=early_res,
        )
        return early_res

    max_rounds = 1 if (resume_only or not effective_target) else max(1, min(max_pages, 10))
    page_states: dict[str, dict[str, Any]] | None = (
        {src: {"has_more": True} for src in watch.sources} if (effective_target and not resume_only) else None
    )

    for page_round in range(1, max_rounds + 1):
        round_label = f"[Page {page_round}] " if effective_target and not resume_only else ""
        pass_items, pass_counts, pass_errors = await _run_watch_pass(
            watch,
            store,
            settings,
            tracker=tracker,
            resumed_candidates=resumed_candidates if page_round == 1 else [],
            resume_only=resume_only,
            page_states=page_states,
            round_label=round_label,
        )
        all_new_items.extend(pass_items)
        all_source_errors.extend(pass_errors)
        for k, v in pass_counts.items():
            totals[k] += v

        if not effective_target or resume_only:
            break
        if is_watch_cancelled(watch.id) or pass_counts["pending_screening"] > 0:
            break
        cur_rel = _count_relevant()
        tracker.update(log=f"Page {page_round} complete: {cur_rel}/{effective_target} relevant trial(s) so far.")
        if cur_rel >= effective_target:
            tracker.update(log=f"Reached target of {effective_target} relevant trial(s)!")
            break
        if page_states is None or not any(
            page_states[s].get("has_more") for s in watch.sources if s != "local_folder"
        ):
            tracker.update(log="All configured sources exhausted before hitting target count.")
            break

    latest_flags = store.recompute_latest_readouts(watch.id)
    all_new_items = [
        item.model_copy(update={"is_latest_readout": latest_flags.get(item.id, item.is_latest_readout)})
        for item in all_new_items
    ]

    store.mark_checked(watch.id, checked_at)

    if watch.out_dir and totals["extracted"] > 0:
        _write_watch_exports(
            watch.out_dir,
            store.list_discovered(watch.id, status="extracted"),
            latest_only=(watch.readout_policy == "latest_only"),
        )

    pending_note = (
        f", {totals['pending_screening']} paused pending screening (switch models & click Resume Screening)"
        if totals["pending_screening"]
        else ""
    )
    target_note = f" ({_count_relevant()}/{effective_target} target relevant)" if effective_target else ""
    run_result = WatchRunResult(
        watch_id=watch.id,
        watch_name=watch.name,
        checked_at=checked_at,
        sources_checked=watch.sources,
        new_discovered=len(all_new_items),
        pdfs_downloaded_count=totals["pdfs_downloaded"],
        extracted_count=totals["extracted"],
        queued_abstract_only_count=totals["queued_abstract"],
        queued_for_extraction_count=totals["queued_extract"],
        pending_screening_count=totals["pending_screening"],
        screened_out_count=totals["screened_out"],
        superseded_count=totals["superseded"],
        failed_count=totals["failed"],
        source_errors=all_source_errors,
        new_items=all_new_items,
    )
    tracker.finish(
        f"Done{target_note}: {totals['extracted']} extracted, {totals['queued_extract']} queued, "
        f"{totals['queued_abstract']} paywalled, {totals['screened_out']} blocked, {totals['failed']} failed{pending_note}.",
        result=run_result,
        cancelled=is_watch_cancelled(watch.id, store=store),
    )
    return run_result


async def extract_queued_watch_studies(
    watch_id: str,
    store: StudyWatchStore,
    settings: Settings,
    latest_only: bool = False,
    include_abstract_only: bool = False,
    fallback_to_ctgov: bool = True,
    job_id: str | None = None,
) -> WatchRunResult:
    """Download OA PDFs (if missing) and run full extraction on queued (and optionally paywalled) studies in a watch."""
    watch = store.get_watch(watch_id)
    if not watch:
        raise ValueError(f"Watch '{watch_id}' not found")

    checked_at = _utc_now()
    op_label = "Backfill Paywalled via CT.gov" if include_abstract_only else "Extract Queued Trials"
    tracker = _WatchProgressTracker(watch.id, op_label, store=store, job_id=job_id)
    queued = store.list_discovered(watch.id, status="queued_for_extraction")
    if include_abstract_only:
        queued.extend(store.list_discovered(watch.id, status="queued_abstract_only"))
    else:
        # Also automatically retry studies that previously failed (e.g., transient API 429/timeout)
        queued.extend(store.list_discovered(watch.id, status="failed"))
    if latest_only:
        queued = [r for r in queued if r.is_latest_readout is True]
    tracker.update(
        phase="Preparing extraction plan",
        current_step=0,
        total_steps=len(queued),
        log=f"Queued {len(queued)} study/studies for extraction.",
    )

    # Track NCT IDs already extracted in this watch so CT.gov fallback doesn't duplicate an already-extracted trial
    already_extracted_ncts: set[str] = {
        r.nct_id.upper()
        for r in store.list_discovered(watch.id, status="extracted")
        if r.nct_id
    }

    source_errors: list[str] = []
    shared_plan: ExtractionPlan | None = watch.extraction_plan
    if queued and not shared_plan and watch.extraction_question:
        try:
            shared_plan = await _pkg.generate_extraction_plan(watch.extraction_question, settings)
            store.set_watch_plan(watch.id, shared_plan)
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            source_errors.append(f"plan_generation: {exc}")

    pdf_dest_dir = (
        Path(watch.pdf_dir).expanduser()
        if watch.pdf_dir
        else (
            Path(watch.out_dir).expanduser() / "pdfs"
            if watch.out_dir
            else Path(settings.watcher_db_path).parent / "pdfs" / watch.id
        )
    )

    processed: list[DiscoveredStudyRecord] = []
    pdfs_downloaded_count = 0
    extracted_count = 0
    queued_abstract_count = 0
    failed_count = 0

    for pos, rec in enumerate(queued, start=1):
        if is_watch_cancelled(watch.id):
            tracker.update(log="Stopped early by user request (already-extracted trials are saved).")
            break
        study_label = f"{rec.trial_name or rec.nct_id or rec.external_id}: {(rec.title or '')[:70]}"
        tracker.update(
            phase=f"Extracting trials ({pos}/{len(queued)})",
            current_step=pos,
            total_steps=len(queued),
            current_item=study_label,
            log=f"[{pos}/{len(queued)}] Fetching full text for {rec.trial_name or rec.external_id}…",
        )
        pmcid: str | None = None
        if rec.url and "/PMC/" in rec.url:
            pmcid = rec.url.rstrip("/").split("/")[-1]
        elif rec.external_id.upper().startswith("PMC"):
            pmcid = rec.external_id.upper()
        doi = rec.doi
        epmc_pdf_urls: list[str] = []
        if not pmcid and rec.source in {"pubmed", "europe_pmc"} and rec.external_id.isdigit():
            pmcid, found_doi, epmc_pdf_urls = await _pkg.lookup_epmc_article_meta(rec.external_id)
            doi = doi or found_doi

        saved_pdf_path = rec.pdf_path
        downloaded_pdf_url = rec.pdf_url
        if watch.download_pdfs and not saved_pdf_path and rec.source in {"pubmed", "europe_pmc"}:
            cand_stub = _CandidateStudy(
                dedup_key=rec.dedup_key,
                source=rec.source,
                external_id=rec.external_id,
                title=rec.title,
                doi=doi,
                nct_id=rec.nct_id,
                trial_name=rec.trial_name,
                pmcid=pmcid,
                pdf_urls=epmc_pdf_urls,
                readout_type=rec.readout_type,
            )
            saved_pdf_path, downloaded_pdf_url = await _pkg.download_oa_pdf(cand_stub, pdf_dest_dir)
            if saved_pdf_path:
                pdfs_downloaded_count += 1

        markdown: str | None = None
        used_ctgov_fallback = False
        error_msg: str | None = None
        try:
            if rec.source == "clinicaltrials" and rec.nct_id:
                markdown = await _pkg.fetch_clinicaltrials_study_markdown(rec.nct_id)
            if markdown is None and pmcid:
                markdown = await _pkg.fetch_europe_pmc_fulltext_markdown(pmcid)
            if markdown is None and saved_pdf_path:
                pdf_file = Path(saved_pdf_path)
                markdown = await _pkg.parse_pdf_cached(pdf_file.read_bytes(), pdf_file.name, settings)
            # Sanctioned NIH/NLM fallback: extract from ClinicalTrials.gov resultsSection when paper is paywalled
            if (
                markdown is None
                and fallback_to_ctgov
                and rec.source in {"pubmed", "europe_pmc"}
                and rec.nct_id
                and rec.nct_id.upper() not in already_extracted_ncts
            ):
                ct_md = await _pkg.fetch_clinicaltrials_study_markdown(rec.nct_id)
                if ct_md and len(ct_md.strip()) >= 80:
                    markdown = ct_md
                    used_ctgov_fallback = True
        except (httpx.HTTPError, ET.ParseError, OSError, ValueError, RuntimeError) as exc:
            error_msg = f"Full-text retrieval failed: {exc}"

        if error_msg:
            updated = rec.model_copy(
                update={
                    "doi": doi,
                    "pdf_path": saved_pdf_path,
                    "pdf_url": downloaded_pdf_url,
                    "status": "failed",
                    "error_message": error_msg,
                }
            )
            store.save_discovered(updated)
            processed.append(updated)
            failed_count += 1
            continue

        if not markdown or len(markdown.strip()) < 80:
            updated = rec.model_copy(
                update={
                    "doi": doi,
                    "pdf_path": saved_pdf_path,
                    "pdf_url": downloaded_pdf_url,
                    "is_open_access": False,
                    "status": "queued_abstract_only",
                }
            )
            store.save_discovered(updated)
            processed.append(updated)
            queued_abstract_count += 1
            tracker.update(log=f"Paywalled (no OA full text / CT.gov results): {rec.trial_name or rec.external_id}")
            continue

        thread_id = str(uuid.uuid4())
        try:
            graph_input = {
                "source_id": Path(saved_pdf_path).name if saved_pdf_path else rec.external_id,
                "markdown": markdown,
                "question": None if shared_plan else watch.extraction_question,
                "extraction_plan": shared_plan.model_dump() if shared_plan else None,
                "auto_plan": watch.auto_plan if (not shared_plan and not watch.extraction_question) else False,
                "include_ae": watch.include_ae,
                "max_chunks": 5,
                "enable_gap_fill": True,
                "gap_fill_attempts": 0,
                "max_gap_fill_attempts": 1,
                "retry_targets": ["metadata", "baseline", "endpoints", "ae"]
                if watch.include_ae
                else ["metadata", "baseline", "endpoints"],
            }
            graph_result = await _pkg.extraction_graph.ainvoke(
                graph_input,
                config={"configurable": {"thread_id": thread_id, "settings": settings}},
            )
            save_workflow_snapshot(thread_id, {**graph_input, **graph_result}, settings)
            study_obj = HarmonizedStudy.model_validate(graph_result["study"])
            cohort_fus = [
                c.endpoints.median_followup_months
                for c in study_obj.cohorts
                if c.endpoints.median_followup_months is not None
            ]
            resolved_fu = max(cohort_fus) if cohort_fus else rec.median_followup_months
            resolved_readout_type = (
                study_obj.metadata.readout_type
                if study_obj.metadata.readout_type and study_obj.metadata.readout_type != "unspecified"
                else rec.readout_type
            )
            warnings = list(graph_result.get("warnings", []))
            if used_ctgov_fallback and rec.nct_id:
                warnings.insert(
                    0,
                    f"Extracted via ClinicalTrials.gov resultsSection fallback for {rec.nct_id} (journal article paywalled).",
                )
            resolved_nct = rec.nct_id or study_obj.metadata.nct_id
            if resolved_nct:
                already_extracted_ncts.add(resolved_nct.upper())
            updated = rec.model_copy(
                update={
                    "doi": doi,
                    "nct_id": resolved_nct,
                    "trial_name": _clean_optional_str(study_obj.metadata.trial_name) or rec.trial_name,
                    "pdf_path": saved_pdf_path,
                    "pdf_url": downloaded_pdf_url,
                    "is_open_access": not used_ctgov_fallback,
                    "status": "extracted",
                    "readout_type": resolved_readout_type,
                    "readout_label": _clean_optional_str(study_obj.metadata.readout_label) or rec.readout_label,
                    "median_followup_months": resolved_fu,
                    "thread_id": thread_id,
                    "warnings": warnings,
                    "error_message": None,
                    "study": study_obj,
                    "extracted_at": _utc_now(),
                }
            )
            store.save_discovered(updated)
            processed.append(updated)
            extracted_count += 1
            src_note = " via CT.gov fallback" if used_ctgov_fallback else ""
            tracker.update(
                log=f"Extracted {updated.trial_name or updated.external_id}{src_note} ({len(study_obj.cohorts)} cohort row(s)).",
            )
        except Exception as exc:  # noqa: BLE001
            updated = rec.model_copy(
                update={
                    "doi": doi,
                    "pdf_path": saved_pdf_path,
                    "pdf_url": downloaded_pdf_url,
                    "status": "failed",
                    "error_message": str(exc),
                }
            )
            store.save_discovered(updated)
            processed.append(updated)
            failed_count += 1
            tracker.update(log=f"Failed {rec.trial_name or rec.external_id}: {exc}")

    latest_flags = store.recompute_latest_readouts(watch.id)
    processed = [
        item.model_copy(update={"is_latest_readout": latest_flags.get(item.id, item.is_latest_readout)})
        for item in processed
    ]
    if watch.out_dir and extracted_count > 0:
        _write_watch_exports(
            watch.out_dir,
            store.list_discovered(watch.id, status="extracted"),
            latest_only=(watch.readout_policy == "latest_only"),
        )

    extract_res = WatchRunResult(
        watch_id=watch.id,
        watch_name=watch.name,
        checked_at=checked_at,
        sources_checked=watch.sources,
        new_discovered=len(processed),
        pdfs_downloaded_count=pdfs_downloaded_count,
        extracted_count=extracted_count,
        queued_abstract_only_count=queued_abstract_count,
        queued_for_extraction_count=0,
        failed_count=failed_count,
        source_errors=source_errors,
        new_items=processed,
    )
    tracker.finish(
        f"Extraction finished: {extracted_count} extracted, {queued_abstract_count} paywalled, {failed_count} failed.",
        result=extract_res,
        cancelled=is_watch_cancelled(watch.id, store=store),
    )
    return extract_res


async def extract_uploaded_pdf_for_watch(
    watch_id: str,
    pdf_bytes: bytes,
    filename: str,
    store: StudyWatchStore,
    settings: Settings,
    target_study_id: str | None = None,
) -> DiscoveredStudyRecord:
    """Attach an uploaded PDF (e.g., institutional paywalled paper) to a watch or existing study and extract it."""
    watch = store.get_watch(watch_id)
    if not watch:
        raise ValueError(f"Watch '{watch_id}' not found")

    existing_rec: DiscoveredStudyRecord | None = None
    if target_study_id:
        existing_rec = store.get_discovered(watch_id, target_study_id)
        if not existing_rec:
            raise ValueError(f"Study '{target_study_id}' not found in watch '{watch_id}'")

    pdf_dest_dir = (
        Path(watch.pdf_dir).expanduser()
        if watch.pdf_dir
        else (
            Path(watch.out_dir).expanduser() / "pdfs"
            if watch.out_dir
            else Path(settings.watcher_db_path).parent / "pdfs" / watch.id
        )
    )
    pdf_dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(filename or "uploaded_study.pdf").name).strip("_")
    if not safe_name.lower().endswith(".pdf"):
        safe_name = f"{safe_name}.pdf"
    saved_path = (pdf_dest_dir / safe_name).resolve()
    saved_path.write_bytes(pdf_bytes)

    shared_plan: ExtractionPlan | None = watch.extraction_plan
    if not shared_plan and watch.extraction_question:
        shared_plan = await _pkg.generate_extraction_plan(watch.extraction_question, settings)
        store.set_watch_plan(watch.id, shared_plan)

    markdown = await _pkg.parse_pdf_cached(pdf_bytes, saved_path.name, settings)
    thread_id = str(uuid.uuid4())
    graph_input = {
        "source_id": saved_path.name,
        "markdown": markdown,
        "question": None if shared_plan else watch.extraction_question,
        "extraction_plan": shared_plan.model_dump() if shared_plan else None,
        "auto_plan": watch.auto_plan if (not shared_plan and not watch.extraction_question) else False,
        "include_ae": watch.include_ae,
        "max_chunks": 5,
        "enable_gap_fill": True,
        "gap_fill_attempts": 0,
        "max_gap_fill_attempts": 1,
        "retry_targets": ["metadata", "baseline", "endpoints", "ae"]
        if watch.include_ae
        else ["metadata", "baseline", "endpoints"],
    }
    graph_result = await _pkg.extraction_graph.ainvoke(
        graph_input,
        config={"configurable": {"thread_id": thread_id, "settings": settings}},
    )
    save_workflow_snapshot(thread_id, {**graph_input, **graph_result}, settings)
    study_obj = HarmonizedStudy.model_validate(graph_result["study"])
    cohort_fus = [
        c.endpoints.median_followup_months
        for c in study_obj.cohorts
        if c.endpoints.median_followup_months is not None
    ]
    resolved_fu = max(cohort_fus) if cohort_fus else (existing_rec.median_followup_months if existing_rec else None)
    now = _utc_now()

    if existing_rec:
        resolved_readout = (
            study_obj.metadata.readout_type
            if study_obj.metadata.readout_type and study_obj.metadata.readout_type != "unspecified"
            else existing_rec.readout_type
        )
        rec = existing_rec.model_copy(
            update={
                "nct_id": existing_rec.nct_id or study_obj.metadata.nct_id,
                "trial_name": _clean_optional_str(study_obj.metadata.trial_name) or existing_rec.trial_name,
                "pdf_path": str(saved_path),
                "is_open_access": True,
                "status": "extracted",
                "readout_type": resolved_readout,
                "readout_label": _clean_optional_str(study_obj.metadata.readout_label) or existing_rec.readout_label,
                "median_followup_months": resolved_fu,
                "thread_id": thread_id,
                "warnings": graph_result.get("warnings", []),
                "error_message": None,
                "study": study_obj,
                "extracted_at": now,
            }
        )
    else:
        digest = hashlib.sha256(pdf_bytes).hexdigest()
        rec = DiscoveredStudyRecord(
            id=str(uuid.uuid4()),
            watch_id=watch.id,
            dedup_key=f"file:{digest}",
            source="local_folder",
            external_id=saved_path.name,
            title=study_obj.metadata.trial_name or saved_path.stem.replace("_", " "),
            journal="Uploaded PDF",
            pub_date=str(study_obj.metadata.publication_year) if study_obj.metadata.publication_year else now[:10],
            nct_id=study_obj.metadata.nct_id,
            trial_name=_clean_optional_str(study_obj.metadata.trial_name),
            url=str(saved_path),
            pdf_path=str(saved_path),
            is_open_access=True,
            status="extracted",
            readout_type=study_obj.metadata.readout_type,
            readout_label=_clean_optional_str(study_obj.metadata.readout_label),
            median_followup_months=resolved_fu,
            thread_id=thread_id,
            warnings=graph_result.get("warnings", []),
            study=study_obj,
            discovered_at=now,
            extracted_at=now,
        )

    store.save_discovered(rec)
    latest_flags = store.recompute_latest_readouts(watch.id)
    rec = rec.model_copy(update={"is_latest_readout": latest_flags.get(rec.id, rec.is_latest_readout)})
    if watch.out_dir:
        _write_watch_exports(
            watch.out_dir,
            store.list_discovered(watch.id, status="extracted"),
            latest_only=(watch.readout_policy == "latest_only"),
        )
    return rec


async def review_watch_study_with_feedback(
    watch_id: str,
    study_id: str,
    feedback: str,
    retry_targets: list[str],
    store: StudyWatchStore,
    settings: Settings,
) -> DiscoveredStudyRecord:
    """Re-run extraction on an extracted watch study using human-in-the-loop feedback and persist the updated record."""
    watch = store.get_watch(watch_id)
    if not watch:
        raise ValueError(f"Watch '{watch_id}' not found")
    rec = store.get_discovered(watch_id, study_id)
    if not rec:
        raise ValueError(f"Study '{study_id}' not found in watch '{watch_id}'")

    thread_id = rec.thread_id or str(uuid.uuid4())
    decision = {
        "approved": False,
        "feedback": feedback.strip(),
        "retry_targets": retry_targets or ["metadata", "baseline", "endpoints", "ae"],
    }

    try:
        result, _ = await resume_or_replay_review(thread_id, decision, settings)
    except KeyError:
        # Older extracted record without a persisted workflow snapshot -> reconstruct markdown from PDF / EPMC / CT.gov
        markdown: str | None = None
        if rec.pdf_path and Path(rec.pdf_path).exists():
            pdf_file = Path(rec.pdf_path)
            markdown = await _pkg.parse_pdf_cached(pdf_file.read_bytes(), pdf_file.name, settings)
        if markdown is None:
            pmcid: str | None = None
            if rec.url and "/PMC/" in rec.url:
                pmcid = rec.url.rstrip("/").split("/")[-1]
            elif rec.external_id.upper().startswith("PMC"):
                pmcid = rec.external_id.upper()
            if pmcid:
                markdown = await _pkg.fetch_europe_pmc_fulltext_markdown(pmcid)
        if markdown is None and rec.nct_id:
            markdown = await _pkg.fetch_clinicaltrials_study_markdown(rec.nct_id)
        if not markdown or len(markdown.strip()) < 80:
            raise ValueError(
                "Could not locate full text (PDF, Europe PMC XML, or CT.gov results) to re-run this study. "
                "Upload the PDF for this row first."
            ) from None

        shared_plan = watch.extraction_plan or (rec.study.plan if rec.study else None)
        graph_input = {
            "source_id": Path(rec.pdf_path).name if rec.pdf_path else rec.external_id,
            "markdown": markdown,
            "question": None if shared_plan else watch.extraction_question,
            "extraction_plan": shared_plan.model_dump() if shared_plan else None,
            "auto_plan": False if shared_plan else watch.auto_plan,
            "include_ae": watch.include_ae,
            "max_chunks": 7,
            "enable_gap_fill": True,
            "gap_fill_attempts": 0,
            "max_gap_fill_attempts": 1,
            "retry_targets": decision["retry_targets"],
            "user_feedback": decision["feedback"],
            "study": rec.study.model_dump() if rec.study else None,
        }
        result = await _pkg.extraction_graph.ainvoke(
            graph_input,
            config={"configurable": {"thread_id": thread_id, "settings": settings}},
        )
        save_workflow_snapshot(thread_id, {**graph_input, **result}, settings)

    study_obj = HarmonizedStudy.model_validate(result["study"])
    cohort_fus = [
        c.endpoints.median_followup_months
        for c in study_obj.cohorts
        if c.endpoints.median_followup_months is not None
    ]
    resolved_fu = max(cohort_fus) if cohort_fus else rec.median_followup_months
    resolved_readout = (
        study_obj.metadata.readout_type
        if study_obj.metadata.readout_type and study_obj.metadata.readout_type != "unspecified"
        else rec.readout_type
    )
    updated = rec.model_copy(
        update={
            "nct_id": rec.nct_id or study_obj.metadata.nct_id,
            "trial_name": _clean_optional_str(study_obj.metadata.trial_name) or rec.trial_name,
            "readout_type": resolved_readout,
            "readout_label": _clean_optional_str(study_obj.metadata.readout_label) or rec.readout_label,
            "median_followup_months": resolved_fu,
            "thread_id": thread_id,
            "warnings": result.get("warnings", []),
            "study": study_obj,
            "extracted_at": _utc_now(),
        }
    )
    store.save_discovered(updated)
    latest_flags = store.recompute_latest_readouts(watch.id)
    updated = updated.model_copy(update={"is_latest_readout": latest_flags.get(updated.id, updated.is_latest_readout)})
    if watch.out_dir:
        _write_watch_exports(
            watch.out_dir,
            store.list_discovered(watch.id, status="extracted"),
            latest_only=(watch.readout_policy == "latest_only"),
        )
    return updated
