from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path

from app.exporter import readout_rank_key, trial_group_key
from app.planner import sanitize_plan
from app.schemas import ExtractionPlan, HarmonizedStudy
from app.watcher.models import (
    DiscoveredStatus,
    DiscoveredStudyRecord,
    JudgeVote,
    WatchCreateRequest,
    WatchSubscription,
    WatchUpdateRequest,
    _CandidateStudy,
    _utc_now,
)


class StudyWatchStore:
    """SQLite-backed storage for opt-in study watches and discovered/extracted studies."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS watches (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    indication TEXT,
                    search_instructions TEXT,
                    sources_json TEXT NOT NULL,
                    query TEXT,
                    condition TEXT,
                    intervention TEXT,
                    local_folder TEXT,
                    extraction_question TEXT,
                    extraction_plan_json TEXT,
                    auto_plan INTEGER NOT NULL DEFAULT 1,
                    auto_extract INTEGER NOT NULL DEFAULT 1,
                    download_pdfs INTEGER NOT NULL DEFAULT 1,
                    pdf_dir TEXT,
                    open_access_only INTEGER NOT NULL DEFAULT 0,
                    clinical_trials_only INTEGER NOT NULL DEFAULT 1,
                    screen_relevance INTEGER NOT NULL DEFAULT 1,
                    screening_models_json TEXT NOT NULL DEFAULT '[]',
                    screening_consensus TEXT NOT NULL DEFAULT 'majority',
                    min_tfidf_score REAL NOT NULL DEFAULT 0.05,
                    follow_ctgov_publications INTEGER NOT NULL DEFAULT 1,
                    readout_policy TEXT NOT NULL DEFAULT 'all',
                    include_ae INTEGER NOT NULL DEFAULT 1,
                    start_date TEXT,
                    end_date TEXT,
                    lookback_days INTEGER,
                    max_results_per_source INTEGER NOT NULL DEFAULT 10,
                    out_dir TEXT,
                    created_at TEXT NOT NULL,
                    last_checked_at TEXT
                );

                CREATE TABLE IF NOT EXISTS discovered_studies (
                    id TEXT PRIMARY KEY,
                    watch_id TEXT NOT NULL,
                    dedup_key TEXT NOT NULL,
                    source TEXT NOT NULL,
                    external_id TEXT NOT NULL,
                    title TEXT,
                    journal TEXT,
                    pub_date TEXT,
                    doi TEXT,
                    nct_id TEXT,
                    trial_name TEXT,
                    url TEXT,
                    pdf_url TEXT,
                    pdf_path TEXT,
                    abstract TEXT,
                    is_open_access INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    study_category TEXT,
                    rejection_reason TEXT,
                    readout_type TEXT,
                    readout_label TEXT,
                    median_followup_months REAL,
                    is_latest_readout INTEGER,
                    tfidf_score REAL,
                    judge_votes_json TEXT NOT NULL DEFAULT '[]',
                    thread_id TEXT,
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    error_message TEXT,
                    study_json TEXT,
                    discovered_at TEXT NOT NULL,
                    extracted_at TEXT,
                    UNIQUE(watch_id, dedup_key),
                    FOREIGN KEY(watch_id) REFERENCES watches(id) ON DELETE CASCADE
                );
                """
            )
            # Safe additive migrations for existing SQLite databases
            watch_cols = {r["name"] for r in conn.execute("PRAGMA table_info(watches)").fetchall()}
            for col, ddl in (
                ("indication", "TEXT"),
                ("search_instructions", "TEXT"),
                ("download_pdfs", "INTEGER NOT NULL DEFAULT 1"),
                ("pdf_dir", "TEXT"),
                ("open_access_only", "INTEGER NOT NULL DEFAULT 0"),
                ("clinical_trials_only", "INTEGER NOT NULL DEFAULT 1"),
                ("screen_relevance", "INTEGER NOT NULL DEFAULT 1"),
                ("screening_models_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("screening_consensus", "TEXT NOT NULL DEFAULT 'majority'"),
                ("min_tfidf_score", "REAL NOT NULL DEFAULT 0.05"),
                ("follow_ctgov_publications", "INTEGER NOT NULL DEFAULT 1"),
                ("readout_policy", "TEXT NOT NULL DEFAULT 'all'"),
                ("start_date", "TEXT"),
                ("end_date", "TEXT"),
                ("target_relevant_count", "INTEGER"),
            ):
                if col not in watch_cols:
                    conn.execute(f"ALTER TABLE watches ADD COLUMN {col} {ddl}")

            study_cols = {r["name"] for r in conn.execute("PRAGMA table_info(discovered_studies)").fetchall()}
            for col, ddl in (
                ("pdf_url", "TEXT"),
                ("pdf_path", "TEXT"),
                ("trial_name", "TEXT"),
                ("study_category", "TEXT"),
                ("rejection_reason", "TEXT"),
                ("readout_type", "TEXT"),
                ("readout_label", "TEXT"),
                ("median_followup_months", "REAL"),
                ("is_latest_readout", "INTEGER"),
                ("tfidf_score", "REAL"),
                ("judge_votes_json", "TEXT NOT NULL DEFAULT '[]'"),
            ):
                if col not in study_cols:
                    conn.execute(f"ALTER TABLE discovered_studies ADD COLUMN {col} {ddl}")

    @staticmethod
    def _row_to_watch(row: sqlite3.Row) -> WatchSubscription:
        plan = (
            ExtractionPlan.model_validate_json(row["extraction_plan_json"])
            if row["extraction_plan_json"]
            else None
        )
        return WatchSubscription(
            id=row["id"],
            name=row["name"],
            enabled=bool(row["enabled"]),
            indication=row["indication"],
            search_instructions=row["search_instructions"],
            sources=json.loads(row["sources_json"]),
            query=row["query"],
            condition=row["condition"],
            intervention=row["intervention"],
            local_folder=row["local_folder"],
            extraction_question=row["extraction_question"],
            extraction_plan=plan,
            auto_plan=bool(row["auto_plan"]),
            auto_extract=bool(row["auto_extract"]),
            download_pdfs=bool(row["download_pdfs"]),
            pdf_dir=row["pdf_dir"],
            open_access_only=bool(row["open_access_only"]),
            clinical_trials_only=bool(row["clinical_trials_only"]),
            screen_relevance=bool(row["screen_relevance"]),
            screening_models=json.loads(row["screening_models_json"] or "[]"),
            screening_consensus=row["screening_consensus"] or "majority",
            min_tfidf_score=float(row["min_tfidf_score"]) if row["min_tfidf_score"] is not None else 0.05,
            follow_ctgov_publications=bool(row["follow_ctgov_publications"]),
            readout_policy=row["readout_policy"] or "all",
            include_ae=bool(row["include_ae"]),
            start_date=row["start_date"],
            end_date=row["end_date"],
            lookback_days=int(row["lookback_days"]) if row["lookback_days"] else None,
            max_results_per_source=int(row["max_results_per_source"]),
            target_relevant_count=int(row["target_relevant_count"])
            if row["target_relevant_count"] is not None
            else None,
            out_dir=row["out_dir"],
            created_at=row["created_at"],
            last_checked_at=row["last_checked_at"],
        )

    @staticmethod
    def _row_to_discovered(row: sqlite3.Row) -> DiscoveredStudyRecord:
        study = HarmonizedStudy.model_validate_json(row["study_json"]) if row["study_json"] else None
        return DiscoveredStudyRecord(
            id=row["id"],
            watch_id=row["watch_id"],
            dedup_key=row["dedup_key"],
            source=row["source"],
            external_id=row["external_id"],
            title=row["title"],
            journal=row["journal"],
            pub_date=row["pub_date"],
            doi=row["doi"],
            nct_id=row["nct_id"],
            trial_name=row["trial_name"],
            url=row["url"],
            pdf_url=row["pdf_url"],
            pdf_path=row["pdf_path"],
            abstract=row["abstract"],
            is_open_access=bool(row["is_open_access"]),
            status=row["status"],
            study_category=row["study_category"],
            rejection_reason=row["rejection_reason"],
            readout_type=row["readout_type"],
            readout_label=row["readout_label"],
            median_followup_months=float(row["median_followup_months"])
            if row["median_followup_months"] is not None
            else None,
            is_latest_readout=bool(row["is_latest_readout"])
            if row["is_latest_readout"] is not None
            else None,
            tfidf_score=float(row["tfidf_score"]) if row["tfidf_score"] is not None else None,
            judge_votes=[JudgeVote.model_validate(v) for v in json.loads(row["judge_votes_json"] or "[]")],
            thread_id=row["thread_id"],
            warnings=json.loads(row["warnings_json"] or "[]"),
            error_message=row["error_message"],
            study=study,
            discovered_at=row["discovered_at"],
            extracted_at=row["extracted_at"],
        )

    def create_watch(self, req: WatchCreateRequest) -> WatchSubscription:
        watch_id = str(uuid.uuid4())
        now = _utc_now()
        plan_json = sanitize_plan(req.extraction_plan).model_dump_json() if req.extraction_plan else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO watches (
                    id, name, enabled, indication, search_instructions, sources_json, query, condition, intervention,
                    local_folder, extraction_question, extraction_plan_json, auto_plan, auto_extract, download_pdfs,
                    pdf_dir, open_access_only, clinical_trials_only, screen_relevance, screening_models_json,
                    screening_consensus, min_tfidf_score, follow_ctgov_publications, readout_policy, include_ae,
                    start_date, end_date, lookback_days, max_results_per_source, target_relevant_count, out_dir, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    watch_id,
                    req.name,
                    int(req.enabled),
                    req.indication,
                    req.search_instructions,
                    json.dumps(req.sources),
                    req.query,
                    req.condition,
                    req.intervention,
                    req.local_folder,
                    req.extraction_question,
                    plan_json,
                    int(req.auto_plan),
                    int(req.auto_extract),
                    int(req.download_pdfs),
                    req.pdf_dir,
                    int(req.open_access_only),
                    int(req.clinical_trials_only),
                    int(req.screen_relevance),
                    json.dumps(req.screening_models),
                    req.screening_consensus,
                    req.min_tfidf_score,
                    int(req.follow_ctgov_publications),
                    req.readout_policy,
                    int(req.include_ae),
                    req.start_date,
                    req.end_date,
                    req.lookback_days if req.lookback_days is not None else 0,
                    req.max_results_per_source,
                    req.target_relevant_count,
                    req.out_dir,
                    now,
                ),
            )
        return self.get_watch(watch_id)  # type: ignore[return-value]

    def list_watches(self) -> list[WatchSubscription]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM watches ORDER BY created_at DESC").fetchall()
        return [self._row_to_watch(r) for r in rows]

    def get_watch(self, watch_id: str) -> WatchSubscription | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM watches WHERE id = ?", (watch_id,)).fetchone()
        return self._row_to_watch(row) if row else None

    def update_watch(self, watch_id: str, req: WatchUpdateRequest) -> WatchSubscription | None:
        existing = self.get_watch(watch_id)
        if not existing:
            return None
        patch = req.model_dump(exclude_unset=True)
        # If user changed extraction_question without pinning a new plan, clear cached plan so it regenerates
        if "extraction_question" in patch and "extraction_plan" not in patch:
            patch["extraction_plan"] = None
        merged = existing.model_copy(update=patch)
        plan_json = sanitize_plan(merged.extraction_plan).model_dump_json() if merged.extraction_plan else None
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE watches SET
                    name = ?, enabled = ?, indication = ?, search_instructions = ?, sources_json = ?, query = ?,
                    condition = ?, intervention = ?, local_folder = ?, extraction_question = ?,
                    extraction_plan_json = ?, auto_plan = ?, auto_extract = ?, download_pdfs = ?, pdf_dir = ?,
                    open_access_only = ?, clinical_trials_only = ?, screen_relevance = ?, screening_models_json = ?,
                    screening_consensus = ?, min_tfidf_score = ?, follow_ctgov_publications = ?,
                    readout_policy = ?, include_ae = ?, start_date = ?, end_date = ?, lookback_days = ?,
                    max_results_per_source = ?, target_relevant_count = ?, out_dir = ?
                WHERE id = ?
                """,
                (
                    merged.name,
                    int(merged.enabled),
                    merged.indication,
                    merged.search_instructions,
                    json.dumps(merged.sources),
                    merged.query,
                    merged.condition,
                    merged.intervention,
                    merged.local_folder,
                    merged.extraction_question,
                    plan_json,
                    int(merged.auto_plan),
                    int(merged.auto_extract),
                    int(merged.download_pdfs),
                    merged.pdf_dir,
                    int(merged.open_access_only),
                    int(merged.clinical_trials_only),
                    int(merged.screen_relevance),
                    json.dumps(merged.screening_models),
                    merged.screening_consensus,
                    merged.min_tfidf_score,
                    int(merged.follow_ctgov_publications),
                    merged.readout_policy,
                    int(merged.include_ae),
                    merged.start_date,
                    merged.end_date,
                    merged.lookback_days if merged.lookback_days is not None else 0,
                    merged.max_results_per_source,
                    merged.target_relevant_count,
                    merged.out_dir,
                    watch_id,
                ),
            )
        return self.get_watch(watch_id)

    def set_watch_plan(self, watch_id: str, plan: ExtractionPlan) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE watches SET extraction_plan_json = ? WHERE id = ?",
                (sanitize_plan(plan).model_dump_json(), watch_id),
            )

    def mark_checked(self, watch_id: str, checked_at: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE watches SET last_checked_at = ? WHERE id = ?", (checked_at, watch_id))

    def delete_watch(self, watch_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM discovered_studies WHERE watch_id = ?", (watch_id,))
            cur = conn.execute("DELETE FROM watches WHERE id = ?", (watch_id,))
        return cur.rowcount > 0

    def clear_discovered(self, watch_id: str) -> int:
        """Delete discovered study history for a watch so the next run re-discovers and re-screens fresh."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM discovered_studies WHERE watch_id = ?", (watch_id,))
            conn.execute("UPDATE watches SET last_checked_at = NULL WHERE id = ?", (watch_id,))
        return cur.rowcount

    def has_dedup_key(self, watch_id: str, dedup_key: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM discovered_studies WHERE watch_id = ? AND dedup_key = ?",
                (watch_id, dedup_key),
            ).fetchone()
        return row is not None

    def save_discovered(self, rec: DiscoveredStudyRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO discovered_studies (
                    id, watch_id, dedup_key, source, external_id, title, journal, pub_date, doi, nct_id,
                    trial_name, url, pdf_url, pdf_path, abstract, is_open_access, status, study_category,
                    rejection_reason, readout_type, readout_label, median_followup_months, is_latest_readout,
                    tfidf_score, judge_votes_json, thread_id, warnings_json, error_message, study_json,
                    discovered_at, extracted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.id,
                    rec.watch_id,
                    rec.dedup_key,
                    rec.source,
                    rec.external_id,
                    rec.title,
                    rec.journal,
                    rec.pub_date,
                    rec.doi,
                    rec.nct_id,
                    rec.trial_name,
                    rec.url,
                    rec.pdf_url,
                    rec.pdf_path,
                    rec.abstract,
                    int(rec.is_open_access),
                    rec.status,
                    rec.study_category,
                    rec.rejection_reason,
                    rec.readout_type,
                    rec.readout_label,
                    rec.median_followup_months,
                    int(rec.is_latest_readout) if rec.is_latest_readout is not None else None,
                    rec.tfidf_score,
                    json.dumps([v.model_dump() for v in rec.judge_votes]),
                    rec.thread_id,
                    json.dumps(rec.warnings),
                    rec.error_message,
                    rec.study.model_dump_json() if rec.study else None,
                    rec.discovered_at,
                    rec.extracted_at,
                ),
            )

    def get_discovered(self, watch_id: str, study_id: str) -> DiscoveredStudyRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM discovered_studies WHERE watch_id = ? AND id = ?",
                (watch_id, study_id),
            ).fetchone()
        return self._row_to_discovered(row) if row else None

    def list_discovered(
        self,
        watch_id: str,
        status: DiscoveredStatus | None = None,
    ) -> list[DiscoveredStudyRecord]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM discovered_studies WHERE watch_id = ? AND status = ? ORDER BY discovered_at DESC",
                    (watch_id, status),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM discovered_studies WHERE watch_id = ? ORDER BY discovered_at DESC",
                    (watch_id,),
                ).fetchall()
        return [self._row_to_discovered(r) for r in rows]

    def recompute_latest_readouts(self, watch_id: str) -> dict[str, bool | None]:
        """Recompute `is_latest_readout` per trial (nct_id / trial_name) across all eligible studies in a watch."""
        records = self.list_discovered(watch_id)
        groups: dict[str, list[DiscoveredStudyRecord]] = {}
        updates: dict[str, bool | None] = {}

        for rec in records:
            if rec.status in {"screened_out", "pending_screening"}:
                updates[rec.id] = None
                continue
            gkey = trial_group_key(rec.nct_id, rec.trial_name, rec.dedup_key)
            groups.setdefault(gkey, []).append(rec)

        for recs in groups.values():
            # Prefer peer-reviewed / local readout publications over CT.gov registry entries when both exist
            pubs = [r for r in recs if r.source != "clinicaltrials"]
            pool = pubs if pubs else recs
            winner = max(pool, key=lambda r: _record_rank_key(r))
            for r in recs:
                updates[r.id] = r.id == winner.id

        with self._connect() as conn:
            for rec_id, flag in updates.items():
                conn.execute(
                    "UPDATE discovered_studies SET is_latest_readout = ? WHERE id = ?",
                    (int(flag) if flag is not None else None, rec_id),
                )
        return updates


def _record_rank_key(rec: DiscoveredStudyRecord) -> tuple[int, str, str, float, int]:
    meta = rec.study.metadata if rec.study else None
    max_fu = rec.median_followup_months
    if rec.study:
        cohort_fus = [
            c.endpoints.median_followup_months
            for c in rec.study.cohorts
            if c.endpoints.median_followup_months is not None
        ]
        if cohort_fus:
            max_fu = max(cohort_fus)
    return readout_rank_key(
        readout_type=(meta.readout_type if meta and meta.readout_type else None) or rec.readout_type,
        pub_date=rec.pub_date,
        publication_year=meta.publication_year if meta else None,
        data_cutoff_date=meta.data_cutoff_date if meta else None,
        median_followup_months=max_fu,
    )


def _candidate_rank_key(cand: _CandidateStudy) -> tuple[int, str, str, float, int]:
    return readout_rank_key(
        readout_type=cand.readout_type,
        pub_date=cand.pub_date,
        median_followup_months=cand.median_followup_months,
    )

