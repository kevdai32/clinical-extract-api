import io

from fastapi.testclient import TestClient
from openpyxl import load_workbook

from app.config import Settings, get_settings
from app.main import app
from app.schemas import (
    AdverseEventRecord,
    AEArmExtraction,
    BaselineArmExtraction,
    BaselineCovariates,
    EfficacyEndpoints,
    EndpointCohortExtraction,
    EndpointMetric,
    HazardRatioMetric,
    SafetySummary,
    StudyAEExtraction,
    StudyBaselineExtraction,
    StudyEndpointsExtraction,
    StudyMetadata,
    StudyMetadataExtraction,
)
from app.watcher import (
    GeneratedWatchQuery,
    StudyScreeningDecision,
    _build_ctgov_params,
    _build_epmc_query,
    _build_pubmed_esearch_params,
    _CandidateStudy,
    _clean_optional_str,
    _ensure_clinical_trial_clause,
    _extract_ctgov_result_pmids,
    _extract_epmc_pdf_urls,
    _extract_pdf_from_tgz,
    _parse_ncbi_oa_links,
    _scope_query_to_title_abs,
    _split_ctgov_condition_and_setting,
    _strip_pubmed_tags,
    compute_tfidf_cosine_scores,
    ctgov_study_to_markdown,
    jats_xml_to_markdown,
    score_and_prefilter_candidates,
)

client = TestClient(app)


def test_jats_xml_to_markdown_converts_sections_and_tables():
    xml = """
    <article>
      <front>
        <article-meta>
          <title-group><article-title>Phase 3 Trial of DrugZ in NSCLC</article-title></title-group>
          <abstract><p>Randomized study (NCT05551234) enrolling 300 patients.</p></abstract>
        </article-meta>
      </front>
      <body>
        <sec>
          <title>Results</title>
          <p>Median PFS was 11.2 months vs 5.4 months (HR 0.55).</p>
          <table-wrap>
            <label>Table 1</label>
            <caption><p>Baseline Demographics</p></caption>
            <table>
              <thead><tr><th>Characteristic</th><th>DrugZ (n=150)</th><th>Placebo (n=150)</th></tr></thead>
              <tbody>
                <tr><td>Median age, yr</td><td>64</td><td>63</td></tr>
                <tr><td>Never smokers</td><td>20%</td><td>19%</td></tr>
              </tbody>
            </table>
          </table-wrap>
        </sec>
      </body>
    </article>
    """
    md = jats_xml_to_markdown(xml)
    assert "# Phase 3 Trial of DrugZ in NSCLC" in md
    assert "## Abstract" in md
    assert "| Characteristic | DrugZ (n=150) | Placebo (n=150) |" in md
    assert "| Never smokers | 20% | 19% |" in md


def test_ctgov_study_to_markdown_renders_baseline_outcomes_and_aes():
    sample_study = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT04440001", "officialTitle": "Trial of DrugC vs Placebo"},
            "designModule": {"phases": ["PHASE3"]},
            "conditionsModule": {"conditions": ["Non-Small Cell Lung Cancer"]},
            "sponsorCollaboratorsModule": {"leadSponsor": {"name": "BioPharma"}},
            "statusModule": {"startDateStruct": {"date": "2022-01"}},
            "descriptionModule": {"briefSummary": "Phase 3 randomized study."},
        },
        "resultsSection": {
            "baselineCharacteristicsModule": {
                "groups": [{"id": "BG000", "title": "DrugC"}, {"id": "BG001", "title": "Placebo"}],
                "denoms": [{"counts": [{"groupId": "BG000", "value": "120"}, {"groupId": "BG001", "value": "118"}]}],
                "measures": [
                    {
                        "title": "Age",
                        "unitOfMeasure": "years",
                        "classes": [
                            {
                                "categories": [
                                    {
                                        "measurements": [
                                            {"groupId": "BG000", "value": "62.5", "lowerLimit": "55", "upperLimit": "70"},
                                            {"groupId": "BG001", "value": "61.8", "lowerLimit": "54", "upperLimit": "69"},
                                        ]
                                    }
                                ]
                            }
                        ],
                    }
                ],
            },
            "outcomeMeasuresModule": {
                "outcomeMeasures": [
                    {
                        "type": "PRIMARY",
                        "title": "Progression-Free Survival",
                        "unitOfMeasure": "months",
                        "groups": [{"id": "OG000", "title": "DrugC"}, {"id": "OG001", "title": "Placebo"}],
                        "classes": [
                            {
                                "categories": [
                                    {
                                        "measurements": [
                                            {"groupId": "OG000", "value": "10.4", "lowerLimit": "8.9", "upperLimit": "12.1"},
                                            {"groupId": "OG001", "value": "5.1", "lowerLimit": "4.4", "upperLimit": "6.0"},
                                        ]
                                    }
                                ]
                            }
                        ],
                        "analyses": [
                            {
                                "paramType": "Hazard Ratio (HR)",
                                "paramValue": "0.51",
                                "ciLowerLimit": "0.39",
                                "ciUpperLimit": "0.66",
                                "pValue": "<0.0001",
                            }
                        ],
                    }
                ]
            },
            "adverseEventsModule": {
                "eventGroups": [
                    {"id": "EG000", "title": "DrugC", "seriousNumAffected": 30, "seriousNumAtRisk": 120},
                    {"id": "EG001", "title": "Placebo", "seriousNumAffected": 18, "seriousNumAtRisk": 118},
                ],
                "seriousEvents": [
                    {
                        "term": "Pneumonitis",
                        "stats": [
                            {"groupId": "EG000", "numAffected": 6, "numAtRisk": 120},
                            {"groupId": "EG001", "numAffected": 1, "numAtRisk": 118},
                        ],
                    }
                ],
            },
        },
    }
    md = ctgov_study_to_markdown(sample_study)
    assert md is not None
    assert "NCT04440001" in md
    assert "| Enrolled (N) | 120 | 118 |" in md
    assert "Comparative Hazard Ratio (HR): 0.51 (95% CI 0.39-0.66), P=<0.0001" in md
    assert "| Pneumonitis | Serious | 6/120 (5.0%) | 1/118 (0.8%) |" in md


def test_watch_crud_run_dedup_and_export(monkeypatch, tmp_path):
    """End-to-end watcher test across Europe PMC (OA + paywalled), local PDF inbox, dedup, and XLSX export."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "local_trial.pdf").write_bytes(b"%PDF-1.4 fake local study pdf")

    out_dir = tmp_path / "watch_out"
    test_settings = Settings(
        plan_cache_dir=str(tmp_path / "plans"),
        watcher_db_path=str(tmp_path / "watcher.db"),
    )
    app.dependency_overrides[get_settings] = lambda: test_settings

    async def mock_epmc_candidates(
        query,
        max_results=10,
        open_access_only=False,
        start_date=None,
        end_date=None,
        lookback_days=None,
        clinical_trials_only=True,
    ):
        return [
            _CandidateStudy(
                dedup_key="pmid:11111111",
                source="europe_pmc",
                external_id="11111111",
                title="Open Access IO Trial",
                journal="Nature Medicine",
                pub_date="2026-12-01",
                pmcid="PMC9990001",
                nct_id="NCT01112222",
                url="https://europepmc.org/article/PMC/PMC9990001",
                is_open_access=True,
            ),
            _CandidateStudy(
                dedup_key="pmid:22222222",
                source="europe_pmc",
                external_id="22222222",
                title="Paywalled NEJM Trial",
                journal="NEJM",
                pub_date="2026-12-02",
                doi="10.1056/NEJMoa9999999",
                nct_id="NCT03334444",
                url="https://pubmed.ncbi.nlm.nih.gov/22222222/",
                abstract="Abstract only behind paywall.",
                is_open_access=False,
            ),
        ]

    async def mock_epmc_fulltext(pmcid):
        return (
            "## Abstract\nPhase 3 trial of DrugOA vs Placebo in NSCLC (NCT01112222). N=200 patients.\n\n"
            "## Table 1: Baseline\n| Characteristic | DrugOA (n=100) | Placebo (n=100) |\n|---|---|---|\n| Age | 64 | 63 |\n"
        )

    async def mock_parse_pdf(pdf_bytes, filename, settings):
        return (
            "## Abstract\nLocal PDF Phase 2 trial of DrugLocal (NCT05556666). N=80 patients.\n\n"
            "## Results\nORR was 65% and median PFS was 14.2 months.\n"
        )

    async def mock_call_ollama(system_prompt, user_prompt, schema_cls, settings):
        name = schema_cls.__name__
        if name == "StudyMetadataExtraction":
            return StudyMetadataExtraction(
                metadata=StudyMetadata(nct_id="NCT01112222", trial_name="WATCH-01", phase="phase 3")
            )
        if name == "StudyBaselineExtraction":
            return StudyBaselineExtraction(
                drug_name="DrugW",
                indication="NSCLC",
                phase="phase 3",
                arms=[BaselineArmExtraction(arm_name="DrugW", covariates=BaselineCovariates(n_enrolled=100))],
            )
        if name == "StudyEndpointsExtraction":
            return StudyEndpointsExtraction(
                cohorts=[
                    EndpointCohortExtraction(
                        arm_name="DrugW",
                        endpoints=EfficacyEndpoints(
                            orr_pct=EndpointMetric(value=58.0, n=58, total_n=100),
                            pfs_hr=HazardRatioMetric(hr=0.61, ci_95_low=0.45, ci_95_high=0.82),
                        ),
                    )
                ]
            )
        if name == "StudyAEExtraction":
            return StudyAEExtraction(
                arms=[
                    AEArmExtraction(
                        arm_name="DrugW",
                        safety=SafetySummary(
                            n_safety_evaluable=100,
                            events=[AdverseEventRecord(term="Pneumonitis", pct_any_grade=5.0)],
                        ),
                    )
                ]
            )
        raise AssertionError(f"Unexpected schema call: {name}")

    async def mock_download_oa_pdf(cand, dest_dir):
        if cand.pmcid == "PMC9990001":
            dest_dir.mkdir(parents=True, exist_ok=True)
            p = dest_dir / "NCT01112222_PMC9990001.pdf"
            p.write_bytes(b"%PDF-1.4 " + b"x" * 1200)
            return str(p), "https://europepmc.org/articles/PMC9990001?pdf=render"
        return None, None

    monkeypatch.setattr("app.watcher.fetch_europe_pmc_candidates", mock_epmc_candidates)
    monkeypatch.setattr("app.watcher.fetch_europe_pmc_fulltext_markdown", mock_epmc_fulltext)
    monkeypatch.setattr("app.watcher.download_oa_pdf", mock_download_oa_pdf)
    monkeypatch.setattr("app.watcher.parse_pdf_cached", mock_parse_pdf)
    monkeypatch.setattr("app.graph._call_ollama_structured", mock_call_ollama)

    try:
        # 1. Create opt-in watch
        create_resp = client.post(
            "/v1/watches",
            json={
                "name": "NSCLC Live Monitor",
                "sources": ["europe_pmc", "local_folder"],
                "query": '"non-small cell lung cancer" AND "phase 3"',
                "local_folder": str(inbox),
                "auto_plan": False,
                "auto_extract": True,
                "screen_relevance": False,
                "include_ae": True,
                "out_dir": str(out_dir),
            },
        )
        assert create_resp.status_code == 201
        watch = create_resp.json()
        wid = watch["id"]

        # 2. List & pause/resume via PATCH
        assert len(client.get("/v1/watches").json()) == 1
        patch_resp = client.patch(f"/v1/watches/{wid}", json={"enabled": False})
        assert patch_resp.status_code == 200
        assert patch_resp.json()["enabled"] is False
        client.patch(f"/v1/watches/{wid}", json={"enabled": True})

        # 3. Run cycle #1 -> discovers 3 items: 1 OA extracted, 1 paywalled queued, 1 local PDF extracted
        run1 = client.post(f"/v1/watches/{wid}/run?wait=true")
        assert run1.status_code == 200
        r1 = run1.json()
        assert r1["new_discovered"] == 3
        assert r1["pdfs_downloaded_count"] == 1
        assert r1["extracted_count"] == 2
        assert r1["queued_abstract_only_count"] == 1
        assert r1["failed_count"] == 0

        # Download the grabbed OA PDF via the API endpoint
        oa_item = next(it for it in r1["new_items"] if it["external_id"] == "11111111")
        assert oa_item["pdf_path"] is not None
        pdf_resp = client.get(f"/v1/watches/{wid}/studies/{oa_item['id']}/pdf")
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        assert pdf_resp.content.startswith(b"%PDF-1.4")

        # Auto-updated export files on disk
        assert (out_dir / "watch_cohorts.csv").exists()
        assert (out_dir / "watch_studies.xlsx").exists()

        # 4. Run cycle #2 -> dedup prevents re-extracting already-seen studies
        run2 = client.post(f"/v1/watches/{wid}/run?wait=true")
        assert run2.status_code == 200
        assert run2.json()["new_discovered"] == 0

        # 5. Filter discovered studies by status
        paywalled = client.get(f"/v1/watches/{wid}/studies", params={"status": "queued_abstract_only"}).json()
        assert len(paywalled) == 1
        assert paywalled[0]["external_id"] == "22222222"

        extracted = client.get(f"/v1/watches/{wid}/studies", params={"status": "extracted"}).json()
        assert len(extracted) == 2

        # 6. Export watch studies via API as XLSX
        exp_resp = client.get(f"/v1/watches/{wid}/export", params={"export_format": "xlsx"})
        assert exp_resp.status_code == 200
        wb = load_workbook(io.BytesIO(exp_resp.content))
        assert "cohorts" in wb.sheetnames
        assert wb["cohorts"].max_row == 3  # 1 header + 2 extracted studies

        # 7. Delete watch
        del_resp = client.delete(f"/v1/watches/{wid}")
        assert del_resp.status_code == 200
        assert client.get(f"/v1/watches/{wid}").status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_watch_create_synthesizes_queries_from_indication_and_extracts_epmc_pdf_urls(monkeypatch, tmp_path):
    """Plain-English indication like 'first-line HER2+ breast cancer' auto-generates search queries."""
    test_settings = Settings(
        plan_cache_dir=str(tmp_path / "plans"),
        watcher_db_path=str(tmp_path / "watcher.db"),
    )
    app.dependency_overrides[get_settings] = lambda: test_settings

    async def mock_gen_query(indication, settings):
        return GeneratedWatchQuery(
            literature_query='("HER2-positive" OR "HER2+") AND "breast cancer" AND "first-line"',
            ctgov_condition="HER2-positive Breast Cancer",
            ctgov_intervention=None,
            extraction_question="Extract HR status, visceral disease, PFS/OS HRs, and LVEF decline in 1L HER2+ BC.",
        )

    monkeypatch.setattr("app.main.generate_watch_query_from_indication", mock_gen_query)

    try:
        resp = client.post(
            "/v1/watches",
            json={
                "name": "1L HER2+ Breast Cancer",
                "indication": "first-line HER2-positive metastatic breast cancer",
                "sources": ["europe_pmc", "clinicaltrials"],
                "open_access_only": True,
                "download_pdfs": True,
            },
        )
        assert resp.status_code == 201
        w = resp.json()
        assert "HER2-positive" in w["query"]
        assert w["condition"] == "HER2-positive Breast Cancer"
        assert "LVEF" in w["extraction_question"]
        assert w["download_pdfs"] is True
        assert w["open_access_only"] is True
    finally:
        app.dependency_overrides.clear()

    # Verify Europe PMC fullTextUrlList OA PDF URL extraction (excluding 403 ?pdf=render)
    epmc_item = {
        "isOpenAccess": "Y",
        "fullTextUrlList": {
            "fullTextUrl": [
                {"documentStyle": "html", "availabilityCode": "OA", "url": "https://example.org/html"},
                {"documentStyle": "pdf", "availabilityCode": "S", "url": "https://example.org/paywalled.pdf"},
                {"documentStyle": "pdf", "availabilityCode": "OA", "url": "https://europepmc.org/articles/PMC1234567?pdf=render"},
                {"documentStyle": "pdf", "availabilityCode": "OA", "url": "https://example.org/open.pdf"},
            ]
        },
    }
    urls = _extract_epmc_pdf_urls(epmc_item, "PMC1234567")
    assert urls == ["https://example.org/open.pdf"]

    # Verify clinical-trial clause enforcement
    assert '"phase 3"' in _ensure_clinical_trial_clause('"HER2-positive" AND "breast cancer" AND "first-line"')
    already_has_trial = _ensure_clinical_trial_clause('"HER2-positive" AND "phase 3"')
    assert already_has_trial == '"HER2-positive" AND "phase 3"'

    # Verify NCBI PMC OA XML parser + tar.gz PDF extraction
    oa_xml = """
    <OA>
      <records returned-count="1" total-count="1">
        <record id="PMC12724104">
          <link format="tgz" href="ftp://ftp.ncbi.nlm.nih.gov/pub/pmc/oa_package/aa/bb/PMC12724104.tar.gz"/>
          <link format="pdf" href="ftp://ftp.ncbi.nlm.nih.gov/pub/pmc/oa_pdf/aa/bb/article.pdf"/>
        </record>
      </records>
    </OA>
    """
    pdf_u, tgz_u = _parse_ncbi_oa_links(oa_xml)
    assert pdf_u == "https://ftp.ncbi.nlm.nih.gov/pub/pmc/oa_pdf/aa/bb/article.pdf"
    assert tgz_u == "https://ftp.ncbi.nlm.nih.gov/pub/pmc/oa_package/aa/bb/PMC12724104.tar.gz"

    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        payload = b"%PDF-1.4 " + b"A" * 2048
        info = tarfile.TarInfo(name="PMC12724104/main.pdf")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    extracted_pdf = _extract_pdf_from_tgz(buf.getvalue())
    assert extracted_pdf is not None and extracted_pdf.startswith(b"%PDF-1.4")

    # Verify PubMed tags are stripped for Europe PMC and CT.gov omits raw literature boolean when condition is set
    raw_q = '("breast neoplasms"[MeSH Terms] OR "breast cancer") AND "clinical trial"[Publication Type]'
    assert _strip_pubmed_tags(raw_q) == '("breast neoplasms" OR "breast cancer") AND "clinical trial"'
    params_with_cond = _build_ctgov_params(query=raw_q, condition="HER2-Positive Breast Cancer", max_results=5)
    assert params_with_cond["query.cond"] == "HER2-Positive Breast Cancer"
    assert "query.term" not in params_with_cond
    params_no_cond = _build_ctgov_params(query=raw_q, max_results=5)
    assert "[MeSH Terms]" not in params_no_cond["query.term"]

    # Historical pull up to a designated end_date across Europe PMC, PubMed, and CT.gov
    assert _scope_query_to_title_abs('("HER2-positive" OR "HER2+") AND "breast cancer"') == (
        '(TITLE_ABS:"HER2-positive" OR TITLE_ABS:"HER2+") AND TITLE_ABS:"breast cancer"'
    )
    epmc_q = _build_epmc_query(
        query='"HER2-positive" AND "breast cancer"',
        open_access_only=True,
        end_date="2024-12-31",
    )
    assert 'TITLE_ABS:"HER2-positive"' in epmc_q
    assert 'TITLE:"xenograft"' in epmc_q
    assert "OPEN_ACCESS:Y" in epmc_q
    assert "FIRST_PDATE:[1900-01-01 TO 2024-12-31]" in epmc_q

    pm_params = _build_pubmed_esearch_params(
        query='"HER2-positive" AND "breast cancer"',
        start_date="2015-01-01",
        end_date="2024-12-31",
        max_results=25,
    )
    assert pm_params["mindate"] == "2015/01/01"
    assert pm_params["maxdate"] == "2024/12/31"
    assert pm_params["datetype"] == "pdat"
    assert pm_params["sort"] == "relevance"
    assert '"Clinical Trial"[pt]' in pm_params["term"]

    pm_rolling = _build_pubmed_esearch_params(
        query='"HER2-positive" AND "breast cancer"',
        lookback_days=30,
    )
    assert pm_rolling["sort"] == "pub date"

    ct_params = _build_ctgov_params(
        condition="HER2-Positive Breast Cancer",
        end_date="2024-12-31",
        max_results=25,
    )
    assert "AREA[StudyType]INTERVENTIONAL" in ct_params["filter.advanced"]
    assert "AREA[Phase](PHASE2 OR PHASE3 OR PHASE4)" in ct_params["filter.advanced"]
    assert "AREA[StudyFirstPostDate]RANGE[MIN,2024-12-31]" in ct_params["filter.advanced"]
    assert ct_params["sort"] == "EnrollmentCount:desc"

    # Extract only RESULT/DERIVED PMIDs from CT.gov referencesModule (skip BACKGROUND)
    ct_study_refs = {
        "protocolSection": {
            "referencesModule": {
                "references": [
                    {"pmid": "11111111", "type": "BACKGROUND"},
                    {"pmid": "22149876", "type": "RESULT"},
                    {"pmid": "25693012", "type": "RESULT"},
                    {"pmid": "32171071", "type": "DERIVED"},
                ]
            }
        }
    }
    assert _extract_ctgov_result_pmids(ct_study_refs) == ["22149876", "25693012", "32171071"]


def test_watch_store_migrates_legacy_not_null_lookback_days(tmp_path):
    """Existing SQLite DBs with `lookback_days INTEGER NOT NULL DEFAULT 30` accept lookback_days=None."""
    import sqlite3

    from app.watcher import StudyWatchStore, WatchCreateRequest

    db_path = tmp_path / "legacy_watcher.db"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE watches (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                sources_json TEXT NOT NULL,
                query TEXT,
                condition TEXT,
                intervention TEXT,
                local_folder TEXT,
                extraction_question TEXT,
                extraction_plan_json TEXT,
                auto_plan INTEGER NOT NULL DEFAULT 1,
                auto_extract INTEGER NOT NULL DEFAULT 1,
                include_ae INTEGER NOT NULL DEFAULT 1,
                lookback_days INTEGER NOT NULL DEFAULT 30,
                max_results_per_source INTEGER NOT NULL DEFAULT 10,
                out_dir TEXT,
                created_at TEXT NOT NULL,
                last_checked_at TEXT
            );
            CREATE TABLE discovered_studies (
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
                url TEXT,
                abstract TEXT,
                is_open_access INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                thread_id TEXT,
                warnings_json TEXT NOT NULL DEFAULT '[]',
                error_message TEXT,
                study_json TEXT,
                discovered_at TEXT NOT NULL,
                extracted_at TEXT,
                UNIQUE(watch_id, dedup_key)
            );
            """
        )

    store = StudyWatchStore(db_path)
    watch = store.create_watch(
        WatchCreateRequest(
            name="Legacy DB Historical Watch",
            sources=["europe_pmc"],
            query='"HER2-positive" AND "breast cancer"',
            end_date="2025-12-31",
            lookback_days=None,
        )
    )
    assert watch.end_date == "2025-12-31"
    assert watch.lookback_days is None


def test_watcher_screens_false_positives_and_ranks_trial_readouts(monkeypatch, tmp_path):
    """Screen out CRC/review/spatial/CEA false positives and track primary vs updated/final CLEOPATRA readouts."""
    test_settings = Settings(
        plan_cache_dir=str(tmp_path / "plans"),
        watcher_db_path=str(tmp_path / "watcher.db"),
    )
    app.dependency_overrides[get_settings] = lambda: test_settings

    downloaded_ids: list[str] = []

    async def mock_epmc_candidates(
        query,
        max_results=10,
        open_access_only=False,
        start_date=None,
        end_date=None,
        lookback_days=None,
        clinical_trials_only=True,
    ):
        return [
            # 4 real false-positive archetypes
            _CandidateStudy(
                dedup_key="pmcid:PMC13294262",
                source="europe_pmc",
                external_id="PMC13294262",
                title="Evaluation of nanoencapsulated bevacizumab combined with paclitaxel in a colorectal cancer xenograft model",
                journal="Drug Deliv Transl Res",
                pub_date="2026-01-15",
                pmcid="PMC13294262",
                abstract="Colorectal cancer mouse xenograft study testing nanoparticle formulation.",
                is_open_access=True,
            ),
            _CandidateStudy(
                dedup_key="pmcid:PMC13723549",
                source="europe_pmc",
                external_id="PMC13723549",
                title="Physical activity interventions for women with metastatic breast cancer: a systematic review",
                journal="J Cancer Surviv",
                pub_date="2026-02-01",
                pmcid="PMC13723549",
                abstract="Systematic review of exercise interventions in metastatic breast cancer.",
                is_open_access=True,
            ),
            _CandidateStudy(
                dedup_key="pmcid:PMC12858834",
                source="europe_pmc",
                external_id="PMC12858834",
                title="Spatial molecular analyses reveal key features associated with response to KN026 in advanced HER2-positive breast cancer",
                journal="Br J Cancer",
                pub_date="2026-01-20",
                pmcid="PMC12858834",
                abstract="Spatial transcriptomics on 8 tumor biopsies from 6 patients.",
                is_open_access=True,
            ),
            _CandidateStudy(
                dedup_key="pmcid:PMC12753842",
                source="europe_pmc",
                external_id="PMC12753842",
                title="Inavolisib-Based Therapy for PIK3CA-Mutated Advanced Male Breast Cancer: A Cost-Effectiveness Analysis",
                journal="Breast Cancer Targets Ther",
                pub_date="2025-11-10",
                pmcid="PMC12753842",
                abstract="Markov cost-effectiveness model in HR-positive, HER2-negative male breast cancer.",
                is_open_access=True,
            ),
            # 4 CLEOPATRA (NCT00567190) readouts across time
            _CandidateStudy(
                dedup_key="pmid:22149876",
                source="europe_pmc",
                external_id="22149876",
                title="Pertuzumab plus trastuzumab plus docetaxel for metastatic breast cancer (CLEOPATRA primary PFS)",
                journal="N Engl J Med",
                pub_date="2012-01-12",
                nct_id="NCT00567190",
                trial_name="CLEOPATRA",
                pmcid="PMC_CLEO_2012",
                abstract="Primary PFS analysis of CLEOPATRA (NCT00567190) with 19.3 months median follow-up.",
                is_open_access=True,
            ),
            _CandidateStudy(
                dedup_key="pmid:25693012",
                source="europe_pmc",
                external_id="25693012",
                title="Pertuzumab, trastuzumab, and docetaxel in HER2-positive metastatic breast cancer (CLEOPATRA final OS)",
                journal="N Engl J Med",
                pub_date="2015-02-19",
                nct_id="NCT00567190",
                trial_name="CLEOPATRA",
                pmcid="PMC_CLEO_2015",
                abstract="Prespecified final OS analysis of CLEOPATRA (NCT00567190) with 50 months median follow-up.",
                is_open_access=True,
            ),
            _CandidateStudy(
                dedup_key="pmid:32171071",
                source="europe_pmc",
                external_id="32171071",
                title="Pertuzumab, trastuzumab, and docetaxel for HER2-positive metastatic breast cancer (CLEOPATRA): end-of-study results",
                journal="Lancet Oncol",
                pub_date="2020-04-01",
                nct_id="NCT00567190",
                trial_name="CLEOPATRA",
                pmcid="PMC_CLEO_2020",
                abstract="End-of-study 8-year follow-up of CLEOPATRA (NCT00567190) with 99.9 months median follow-up.",
                is_open_access=True,
            ),
            _CandidateStudy(
                dedup_key="pmid:34000001",
                source="europe_pmc",
                external_id="34000001",
                title="Elderly subgroup exploratory analysis of CLEOPATRA",
                journal="Breast Cancer Res",
                pub_date="2021-06-01",
                nct_id="NCT00567190",
                trial_name="CLEOPATRA",
                pmcid="PMC_CLEO_2021_SUB",
                abstract="Post-hoc elderly subgroup analysis of CLEOPATRA (NCT00567190).",
                is_open_access=True,
            ),
        ]

    async def mock_screen(
        cand, target_indication, settings, model_name=None, keep_alive=None, search_instructions=None
    ):
        if cand.external_id == "PMC13294262":
            return StudyScreeningDecision(
                is_relevant=False,
                study_category="preclinical_or_animal",
                rejection_reason="Preclinical colorectal cancer mouse xenograft study.",
            )
        if cand.external_id == "PMC13723549":
            return StudyScreeningDecision(
                is_relevant=False,
                study_category="review_or_meta_analysis",
                rejection_reason="Systematic review of physical activity/exercise interventions.",
            )
        if cand.external_id == "PMC12858834":
            return StudyScreeningDecision(
                is_relevant=False,
                study_category="translational_or_correlative",
                rejection_reason="Translational spatial transcriptomics biopsy study without trial efficacy outcomes.",
            )
        if cand.external_id == "PMC12753842":
            return StudyScreeningDecision(
                is_relevant=False,
                study_category="health_economics_or_cea",
                rejection_reason="Cost-effectiveness Markov model in HER2-negative male breast cancer.",
            )
        if cand.external_id == "22149876":
            return StudyScreeningDecision(
                is_relevant=True,
                study_category="clinical_trial_readout",
                trial_name="CLEOPATRA",
                nct_id="NCT00567190",
                readout_type="primary_analysis",
                readout_label="Primary PFS analysis (19.3-mo follow-up)",
                median_followup_months=19.3,
            )
        if cand.external_id == "25693012":
            return StudyScreeningDecision(
                is_relevant=True,
                study_category="clinical_trial_readout",
                trial_name="CLEOPATRA",
                nct_id="NCT00567190",
                readout_type="final_os_analysis",
                readout_label="Final OS analysis (50-mo follow-up)",
                median_followup_months=50.0,
            )
        if cand.external_id == "32171071":
            return StudyScreeningDecision(
                is_relevant=True,
                study_category="clinical_trial_readout",
                trial_name="CLEOPATRA",
                nct_id="NCT00567190",
                readout_type="end_of_study",
                readout_label="End-of-study 8-year follow-up (99.9-mo follow-up)",
                median_followup_months=99.9,
            )
        return StudyScreeningDecision(
            is_relevant=True,
            study_category="subgroup_or_exploratory_readout",
            trial_name="CLEOPATRA",
            nct_id="NCT00567190",
            readout_type="subgroup_or_exploratory",
            readout_label="Elderly subgroup exploratory analysis",
            median_followup_months=50.0,
        )

    async def mock_download_oa_pdf(cand, dest_dir):
        downloaded_ids.append(cand.external_id)
        return None, None

    async def mock_epmc_fulltext(pmcid):
        return f"## Abstract\nFull text markdown for {pmcid} (NCT00567190, CLEOPATRA) in 1L HER2+ mBC.\n" * 3

    async def mock_call_ollama(system_prompt, user_prompt, schema_cls, settings):
        name = schema_cls.__name__
        if name == "StudyMetadataExtraction":
            if "PMC_CLEO_2020" in user_prompt:
                return StudyMetadataExtraction(
                    metadata=StudyMetadata(
                        nct_id="NCT00567190",
                        trial_name="CLEOPATRA",
                        phase="phase 3",
                        data_cutoff_date="2018-11-23",
                        readout_type="end_of_study",
                        readout_label="End-of-study 8-year analysis",
                        publication_year=2020,
                    )
                )
            if "PMC_CLEO_2015" in user_prompt:
                return StudyMetadataExtraction(
                    metadata=StudyMetadata(
                        nct_id="NCT00567190",
                        trial_name="CLEOPATRA",
                        phase="phase 3",
                        data_cutoff_date="2014-02-11",
                        readout_type="final_os_analysis",
                        readout_label="Final OS analysis",
                        publication_year=2015,
                    )
                )
            if "PMC_CLEO_2021_SUB" in user_prompt:
                return StudyMetadataExtraction(
                    metadata=StudyMetadata(
                        nct_id="NCT00567190",
                        trial_name="CLEOPATRA",
                        phase="phase 3",
                        readout_type="subgroup_or_exploratory",
                        readout_label="Elderly subgroup",
                        publication_year=2021,
                    )
                )
            return StudyMetadataExtraction(
                metadata=StudyMetadata(
                    nct_id="NCT00567190",
                    trial_name="CLEOPATRA",
                    phase="phase 3",
                    data_cutoff_date="2011-05-13",
                    readout_type="primary_analysis",
                    readout_label="Primary PFS analysis",
                    publication_year=2012,
                )
            )
        if name == "StudyBaselineExtraction":
            return StudyBaselineExtraction(
                drug_name="Pertuzumab + Trastuzumab + Docetaxel",
                indication="1L HER2+ mBC",
                phase="phase 3",
                arms=[BaselineArmExtraction(arm_name="Pertuzumab", covariates=BaselineCovariates(n_enrolled=402))],
            )
        if name == "StudyEndpointsExtraction":
            fu = 99.9 if "PMC_CLEO_2020" in user_prompt else (50.0 if "PMC_CLEO_2015" in user_prompt else 19.3)
            return StudyEndpointsExtraction(
                cohorts=[
                    EndpointCohortExtraction(
                        arm_name="Pertuzumab",
                        endpoints=EfficacyEndpoints(
                            median_followup_months=fu,
                            median_os_months=EndpointMetric(value=57.1 if fu > 90 else 56.5),
                        ),
                    )
                ]
            )
        raise AssertionError(f"Unexpected schema call: {name}")

    monkeypatch.setattr("app.watcher.fetch_europe_pmc_candidates", mock_epmc_candidates)
    monkeypatch.setattr("app.watcher.screen_candidate_study", mock_screen)
    monkeypatch.setattr("app.watcher.download_oa_pdf", mock_download_oa_pdf)
    monkeypatch.setattr("app.watcher.fetch_europe_pmc_fulltext_markdown", mock_epmc_fulltext)
    monkeypatch.setattr("app.graph._call_ollama_structured", mock_call_ollama)

    try:
        # 1. Watch with readout_policy="all": extracts all 4 CLEOPATRA readouts, screens out all 4 false positives
        w_all = client.post(
            "/v1/watches",
            json={
                "name": "1L HER2+ BC All Readouts",
                "indication": "first-line HER2-positive metastatic breast cancer",
                "sources": ["europe_pmc"],
                "query": '"HER2-positive" AND "breast cancer"',
                "auto_plan": False,
                "auto_extract": True,
                "include_ae": False,
                "screen_relevance": True,
                "readout_policy": "all",
            },
        ).json()
        r_all = client.post(f"/v1/watches/{w_all['id']}/run?wait=true").json()
        assert r_all["screened_out_count"] == 4
        assert r_all["extracted_count"] == 4
        # Zero PDF download attempts for the 4 false positives
        assert set(downloaded_ids) == {"22149876", "25693012", "32171071", "34000001"}

        # 2020 End-of-Study beats 2012 primary, 2015 final OS, AND 2021 exploratory subgroup!
        latest_studies = client.get(
            f"/v1/watches/{w_all['id']}/studies", params={"latest_only": "true"}
        ).json()
        assert len(latest_studies) == 1
        assert latest_studies[0]["external_id"] == "32171071"
        assert latest_studies[0]["readout_type"] == "end_of_study"
        assert latest_studies[0]["is_latest_readout"] is True

        # Export all readouts vs latest_only=true
        exp_all = client.get(
            f"/v1/watches/{w_all['id']}/export", params={"export_format": "xlsx", "latest_only": "false"}
        )
        wb_all = load_workbook(io.BytesIO(exp_all.content))
        headers = [c.value for c in wb_all["cohorts"][1]]
        assert "readout_type" in headers
        assert "readout_label" in headers
        assert "publication_year" in headers
        assert "is_latest_readout" in headers
        assert wb_all["cohorts"].max_row == 5  # header + 4 CLEOPATRA readouts

        exp_latest = client.get(
            f"/v1/watches/{w_all['id']}/export", params={"export_format": "xlsx", "latest_only": "true"}
        )
        wb_latest = load_workbook(io.BytesIO(exp_latest.content))
        assert wb_latest["cohorts"].max_row == 2  # header + ONLY 2020 End-of-Study readout
        sid_idx = headers.index("source_id")
        assert wb_latest["cohorts"].cell(2, sid_idx + 1).value == "32171071"

        # 2. Watch with readout_policy="latest_only": skips older readouts BEFORE downloading PDFs or extracting
        downloaded_ids.clear()
        w_latest = client.post(
            "/v1/watches",
            json={
                "name": "1L HER2+ BC Latest Readout Only",
                "indication": "first-line HER2-positive metastatic breast cancer",
                "sources": ["europe_pmc"],
                "query": '"HER2-positive" AND "breast cancer"',
                "auto_plan": False,
                "auto_extract": True,
                "include_ae": False,
                "screen_relevance": True,
                "readout_policy": "latest_only",
            },
        ).json()
        r_latest = client.post(f"/v1/watches/{w_latest['id']}/run?wait=true").json()
        assert r_latest["screened_out_count"] == 4
        assert r_latest["superseded_count"] == 3
        assert r_latest["extracted_count"] == 1
        assert downloaded_ids == ["32171071"]
    finally:
        app.dependency_overrides.clear()


def test_stage0_tfidf_prefilter_and_sequential_multi_llm_judges(monkeypatch, tmp_path):
    """Stage-0 drops rule/TF-IDF rejects with zero LLM calls; multi-LLM judges run sequentially with unload & tie-breaking."""
    # 1. Verify pure-Python TF-IDF cosine scores rank HER2+ breast cancer far above CRC / glioblastoma
    scores = compute_tfidf_cosine_scores(
        "first-line HER2-positive metastatic breast cancer",
        [
            "Pertuzumab plus trastuzumab in first-line HER2-positive metastatic breast cancer (CLEOPATRA)",
            "Phase 2 trial of temozolomide and lomustine in recurrent glioblastoma multiforme",
            "Nanoencapsulated bevacizumab in a colorectal cancer xenograft mouse model",
        ],
    )
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]
    assert scores[1] < 0.05
    assert scores[2] < 0.05

    # Verify Stage-0 catches title rules + low-TFIDF off-topic papers, while keeping KN026 (high TF-IDF) & CLEOPATRA
    raw_cands = [
        _CandidateStudy(
            dedup_key="pmcid:PMC_XENO",
            source="europe_pmc",
            external_id="PMC_XENO",
            title="Nanoencapsulated bevacizumab in colorectal cancer xenograft model",
            abstract="Mouse xenograft study evaluating colorectal cancer tumors.",
        ),
        _CandidateStudy(
            dedup_key="pmcid:PMC_GBM",
            source="europe_pmc",
            external_id="PMC_GBM",
            title="Phase 2 study of lomustine plus temozolomide in recurrent glioblastoma",
            abstract="Patients with recurrent glioblastoma multiforme received lomustine and temozolomide.",
        ),
        _CandidateStudy(
            dedup_key="pmcid:PMC_KN026",
            source="europe_pmc",
            external_id="PMC_KN026",
            title="Spatial molecular analyses of response to KN026 in advanced HER2-positive breast cancer",
            abstract="Spatial transcriptomics in HER2-positive metastatic breast cancer tumor biopsies.",
        ),
        _CandidateStudy(
            dedup_key="pmid:32171071",
            source="europe_pmc",
            external_id="32171071",
            title="CLEOPATRA end-of-study results in first-line HER2-positive metastatic breast cancer",
            nct_id="NCT00567190",
            abstract="Phase 3 randomized trial in first-line HER2-positive metastatic breast cancer.",
        ),
    ]
    survivors, rejected = score_and_prefilter_candidates(
        raw_cands,
        target_indication="first-line HER2-positive metastatic breast cancer",
        clinical_trials_only=True,
        min_tfidf_score=0.05,
    )
    assert {r.external_id for r in rejected} == {"PMC_XENO", "PMC_GBM"}
    assert {s.external_id for s in survivors} == {"PMC_KN026", "32171071"}
    assert survivors[0].external_id == "32171071"  # Ranked highest by TF-IDF

    # 2. Verify sequential multi-LLM judge panel: batch-by-model -> unload -> next -> Judge 3 ONLY on disagreements
    test_settings = Settings(
        plan_cache_dir=str(tmp_path / "plans"),
        watcher_db_path=str(tmp_path / "watcher.db"),
    )
    app.dependency_overrides[get_settings] = lambda: test_settings

    event_log: list[tuple[str, str, str | None]] = []

    async def mock_epmc_candidates(
        query,
        max_results=10,
        open_access_only=False,
        start_date=None,
        end_date=None,
        lookback_days=None,
        clinical_trials_only=True,
    ):
        return [
            # Rejected at Stage-0 (never hits any LLM judge!)
            _CandidateStudy(
                dedup_key="pmcid:PMC_CEA",
                source="europe_pmc",
                external_id="PMC_CEA",
                title="Inavolisib in Male Breast Cancer: A Cost-Effectiveness Analysis",
                abstract="Markov cost-effectiveness model in HER2-negative breast cancer.",
            ),
            # Unanimous YES from Judge 1 & Judge 2 -> Judge 3 skipped!
            _CandidateStudy(
                dedup_key="pmid:32171071",
                source="europe_pmc",
                external_id="32171071",
                title="CLEOPATRA end-of-study results in first-line HER2-positive metastatic breast cancer",
                nct_id="NCT00567190",
                abstract="Phase 3 trial in first-line HER2-positive metastatic breast cancer.",
            ),
            # Unanimous NO from Judge 1 & Judge 2 -> Judge 3 skipped!
            # (PMC_KN026 is caught even earlier by Stage-0 semantic router; PMC_HER2NEG is a real trial in wrong biomarker)
            _CandidateStudy(
                dedup_key="pmcid:PMC_KN026",
                source="europe_pmc",
                external_id="PMC_KN026",
                title="Spatial molecular analyses of KN026 in advanced HER2-positive breast cancer",
                abstract="Spatial transcriptomics on 8 biopsies from 6 patients with HER2-positive breast cancer.",
            ),
            _CandidateStudy(
                dedup_key="pmid:99000002",
                source="europe_pmc",
                external_id="99000002",
                title="Phase 3 randomized trial of tucatinib in previously treated third-line HER2-positive metastatic breast cancer",
                nct_id="NCT02614794",
                abstract="Multicenter phase 3 randomized clinical trial reporting median PFS and OS in heavily pretreated third-line HER2-positive metastatic breast cancer.",
            ),
            # Disagreement (Judge 1 YES, Judge 2 NO) -> Judge 3 loads ONLY for this paper and breaks tie YES!
            _CandidateStudy(
                dedup_key="pmid:99000001",
                source="europe_pmc",
                external_id="99000001",
                title="Phase 2 study of Pyrotinib in HER2-positive metastatic breast cancer",
                abstract="Multicenter phase 2 clinical trial in untreated HER2-positive metastatic breast cancer.",
            ),
        ]

    async def mock_screen_judge(
        cand, target_indication, settings, model_name=None, keep_alive=None, search_instructions=None
    ):
        event_log.append(("call", model_name or settings.model_name, cand.external_id))
        if cand.external_id == "32171071":
            return StudyScreeningDecision(
                is_relevant=True,
                study_category="clinical_trial_readout",
                trial_name="CLEOPATRA",
                nct_id="NCT00567190",
                readout_type="end_of_study",
                readout_label="End-of-study analysis",
            )
        if cand.external_id in {"PMC_KN026", "99000002"}:
            return StudyScreeningDecision(
                is_relevant=False,
                study_category="wrong_indication_or_biomarker",
                rejection_reason="HER2-negative breast cancer trial (wrong biomarker).",
            )
        # Borderline candidate: model-a=YES, model-b=NO, model-c=YES (tie-breaker)
        if model_name == "model-b":
            return StudyScreeningDecision(
                is_relevant=False,
                study_category="wrong_indication_or_biomarker",
                rejection_reason="Uncertain line of therapy.",
            )
        return StudyScreeningDecision(
            is_relevant=True,
            study_category="clinical_trial_readout",
            trial_name="PYRO-1L",
            readout_type="primary_analysis",
            readout_label="Primary Phase 2 analysis",
        )

    async def mock_unload(model_name, settings):
        event_log.append(("unload", model_name, None))

    async def mock_download_oa_pdf(cand, dest_dir):
        return None, None

    monkeypatch.setattr("app.watcher.fetch_europe_pmc_candidates", mock_epmc_candidates)
    monkeypatch.setattr("app.watcher.screen_candidate_study", mock_screen_judge)
    monkeypatch.setattr("app.harmonizer.unload_ollama_model", mock_unload)
    monkeypatch.setattr("app.watcher.download_oa_pdf", mock_download_oa_pdf)

    try:
        w = client.post(
            "/v1/watches",
            json={
                "name": "Multi-Judge HER2+ Watch",
                "indication": "first-line HER2-positive metastatic breast cancer",
                "sources": ["europe_pmc"],
                "query": '"HER2-positive" AND "breast cancer"',
                "auto_extract": False,
                "screen_relevance": True,
                "screening_models": ["model-a", "model-b", "model-c"],
                "screening_consensus": "majority",
            },
        ).json()
        res = client.post(f"/v1/watches/{w['id']}/run?wait=true").json()

        # PMC_CEA rejected at Stage-0 rule, PMC_KN026 rejected at Stage-0 semantic router,
        # 99000002 (HER2-negative) rejected 2/2 by judges, CLEOPATRA accepted 2/2, PYRO-1L accepted 2/3
        assert res["screened_out_count"] == 3
        assert res["queued_for_extraction_count"] == 2

        # Verify strict sequential batch-by-model ordering and unload between models
        model_a_events = [i for i, e in enumerate(event_log) if e[1] == "model-a"]
        model_b_events = [i for i, e in enumerate(event_log) if e[1] == "model-b"]
        model_c_events = [i for i, e in enumerate(event_log) if e[1] == "model-c"]
        assert max(model_a_events) < min(model_b_events)
        assert max(model_b_events) < min(model_c_events)

        # Verify unload happened right after each model's batch
        assert event_log[max(model_a_events)] == ("unload", "model-a", None)
        assert event_log[max(model_b_events)] == ("unload", "model-b", None)
        assert event_log[max(model_c_events)] == ("unload", "model-c", None)

        # Verify PMC_CEA & PMC_KN026 never touched any LLM, and model-c ONLY ran on the 1 disputed paper (99000001)
        all_called_ids = {e[2] for e in event_log if e[0] == "call"}
        assert "PMC_CEA" not in all_called_ids
        assert "PMC_KN026" not in all_called_ids
        model_c_called_ids = [e[2] for e in event_log if e[0] == "call" and e[1] == "model-c"]
        assert model_c_called_ids == ["99000001"]

        # Verify judge_votes & tfidf_score persisted in SQLite
        studies = {s["external_id"]: s for s in client.get(f"/v1/watches/{w['id']}/studies").json()}
        assert len(studies["32171071"]["judge_votes"]) == 2
        assert len(studies["99000001"]["judge_votes"]) == 3
        assert studies["PMC_KN026"]["status"] == "screened_out"
        assert "Stage-0 semantic router" in studies["PMC_KN026"]["rejection_reason"]
        assert studies["99000002"]["status"] == "screened_out"
        assert "[2/2 reject]" in studies["99000002"]["rejection_reason"]
        assert studies["PMC_CEA"]["judge_votes"] == []
        assert studies["32171071"]["tfidf_score"] > 0.0

        # Verify reset clears discovered studies
        prog_resp = client.get(f"/v1/watches/{w['id']}/progress")
        assert prog_resp.status_code == 200
        prog = prog_resp.json()
        assert prog["running"] is False
        assert prog["phase"] == "Completed"
        assert any("Stage-0 TF-IDF" in ln for ln in prog["logs"])
        assert any("Judge 1/3" in ln for ln in prog["logs"])

        clr = client.delete(f"/v1/watches/{w['id']}/studies")
        assert clr.status_code == 200
        assert clr.json()["cleared_count"] == 5
        assert client.get(f"/v1/watches/{w['id']}/studies").json() == []
    finally:
        app.dependency_overrides.clear()


def test_ctgov_condition_normalization_preprint_dedup_and_queued_extract(monkeypatch, tmp_path):
    """Verify CT.gov setting split, SRC:PPR + title dedup, 'unknown' cleanup, and POST /extract on queued studies."""
    assert _split_ctgov_condition_and_setting("HER2-Positive Metastatic Breast Cancer") == (
        "HER2-Positive Breast Cancer",
        "metastatic",
    )
    assert _clean_optional_str("unknown") is None
    assert _clean_optional_str("CLEOPATRA") == "CLEOPATRA"
    assert "SRC:PPR" in _build_epmc_query('"HER2-positive" AND "breast cancer"')

    test_settings = Settings(
        plan_cache_dir=str(tmp_path / "plans"),
        watcher_db_path=str(tmp_path / "watcher.db"),
    )
    app.dependency_overrides[get_settings] = lambda: test_settings

    async def mock_epmc_candidates(
        query,
        max_results=10,
        open_access_only=False,
        start_date=None,
        end_date=None,
        lookback_days=None,
        clinical_trials_only=True,
    ):
        same_title = "A randomized phase III trial of first-line chemotherapy and trastuzumab with or without bevacizumab (E1105)"
        return [
            _CandidateStudy(
                dedup_key="epmc:PPR845410",
                source="europe_pmc",
                external_id="PPR845410",
                title=same_title,
                abstract="Phase 3 trial E1105 in HER2-positive metastatic breast cancer.",
            ),
            _CandidateStudy(
                dedup_key="pmid:38967884",
                source="europe_pmc",
                external_id="38967884",
                title=same_title + ".",
                pmcid="PMC11111111",
                nct_id="NCT00520975",
                url="https://europepmc.org/article/PMC/PMC11111111",
                abstract="Phase 3 trial E1105 (NCT00520975) in HER2-positive metastatic breast cancer.",
                is_open_access=True,
            ),
        ]

    async def mock_epmc_fulltext(pmcid):
        return (
            "## Abstract\nPhase 3 trial E1105 (NCT00520975) in 1L HER2+ metastatic breast cancer. N=400.\n"
            "## Results\nFinal OS analysis with 70.7 months median follow-up.\n"
        )

    async def mock_download_oa_pdf(cand, dest_dir):
        return None, None

    async def mock_call_ollama(system_prompt, user_prompt, schema_cls, settings):
        name = schema_cls.__name__
        if name == "StudyMetadataExtraction":
            return StudyMetadataExtraction(
                metadata=StudyMetadata(
                    nct_id="NCT00520975",
                    trial_name="E1105",
                    phase="phase 3",
                    readout_type="final_os_analysis",
                    readout_label="Final OS analysis (70.7-mo follow-up)",
                    publication_year=2024,
                )
            )
        if name == "StudyBaselineExtraction":
            return StudyBaselineExtraction(
                drug_name="Trastuzumab + Bevacizumab",
                indication="1L HER2+ mBC",
                phase="phase 3",
                arms=[BaselineArmExtraction(arm_name="Bevacizumab", covariates=BaselineCovariates(n_enrolled=200))],
            )
        if name == "StudyEndpointsExtraction":
            return StudyEndpointsExtraction(
                cohorts=[
                    EndpointCohortExtraction(
                        arm_name="Bevacizumab",
                        endpoints=EfficacyEndpoints(
                            median_followup_months=70.7,
                            median_pfs_months=EndpointMetric(value=13.3),
                        ),
                    )
                ]
            )
        raise AssertionError(f"Unexpected schema call: {name}")

    monkeypatch.setattr("app.watcher.fetch_europe_pmc_candidates", mock_epmc_candidates)
    monkeypatch.setattr("app.watcher.fetch_europe_pmc_fulltext_markdown", mock_epmc_fulltext)
    monkeypatch.setattr("app.watcher.download_oa_pdf", mock_download_oa_pdf)
    monkeypatch.setattr("app.graph._call_ollama_structured", mock_call_ollama)

    try:
        w = client.post(
            "/v1/watches",
            json={
                "name": "Digest Then Extract",
                "indication": "first-line HER2-positive metastatic breast cancer",
                "sources": ["europe_pmc"],
                "query": '"HER2-positive" AND "breast cancer"',
                "auto_plan": False,
                "auto_extract": False,
                "screen_relevance": False,
                "include_ae": False,
            },
        ).json()

        # Run digest -> collapses preprint PPR845410 + published 38967884 into 1 queued PMID record
        r_digest = client.post(f"/v1/watches/{w['id']}/run?wait=true").json()
        assert r_digest["new_discovered"] == 1
        assert r_digest["queued_for_extraction_count"] == 1
        assert r_digest["new_items"][0]["external_id"] == "38967884"

        # Now run POST /v1/watches/{id}/extract -> extracts the queued study cleanly
        r_ext = client.post(f"/v1/watches/{w['id']}/extract?wait=true").json()
        assert r_ext["extracted_count"] == 1
        assert r_ext["new_items"][0]["status"] == "extracted"
        assert r_ext["new_items"][0]["trial_name"] == "E1105"
        assert r_ext["new_items"][0]["readout_type"] == "final_os_analysis"
    finally:
        app.dependency_overrides.clear()


def test_ctgov_fallback_for_paywalled_cleopatra_upload_pdf_and_web_ui(monkeypatch, tmp_path):
    """Verify CT.gov fallback extracts paywalled CLEOPATRA, /upload-pdf extracts uploaded PDFs, and Web UI loads."""
    # 1. Verify Web UI assets & /v1/models route
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "Clinical Extract Studio" in ui_resp.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    test_settings = Settings(
        plan_cache_dir=str(tmp_path / "plans"),
        watcher_db_path=str(tmp_path / "watcher.db"),
    )
    app.dependency_overrides[get_settings] = lambda: test_settings

    async def mock_epmc_candidates(
        query,
        max_results=10,
        open_access_only=False,
        start_date=None,
        end_date=None,
        lookback_days=None,
        clinical_trials_only=True,
    ):
        return [
            _CandidateStudy(
                dedup_key="pmid:25693012",
                source="pubmed",
                external_id="25693012",
                title="Pertuzumab, trastuzumab, and docetaxel in HER2-positive metastatic breast cancer (CLEOPATRA)",
                journal="N Engl J Med",
                pub_date="2015-02-19",
                nct_id="NCT00567190",
                trial_name="CLEOPATRA",
                abstract="Final OS analysis of CLEOPATRA.",
                is_open_access=False,
            ),
            _CandidateStudy(
                dedup_key="pmid:41160818",
                source="europe_pmc",
                external_id="41160818",
                title="Trastuzumab Deruxtecan plus Pertuzumab for HER2-Positive Metastatic Breast Cancer (DESTINY-Breast09)",
                journal="N Engl J Med",
                pub_date="2025-10-29",
                nct_id="NCT04784715",
                trial_name="DESTINY-Breast09",
                abstract="Interim PFS readout.",
                is_open_access=False,
            ),
        ]

    async def mock_lookup_epmc_meta(pmid):
        return None, None, []

    async def mock_download_oa_pdf(cand, dest_dir):
        return None, None

    async def mock_ctgov_md(nct_id):
        if nct_id == "NCT00567190":
            return (
                "## Abstract\nTrial: CLEOPATRA (NCT00567190). N=808 1L HER2+ mBC.\n\n"
                "## Table 1: Baseline\n| Characteristic | Pertuzumab (n=402) | Placebo (n=406) |\n|---|---|---|\n| Age | 54 | 54 |\n"
            )
        return None  # DESTINY-Breast09 has no CT.gov results posted yet

    async def mock_parse_pdf(pdf_bytes, filename, settings):
        return "## Abstract\nDESTINY-Breast09 (NCT04784715) uploaded institutional NEJM PDF. N=1157 patients.\n" * 2

    async def mock_call_ollama(system_prompt, user_prompt, schema_cls, settings):
        name = schema_cls.__name__
        if name == "StudyMetadataExtraction":
            if "NCT04784715" in user_prompt:
                return StudyMetadataExtraction(
                    metadata=StudyMetadata(
                        nct_id="NCT04784715",
                        trial_name="DESTINY-Breast09",
                        phase="phase 3",
                        readout_type="interim_analysis",
                        readout_label="Interim PFS analysis",
                        publication_year=2025,
                    )
                )
            return StudyMetadataExtraction(
                metadata=StudyMetadata(
                    nct_id="NCT00567190",
                    trial_name="CLEOPATRA",
                    phase="phase 3",
                    readout_type="final_os_analysis",
                    readout_label="Final OS analysis",
                    publication_year=2015,
                )
            )
        if name == "StudyBaselineExtraction":
            return StudyBaselineExtraction(
                drug_name="Pertuzumab + Trastuzumab + Docetaxel",
                indication="1L HER2+ mBC",
                phase="phase 3",
                arms=[BaselineArmExtraction(arm_name="Experimental", covariates=BaselineCovariates(n_enrolled=402))],
            )
        if name == "StudyEndpointsExtraction":
            return StudyEndpointsExtraction(
                cohorts=[
                    EndpointCohortExtraction(
                        arm_name="Experimental",
                        endpoints=EfficacyEndpoints(
                            median_pfs_months=EndpointMetric(value=18.7),
                            median_os_months=EndpointMetric(value=56.5),
                            os_hr=HazardRatioMetric(hr=0.68, ci_95_low=0.56, ci_95_high=0.84),
                        ),
                    )
                ]
            )
        raise AssertionError(f"Unexpected schema call: {name}")

    monkeypatch.setattr("app.watcher.fetch_europe_pmc_candidates", mock_epmc_candidates)
    monkeypatch.setattr("app.watcher.lookup_epmc_article_meta", mock_lookup_epmc_meta)
    monkeypatch.setattr("app.watcher.download_oa_pdf", mock_download_oa_pdf)
    monkeypatch.setattr("app.watcher.fetch_clinicaltrials_study_markdown", mock_ctgov_md)
    monkeypatch.setattr("app.watcher.parse_pdf_cached", mock_parse_pdf)
    monkeypatch.setattr("app.graph._call_ollama_structured", mock_call_ollama)

    try:
        w = client.post(
            "/v1/watches",
            json={
                "name": "CLEOPATRA Fallback & Upload Test",
                "indication": "first-line HER2-positive metastatic breast cancer",
                "sources": ["europe_pmc"],
                "query": '"HER2-positive" AND "breast cancer"',
                "auto_plan": False,
                "auto_extract": False,
                "screen_relevance": False,
                "include_ae": False,
            },
        ).json()
        wid = w["id"]

        # Step 1: discover (both queued)
        r_run = client.post(f"/v1/watches/{wid}/run?wait=true").json()
        assert r_run["queued_for_extraction_count"] == 2

        # Step 2: extract with CT.gov fallback -> CLEOPATRA extracts from CT.gov, DESTINY-Breast09 stays paywalled
        r_ext = client.post(f"/v1/watches/{wid}/extract", params={"fallback_to_ctgov": "true", "wait": "true"}).json()
        assert r_ext["extracted_count"] == 1
        assert r_ext["queued_abstract_only_count"] == 1
        cleo = next(it for it in r_ext["new_items"] if it["external_id"] == "25693012")
        assert cleo["status"] == "extracted"
        assert any("ClinicalTrials.gov resultsSection fallback" in w_txt for w_txt in cleo["warnings"])

        db09 = next(it for it in r_ext["new_items"] if it["external_id"] == "41160818")
        assert db09["status"] == "queued_abstract_only"

        # Step 3: upload institutional PDF right onto the paywalled DESTINY-Breast09 row!
        up_resp = client.post(
            f"/v1/watches/{wid}/upload-pdf",
            files={"file": ("destiny_breast09.pdf", b"%PDF-1.4 " + b"X" * 1500, "application/pdf")},
            data={"target_study_id": db09["id"]},
        )
        assert up_resp.status_code == 200
        up_rec = up_resp.json()
        assert up_rec["id"] == db09["id"]
        assert up_rec["status"] == "extracted"
        assert up_rec["pdf_path"] is not None
        assert up_rec["trial_name"] == "DESTINY-Breast09"
    finally:
        app.dependency_overrides.clear()


def test_llm_config_cloud_provider_routing_and_search_instructions(monkeypatch, tmp_path):
    """Verify /v1/llm-config masks keys, routes Gemini/OpenAI calls, and feeds search_instructions to judges."""
    import asyncio

    import httpx

    from app.config import parse_model_spec
    from app.harmonizer import _call_ollama_structured, _strip_json_fences

    # Verify UI exposes model dropdown, API settings modal, custom model input, and search/extraction prompt boxes
    ui_html = client.get("/").text
    assert 'id="activeModelSelect"' in ui_html
    assert 'id="apiSettingsModal"' in ui_html
    assert 'id="apiSpecModel"' in ui_html
    assert 'id="wJudge1"' in ui_html
    assert 'id="wJudge2"' in ui_html
    assert 'id="wJudge3"' in ui_html
    assert 'id="wSearchInstructions"' in ui_html
    assert 'id="wExtractionQuestion"' in ui_html

    assert _strip_json_fences('```json\n{"is_relevant": true}\n```') == '{"is_relevant": true}'

    test_settings = Settings(
        plan_cache_dir=str(tmp_path / "plans"),
        watcher_db_path=str(tmp_path / "watcher.db"),
        llm_config_path=str(tmp_path / "llm_config.json"),
    )
    app.dependency_overrides[get_settings] = lambda: test_settings

    try:
        # 1. Save Gemini API key + user-specified model via POST /v1/llm-config (key is masked, no preset catalog)
        cfg_resp = client.post(
            "/v1/llm-config",
            json={
                "model_name": "gemini/gemini-4-hydrogen",
                "gemini_api_key": "AIzaSecretTestKey6789",
            },
        )
        assert cfg_resp.status_code == 200
        cfg = cfg_resp.json()
        assert cfg["provider"] == "gemini"
        assert cfg["model_name"] == "gemini-4-hydrogen"
        assert cfg["active_model_spec"] == "gemini/gemini-4-hydrogen"
        assert "gemini/gemini-4-hydrogen" in cfg["saved_models"]
        assert cfg["providers"]["gemini"]["configured"] is True
        assert cfg["providers"]["gemini"]["masked_key"] == "••••6789"
        assert "AIzaSecretTestKey6789" not in cfg_resp.text

        # Verify GET /v1/models dynamically discovers provider models & merges user-specified models (no preset catalog)
        async def mock_get_models(self, url, headers=None, **kwargs):
            if "generativelanguage.googleapis.com" in url:
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "models/gemini-live-discovered",
                                "displayName": "Gemini Live",
                                "supportedGenerationMethods": ["generateContent"],
                            },
                            {
                                "name": "models/text-embedding-004",
                                "displayName": "Embedding",
                                "supportedGenerationMethods": ["embedContent"],
                            },
                        ]
                    },
                    request=httpx.Request("GET", url),
                )
            return httpx.Response(200, json={"models": []}, request=httpx.Request("GET", url))

        monkeypatch.setattr(httpx.AsyncClient, "get", mock_get_models)
        # Apply runtime config like production get_settings()
        from app.config import apply_runtime_llm_config

        app.dependency_overrides[get_settings] = lambda: apply_runtime_llm_config(test_settings)
        models_res = client.get("/v1/models").json()
        assert "cloud_catalog" not in models_res
        gemini_ids = [m["id"] for m in models_res["provider_models"].get("gemini", [])]
        assert "gemini/gemini-4-hydrogen" in gemini_ids
        assert "gemini/gemini-live-discovered" in gemini_ids
        assert "gemini/text-embedding-004" not in gemini_ids

        # Verify model spec parsing — including bare Ollama tags when active provider is Gemini!
        gemini_active = test_settings.model_copy(update={"llm_provider": "gemini", "model_name": "gemini-4-hydrogen"})
        assert parse_model_spec("gemma4:31b", gemini_active) == ("ollama", "gemma4:31b")
        assert parse_model_spec("qwen3.6:27b", gemini_active) == ("ollama", "qwen3.6:27b")
        assert parse_model_spec("ollama/gemma4:31b", gemini_active) == ("ollama", "gemma4:31b")
        assert parse_model_spec("gemini/gemini-4-hydrogen", test_settings) == ("gemini", "gemini-4-hydrogen")
        assert parse_model_spec("openai/gpt-4.1", test_settings) == ("openai", "gpt-4.1")
        assert parse_model_spec("anthropic/claude-sonnet-4-5", test_settings) == ("anthropic", "claude-sonnet-4-5")
        assert parse_model_spec("custom/llama-3.3-70b", test_settings) == ("openai_compatible", "llama-3.3-70b")

        # 2. Verify _call_ollama_structured retries Gemini 429 with RetryInfo backoff and skips thought: true parts
        seen_urls: list[str] = []
        sleep_calls: list[float] = []

        async def mock_sleep(delay: float):
            sleep_calls.append(delay)

        monkeypatch.setattr(asyncio, "sleep", mock_sleep)

        async def mock_post(self, url, headers=None, json=None):
            seen_urls.append(url)
            assert headers and headers.get("x-goog-api-key") == "AIzaSecretTestKey6789"
            if len(seen_urls) == 1:
                return httpx.Response(
                    429,
                    json={
                        "error": {
                            "code": 429,
                            "message": "Resource exhausted. Please retry in 7.5s.",
                            "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "8s"}],
                        }
                    },
                    request=httpx.Request("POST", url),
                )
            payload = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Thinking about CLEOPATRA...", "thought": True},
                                {
                                    "text": '{"is_relevant": true, "study_category": "clinical_trial_readout", "trial_name": "CLEOPATRA", "readout_type": "final_os_analysis"}'
                                },
                            ]
                        }
                    }
                ]
            }
            return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

        monkeypatch.setattr(httpx.AsyncClient, "post", mock_post)
        gemini_settings = test_settings.model_copy(update={"gemini_api_key": "AIzaSecretTestKey6789"})
        dec = asyncio.run(
            _call_ollama_structured(
                "Screen study",
                "CLEOPATRA final OS",
                StudyScreeningDecision,
                gemini_settings,
                model_name="gemini/gemini-4-hydrogen",
            )
        )
        assert dec.is_relevant is True
        assert dec.trial_name == "CLEOPATRA"
        assert len(seen_urls) == 2
        assert any(s >= 8.0 for s in sleep_calls)
        assert any("generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent" in u for u in seen_urls)

        # 3. Verify search_instructions & extraction_question save and update cleanly on a watch
        w = client.post(
            "/v1/watches",
            json={
                "name": "Prompted HER2 Watch",
                "indication": "first-line HER2-positive metastatic breast cancer",
                "search_instructions": "Focus on Phase 3 RCTs and ADCs; exclude biosimilars.",
                "extraction_question": "Extract HR+ %, visceral disease %, median PFS/OS with HRs, and LVEF decline.",
                "query": '"HER2-positive" AND "breast cancer"',
                "sources": ["europe_pmc"],
            },
        ).json()
        assert w["search_instructions"] == "Focus on Phase 3 RCTs and ADCs; exclude biosimilars."
        assert "LVEF decline" in w["extraction_question"]

        patched = client.patch(
            f"/v1/watches/{w['id']}",
            json={"search_instructions": "Include only pertuzumab or T-DXd trials."},
        ).json()
        assert patched["search_instructions"] == "Include only pertuzumab or T-DXd trials."
    finally:
        app.dependency_overrides.clear()


def test_mcp_http_protocol_and_pypdf_ocr_fallback(monkeypatch, tmp_path):
    """Verify POST /mcp JSON-RPC handshake/tools and built-in pypdf fallback when Marker OCR is offline."""
    import asyncio

    import httpx

    from app.ocr import parse_pdf_to_markdown

    # 1. Build a tiny valid PDF containing real selectable text and verify pypdf fallback when Marker fails
    # Minimal valid PDF 1.4 with one page drawing text using Helvetica
    stream = b"BT /F1 12 Tf 72 720 Td (Phase 3 CLEOPATRA trial NCT00567190 in HER2-positive metastatic breast cancer N=808) Tj ET"
    pdf_objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(stream)} >> stream\n".encode() + stream + b"\nendstream endobj\n",
    ]
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = []
    for obj in pdf_objs:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(pdf_objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        buf.write(f"{off:010d} 00000 n \n".encode())
    buf.write(f"trailer << /Size {len(pdf_objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode())
    sample_pdf = buf.getvalue()

    async def fail_marker_post(self, url, **kwargs):
        raise httpx.ConnectError("Marker offline")

    monkeypatch.setattr(httpx.AsyncClient, "post", fail_marker_post)
    test_settings = Settings(
        plan_cache_dir=str(tmp_path / "plans"),
        watcher_db_path=str(tmp_path / "watcher.db"),
        llm_config_path=str(tmp_path / "llm_config.json"),
    )
    md, engine = asyncio.run(parse_pdf_to_markdown(sample_pdf, "cleopatra.pdf", test_settings))
    assert engine == "pypdf"
    assert "CLEOPATRA" in md
    assert "NCT00567190" in md

    # 2. Verify MCP JSON-RPC 2.0 over POST /mcp
    app.dependency_overrides[get_settings] = lambda: test_settings
    try:
        init_resp = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp.status_code == 200
        init_data = init_resp.json()["result"]
        assert init_data["serverInfo"]["name"] == "clinical-extract-studio"

        tools_resp = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert tools_resp.status_code == 200
        tool_names = {t["name"] for t in tools_resp.json()["result"]["tools"]}
        assert {"list_watches", "create_watch", "run_watch", "extract_watch_studies", "get_extracted_trial_table", "extract_pdf_file"} <= tool_names

        # Create a watch and query it via MCP tools/call
        client.post(
            "/v1/watches",
            json={
                "name": "MCP Demo Watch",
                "indication": "1L HER2+ mBC",
                "query": '"HER2-positive" AND "breast cancer"',
                "sources": ["europe_pmc"],
            },
        )
        call_resp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_watches", "arguments": {}}},
        )
        assert call_resp.status_code == 200
        call_res = call_resp.json()["result"]
        assert call_res["isError"] is False
        assert "MCP Demo Watch" in call_res["content"][0]["text"]
    finally:
        app.dependency_overrides.clear()


def test_semantic_router_study_types_and_indication_plan_routing(tmp_path):
    """Verify Stage-0 semantic router catches paraphrased non-trials and routes cached indication plans."""
    import asyncio

    from app.schemas import ExtractionPlan, PlannedField
    from app.semantic_router import route_indication_plan, route_study_types

    settings = Settings(
        embedding_model="lexical",
        plan_cache_dir=str(tmp_path / "plans"),
        watcher_db_path=str(tmp_path / "watcher.db"),
    )

    samples = [
        "Pertuzumab plus trastuzumab and docetaxel in a randomized phase III double-blind clinical trial showing median PFS 18.7 months and OS hazard ratio 0.68 with manageable grade 3-4 adverse events",
        "Spatial molecular transcriptomics and single-cell RNA sequencing reveal tumor microenvironment features on paired tumor biopsies",
        "Economic burden and partitioned survival Markov modeling evaluating ICER and QALYs from a healthcare payer perspective",
        "Aerobic exercise and resistance training walking intervention improving fatigue and quality of life in cancer survivors",
    ]
    decisions, backend = asyncio.run(route_study_types(samples, settings))
    assert backend == "lexical_ngram_fallback"
    assert decisions[0].route == "interventional_trial_readout"
    assert decisions[0].should_reject is False
    assert decisions[1].route == "translational_or_correlative"
    assert decisions[1].should_reject is True
    assert decisions[2].route == "health_economics_or_cea"
    assert decisions[2].should_reject is True
    assert decisions[3].route == "behavioral_or_non_drug"
    assert decisions[3].should_reject is True

    # Cached indication plan routing
    cached_plans = {
        "her2_breast": ExtractionPlan(
            question="1L HER2-positive metastatic breast cancer pertuzumab trastuzumab PFS OS LVEF cardiotoxicity",
            indication_key="her2_breast",
            indication_context="1L HER2-positive metastatic breast cancer",
            custom_covariates=[
                PlannedField(name="pct_hr_positive", label="HR positive (%)", description="HR+"),
                PlannedField(name="pct_visceral", label="Visceral metastases (%)", description="Visceral"),
            ],
            aes_of_interest=["LVEF decline", "left ventricular dysfunction", "cardiotoxicity"],
        ),
        "nsclc_io": ExtractionPlan(
            question="1L metastatic NSCLC pembrolizumab PD-L1 smoking status pneumonitis",
            indication_key="nsclc_io",
            indication_context="1L metastatic non-small cell lung cancer",
            custom_covariates=[
                PlannedField(name="pct_pdl1_high", label="PD-L1 >=50% (%)", description="PD-L1"),
                PlannedField(name="pct_never_smoker", label="Never smokers (%)", description="Smoking"),
            ],
            aes_of_interest=["pneumonitis", "colitis"],
        ),
    }

    her2_abs = (
        "Phase 3 randomized trial of pertuzumab plus trastuzumab in first-line HER2-positive metastatic breast cancer "
        "evaluating progression-free survival, overall survival, HR-positive status, visceral metastases, and LVEF cardiotoxicity."
    )
    key_hit, score_hit, _ = asyncio.run(route_indication_plan(her2_abs, cached_plans, settings))
    assert key_hit == "her2_breast"
    assert score_hit >= 0.28

    aml_abs = "Phase 2 study of venetoclax plus azacitidine in acute myeloid leukemia with FLT3 and NPM1 mutations."
    key_miss, _, _ = asyncio.run(route_indication_plan(aml_abs, cached_plans, settings))
    assert key_miss is None


def test_checkpoint_switch_judge_model_and_resume_screening(monkeypatch, tmp_path):
    """When Judge 3 hits 429/quota or run is stopped, partial votes checkpoint cleanly so switching models & resuming skips completed judges."""
    test_settings = Settings(
        plan_cache_dir=str(tmp_path / "plans"),
        watcher_db_path=str(tmp_path / "watcher.db"),
        enable_semantic_router=False,
    )
    app.dependency_overrides[get_settings] = lambda: test_settings

    calls: list[tuple[str, str]] = []

    async def mock_epmc_candidates(
        query,
        max_results=10,
        open_access_only=False,
        start_date=None,
        end_date=None,
        lookback_days=None,
        clinical_trials_only=True,
    ):
        return [
            _CandidateStudy(
                dedup_key="pmid:11111111",
                source="europe_pmc",
                external_id="11111111",
                title="CLEOPATRA Phase III trial in first-line HER2-positive metastatic breast cancer",
                nct_id="NCT00567190",
                abstract="Phase 3 randomized first-line HER2-positive metastatic breast cancer clinical trial.",
            ),
            _CandidateStudy(
                dedup_key="pmid:22222222",
                source="europe_pmc",
                external_id="22222222",
                title="Phase II trial of novel HER2 ADC in first-line HER2-positive metastatic breast cancer",
                nct_id="NCT09999999",
                abstract="Multicenter phase 2 study in previously untreated HER2-positive metastatic breast cancer.",
            ),
        ]

    async def mock_screen_judge(
        cand, target_indication, settings, model_name=None, keep_alive=None, search_instructions=None
    ):
        m = model_name or settings.model_name
        calls.append((m, cand.external_id))
        if m == "gemini/gemini-4-hydrogen":
            raise RuntimeError("GEMINI daily free-tier quota exhausted (HTTP 429).")
        # Both local judges agree YES on 11111111 -> immediately finalized!
        if cand.external_id == "11111111":
            return StudyScreeningDecision(
                is_relevant=True,
                study_category="clinical_trial_readout",
                trial_name="CLEOPATRA",
                nct_id="NCT00567190",
                readout_type="final_os_analysis",
            )
        # Local judges disagree 1-1 on 22222222 -> needs Judge 3 tie-breaker!
        if m == "gemma4:31b":
            return StudyScreeningDecision(
                is_relevant=True,
                study_category="clinical_trial_readout",
                trial_name="HER2-ADC-01",
                readout_type="primary_analysis",
            )
        if m == "qwen3.6:27b":
            return StudyScreeningDecision(
                is_relevant=False,
                study_category="other_irrelevant",
                rejection_reason="Single-arm exploratory cohort",
            )
        # Replacement Judge 3 breaks the tie YES!
        return StudyScreeningDecision(
            is_relevant=True,
            study_category="clinical_trial_readout",
            trial_name="HER2-ADC-01",
            readout_type="primary_analysis",
        )

    async def mock_unload(model_name, settings):
        return None

    async def mock_download_oa(cand, dest_dir):
        return None, None

    monkeypatch.setattr("app.watcher.fetch_europe_pmc_candidates", mock_epmc_candidates)
    monkeypatch.setattr("app.watcher.screen_candidate_study", mock_screen_judge)
    monkeypatch.setattr("app.harmonizer.unload_ollama_model", mock_unload)
    monkeypatch.setattr("app.watcher.download_oa_pdf", mock_download_oa)

    try:
        w = client.post(
            "/v1/watches",
            json={
                "name": "1L HER2+ Resumable",
                "indication": "first-line HER2-positive metastatic breast cancer",
                "query": '"HER2-positive" AND "breast cancer"',
                "sources": ["europe_pmc"],
                "screening_models": ["gemma4:31b", "qwen3.6:27b", "gemini/gemini-4-hydrogen"],
                "screening_consensus": "majority",
                "auto_extract": False,
                "screen_relevance": True,
            },
        ).json()

        # Run 1: gemma4 + qwen3.6:27b run, CLEOPATRA reaches 2/2 consensus immediately,
        # HER2-ADC-01 ties 1-1 and gemini-4-hydrogen hits 429 -> stays pending_screening with 2 saved votes!
        r1 = client.post(f"/v1/watches/{w['id']}/run?wait=true").json()
        assert r1["queued_for_extraction_count"] == 1
        assert r1["pending_screening_count"] == 1

        studies_mid = client.get(f"/v1/watches/{w['id']}/studies").json()
        pending_rec = next(s for s in studies_mid if s["external_id"] == "22222222")
        assert pending_rec["status"] == "pending_screening"
        assert {v["model"] for v in pending_rec["judge_votes"]} == {"gemma4:31b", "qwen3.6:27b"}

        # User swaps Judge 3 on the fly to qwen3.6:35b-a3b and clicks Resume Screening (resume_only=true)
        calls.clear()
        patched = client.patch(
            f"/v1/watches/{w['id']}",
            json={"screening_models": ["gemma4:31b", "qwen3.6:27b", "qwen3.6:35b-a3b"]},
        ).json()
        assert patched["screening_models"] == ["gemma4:31b", "qwen3.6:27b", "qwen3.6:35b-a3b"]

        r2 = client.post(f"/v1/watches/{w['id']}/run?resume_only=true&wait=true").json()
        assert r2["pending_screening_count"] == 0
        assert r2["queued_for_extraction_count"] == 1
        # CRITICAL: gemma4:31b and qwen3.6:27b were NOT re-run; ONLY the replacement Judge 3 ran on 22222222!
        assert calls == [("qwen3.6:35b-a3b", "22222222")]

        studies_after = client.get(f"/v1/watches/{w['id']}/studies").json()
        resolved_rec = next(s for s in studies_after if s["external_id"] == "22222222")
        assert resolved_rec["status"] == "queued_for_extraction"
        assert len(resolved_rec["judge_votes"]) == 3
        assert resolved_rec["trial_name"] == "HER2-ADC-01"
    finally:
        app.dependency_overrides.clear()


def test_json_repair_and_retry_on_malformed_ae_extraction(monkeypatch):
    """Deterministic JSON repair fixes trailing/missing commas & extra braces; unrepairable JSON triggers 1 automatic retry."""
    import asyncio

    import httpx

    from app.harmonizer import _call_ollama_structured, _validate_structured_json
    from app.schemas import StudyAEExtraction

    # 1. Deterministic repair fixes missing comma + trailing comma + extra closing brace on StudyAEExtraction
    glitched = (
        '{"arms": [{"arm_name": "Pertuzumab" "safety": {"n_safety_evaluable": 407, '
        '"events": [{"term": "Diarrhea", "any_grade_pct": 66.8, "source_quote": null,}],},}]}]}'
    )
    parsed = _validate_structured_json(glitched, StudyAEExtraction)
    assert len(parsed.arms) == 1
    assert parsed.arms[0].arm_name == "Pertuzumab"
    assert parsed.arms[0].safety.events[0].term == "Diarrhea"

    # 2. Unrepairable JSON on attempt 1 automatically retries once and succeeds on attempt 2
    attempts = 0

    async def mock_post(self, url, headers=None, json=None):
        nonlocal attempts
        attempts += 1
        content = (
            '{"arms": [{"arm_name": "Broken'
            if attempts == 1
            else '{"arms": [{"arm_name": "T-DXd", "safety": {"events": [{"term": "ILD", "any_grade_pct": 12.1}]}}]}'
        )
        return httpx.Response(
            200,
            json={"message": {"content": content}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", mock_post)
    res = asyncio.run(
        _call_ollama_structured("Extract AEs", "Safety table", StudyAEExtraction, Settings())
    )
    assert attempts == 2
    assert res.arms[0].arm_name == "T-DXd"
    assert res.arms[0].safety.events[0].term == "ILD"


def test_stage0_biomarker_stage_and_supportive_care_guards_plus_manual_dismiss(tmp_path):
    """Stage-0 deterministically blocks HER2-negative, early-stage, and supportive-care trials, and UI PATCH dismisses false positives."""
    from app.watcher import DiscoveredStudyRecord, StudyWatchStore

    # 1. Exact false positive reported by user: HER2 negative + early breast cancer + hand-foot syndrome supportive care
    cands = [
        _CandidateStudy(
            dedup_key="pmid:40999991",
            source="pubmed",
            external_id="40999991",
            title="Effect of methylcobalamin on capecitabine induced hand-foot syndrome in patients with HER2 negative early breast cancer: multicentre, double blind, randomised, placebo controlled, phase 3 trial.",
            abstract="Multicentre double-blind phase 3 trial of methylcobalamin for capecitabine-induced hand-foot syndrome in HER2-negative early breast cancer.",
        ),
        _CandidateStudy(
            dedup_key="pmid:40999992",
            source="europe_pmc",
            external_id="40999992",
            title="Adjuvant trastuzumab emtansine in patients with early HER2-positive breast cancer: KATHERINE Phase 3 trial.",
            abstract="Phase 3 trial of adjuvant T-DM1 in early-stage HER2-positive breast cancer.",
        ),
        _CandidateStudy(
            dedup_key="pmid:40999993",
            source="europe_pmc",
            external_id="40999993",
            title="Effect of methylcobalamin on capecitabine induced hand-foot syndrome in HER2-positive metastatic breast cancer.",
            abstract="Supportive-care trial evaluating methylcobalamin for hand-foot syndrome.",
        ),
        _CandidateStudy(
            dedup_key="pmid:40999994",
            source="europe_pmc",
            external_id="40999994",
            title="Pertuzumab plus trastuzumab and docetaxel in first-line HER2-positive metastatic breast cancer (CLEOPATRA).",
            abstract="Phase 3 randomized clinical trial in first-line HER2-positive metastatic breast cancer.",
        ),
    ]
    survivors, rejected = score_and_prefilter_candidates(
        cands,
        target_indication="first-line HER2-positive metastatic breast cancer",
        clinical_trials_only=True,
        min_tfidf_score=0.05,
    )
    assert [s.external_id for s in survivors] == ["40999994"]
    rej_by_id = {r.external_id: r for r in rejected}
    assert set(rej_by_id.keys()) == {"40999991", "40999992", "40999993"}
    assert "biomarker guard" in (rej_by_id["40999991"].rejection_reason or "")
    assert "stage guard" in (rej_by_id["40999992"].rejection_reason or "")
    assert "Supportive-care" in (rej_by_id["40999993"].rejection_reason or "")

    # Also verify "first-line HER2 positive breast cancer" (without typing 'metastatic') blocks Adjuvant CT.gov trials at Stage-0
    adj_ctgov = _CandidateStudy(
        dedup_key="nct:NCT00004067",
        source="clinicaltrials",
        external_id="NCT00004067",
        nct_id="NCT00004067",
        title="Phase III Trial of Doxorubicin and Cyclophosphamide (AC) Followed by Weekly Paclitaxel With or Without Trastuzumab as Adjuvant Treatment for Women With HER-2 Over-Expressing or Amplified Node Positive or High-Risk Node Negative Breast Cancer",
    )
    surv_1l, rej_1l = score_and_prefilter_candidates(
        [adj_ctgov],
        target_indication="first-line Her2 positive Breast Cancer",
        clinical_trials_only=True,
    )
    assert surv_1l == []
    assert len(rej_1l) == 1 and "stage guard" in (rej_1l[0].rejection_reason or "")

    # Verify indication-agnostic biomarker guards work across NSCLC (EGFR), CRC (MSI-H/dMMR), and novel markers (FGFR2)
    egfr_cands = [
        _CandidateStudy(
            dedup_key="pmid:60000001",
            source="pubmed",
            external_id="60000001",
            title="Pembrolizumab plus chemotherapy in EGFR wild-type metastatic non-small cell lung cancer",
            abstract="Phase 3 trial in EGFR wild-type metastatic NSCLC.",
        ),
        _CandidateStudy(
            dedup_key="pmid:60000002",
            source="pubmed",
            external_id="60000002",
            title="Osimertinib in resectable early-stage EGFR-mutant NSCLC: neoadjuvant Phase 3 trial",
            abstract="Neoadjuvant trial in resectable EGFR-mutant NSCLC.",
        ),
        _CandidateStudy(
            dedup_key="pmid:60000003",
            source="pubmed",
            external_id="60000003",
            title="Osimertinib plus chemotherapy in first-line EGFR-mutated metastatic NSCLC (FLAURA2)",
            abstract="Phase 3 randomized trial in first-line EGFR-mutant metastatic NSCLC.",
        ),
    ]
    surv_egfr, rej_egfr = score_and_prefilter_candidates(
        egfr_cands,
        target_indication="first-line EGFR-mutant metastatic NSCLC",
        clinical_trials_only=True,
    )
    assert [s.external_id for s in surv_egfr] == ["60000003"]
    assert len(rej_egfr) == 2

    msi_cands = [
        _CandidateStudy(
            dedup_key="pmid:60000004",
            source="pubmed",
            external_id="60000004",
            title="Nivolumab plus ipilimumab in MSS/pMMR metastatic colorectal cancer",
            abstract="Phase 2 study in microsatellite stable metastatic colorectal cancer.",
        ),
        _CandidateStudy(
            dedup_key="pmid:60000005",
            source="pubmed",
            external_id="60000005",
            title="Pembrolizumab in MSI-H/dMMR metastatic colorectal cancer (KEYNOTE-177)",
            abstract="Phase 3 trial in MSI-H/dMMR metastatic colorectal cancer.",
        ),
    ]
    surv_msi, rej_msi = score_and_prefilter_candidates(
        msi_cands,
        target_indication="first-line MSI-H/dMMR metastatic colorectal cancer",
        clinical_trials_only=True,
    )
    assert [s.external_id for s in surv_msi] == ["60000005"]
    assert len(rej_msi) == 1 and "MSI" in (rej_msi[0].rejection_reason or "")

    # Novel unlisted marker (FGFR2) works automatically
    fgfr_cands = [
        _CandidateStudy(
            dedup_key="pmid:60000006",
            source="pubmed",
            external_id="60000006",
            title="Pemigatinib in FGFR2-negative advanced cholangiocarcinoma",
            abstract="Phase 2 study in FGFR2-negative cholangiocarcinoma.",
        ),
    ]
    surv_fgfr, rej_fgfr = score_and_prefilter_candidates(
        fgfr_cands,
        target_indication="FGFR2-positive advanced cholangiocarcinoma",
        clinical_trials_only=True,
    )
    assert surv_fgfr == []
    assert len(rej_fgfr) == 1 and "FGFR2" in (rej_fgfr[0].rejection_reason or "")

    # 2. Verify PATCH /v1/watches/{id}/studies/{study_id} lets user manually dismiss & restore a study
    test_settings = Settings(
        plan_cache_dir=str(tmp_path / "plans"),
        watcher_db_path=str(tmp_path / "watcher.db"),
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    try:
        w = client.post(
            "/v1/watches",
            json={"name": "Dismiss Test", "query": '"HER2-positive" AND "breast cancer"', "sources": ["europe_pmc"]},
        ).json()
        store = StudyWatchStore(test_settings.watcher_db_path)
        rec = DiscoveredStudyRecord(
            id="study-fp-1",
            watch_id=w["id"],
            dedup_key="pmid:40999991",
            source="pubmed",
            external_id="40999991",
            title="Methylcobalamin hand-foot syndrome HER2 negative early breast cancer",
            status="extracted",
            is_latest_readout=True,
            discovered_at="2026-12-09T10:00:00+00:00",
        )
        store.save_discovered(rec)

        dismissed = client.patch(
            f"/v1/watches/{w['id']}/studies/study-fp-1",
            json={"status": "screened_out", "rejection_reason": "HER2-negative false positive"},
        )
        assert dismissed.status_code == 200
        assert dismissed.json()["status"] == "screened_out"
        assert dismissed.json()["is_latest_readout"] is None

        restored = client.patch(
            f"/v1/watches/{w['id']}/studies/study-fp-1",
            json={"status": "queued_for_extraction"},
        )
        assert restored.status_code == 200
        assert restored.json()["status"] == "queued_for_extraction"
    finally:
        app.dependency_overrides.clear()


def test_paginated_deep_search_until_target_relevant_count(monkeypatch, tmp_path):
    """When target_relevant_count is set, run_watch_cycle keeps paginating across pages until the target is hit."""
    test_settings = Settings(
        plan_cache_dir=str(tmp_path / "plans"),
        watcher_db_path=str(tmp_path / "watcher.db"),
        enable_semantic_router=False,
    )
    app.dependency_overrides[get_settings] = lambda: test_settings

    pages_fetched: list[str] = []

    async def mock_epmc_paginated(
        query,
        max_results=10,
        open_access_only=False,
        start_date=None,
        end_date=None,
        lookback_days=None,
        clinical_trials_only=True,
        page_state=None,
    ):
        cursor = (page_state or {}).get("cursor_mark") or "*"
        pages_fetched.append(cursor)
        if cursor == "*":
            if page_state is not None:
                page_state["cursor_mark"] = "page2_cursor"
                page_state["has_more"] = True
            return [
                _CandidateStudy(
                    dedup_key="pmid:50000001",
                    source="europe_pmc",
                    external_id="50000001",
                    title="Trial Alpha Phase 3 first-line HER2-positive metastatic breast cancer",
                    abstract="Phase 3 randomized first-line HER2-positive metastatic breast cancer clinical trial.",
                ),
                _CandidateStudy(
                    dedup_key="pmid:50000002",
                    source="europe_pmc",
                    external_id="50000002",
                    title="Systematic review of HER2-positive metastatic breast cancer",
                    abstract="Systematic review and meta-analysis.",
                ),
            ]
        if cursor == "page2_cursor":
            if page_state is not None:
                page_state["cursor_mark"] = "page3_cursor"
                page_state["has_more"] = True
            return [
                _CandidateStudy(
                    dedup_key="pmid:50000003",
                    source="europe_pmc",
                    external_id="50000003",
                    title="Trial Beta Phase 3 first-line HER2-positive metastatic breast cancer",
                    abstract="Phase 3 randomized first-line HER2-positive metastatic breast cancer clinical trial.",
                ),
                _CandidateStudy(
                    dedup_key="pmid:50000004",
                    source="europe_pmc",
                    external_id="50000004",
                    title="Trial Gamma Phase 2 first-line HER2-positive metastatic breast cancer",
                    abstract="Phase 2 first-line HER2-positive metastatic breast cancer clinical trial.",
                ),
            ]
        raise AssertionError("Should have stopped after page 2 once target_relevant_count=3 was reached!")

    async def mock_screen(
        cand, target_indication, settings, model_name=None, keep_alive=None, search_instructions=None
    ):
        return StudyScreeningDecision(
            is_relevant=True,
            study_category="clinical_trial_readout",
            trial_name=cand.external_id,
            readout_type="primary_analysis",
        )

    async def mock_download_oa(cand, dest_dir):
        return None, None

    monkeypatch.setattr("app.watcher.fetch_europe_pmc_candidates", mock_epmc_paginated)
    monkeypatch.setattr("app.watcher.screen_candidate_study", mock_screen)
    monkeypatch.setattr("app.watcher.download_oa_pdf", mock_download_oa)

    try:
        w = client.post(
            "/v1/watches",
            json={
                "name": "Deep Search HER2",
                "indication": "first-line HER2-positive metastatic breast cancer",
                "query": '"HER2-positive" AND "breast cancer"',
                "sources": ["europe_pmc"],
                "target_relevant_count": 3,
                "auto_extract": False,
                "screen_relevance": True,
            },
        ).json()
        assert w["target_relevant_count"] == 3

        res = client.post(f"/v1/watches/{w['id']}/run?wait=true").json()
        assert pages_fetched == ["*", "page2_cursor"]
        assert res["queued_for_extraction_count"] == 3
        assert res["screened_out_count"] == 1
    finally:
        app.dependency_overrides.clear()


def test_async_202_background_job_and_sqlite_progress_persistence(monkeypatch, tmp_path):
    """Default POST /run returns 202 Accepted with job_id, runs in background, and persists progress in SQLite across restarts."""
    import time as _time

    from app.watcher import StudyWatchStore
    from app.watcher.runner import _WATCH_PROGRESS

    test_settings = Settings(
        plan_cache_dir=str(tmp_path / "plans"),
        watcher_db_path=str(tmp_path / "watcher.db"),
        enable_semantic_router=False,
    )
    app.dependency_overrides[get_settings] = lambda: test_settings

    async def mock_epmc(query, max_results=10, open_access_only=False, start_date=None, end_date=None, lookback_days=None, clinical_trials_only=True):
        return [
            _CandidateStudy(
                dedup_key="pmid:70000001",
                source="europe_pmc",
                external_id="70000001",
                title="CLEOPATRA Phase 3 first-line HER2-positive metastatic breast cancer",
                nct_id="NCT00567190",
                abstract="Phase 3 randomized trial in first-line HER2-positive metastatic breast cancer.",
            )
        ]

    async def mock_screen(cand, target_indication, settings, model_name=None, keep_alive=None, search_instructions=None):
        return StudyScreeningDecision(
            is_relevant=True,
            study_category="clinical_trial_readout",
            trial_name="CLEOPATRA",
            nct_id="NCT00567190",
            readout_type="primary_analysis",
        )

    async def mock_download(cand, dest_dir):
        return None, None

    monkeypatch.setattr("app.watcher.fetch_europe_pmc_candidates", mock_epmc)
    monkeypatch.setattr("app.watcher.screen_candidate_study", mock_screen)
    monkeypatch.setattr("app.watcher.download_oa_pdf", mock_download)

    try:
        w = client.post(
            "/v1/watches",
            json={
                "name": "Async 202 Watch",
                "indication": "first-line HER2-positive metastatic breast cancer",
                "query": '"HER2-positive" AND "breast cancer"',
                "sources": ["europe_pmc"],
                "auto_extract": False,
                "screen_relevance": True,
            },
        ).json()

        # 1. Default POST /run returns 202 Accepted immediately with job_id & poll_url
        accepted = client.post(f"/v1/watches/{w['id']}/run")
        assert accepted.status_code == 202
        body = accepted.json()
        assert body["job_id"]
        assert body["poll_url"] == f"/v1/jobs/{body['job_id']}"

        # 2. Poll GET /v1/jobs/{job_id} until background worker completes
        job_data = None
        for _ in range(40):
            job_resp = client.get(body["poll_url"])
            assert job_resp.status_code == 200
            job_data = job_resp.json()
            if job_data["status"] in {"completed", "failed", "cancelled"}:
                break
            _time.sleep(0.05)

        assert job_data is not None
        assert job_data["status"] == "completed"
        assert job_data["result"]["queued_for_extraction_count"] == 1
        assert len(job_data["logs"]) >= 2

        # 3. Simulate server restart by clearing in-memory progress cache; SQLite still serves /progress & /v1/jobs
        _WATCH_PROGRESS.clear()
        prog_resp = client.get(f"/v1/watches/{w['id']}/progress")
        assert prog_resp.status_code == 200
        prog = prog_resp.json()
        assert prog["running"] is False
        assert prog["phase"] == "Completed"
        assert len(prog["logs"]) >= 2

        # 4. Verify startup recovery marks orphaned running jobs cleanly
        store = StudyWatchStore(test_settings.watcher_db_path)
        orphan = store.create_job(w["id"], "Orphaned Sweep")
        store.update_job(orphan.id, status="running", phase="Judge 1/2")
        recovered = store.recover_interrupted_jobs()
        assert recovered == 1
        assert store.get_job(orphan.id).status == "cancelled"
    finally:
        app.dependency_overrides.clear()
