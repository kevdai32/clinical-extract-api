import csv
import io

from fastapi.testclient import TestClient
from openpyxl import load_workbook

from app.config import Settings, get_settings
from app.exporter import flatten_study, to_csv_bytes, to_xlsx_bytes
from app.main import app
from app.planner import (
    IndicationPlanCache,
    build_ae_prompt,
    build_baseline_prompt_and_schema,
    build_endpoints_prompt_and_schema,
    build_retrieval_queries,
    sanitize_plan,
)
from app.schemas import (
    AdverseEventRecord,
    AEArmExtraction,
    BaselineCovariates,
    ChunkLookupDecision,
    CohortRecord,
    CustomFieldValue,
    EfficacyEndpoints,
    EndpointMetric,
    ExtractionPlan,
    HarmonizedStudy,
    HazardRatioMetric,
    PaperTriage,
    PlannedField,
    SafetySummary,
    StudyAEExtraction,
    StudyMetadata,
    StudyMetadataExtraction,
)

client = TestClient(app)


def _sample_nsclc_plan() -> ExtractionPlan:
    return ExtractionPlan(
        question="Compare 1L NSCLC IO trials focusing on smoking status, PD-L1 >=50%, pCR, and pneumonitis.",
        indication_key="nsclc_io",
        indication_context="1L NSCLC immunotherapy",
        custom_covariates=[
            PlannedField(
                name="pct_never_smoker",
                label="Never smokers (%)",
                description="Percentage of never smokers (0-100 float).",
                value_type="pct",
                unit="%",
                synonyms=["never smoker", "non-smoker", "smoking status"],
                required=True,
            ),
            PlannedField(
                name="pct_pdl1_gte_50",
                label="PD-L1 TPS >=50% (%)",
                description="Percentage with PD-L1 TPS >=50% (0-100 float).",
                value_type="pct",
                unit="%",
                synonyms=["PD-L1 >=50%", "TPS >=50%"],
                required=True,
            ),
        ],
        custom_endpoints=[
            PlannedField(
                name="pcr_pct",
                label="Pathologic complete response (%)",
                description="Pathologic complete response rate (0-100 float).",
                value_type="pct",
                unit="%",
                synonyms=["pCR", "pathologic complete response"],
                required=False,
            ),
        ],
        aes_of_interest=["pneumonitis", "hypertension"],
        baseline_keywords=["smoking", "PD-L1", "histology"],
        endpoint_keywords=["pCR", "PD-L1"],
        ae_keywords=["pneumonitis", "immune-mediated"],
        extra_baseline_instructions=["Sum current and former smokers only if requested."],
        extra_ae_instructions=["Include pneumonitis even if reported only in prose."],
    )


def test_sanitize_plan_removes_core_collisions_and_duplicates():
    raw = ExtractionPlan(
        question="NSCLC test",
        custom_covariates=[
            PlannedField(name="median_age_years", label="Age", description="Duplicate of core"),
            PlannedField(name="Pct Never-Smoker!", label="Never smoker", description="Valid"),
            PlannedField(name="pct_never_smoker", label="Dup", description="Duplicate custom"),
        ],
        custom_endpoints=[
            PlannedField(name="orr_pct", label="ORR", description="Duplicate of core"),
            PlannedField(name="pfs_hr", label="PFS HR", description="Duplicate of core HR"),
            PlannedField(name="pcr_pct", label="pCR", description="Valid custom endpoint"),
        ],
        aes_of_interest=["Pneumonitis", "pneumonitis", "Hypertension"],
    )
    cleaned = sanitize_plan(raw)
    assert [f.name for f in cleaned.custom_covariates] == ["pct_never_smoker"]
    assert [f.name for f in cleaned.custom_endpoints] == ["pcr_pct"]
    assert cleaned.aes_of_interest == ["Pneumonitis", "Hypertension"]


def test_dynamic_prompt_and_schema_compilation():
    plan = _sample_nsclc_plan()
    b_prompt, b_schema = build_baseline_prompt_and_schema(plan)
    e_prompt, e_schema = build_endpoints_prompt_and_schema(plan)
    ae_prompt = build_ae_prompt(plan)
    queries = build_retrieval_queries(plan)

    assert "pct_never_smoker" in b_prompt
    assert "pct_pdl1_gte_50" in b_prompt
    b_json_schema = b_schema.model_json_schema()
    assert "arms" in b_json_schema["properties"]
    cov_defs = b_json_schema["$defs"]["DynamicCustomCovariates"]["properties"]
    assert "pct_never_smoker" in cov_defs
    assert "pct_pdl1_gte_50" in cov_defs

    assert "pcr_pct" in e_prompt
    e_json_schema = e_schema.model_json_schema()
    ep_defs = e_json_schema["$defs"]["DynamicCustomEndpoints"]["properties"]
    assert "pcr_pct" in ep_defs

    assert "pneumonitis, hypertension" in ae_prompt
    assert "smoking" in queries["baseline"].lower()
    assert "pneumonitis" in queries["ae"].lower()


def test_plan_endpoint(monkeypatch):
    plan = _sample_nsclc_plan()

    async def mock_generate(question, settings, sample_text=None):
        return plan

    monkeypatch.setattr("app.main.generate_extraction_plan", mock_generate)
    resp = client.post("/v1/extract/plan", json={"question": plan.question})
    assert resp.status_code == 200
    body = resp.json()
    assert body["plan"]["indication_context"] == "1L NSCLC immunotherapy"
    assert [f["name"] for f in body["plan"]["custom_covariates"]] == ["pct_never_smoker", "pct_pdl1_gte_50"]


def test_study_start_rejects_invalid_plan_json():
    resp = client.post(
        "/v1/extract/study/start",
        files={"file": ("paper.pdf", b"%PDF-1.4 fake", "application/pdf")},
        data={"extraction_plan": "{not valid json"},
    )
    assert resp.status_code == 422
    assert "Invalid extraction_plan JSON" in resp.json()["detail"]


def test_multi_arm_rct_workflow_with_hr_gap_fill_and_export(monkeypatch):
    """End-to-end 2-arm RCT test: fuzzy arm matching, HRs, per-arm AEs, gap-fill recovery, and CSV export."""
    plan = _sample_nsclc_plan()

    pad = "Background study context paragraph. " * 130
    markdown = "\n\n".join(
        [
            f"## Abstract\nPhase 3 trial of Pembrolizumab + Chemo vs Placebo + Chemo in 1L NSCLC (NCT09999999).\n{pad}",
            f"## Table 1: Baseline Characteristics\nBaseline demographics age male female white asian ECOG stage PD-L1 >=50%.\n{pad}",
            f"## Table 2: Safety Overview\nAdverse events safety grade 1-2 grade 3 grade 4 fatigue.\n{pad}",
            f"## Table 3: Efficacy Summary\nObjective response progression-free survival overall survival HR 0.52.\n{pad}",
            f"## Appendix Table A: Tobacco Exposure\n| Exposure | Pembro+Chemo (n=410) | Placebo+Chemo (n=206) |\n|---|---|---|\n| Lifelong non-users of tobacco | 48 (11.7%) | 25 (12.1%) |\n{pad}",
            f"## Appendix B: Immune-Mediated & Vascular Events\nPneumonitis occurred in 18 (4.4%) vs 5 (2.5%). Hypertension in 20 (4.9%) vs 8 (4.0%).\n{pad}",
        ]
    )

    async def mock_parse_pdf_cached(pdf_bytes, filename, settings):
        return markdown

    call_log: list[str] = []

    async def mock_call_ollama(system_prompt, user_prompt, schema_cls, settings):
        name = schema_cls.__name__
        call_log.append(name)

        if name == "StudyMetadataExtraction":
            return StudyMetadataExtraction(
                metadata=StudyMetadata(nct_id="NCT09999999", trial_name="KEYNOTE-TEST", phase="phase 3")
            )

        if name == "DynamicStudyBaselineExtraction":
            return schema_cls.model_validate(
                {
                    "drug_name": "Pembrolizumab",
                    "indication": "1L NSCLC",
                    "phase": "phase 3",
                    "arms": [
                        {
                            "arm_name": "Pembrolizumab + Chemotherapy",
                            "population": "overall / ITT",
                            "covariates": {"n_enrolled": 410, "median_age_years": 65.0},
                            "custom_covariates": {
                                "pct_never_smoker": None,
                                "pct_pdl1_gte_50": {
                                    "value": 32.2,
                                    "unit": "%",
                                    "source_quote": "PD-L1 >=50%: 132 (32.2%)",
                                },
                            },
                        },
                        {
                            "arm_name": "Placebo + Chemotherapy",
                            "population": "overall / ITT",
                            "covariates": {"n_enrolled": 206, "median_age_years": 63.5},
                            "custom_covariates": {
                                "pct_never_smoker": None,
                                "pct_pdl1_gte_50": {
                                    "value": 34.0,
                                    "unit": "%",
                                    "source_quote": "PD-L1 >=50%: 70 (34.0%)",
                                },
                            },
                        },
                    ],
                }
            )

        if name == "DynamicStudyEndpointsExtraction":
            return schema_cls.model_validate(
                {
                    "cohorts": [
                        {
                            # Intentionally different arm phrasing to test fuzzy arm matching!
                            "arm_name": "Pembrolizumab-Combination Group (N=410)",
                            "population": "overall / ITT",
                            "assessment_type": "IRC",
                            "is_subgroup": False,
                            "endpoints": {
                                "median_followup_months": 10.5,
                                "orr_pct": {"value": 47.6, "n": 195, "total_n": 410, "source_quote": "ORR 47.6%"},
                                "median_pfs_months": {"value": 8.8, "total_n": 410, "source_quote": "mPFS 8.8 mo"},
                                "pfs_hr": {
                                    "hr": 0.52,
                                    "ci_95_low": 0.43,
                                    "ci_95_high": 0.64,
                                    "p_value": 0.001,
                                    "comparator_arm": "Placebo-Combination Group",
                                    "source_quote": "HR 0.52 (95% CI 0.43-0.64)",
                                },
                            },
                            "custom_endpoints": {"pcr_pct": None},
                        },
                        {
                            "arm_name": "Placebo-Combination Group (N=206)",
                            "population": "overall / ITT",
                            "assessment_type": "IRC",
                            "is_subgroup": False,
                            "endpoints": {
                                "median_followup_months": 10.5,
                                "orr_pct": {"value": 18.9, "n": 39, "total_n": 206, "source_quote": "ORR 18.9%"},
                                "median_pfs_months": {"value": 4.9, "total_n": 206, "source_quote": "mPFS 4.9 mo"},
                            },
                            "custom_endpoints": {"pcr_pct": None},
                        },
                    ]
                }
            )

        if name == "StudyAEExtraction":
            if "GAP-FILL TARGET" in system_prompt:
                return StudyAEExtraction(
                    arms=[
                        AEArmExtraction(
                            arm_name="Pembrolizumab + Chemo",
                            safety=SafetySummary(
                                events=[
                                    AdverseEventRecord(term="Pneumonitis", pct_any_grade=4.4, pct_grade_3_4=2.7),
                                    AdverseEventRecord(term="Hypertension", pct_any_grade=4.9),
                                ]
                            ),
                        ),
                        AEArmExtraction(
                            arm_name="Placebo + Chemo",
                            safety=SafetySummary(
                                events=[
                                    AdverseEventRecord(term="Pneumonitis", pct_any_grade=2.5, pct_grade_3_4=1.0),
                                    AdverseEventRecord(term="Hypertension", pct_any_grade=4.0),
                                ]
                            ),
                        ),
                    ]
                )
            return StudyAEExtraction(
                arms=[
                    AEArmExtraction(
                        arm_name="Pembrolizumab + Chemo",
                        safety=SafetySummary(
                            n_safety_evaluable=405,
                            events=[AdverseEventRecord(term="Fatigue", pct_any_grade=40.7)],
                        ),
                    ),
                    AEArmExtraction(
                        arm_name="Placebo + Chemo",
                        safety=SafetySummary(
                            n_safety_evaluable=202,
                            events=[AdverseEventRecord(term="Fatigue", pct_any_grade=38.1)],
                        ),
                    ),
                ]
            )

        if name == "ChunkLookupDecision":
            return ChunkLookupDecision(
                reasoning="Appendix Table A contains Tobacco Exposure and Appendix B has immune/vascular AEs.",
                selected_chunk_indices=[4, 5],
                search_terms=["tobacco", "pneumonitis", "hypertension"],
            )

        if name == "GapFillCustomCovariates":
            return schema_cls.model_validate(
                {
                    "arms": [
                        {
                            "arm_name": "Pembrolizumab + Chemotherapy",
                            "custom_covariates": {
                                "pct_never_smoker": {
                                    "value": 11.7,
                                    "unit": "%",
                                    "source_quote": "Lifelong non-users of tobacco | 48 (11.7%)",
                                }
                            },
                        },
                        {
                            "arm_name": "Placebo + Chemotherapy",
                            "custom_covariates": {
                                "pct_never_smoker": {
                                    "value": 12.1,
                                    "unit": "%",
                                    "source_quote": "Lifelong non-users of tobacco | 25 (12.1%)",
                                }
                            },
                        },
                    ]
                }
            )

        raise AssertionError(f"Unexpected schema call: {name}")

    monkeypatch.setattr("app.main.parse_pdf_cached", mock_parse_pdf_cached)
    monkeypatch.setattr("app.graph._call_ollama_structured", mock_call_ollama)

    start_resp = client.post(
        "/v1/extract/study/start",
        files={"file": ("keynote189.pdf", b"%PDF-1.4 mock", "application/pdf")},
        data={
            "include_ae": "true",
            "max_chunks": "3",
            "extraction_plan": plan.model_dump_json(),
            "enable_gap_fill": "true",
        },
    )
    assert start_resp.status_code == 200
    body = start_resp.json()

    assert "ChunkLookupDecision" in call_log
    assert "GapFillCustomCovariates" in call_log
    assert body["gap_fill_notes"]
    assert not any("pct_never_smoker" in w for w in body["warnings"])
    assert not any("pneumonitis" in w.lower() for w in body["warnings"])

    cohorts = body["study"]["cohorts"]
    assert len(cohorts) == 2
    pembro, placebo = cohorts[0], cohorts[1]

    # Verify per-arm baseline + custom covariates + HRs + per-arm safety all matched accurately
    assert pembro["covariates"]["n_enrolled"] == 410
    assert placebo["covariates"]["n_enrolled"] == 206
    assert pembro["custom_covariates"]["pct_never_smoker"]["value"] == 11.7
    assert placebo["custom_covariates"]["pct_never_smoker"]["value"] == 12.1
    assert pembro["endpoints"]["pfs_hr"]["hr"] == 0.52
    assert pembro["safety"]["n_safety_evaluable"] == 405
    assert placebo["safety"]["n_safety_evaluable"] == 202
    assert {"Fatigue", "Pneumonitis", "Hypertension"} <= {e["term"] for e in pembro["safety"]["events"]}
    assert {"Fatigue", "Pneumonitis", "Hypertension"} <= {e["term"] for e in placebo["safety"]["events"]}

    # Export CSV -> check both rows + HR & custom columns
    review_resp = client.post(
        f"/v1/extract/study/{body['thread_id']}/review",
        json={"approved": True, "export_format": "csv"},
    )
    assert review_resp.status_code == 200
    rows = list(csv.DictReader(io.StringIO(review_resp.text)))
    assert len(rows) == 2
    assert rows[0]["pfs_hr_value"] == "0.52"
    assert rows[0]["custom_pct_never_smoker"] == "11.7"
    assert rows[1]["custom_pct_never_smoker"] == "12.1"


def test_auto_plan_triage_and_indication_plan_cache(monkeypatch, tmp_path):
    """Auto-plan triages paper 1, caches plan by indication_key, and reuses it on paper 2."""
    test_settings = Settings(plan_cache_dir=str(tmp_path / "plans"), watcher_db_path=str(tmp_path / "watcher.db"))
    app.dependency_overrides[get_settings] = lambda: test_settings

    plan_gen_calls = 0

    async def mock_parse_pdf_cached(pdf_bytes, filename, settings):
        return f"## Abstract\nPhase 3 trial in 1L NSCLC with immunotherapy ({filename}). N=300. DFS HR 0.45."

    async def mock_triage(abstract_text, settings):
        return PaperTriage(
            indication_key="nsclc_io",
            indication_label="1L NSCLC immunotherapy",
            modality_or_drug_class="PD-1/PD-L1 inhibitor",
            trial_design="multi_arm_rct",
            expected_arms=["IO + Chemo", "Placebo + Chemo"],
            suggested_question="Extract smoking history and PD-L1 >=50% for NSCLC IO trials.",
        )

    async def mock_generate_plan(question, settings, sample_text=None):
        nonlocal plan_gen_calls
        plan_gen_calls += 1
        return _sample_nsclc_plan()

    async def mock_call_ollama(system_prompt, user_prompt, schema_cls, settings):
        name = schema_cls.__name__
        if name == "StudyMetadataExtraction":
            return StudyMetadataExtraction()
        if name == "DynamicStudyBaselineExtraction":
            return schema_cls.model_validate(
                {
                    "drug_name": "DrugIO",
                    "indication": "1L NSCLC",
                    "arms": [
                        {
                            "arm_name": "IO + Chemo",
                            "covariates": {"n_enrolled": 150},
                            "custom_covariates": {
                                "pct_never_smoker": {"value": 15.0, "unit": "%"},
                                "pct_pdl1_gte_50": {"value": 40.0, "unit": "%"},
                            },
                        }
                    ],
                }
            )
        if name == "DynamicStudyEndpointsExtraction":
            return schema_cls.model_validate(
                {
                    "cohorts": [
                        {
                            "arm_name": "IO + Chemo",
                            "endpoints": {
                                "median_dfs_or_efs_months": {"value": 36.0},
                                "dfs_or_efs_hr": {"hr": 0.45, "ci_95_low": 0.35, "ci_95_high": 0.58},
                            },
                        }
                    ]
                }
            )
        raise AssertionError(f"Unexpected schema call: {name}")

    monkeypatch.setattr("app.main.parse_pdf_cached", mock_parse_pdf_cached)
    monkeypatch.setattr("app.graph.triage_paper", mock_triage)
    monkeypatch.setattr("app.planner.generate_extraction_plan", mock_generate_plan)
    monkeypatch.setattr("app.graph._call_ollama_structured", mock_call_ollama)

    try:
        r1 = client.post(
            "/v1/extract/study/start",
            files={"file": ("nsclc_1.pdf", b"%PDF-1.4 mock1", "application/pdf")},
            data={"auto_plan": "true"},
        )
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["study"]["triage"]["indication_key"] == "nsclc_io"
        assert b1["study"]["plan"]["indication_key"] == "nsclc_io"
        # Adjuvant/DFS-only trial should NOT trigger a false "Both ORR and CR are null" warning!
        assert not any("ORR" in w for w in b1["warnings"])
        assert plan_gen_calls == 1

        # Second paper in same indication hits the cached plan without regenerating
        r2 = client.post(
            "/v1/extract/study/start",
            files={"file": ("nsclc_2.pdf", b"%PDF-1.4 mock2", "application/pdf")},
            data={"auto_plan": "true"},
        )
        assert r2.status_code == 200
        assert plan_gen_calls == 1

        # Verify /v1/plans lists and deletes cached plans
        list_resp = client.get("/v1/plans")
        assert list_resp.status_code == 200
        assert "nsclc_io" in list_resp.json()

        del_resp = client.delete("/v1/plans/nsclc_io")
        assert del_resp.status_code == 200
        assert IndicationPlanCache(test_settings.plan_cache_dir).get("nsclc_io") is None
    finally:
        app.dependency_overrides.clear()


def test_exporter_preserves_plan_columns_and_grouped_xlsx_sheets():
    nsclc_plan = _sample_nsclc_plan()
    ovarian_plan = ExtractionPlan(
        question="Ovarian BRCA",
        indication_key="ovarian_cancer",
        custom_covariates=[
            PlannedField(name="pct_brca1", label="BRCA1 (%)", description="BRCA1 mutation rate"),
        ],
    )
    study_a = HarmonizedStudy(
        drug_name="DrugA",
        indication="NSCLC",
        plan=nsclc_plan,
        cohorts=[
            CohortRecord(
                arm_name="DrugA",
                covariates=BaselineCovariates(n_enrolled=100),
                endpoints=EfficacyEndpoints(
                    orr_pct=EndpointMetric(value=50.0),
                    os_hr=HazardRatioMetric(hr=0.72, ci_95_low=0.58, ci_95_high=0.90),
                ),
                custom_covariates={"pct_never_smoker": CustomFieldValue(value=14.0)},
            )
        ],
    )
    study_b = HarmonizedStudy(
        drug_name="Olaparib",
        indication="Ovarian Cancer",
        plan=ovarian_plan,
        cohorts=[
            CohortRecord(
                arm_name="Olaparib",
                covariates=BaselineCovariates(n_enrolled=260),
                endpoints=EfficacyEndpoints(pfs_hr=HazardRatioMetric(hr=0.30, ci_95_low=0.23, ci_95_high=0.41)),
                custom_covariates={"pct_brca1": CustomFieldValue(value=73.0)},
            )
        ],
    )
    rows_a, ae_a = flatten_study("nsclc.pdf", study_a)
    rows_b, ae_b = flatten_study("solo1.pdf", study_b)

    # Heterogeneous CSV union works cleanly without missing-key errors
    csv_text = to_csv_bytes(rows_a + rows_b).decode("utf-8")
    headers = next(csv.reader(io.StringIO(csv_text)))
    assert "custom_pct_never_smoker" in headers
    assert "custom_pct_brca1" in headers
    assert "os_hr_value" in headers
    assert "pfs_hr_value" in headers

    # Grouped XLSX creates per-indication tabs with clean indication-specific columns
    xlsx_bytes = to_xlsx_bytes(rows_a + rows_b, ae_a + ae_b, group_by_indication=True)
    wb = load_workbook(io.BytesIO(xlsx_bytes))
    assert "cohorts" in wb.sheetnames
    assert "ind_nsclc_io" in wb.sheetnames
    assert "ind_ovarian_cancer" in wb.sheetnames
    ov_headers = [cell.value for cell in wb["ind_ovarian_cancer"][1]]
    assert "custom_pct_brca1" in ov_headers
    assert "custom_pct_never_smoker" not in ov_headers


def test_batch_pdf_cache_roundtrip_and_seed(tmp_path):
    import json

    import pandas as pd

    from scripts.batch_extract import (
        _compute_cache_key,
        _load_pdf_cache,
        _save_pdf_cache,
        _seed_cache_from_output_dir,
    )

    pdf = tmp_path / "trial_a.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake bytes")
    cache_dir = tmp_path / "out" / ".pdf_cache"

    key = _compute_cache_key(pdf, include_ae=True, query=None, plan=None, auto_plan=True, enable_gap_fill=True)
    cache_path = cache_dir / f"{key}.json"
    df_c = pd.DataFrame([{"source_id": "trial_a.pdf", "indication_key": "ovarian_cancer", "n_enrolled": 260}])
    df_ae = pd.DataFrame([{"source_id": "trial_a.pdf", "term": "Anemia", "pct_any_grade": 39.0}])

    _save_pdf_cache(
        cache_path,
        filename="trial_a.pdf",
        status="OK",
        cohorts_df=df_c,
        ae_df=df_ae,
        warnings=[],
        gap_fill_notes=[],
        triage={"indication_key": "ovarian_cancer", "trial_design": "multi_arm_rct"},
        resolved_plan={"indication_key": "ovarian_cancer", "question": "Ovarian"},
    )
    loaded = _load_pdf_cache(cache_path)
    assert loaded is not None
    c_out, ae_out, _, _, triage, _, status = loaded
    assert status == "OK"
    assert len(c_out) == 1 and int(c_out.iloc[0]["n_enrolled"]) == 260
    assert len(ae_out) == 1 and ae_out.iloc[0]["term"] == "Anemia"
    assert triage["indication_key"] == "ovarian_cancer"

    # Also verify seeding from a previous batch_output directory without `.pdf_cache`
    prev_dir = tmp_path / "prev_out"
    prev_dir.mkdir()
    df_c.to_csv(prev_dir / "combined_cohorts.csv", index=False)
    df_ae.to_csv(prev_dir / "combined_adverse_events.csv", index=False)
    (prev_dir / "batch_audit.json").write_text(
        json.dumps([{"file": "trial_a.pdf", "status": "OK", "indication_key": "ovarian_cancer"}]),
        encoding="utf-8",
    )
    fresh_cache_dir = tmp_path / "fresh" / ".pdf_cache"
    seeded = _seed_cache_from_output_dir(
        prev_dir,
        fresh_cache_dir,
        [pdf],
        include_ae=True,
        query=None,
        plan=None,
        auto_plan=True,
        enable_gap_fill=True,
    )
    assert seeded == 1
    assert (fresh_cache_dir / f"{key}.json").exists()


def test_subgroup_n_enrolled_inferred_from_n_patients_label_and_endpoint_total():
    from app.graph import _build_cohorts_from_state

    baseline_raw = {
        "drug_name": "Pertuzumab",
        "arms": [
            {
                "arm_name": "Pertuzumab + Trastuzumab + Taxane",
                "population": "ITT (All Patients)",
                "covariates": {"n_enrolled": 1436, "median_age_years": 54.0},
            }
        ],
    }
    endpoints_raw = {
        "cohorts": [
            {
                "arm_name": "Pertuzumab + Trastuzumab + Taxane",
                "population": "ITT (All Patients)",
                "is_subgroup": False,
                "endpoints": {"orr_pct": {"value": 79.0}},
            },
            {
                "arm_name": "Pertuzumab + Trastuzumab + Taxane",
                "population": "HR Positive (n=918)",
                "is_subgroup": True,
                "endpoints": {"median_pfs_months": {"value": 20.6}},
            },
            {
                "arm_name": "Pertuzumab + Trastuzumab + Taxane",
                "population": "No Prior Trastuzumab (n=1,036)",
                "is_subgroup": True,
                "endpoints": {"median_pfs_months": {"value": 23.4}},
            },
            {
                "arm_name": "Pertuzumab + Trastuzumab + Docetaxel",
                "population": "Docetaxel subgroup",
                "n_patients": 775,
                "is_subgroup": True,
                "endpoints": {"median_pfs_months": {"value": 19.4}},
            },
            {
                "arm_name": "Pertuzumab + Trastuzumab + Paclitaxel",
                "population": "Paclitaxel subgroup",
                "is_subgroup": True,
                "endpoints": {"median_pfs_months": {"value": 23.2, "total_n": 588}},
            },
        ]
    }
    cohorts = _build_cohorts_from_state(None, baseline_raw, endpoints_raw, None)
    assert [c.covariates.n_enrolled for c in cohorts] == [1436, 918, 1036, 775, 588]
    # Subgroups must NOT inherit ITT median_age_years
    assert cohorts[0].covariates.median_age_years == 54.0
    assert all(c.covariates.median_age_years is None for c in cohorts[1:])


def test_hitl_feedback_retrieves_target_chunk_and_survives_approve_or_restart(monkeypatch, tmp_path):
    """HITL feedback pulls matching document sections, passes prior context, and keeps working after Approve or restart."""
    from app.graph import extraction_graph
    from app.schemas import DosingRegimen

    test_settings = Settings(
        plan_cache_dir=str(tmp_path / "plans"),
        watcher_db_path=str(tmp_path / "watcher.db"),
        enable_semantic_router=False,
    )
    app.dependency_overrides[get_settings] = lambda: test_settings

    # Multi-section document where Figure 2 subgroup data lives in a distant chunk without standard efficacy keywords
    filler = "\n\n".join(
        f"## Efficacy Results Section {i}\n"
        + ("Progression-free survival overall survival hazard ratio objective response rate complete response. " * 45)
        for i in range(6)
    )
    markdown = (
        "# CLEOPATRA Phase 3 Trial (NCT00567190)\n"
        "First-line HER2-positive metastatic breast cancer. Pertuzumab arm N=402, median PFS 18.7 months.\n\n"
        f"{filler}\n\n"
        "## Appendix Figure 2 Forest Plot\n"
        "In the estrogen receptor positive stratum (n=190), landmark 21.6 months was observed.\n"
    )

    async def mock_parse_pdf_cached(pdf_bytes, filename, settings):
        return markdown

    seen_endpoint_prompts: list[str] = []

    async def mock_call_ollama(system_prompt, user_prompt, schema_cls, settings, **kwargs):
        name = schema_cls.__name__
        if name == "StudyMetadataExtraction":
            return StudyMetadataExtraction(
                metadata=StudyMetadata(nct_id="NCT00567190", trial_name="CLEOPATRA", phase="Phase 3"),
                regimen=DosingRegimen(drug_name="Pertuzumab + Trastuzumab + Docetaxel"),
            )
        if name == "StudyAEExtraction":
            return StudyAEExtraction(arms=[])
        if "Baseline" in name:
            return schema_cls.model_validate(
                {"arms": [{"arm_name": "Pertuzumab", "covariates": {"n_enrolled": 402}}]}
            )
        if "Endpoints" in name:
            seen_endpoint_prompts.append(user_prompt)
            cohorts = [
                {
                    "arm_name": "Pertuzumab",
                    "endpoints": {"median_pfs_months": {"value": 18.7}},
                }
            ]
            if "Figure 2" in user_prompt and "21.6" in user_prompt:
                cohorts.append(
                    {
                        "arm_name": "Pertuzumab",
                        "population": "HR-positive subgroup (n=190)",
                        "is_subgroup": True,
                        "endpoints": {"median_pfs_months": {"value": 21.6}},
                    }
                )
            return schema_cls.model_validate({"cohorts": cohorts})
        raise AssertionError(f"Unexpected schema: {name}")

    monkeypatch.setattr("app.main.parse_pdf_cached", mock_parse_pdf_cached)
    monkeypatch.setattr("app.graph._call_ollama_structured", mock_call_ollama)

    try:
        # 1. Start extraction
        start_resp = client.post(
            "/v1/extract/study/start",
            files={"file": ("cleopatra.pdf", b"%PDF-1.4 mock", "application/pdf")},
            data={"auto_plan": "false", "enable_gap_fill": "false", "include_ae": "true"},
        )
        assert start_resp.status_code == 200
        tid = start_resp.json()["thread_id"]
        assert len(start_resp.json()["study"]["cohorts"]) == 1

        # 2. First Approve & Download Excel (previously this consumed the interrupt and broke subsequent feedback!)
        export_resp = client.post(
            f"/v1/extract/study/{tid}/review",
            json={"approved": True, "export_format": "xlsx"},
        )
        assert export_resp.status_code == 200
        assert export_resp.content[:2] == b"PK"

        # 3. Simulate server restart by clearing in-memory LangGraph checkpointer storage!
        extraction_graph.checkpointer.storage.clear()

        # 4. Now click "Re-run with Feedback" pointing to Figure 2 HR-positive subgroup -> MUST still work!
        retry_resp = client.post(
            f"/v1/extract/study/{tid}/review",
            json={
                "approved": False,
                "feedback": "Also extract the HR-positive subgroup median PFS from Figure 2",
                "retry_targets": ["metadata", "baseline", "endpoints", "ae"],
            },
        )
        assert retry_resp.status_code == 200
        retry_data = retry_resp.json()
        assert retry_data["status"] == "needs_review"
        assert len(retry_data["study"]["cohorts"]) == 2
        assert retry_data["study"]["cohorts"][1]["endpoints"]["median_pfs_months"]["value"] == 21.6
        # Verify feedback-driven retrieval actually pulled Figure 2 AND included PREVIOUS EXTRACTION summary
        assert "USER CORRECTION FEEDBACK" in seen_endpoint_prompts[-1]
        assert "PREVIOUS EXTRACTION SUMMARY" in seen_endpoint_prompts[-1]
        assert "Appendix Figure 2 Forest Plot" in seen_endpoint_prompts[-1]

        # 5. Unknown thread_id returns clean 404 (not 502 KeyError: 'markdown')
        missing = client.post(
            "/v1/extract/study/does-not-exist/review",
            json={"approved": False, "feedback": "Fix PFS"},
        )
        assert missing.status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_table1_bm25_retrieval_overall_vs_subgroup_matching_and_age_gte_65():
    """Verify PERUSE-style Table 1 retrieval, overall vs subgroup arm matching, and pct_age_gte_65."""
    from app.graph import _build_cohorts_from_state
    from app.ocr import chunk_markdown, select_chunk_indices
    from app.planner import DEFAULT_BASELINE_QUERY

    # 1. Orphan "## ORIGINAL ARTICLE" merges into abstract, OCR artifacts normalize, and Table 1 beats huge Discussion/Disclosure
    md = (
        "## ORIGINAL ARTICLE\n\n"
        "## Final results from the PERUSE study\n\n"
        "Of 1436 treated patients, 918 (64%) had HR-positive disease.\n\n"
        "## Safety\n\n"
        "Table 1. Baseline characteristics overall and by taxane, HR and prior trastuzumab subgroup\n\n"
        "| Characteristic | All patients (n [ 1436) | Docetaxel (n ¼ 775) | HR Positive (n ¼ 918) | Prior trastuzumab Yes (n ¼ 400) |\n"
        "|---|---|---|---|---|\n"
        "| Age, years Median (range) | 54 (23-87) | 53 (23-82) | 54 (26-83) | 53 (27-82) |\n"
        "| >65, n (%) | 269 (19) | 120 (15) | 174 (19) | 59 (15) |\n"
        "| ECOG PS 0 or 1 | 1371 (95) | 754 (97) | 873 (95) | 382 (96) |\n"
        "| Female | 1429 (100) | 772 (100) | 911 (99) | 397 (99) |\n"
        "| Visceral disease | 992 (69) | 547 (71) | 614 (67) | 262 (66) |\n\n"
        "## DISCUSSION\n\n"
        + ("In this study management of stage and age-related percentage outcomes for trastuzumab and pertuzumab " * 120)
        + "\n\n## DISCLOSURE\n\n"
        + ("Author received honoraria from Roche, AstraZeneca, Novartis, Pfizer, Lilly for breast cancer stage and age trials. " * 100)
    )
    chunks = chunk_markdown(md, max_chars=4500)
    # Orphan "## ORIGINAL ARTICLE" was merged with abstract into chunk 0
    assert "1436 treated patients" in chunks[0]
    # Elsevier OCR artifacts normalized
    table_chunks = [i for i, c in enumerate(chunks) if "Table 1. Baseline characteristics" in c]
    assert len(table_chunks) == 1
    t1_idx = table_chunks[0]
    assert "All patients (n = 1436)" in chunks[t1_idx]
    assert "Docetaxel (n = 775)" in chunks[t1_idx]

    selected = select_chunk_indices(chunks, DEFAULT_BASELINE_QUERY, max_chunks=2)
    assert t1_idx in selected

    # 2. Overall ITT must match "All patients" (n=1436), NEVER "Prior trastuzumab Yes" (n=400),
    # and Table 1 subgroups must attach to their matching subgroup cohorts without polarity mix-ups.
    baseline_raw = {
        "drug_name": "Pertuzumab + Trastuzumab + Taxane",
        "indication": "1L HER2+ mBC",
        "phase": "phase IIIb",
        "arms": [
            {
                "arm_name": "All patients",
                "population": "overall / ITT",
                "covariates": {
                    "n_enrolled": 1436,
                    "median_age_years": 54.0,
                    "age_iqr_low": 23.0,
                    "age_iqr_high": 87.0,
                    "pct_age_gte_65": 19.0,
                    "pct_female": 100.0,
                    "pct_ecog_0_1": 95.0,
                    "pct_ecog_2_plus": 4.0,
                },
                "custom_covariates": {
                    "pct_hr_positive": {"value": 64.0, "unit": "%"},
                    "pct_visceral_mets": {"value": 69.0, "unit": "%"},
                },
            },
            {
                "arm_name": "Docetaxel",
                "population": "Taxane: Docetaxel",
                "covariates": {"n_enrolled": 775, "median_age_years": 53.0, "pct_age_gte_65": 15.0},
                "custom_covariates": {},
            },
            {
                "arm_name": "HR Positive",
                "population": "HR Positive",
                "covariates": {"n_enrolled": 918, "median_age_years": 54.0, "pct_age_gte_65": 19.0},
                "custom_covariates": {},
            },
            {
                "arm_name": "HR Negative",
                "population": "HR Negative",
                "covariates": {"n_enrolled": 512, "median_age_years": 55.0, "pct_age_gte_65": 19.0},
                "custom_covariates": {},
            },
            {
                "arm_name": "Prior trastuzumab Yes",
                "population": "Prior trastuzumab",
                "covariates": {"n_enrolled": 400, "median_age_years": 53.0, "pct_age_gte_65": 15.0},
                "custom_covariates": {},
            },
            {
                "arm_name": "Prior trastuzumab No",
                "population": "No prior trastuzumab",
                "covariates": {"n_enrolled": 1036, "median_age_years": 55.0, "pct_age_gte_65": 20.0},
                "custom_covariates": {},
            },
        ],
    }
    endpoints_raw = {
        "cohorts": [
            {"arm_name": "Pertuzumab + Trastuzumab + Taxane", "population": "overall / ITT", "n_patients": 1436, "is_subgroup": False, "endpoints": {}},
            {"arm_name": "Pertuzumab + Trastuzumab + Docetaxel", "population": "Docetaxel Subgroup", "n_patients": 775, "is_subgroup": True, "endpoints": {}},
            {"arm_name": "Pertuzumab + Trastuzumab + Taxane (HR Positive)", "population": "HR Positive", "n_patients": 918, "is_subgroup": True, "endpoints": {}},
            {"arm_name": "Pertuzumab + Trastuzumab + Taxane (HR Negative)", "population": "HR Negative", "n_patients": 512, "is_subgroup": True, "endpoints": {}},
            {"arm_name": "Pertuzumab + Trastuzumab + Taxane (Prior Trastuzumab)", "population": "Prior Trastuzumab", "n_patients": 400, "is_subgroup": True, "endpoints": {}},
            {"arm_name": "Pertuzumab + Trastuzumab + Taxane (No Prior Trastuzumab)", "population": "No Prior Trastuzumab", "n_patients": 1036, "is_subgroup": True, "endpoints": {}},
            {"arm_name": "Pertuzumab + Trastuzumab + Taxane (Visceral Disease)", "population": "Visceral Disease", "n_patients": 992, "is_subgroup": True, "endpoints": {}},
        ]
    }
    cohorts = _build_cohorts_from_state(None, baseline_raw, endpoints_raw, None)
    by_pop = {c.population: c for c in cohorts}

    assert by_pop["overall / ITT"].covariates.n_enrolled == 1436
    assert by_pop["overall / ITT"].covariates.median_age_years == 54.0
    assert by_pop["overall / ITT"].covariates.pct_age_gte_65 == 19.0
    assert by_pop["overall / ITT"].custom_covariates["pct_hr_positive"].value == 64.0

    assert by_pop["Docetaxel Subgroup"].covariates.n_enrolled == 775
    assert by_pop["Docetaxel Subgroup"].covariates.pct_age_gte_65 == 15.0

    assert by_pop["HR Positive"].covariates.n_enrolled == 918
    assert by_pop["HR Negative"].covariates.n_enrolled == 512
    assert by_pop["HR Negative"].covariates.median_age_years == 55.0

    assert by_pop["Prior Trastuzumab"].covariates.n_enrolled == 400
    assert by_pop["Prior Trastuzumab"].covariates.pct_age_gte_65 == 15.0
    assert by_pop["No Prior Trastuzumab"].covariates.n_enrolled == 1036
    assert by_pop["No Prior Trastuzumab"].covariates.pct_age_gte_65 == 20.0

    # Visceral Disease is not a Table 1 column -> retains n_enrolled=992 without falsely copying All patients
    assert by_pop["Visceral Disease"].covariates.n_enrolled == 992
    assert by_pop["Visceral Disease"].covariates.median_age_years is None

    # 3. Verify pct_age_gte_65 exports cleanly in flatten_study
    study = HarmonizedStudy(drug_name="PERUSE", cohorts=cohorts)
    rows, _ = flatten_study("peruse.pdf", study)
    assert rows[0]["pct_age_gte_65"] == 19.0
