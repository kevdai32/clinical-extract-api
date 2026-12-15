from fastapi.testclient import TestClient

from app.main import app
from app.schemas import CharInterval, GroundedExtraction

client = TestClient(app)


def test_healthz():
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_extract_success(monkeypatch):
    async def mock_extract_chunk(text, chunk_type, settings):
        return [
            GroundedExtraction(
                extraction_class="endpoint",
                extraction_text="Median overall survival was 52.6 months",
                attributes={"metric": "mOS", "value": 52.6, "unit": "months"},
                char_interval=CharInterval(start_pos=0, end_pos=39),
            )
        ]

    # Replace the function where main.py imported it
    monkeypatch.setattr("app.main.extract_chunk", mock_extract_chunk)

    payload = {
        "text": "Median overall survival was 52.6 months with T-DXd versus 42.7 months.",
        "chunk_type": "endpoints",
        "source_id": "test_paper.pdf",
        "page_number": 2,
    }
    response = client.post("/v1/extract", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["source_id"] == "test_paper.pdf"
    assert body["chunk_type"] == "endpoints"
    assert len(body["extractions"]) == 1
    assert body["extractions"][0]["attributes"]["value"] == 52.6


def test_extract_rejects_short_text():
    # Fails Pydantic min_length=20 before ever touching the LLM
    response = client.post("/v1/extract", json={"text": "Too short"})
    assert response.status_code == 422


def test_extract_handles_llm_failure(monkeypatch):
    async def mock_extract_failure(text, chunk_type, settings):
        raise RuntimeError("Ollama connection refused")

    monkeypatch.setattr("app.main.extract_chunk", mock_extract_failure)

    response = client.post(
        "/v1/extract",
        json={"text": "Median progression-free survival was 12.4 months in the active arm."},
    )
    assert response.status_code == 502
    assert "Extraction failed" in response.json()["detail"]


def test_optional_api_auth_token_protects_v1_and_mcp(tmp_path):
    from app.config import Settings, get_settings

    secured = Settings(
        api_auth_token="super-secret-token-123",
        watcher_db_path=str(tmp_path / "watcher.db"),
        llm_config_path=str(tmp_path / "llm_config.json"),
    )
    app.dependency_overrides[get_settings] = lambda: secured
    try:
        # Health endpoint stays accessible without auth
        assert client.get("/healthz").status_code == 200

        # /v1/* and /mcp reject missing or wrong bearer tokens
        assert client.get("/v1/watches").status_code == 401
        assert client.get("/v1/watches", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).status_code == 401

        # Valid Authorization: Bearer or X-API-Key succeeds
        ok_bearer = client.get("/v1/watches", headers={"Authorization": "Bearer super-secret-token-123"})
        assert ok_bearer.status_code == 200
        ok_header = client.get("/v1/watches", headers={"X-API-Key": "super-secret-token-123"})
        assert ok_header.status_code == 200
        ok_mcp = client.post(
            "/mcp",
            headers={"Authorization": "Bearer super-secret-token-123"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert ok_mcp.status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_mcp_extract_pdf_path_confinement(tmp_path):
    import pytest

    from app.config import Settings
    from app.mcp_server import resolve_safe_pdf_path

    allowed_dir = tmp_path / "allowed"
    outside_dir = tmp_path / "outside"
    allowed_dir.mkdir()
    outside_dir.mkdir()

    good_pdf = allowed_dir / "trial.pdf"
    good_pdf.write_bytes(b"%PDF-1.4 test")
    bad_txt = allowed_dir / "secrets.env"
    bad_txt.write_text("GEMINI_API_KEY=secret")
    outside_pdf = outside_dir / "other.pdf"
    outside_pdf.write_bytes(b"%PDF-1.4 outside")

    settings = Settings(allowed_pdf_dirs=str(allowed_dir))

    assert resolve_safe_pdf_path(str(good_pdf), settings) == good_pdf.resolve()

    with pytest.raises(PermissionError, match="non-PDF"):
        resolve_safe_pdf_path(str(bad_txt), settings)

    with pytest.raises(PermissionError, match="outside ALLOWED_PDF_DIRS"):
        resolve_safe_pdf_path(str(outside_pdf), settings)