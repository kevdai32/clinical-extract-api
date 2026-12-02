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