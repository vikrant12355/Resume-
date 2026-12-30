"""Automated tests for the AI Resume Screener FastAPI application."""

from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import ScreeningResult
import app.screener as screener

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
JD_TEXT = (SAMPLES_DIR / "job_description.txt").read_text(encoding="utf-8")
RESUME_TEXT = (SAMPLES_DIR / "sample_resume.txt").read_text(encoding="utf-8")
RESUME_PDF_BYTES = (SAMPLES_DIR / "sample_resume.pdf").read_bytes()

client = TestClient(app)


def test_health_endpoint(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("app.main.GEMINI_API_KEY", None)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "gemini_configured": False,
        "default_engine": "tfidf_fallback",
    }

    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "gemini_configured": True,
        "default_engine": "gemini",
    }


def test_screen_json_with_samples_fallback():
    resp = client.post(
        "/screen/json",
        json={
            "job_description": JD_TEXT,
            "resume_text": RESUME_TEXT,
            "force_fallback": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    result = ScreeningResult.model_validate(data)
    assert result.engine_used == "tfidf_fallback"
    assert len(result.top_matching_skills) == 3
    assert len(result.top_missing_skills) == 2
    assert len(result.summary.split("\n")) == 2
    assert result.match_score >= 60
    assert "Docker" in result.top_missing_skills
    assert "SQL" in result.top_missing_skills


def test_screen_multipart_pdf_upload_fallback():
    resp = client.post(
        "/screen",
        data={"job_description": JD_TEXT, "force_fallback": "true"},
        files={"resume_pdf": ("sample_resume.pdf", RESUME_PDF_BYTES, "application/pdf")},
    )
    assert resp.status_code == 200
    result = ScreeningResult.model_validate(resp.json())
    assert result.engine_used == "tfidf_fallback"
    assert len(result.top_matching_skills) == 3
    assert len(result.top_missing_skills) == 2
    assert result.match_score >= 60


def test_screen_missing_resume_returns_400():
    resp = client.post("/screen", data={"job_description": JD_TEXT})
    assert resp.status_code == 400
    assert "resume_text" in resp.json()["detail"] or "resume_pdf" in resp.json()["detail"]


def test_screen_corrupted_pdf_returns_400():
    resp = client.post(
        "/screen",
        data={"job_description": JD_TEXT, "force_fallback": "true"},
        files={"resume_pdf": ("bad.pdf", b"not a valid pdf file", "application/pdf")},
    )
    assert resp.status_code == 400


def test_screen_short_job_description_returns_400():
    resp = client.post(
        "/screen/json",
        json={
            "job_description": "too short",
            "resume_text": RESUME_TEXT,
            "force_fallback": True,
        },
    )
    assert resp.status_code == 400


def test_gemini_engine_success_and_automatic_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-testing")

    mock_gemini_result = ScreeningResult(
        match_score=84,
        top_matching_skills=["Python", "FastAPI", "LLM APIs"],
        top_missing_skills=["Docker", "SQL"],
        summary="Strong Python, FastAPI, and LLM API background matching core role goals.\nMissing hands-on Docker and SQL experience; recommend a technical screen.",
        engine_used="gemini",
    )

    monkeypatch.setattr(
        screener,
        "_screen_with_gemini",
        lambda jd, res, api_key, model_name: mock_gemini_result,
    )
    resp = client.post(
        "/screen/json",
        json={
            "job_description": JD_TEXT,
            "resume_text": RESUME_TEXT,
            "force_fallback": False,
        },
    )
    assert resp.status_code == 200
    result = ScreeningResult.model_validate(resp.json())
    assert result.engine_used == "gemini"
    assert result.match_score == 84

    def _boom(jd, res, api_key, model_name):
        raise RuntimeError("Simulated Gemini outage")

    monkeypatch.setattr(screener, "_screen_with_gemini", _boom)
    fallback_resp = client.post(
        "/screen/json",
        json={
            "job_description": JD_TEXT,
            "resume_text": RESUME_TEXT,
            "force_fallback": False,
        },
    )
    assert fallback_resp.status_code == 200
    fallback_result = ScreeningResult.model_validate(fallback_resp.json())
    assert fallback_result.engine_used == "tfidf_fallback"
