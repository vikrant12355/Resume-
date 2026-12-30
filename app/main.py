"""FastAPI entrypoint for the AI Resume Screener API."""

import os
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.config import GEMINI_API_KEY
from app.parser import extract_text_from_pdf
from app.schemas import ScreeningResult, ScreenTextRequest
from app.screener import screen_resume

_MAX_PDF_BYTES = 5 * 1024 * 1024  # 5 MB
_INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"

app = FastAPI(
    title="AI Resume Screener API",
    version="1.0.0",
    description=(
        "Screen candidate resumes (PDF or plain text) against a job description. "
        "Uses Gemini structured outputs when GEMINI_API_KEY is configured, with "
        "automatic fallback to a local TF-IDF + skill-extraction engine."
    ),
)


def _is_gemini_configured() -> bool:
    return bool((os.getenv("GEMINI_API_KEY") or "").strip())


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    """Serve the minimal single-page web UI."""
    return FileResponse(_INDEX_HTML)


@app.get("/health")
def health() -> dict[str, object]:
    """Return service status and active default screening engine."""
    gemini_configured = _is_gemini_configured()
    return {
        "status": "ok",
        "gemini_configured": gemini_configured,
        "default_engine": "gemini" if gemini_configured else "tfidf_fallback",
    }


@app.post("/screen", response_model=ScreeningResult)
async def screen_multipart(
    job_description: str = Form(...),
    resume_text: str | None = Form(default=None),
    resume_pdf: UploadFile | None = File(default=None),
    force_fallback: bool = Form(default=False),
) -> ScreeningResult:
    """Screen a resume submitted via multipart form data (PDF upload or plain text)."""
    has_text = bool(resume_text and resume_text.strip())
    has_pdf = resume_pdf is not None and bool(resume_pdf.filename)

    if not has_text and not has_pdf:
        raise HTTPException(
            status_code=400,
            detail="Provide either 'resume_text' or 'resume_pdf'.",
        )

    extracted_resume = ""
    if has_pdf and resume_pdf is not None:
        filename = (resume_pdf.filename or "").lower()
        content_type = (resume_pdf.content_type or "").lower()
        if not filename.endswith(".pdf") and content_type != "application/pdf":
            raise HTTPException(
                status_code=400,
                detail="Uploaded file must be a PDF (.pdf).",
            )

        file_bytes = await resume_pdf.read(_MAX_PDF_BYTES + 1)
        if len(file_bytes) > _MAX_PDF_BYTES:
            raise HTTPException(
                status_code=400,
                detail="PDF file exceeds the 5 MB maximum size limit.",
            )

        try:
            extracted_resume = extract_text_from_pdf(file_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        extracted_resume = resume_text or ""

    try:
        return screen_resume(
            job_description=job_description,
            resume_text=extracted_resume,
            force_fallback=force_fallback,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/screen/json", response_model=ScreeningResult)
def screen_json(payload: ScreenTextRequest) -> ScreeningResult:
    """Screen a plain-text resume submitted as a JSON body."""
    try:
        return screen_resume(
            job_description=payload.job_description,
            resume_text=payload.resume_text,
            force_fallback=payload.force_fallback,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
