# AI Resume Screener API

A clean, production-minded FastAPI service that evaluates a candidate resume (PDF or plain text) against a job description.
It returns a strict JSON result with a `0–100` match score, top 3 matching skills, top 2 missing skills, and a concise 2-line candidate fit summary.

## Key Highlights

- **Dual Screening Engine:** Uses **Gemini structured JSON outputs** (`google-genai`) when `GEMINI_API_KEY` is configured, and automatically falls back to a **local TF-IDF + curated skill-extraction engine** if no key is set or the API call fails.
- **PDF & Plain-Text Support:** Extracts and normalizes text from uploaded PDFs via `pypdf` with clear `400` validation errors for missing, oversized (>5 MB), corrupted, or textless files.
- **Strict Pydantic v2 Schema:** Guarantees exact output shape (`match_score` 0–100, 3 matching skills, 2 missing skills, 2-line summary, `engine_used`).
- **Automated Tests:** Covered by a `pytest` + `TestClient` suite validating endpoints, PDF uploads, error handling, Gemini mocking, and automatic fallback.

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── static/
│   │   └── index.html   # Single-page Web UI served at GET /
│   ├── config.py        # Loads GEMINI_API_KEY and GEMINI_MODEL from .env
│   ├── main.py          # FastAPI app and HTTP endpoints
│   ├── parser.py        # PDF extraction and text normalization
│   ├── schemas.py       # Pydantic v2 request/response models
│   └── screener.py      # Gemini + TF-IDF fallback screening engine
├── samples/
│   ├── job_description.txt
│   ├── sample_resume.pdf
│   └── sample_resume.txt
├── tests/
│   ├── __init__.py
│   └── test_api.py      # Automated API & fallback tests
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Quickstart

### 1. Setup Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Optional `.env` Configuration

```bash
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env` to enable Gemini screening (defaults to `gemini-2.5-flash`).
No API key? The service works out of the box using the automatic local `tfidf_fallback` engine.

### 3. Run the Server

```bash
uvicorn app.main:app --reload
```

- Open the **Web UI** at: `http://127.0.0.1:8000` (PDF drag-and-drop, text toggle, and 1-click sample loader)
- Open interactive **Swagger UI** at: `http://127.0.0.1:8000/docs`

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the single-page Web UI (`app/static/index.html`). |
| `GET` | `/health` | Returns service status, whether Gemini is configured, and default engine. |
| `POST` | `/screen` | Multipart form upload accepting `job_description` plus `resume_pdf` or `resume_text` (optional `force_fallback`). |
| `POST` | `/screen/json` | JSON body (`job_description`, `resume_text`, optional `force_fallback`). |

### Example: `POST /screen` (PDF Upload)

**macOS / Linux:**
```bash
curl -X POST http://127.0.0.1:8000/screen \
  -F "job_description=$(cat samples/job_description.txt)" \
  -F "resume_pdf=@samples/sample_resume.pdf;type=application/pdf"
```

**Windows (PowerShell):**
```powershell
curl.exe -X POST http://127.0.0.1:8000/screen `
  -F "job_description=<samples/job_description.txt" `
  -F "resume_pdf=@samples/sample_resume.pdf;type=application/pdf"
```

### Example: `POST /screen/json` (Plain Text)

```bash
curl -X POST http://127.0.0.1:8000/screen/json \
  -H "Content-Type: application/json" \
  -d '{
    "job_description": "Role: Python & Applied AI Engineer. Required: Python, FastAPI, REST APIs, LLM APIs, NLP, TF-IDF, Git, Docker, SQL.",
    "resume_text": "Python developer experienced with FastAPI, REST APIs, NLP, TF-IDF, Scikit-learn, LLM APIs, and Git.",
    "force_fallback": true
  }'
```

### Sample Verified Response (`samples/job_description.txt` + `samples/sample_resume.pdf`)

```json
{
  "match_score": 74,
  "top_matching_skills": [
    "Python",
    "NLP",
    "REST APIs"
  ],
  "top_missing_skills": [
    "Docker",
    "SQL"
  ],
  "summary": "Moderate fit (74/100) with demonstrated alignment in Python, NLP, and REST APIs.\nKey gaps include Docker and SQL. Consider for screening with targeted questions on the missing areas.",
  "engine_used": "tfidf_fallback"
}
```

## Running Tests

```bash
pytest -v
```
