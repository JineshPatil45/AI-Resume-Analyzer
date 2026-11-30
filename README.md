# AI Resume Analyzer

A modular **Python + FastAPI** backend service that parses PDF and DOCX resumes, compares them against job descriptions using **deterministic NLP** and **Google Gemini Structured Outputs**, computes a **transparent weighted match score**, and stores analysis history in **SQLite**.

---

## Problem Statement

Recruiters and candidates often rely on opaque keyword filters or ungrounded AI summaries when screening resumes. **AI Resume Analyzer** solves this by combining:
1. **Auditable NLP skill matching** (exact + alias matching and TF-IDF similarity) *before* calling an LLM.
2. **Evidence-backed Generative AI evaluation** (Google Gemini with strict Pydantic Structured Outputs and anti-hallucination guardrails).
3. **A configurable, deterministic scoring engine** that credits transferable/equivalent technologies instead of blindly penalizing missing keywords.

---

## Technology Stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| Web Framework | FastAPI | REST APIs, OpenAPI/Swagger UI, dependency injection |
| Validation | Pydantic v2 & `pydantic-settings` | Request/response contracts and typed `.env` config |
| Resume Parsing | `pypdf` & `python-docx` | Pure-Python PDF and DOCX (paragraphs, tables, headers) extraction |
| NLP Matching | Pure-Python NLP + Regex + TF-IDF | Boundary-safe skill extraction, alias mapping, cosine similarity |
| Generative AI | Google Gemini (`google-genai`) | Structured JSON reasoning, gap/strength analysis, ATS suggestions |
| Database | SQLAlchemy 2.0 + SQLite | Persist resume metadata, analysis reports, and history |
| Testing | `pytest` + FastAPI `TestClient` | Automated unit, integration, DB, and edge-case test suite |

---

## Architecture & Folder Structure

```text
Ai Resume Analyzer/
├── app/
│   ├── main.py                      # FastAPI app factory, lifespan, CORS, routers
│   ├── config.py                    # Typed .env settings via pydantic-settings
│   ├── database/
│   │   └── connection.py            # SQLAlchemy engine, SQLite FK pragma, get_db
│   ├── models/
│   │   ├── resume_model.py          # ResumeRecord ORM (resumes table)
│   │   └── analysis_model.py        # AnalysisRecord ORM (analysis_results table)
│   ├── schemas/
│   │   ├── health_schema.py         # AppStatusResponse
│   │   ├── resume_schema.py         # ParsedResume, ResumeSections, ResumeUploadResponse
│   │   ├── nlp_schema.py            # ExtractedSkills, SkillComparisonResult
│   │   ├── ai_schema.py             # AIAnalysisResult, CategoryEvaluation
│   │   ├── scoring_schema.py        # ScoringWeights, ScoringResult
│   │   └── analysis_schema.py       # API request/response and history schemas
│   ├── services/
│   │   ├── resume_parser.py         # PDF/DOCX extraction and section detection
│   │   ├── nlp_processor.py         # Tokenization, skill matching, TF-IDF similarity
│   │   ├── ai_analyzer.py           # GeminiAIAnalyzer + offline MockAIAnalyzer
│   │   ├── scoring_engine.py        # Weighted scoring formula & explanations
│   │   ├── analysis_pipeline.py     # Shared Parse -> NLP -> AI -> Score orchestrator
│   │   └── history_service.py       # SQLAlchemy CRUD operations
│   ├── routes/
│   │   ├── health_routes.py         # GET /, GET /health
│   │   ├── resume_routes.py         # POST /api/resume/extract, POST /api/resume/upload
│   │   ├── analysis_routes.py       # POST /api/analyze, /api/analyze/text, /by-resume/{id}
│   │   └── history_routes.py        # GET /api/history, GET/DELETE /api/analysis/{id}
│   └── utils/
│       ├── file_validator.py        # Extension, size, and magic-byte validation
│       ├── skills_taxonomy.py       # Canonical skill & alias taxonomy
│       ├── prompt_templates.py      # Anti-hallucination system prompt & prompt builder
│       └── error_handlers.py        # Domain exception -> HTTP status mapping
├── scripts/
│   └── evaluate_pipeline.py         # Batch CLI evaluator for sample resumes
├── sample_resumes/                  # Sample PDF/DOCX resumes and sample JD
├── tests/                           # Automated pytest suite
├── .env.example
├── requirements.txt
└── README.md
```

---

## Setup & Installation

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   python -m pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Copy `.env.example` to `.env` and set your Google Gemini key (optional if testing with `use_mock_ai=true`):
   ```env
   GEMINI_API_KEY="your_gemini_api_key_here"
   GEMINI_MODEL="gemini-2.5-flash"
   DATABASE_URL="sqlite:///./resume_analyzer.db"
   STORE_EXTRACTED_TEXT=true
   ```

4. **Run the API server:**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
   ```
   Open interactive Swagger UI at `http://127.0.0.1:8000/docs`.

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Application metadata and status |
| `GET` | `/health` | Health check probe |
| `POST` | `/api/resume/extract` | Parse PDF/DOCX and return extracted text & sections (no DB write) |
| `POST` | `/api/resume/upload` | Parse PDF/DOCX and save `ResumeRecord` in SQLite |
| `POST` | `/api/analyze` | Upload PDF/DOCX + JD → full Parse, NLP, AI, Score, and optional save |
| `POST` | `/api/analyze/text` | Analyze raw resume text + JD via JSON payload |
| `POST` | `/api/analyze/by-resume/{resume_id}` | Analyze a previously uploaded resume by ID |
| `GET` | `/api/history` | Paginated analysis history (`limit`, `offset`) |
| `GET` | `/api/analysis/{analysis_id}` | Retrieve full stored analysis report |
| `DELETE` | `/api/analysis/{analysis_id}` | Delete a stored analysis record |

### Scoring Model

$$S = 0.40\,T + 0.25\,E + 0.15\,Q + 0.20\,P$$

- **$T$ (40%) — Technical Skills:** Blends deterministic taxonomy matches (`60%`, including `0.75` credit for equivalent technologies like `Flask` for `FastAPI`) with Gemini's technical rubric (`40%`).
- **$E$ (25%) — Relevant Experience:** Evidence-backed experience alignment.
- **$Q$ (15%) — Education Match:** Degree and academic relevance.
- **$P$ (20%) — Project Relevance:** Practical project alignment.

All weights are configurable per request (validated to sum to `1.0`).

### Error Handling

| Scenario | HTTP Status |
| --- | --- |
| Unsupported extension, spoofed signature, or corrupted PDF/DOCX | `400 Bad Request` |
| Resume or analysis ID not found | `404 Not Found` |
| Uploaded file exceeds 5 MB limit | `413 Content Too Large` |
| Empty file, scanned/blank PDF, empty JD, or invalid weights | `422 Unprocessable Content` |
| Unexpected database failure | `500 Internal Server Error` |
| Upstream Gemini API error or invalid structured JSON output | `502 Bad Gateway` |
| Missing `GEMINI_API_KEY` when `use_mock_ai=false` | `503 Service Unavailable` |

---

## Testing & Evaluation

Run the automated test suite (uses isolated temporary SQLite databases and mocked AI responses):
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Evaluate the pipeline on the included sample resumes:
```powershell
# Offline deterministic mode
.\.venv\Scripts\python.exe scripts/evaluate_pipeline.py

# Live Google Gemini mode (requires GEMINI_API_KEY in .env)
.\.venv\Scripts\python.exe scripts/evaluate_pipeline.py --live
```

---

## Privacy & Security Considerations

- **No raw binary storage:** Uploaded PDF/DOCX files are parsed in memory and never written to disk.
- **Configurable text storage:** Set `STORE_EXTRACTED_TEXT=false` in `.env` or pass `save_result=false` to skip storing extracted resume text or analysis records.
- **Prompt injection & bias guardrails:** Resume/JD blocks are delimited as untrusted data, `personal_details` are excluded from structured section blocks, and the system prompt prohibits scoring based on protected attributes.
- **Deletion support:** `DELETE /api/analysis/{analysis_id}` removes stored records on demand.

---

## Future Improvements

- Connect an **Angular** or **Streamlit** frontend using the already-configured `CORS_ORIGINS`.
- Add semantic skill embeddings for richer non-exact matching.
- Add OCR support (e.g., Tesseract) for scanned image-only PDFs.
- Migrate `DATABASE_URL` from SQLite to PostgreSQL for multi-worker deployments.
