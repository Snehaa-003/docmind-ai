# DocMind AI

Production-oriented multi-document AI assistant built with **Python**, **FastAPI**, **LangChain**, **Google Gemini**, **FAISS (`IndexIDMap2`)**, **BM25**, **FlashRank**, **PostgreSQL**, **RAGAS**, and **React**.

## Architecture Highlights
- **Provider-Independent LLM & Embedding Interfaces (`backend/app/providers/`):** `BaseLLMProvider` and `BaseEmbeddingProvider` with Google Gemini (`gemini-3.5-flash-lite` + `models/gemini-embedding-001`) as the initial provider.
- **Zero-Pickle Vector Storage:** FAISS `IndexIDMap2(IndexFlatIP)` stores only L2-normalized vectors keyed by PostgreSQL `chunks.id` (`BIGSERIAL`); PostgreSQL is the single source of truth for chunk text and metadata.
- **Hybrid Retrieval + Local Reranking:** Workspace-scoped FAISS + BM25 fused via Reciprocal Rank Fusion (RRF, `k0=60`), reranked locally with FlashRank (`ms-marco-MiniLM-L-12-v2`) behind `BaseReranker`.
- **Workspace Isolation & Auth Readiness:** Strict `workspace_id` scoping across PostgreSQL, FAISS index files, BM25 caches, and API routes, with `users` and `workspace_members` tables ready for JWT auth (`AUTH_ENABLED=true`).
- **Observability:** `structlog` JSON logging with `request_id` correlation and per-stage latency + token telemetry.

## Local Development

### 1. Environment Configuration
```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY
```

### 2. Start PostgreSQL
```bash
docker compose up -d postgres
```

### 3. Run Backend (FastAPI)
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-eval.txt
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

### 4. Run Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

## Full-Stack Docker Compose
```bash
cp .env.example .env
# Set GOOGLE_API_KEY in .env
docker compose up --build
```
- Frontend: `http://localhost:3000`
- Backend API & OpenAPI docs: `http://localhost:8000/docs`

## Testing & RAGAS Evaluation
```bash
cd backend
.venv\Scripts\pytest.exe -v
.venv\Scripts\ruff.exe check app tests alembic
```

Dry-run or execute live RAGAS evaluation (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`):
```bash
python evals/run_ragas.py --dry-run
python evals/run_ragas.py
```
