# JSON-Based RAG System — FastAPI + Streamlit + LangGraph

A full-stack RAG system with FastAPI backend, Streamlit frontend, LangGraph workflow, and Ollama qwen3:8b running locally on RTX 4050.

## Project Structure
```
rag_system/
├── backend/
│   ├── __init__.py
│   └── main.py          # FastAPI — all RAG logic
├── frontend/
│   └── app.py           # Streamlit — HTTP client UI
├── documents.json
├── requirements.txt
└── README.md
```

## How to Run

```bash
# 1. Install
pip install -r requirements.txt

# 2. Start Ollama
ollama serve
ollama pull qwen3:8b

# 3. Terminal 1 — FastAPI backend
uvicorn backend.main:app --reload --port 8000

# 4. Terminal 2 — Streamlit frontend
streamlit run frontend/app.py
```

- Streamlit UI → http://localhost:8501
- Swagger docs → http://localhost:8000/docs

## API Endpoints
| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST | /ingest | JSON array of docs |
| POST | /ingest/file | Upload .json file |
| POST | /query | Run RAG, get answer |
| GET | /documents | List documents |
| GET | /health | FAISS + Ollama status |
| DELETE | /reset | Clear vector store |
