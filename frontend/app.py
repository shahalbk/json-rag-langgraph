"""
Streamlit Frontend for RAG System
===================================
Communicates with FastAPI backend at http://localhost:8000
Run with: streamlit run frontend/app.py
"""

import json
import time
import requests
import streamlit as st

# ─── Config ───────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"

# ─── Page Setup ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; background-color: #0a0e1a; color: #e2e8f0; }
.stApp { background: #0a0e1a; }

[data-testid="stSidebar"] { background: #0f1629 !important; border-right: 1px solid #1e2d4a; }
[data-testid="stSidebar"] * { color: #94a3b8 !important; }

.rag-header { text-align: center; padding: 2.2rem 0 1.2rem; }
.rag-title  { font-family: 'Space Mono', monospace; font-size: 2.4rem; font-weight: 700; color: #f1f5f9; letter-spacing: -0.02em; margin-bottom: 0.3rem; }
.rag-sub    { font-size: 0.88rem; color: #64748b; font-weight: 300; letter-spacing: 0.08em; text-transform: uppercase; }
.accent     { color: #38bdf8; }

.badge { display: inline-block; padding: 2px 9px; border-radius: 20px; font-size: 0.7rem; font-family: 'Space Mono', monospace; font-weight: 700; letter-spacing: 0.04em; }
.badge-blue  { background: #0c2d48; color: #38bdf8; border: 1px solid #1a4a6e; }
.badge-green { background: #0a2a1a; color: #4ade80; border: 1px solid #166534; }
.badge-amber { background: #2a1a00; color: #fbbf24; border: 1px solid #92400e; }
.badge-red   { background: #2a0a0a; color: #f87171; border: 1px solid #7f1d1d; }
.badge-purple{ background: #1a0a2a; color: #c084fc; border: 1px solid #6b21a8; }

.card { background: #111827; border: 1px solid #1e2d4a; border-radius: 12px; padding: 1.3rem 1.5rem; margin-bottom: 0.9rem; }
.card-title { font-family: 'Space Mono', monospace; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.1em; color: #38bdf8; margin-bottom: 0.6rem; }

.answer-box { background: linear-gradient(135deg, #0f172a 0%, #111827 100%); border: 1px solid #1e3a5f; border-left: 4px solid #38bdf8; border-radius: 12px; padding: 1.5rem 1.8rem; margin-top: 0.8rem; font-size: 1.02rem; line-height: 1.8; color: #e2e8f0; }

.doc-card { background: #111827; border: 1px solid #1e2d4a; border-radius: 8px; padding: 1rem 1.2rem; margin-bottom: 0.65rem; }
.doc-card:hover { border-color: #38bdf8; }
.doc-meta { display: flex; gap: 0.5rem; margin-bottom: 0.4rem; flex-wrap: wrap; align-items: center; }
.doc-content { font-size: 0.88rem; color: #94a3b8; line-height: 1.6; }

.status-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 5px; }
.dot-green { background: #4ade80; box-shadow: 0 0 6px #4ade80; }
.dot-red   { background: #f87171; box-shadow: 0 0 6px #f87171; }
.dot-amber { background: #fbbf24; box-shadow: 0 0 6px #fbbf24; }

.endpoint-pill { background: #0f172a; border: 1px solid #1e2d4a; border-radius: 6px; padding: 0.3rem 0.7rem; font-family: 'Space Mono', monospace; font-size: 0.72rem; color: #38bdf8; display: inline-block; margin: 2px; }

.stButton > button { background: #0ea5e9 !important; color: #fff !important; border: none !important; border-radius: 8px !important; font-weight: 600 !important; font-family: 'DM Sans', sans-serif !important; transition: background 0.2s !important; }
.stButton > button:hover { background: #38bdf8 !important; }

.stTextArea textarea, .stTextInput input { background: #111827 !important; border: 1px solid #1e2d4a !important; border-radius: 8px !important; color: #e2e8f0 !important; }
.stTextArea textarea:focus, .stTextInput input:focus { border-color: #38bdf8 !important; box-shadow: 0 0 0 2px rgba(56,189,248,0.15) !important; }

[data-testid="stMetric"] { background: #111827; border: 1px solid #1e2d4a; border-radius: 10px; padding: 0.9rem; }
[data-testid="stMetricValue"] { font-family: 'Space Mono', monospace !important; color: #38bdf8 !important; }

#MainMenu, footer, header { visibility: hidden; }
hr { border-color: #1e2d4a !important; }
</style>
""", unsafe_allow_html=True)


# ─── Helper: call API ─────────────────────────────────────────────────────────

def api_get(path, params=None):
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=10)
        r.raise_for_status()
        return r.json(), None
    except requests.ConnectionError:
        return None, "❌ Cannot connect to FastAPI backend. Is it running on port 8000?"
    except Exception as e:
        return None, str(e)

def api_post(path, payload=None, files=None, timeout=120):
    try:
        if files:
            r = requests.post(f"{API_BASE}{path}", files=files, timeout=timeout)
        else:
            r = requests.post(f"{API_BASE}{path}", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json(), None
    except requests.ConnectionError:
        return None, "❌ Cannot connect to FastAPI backend. Is it running on port 8000?"
    except requests.HTTPError as e:
        try:
            detail = e.response.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        return None, detail
    except Exception as e:
        return None, str(e)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Backend Config")
    st.markdown("---")

    ollama_url   = st.text_input("Ollama URL", value="http://localhost:11434")
    ollama_model = st.text_input("Model", value="qwen3:8b")
    top_k        = st.slider("Top-K Retrieval", 1, 10, 3)
    st.markdown("---")

    # Health check
    st.markdown("### 🩺 System Health")
    if st.button("Check Status", use_container_width=True):
        health, err = api_get("/health")
        if err:
            st.error(err)
        else:
            faiss_icon  = "🟢" if health["faiss_loaded"]    else "🔴"
            ollama_icon = "🟢" if health["ollama_reachable"] else "🔴"
            st.markdown(f"""
{faiss_icon} **FAISS** — {"Loaded" if health["faiss_loaded"] else "Not loaded"}  
{ollama_icon} **Ollama** — {"Reachable" if health["ollama_reachable"] else "Not reachable"}  
📄 **Docs:** {health["doc_count"]} &nbsp; ✂️ **Chunks:** {health["chunk_count"]}
""")
    st.markdown("---")

    # API endpoints reference
    st.markdown("### 🔗 API Endpoints")
    for method, path in [
        ("POST", "/ingest"),
        ("POST", "/ingest/file"),
        ("POST", "/query"),
        ("GET",  "/documents"),
        ("GET",  "/health"),
        ("DEL",  "/reset"),
    ]:
        color = "#4ade80" if method=="GET" else "#38bdf8" if method=="POST" else "#f87171"
        st.markdown(
            f'<span style="color:{color};font-family:monospace;font-size:0.72rem;">{method}</span>'
            f' <span style="color:#94a3b8;font-size:0.72rem;">{path}</span>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown("### ⚠️ Danger Zone")
    if st.button("🗑️ Reset Vector Store", use_container_width=True):
        data, err = api_post("/reset" , {})
        if err:
            st.error(err)
        else:
            st.success(data.get("message","Reset done."))


# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="rag-header">
  <div class="rag-title">🔍 RAG <span class="accent">System</span></div>

</div>
""", unsafe_allow_html=True)

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab_query, tab_ingest, tab_docs, tab_api = st.tabs(["💬 Query", "📥 Ingest", "📄 Documents", "🔌 API Docs"])


# ══════════════════════════════════════════════════════════
# TAB 1 — QUERY
# ══════════════════════════════════════════════════════════
with tab_query:
    query_text = st.text_area(
        "Ask a question",
        placeholder="e.g. What is Deep Learning?",
        height=100,
        label_visibility="collapsed"
    )
    run_btn = st.button("🚀 Run Query", use_container_width=False)

    if run_btn:
        if not query_text.strip():
            st.warning("Please enter a query.")
        else:
            with st.spinner("Running RAG pipeline via FastAPI..."):
                payload = {
                    "query": query_text,
                    "ollama_url": ollama_url,
                    "model": ollama_model,
                    "top_k": top_k,
                }
                result, err = api_post("/query", payload, timeout=180)

            if err:
                st.error(err)
            else:
                # Check if answer is a fallback (not found in docs)
                FALLBACK_MSGS = [
                    "i cannot find this information in the provided documents",
                    "no relevant documents found"
                ]
                is_fallback = any(msg in result["answer"].lower() for msg in FALLBACK_MSGS)

                # Metrics — hide when fallback
                if not is_fallback:
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Docs Loaded",  result["doc_count"])
                    c2.metric("Chunks",       result["chunk_count"])
                    c3.metric("Retrieved",    len(result["retrieved_docs"]))
                    c4.metric("Time (ms)",    f"{result['elapsed_ms']:.0f}")
                    st.markdown("---")

                # Answer
                st.markdown("#### 💡 Answer")
                st.markdown(f'<div class="answer-box">{result["answer"]}</div>', unsafe_allow_html=True)

                # Only show retrieved context if answer was actually found
                if not is_fallback and result["retrieved_docs"]:
                    st.markdown("#### 📑 Retrieved Context")
                    for i, doc in enumerate(result["retrieved_docs"], 1):
                        cat = doc.get("category", "")
                        badge_cls = "badge-blue" if cat=="AI" else "badge-green" if cat=="ML" else "badge-amber"
                        st.markdown(f"""
<div class="doc-card">
  <div class="doc-meta">
    <strong style="color:#f1f5f9;">#{i} {doc.get('title','Untitled')}</strong>
    &nbsp;<span class="badge {badge_cls}">{cat}</span>
    &nbsp;<span class="badge badge-amber" style="color:#94a3b8;border-color:#334155;background:#0f172a;">ID {doc.get('id','')}</span>
  </div>
  <div class="doc-content">{doc.get('content','')}</div>
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div class="card" style="text-align:center;padding:3rem 1rem;border-style:dashed;">
  <div style="font-size:2.5rem;margin-bottom:0.7rem;">🔍</div>
  <div style="color:#475569;font-size:0.95rem;">Enter a question above and click <strong style="color:#38bdf8;">Run Query</strong>.<br>Make sure you've ingested documents first in the <strong>📥 Ingest</strong> tab.</div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# TAB 2 — INGEST
# ══════════════════════════════════════════════════════════
with tab_ingest:
    st.markdown("#### 📥 Load Documents into Vector Store")
    st.markdown("Choose how to ingest your JSON documents:")

    ingest_mode = st.radio("Source", ["Upload JSON file", "Paste JSON", "Use default documents.json"], horizontal=True)

    if ingest_mode == "Upload JSON file":
        uploaded = st.file_uploader("Upload .json file", type=["json"])
        if uploaded and st.button("⚡ Ingest File", use_container_width=False):
            with st.spinner("Ingesting file via FastAPI..."):
                files = {"file": (uploaded.name, uploaded.getvalue(), "application/json")}
                result, err = api_post("/ingest/file", files=files)
            if err:
                st.error(err)
            else:
                st.success(f"✅ {result['message']}")
                c1, c2 = st.columns(2)
                c1.metric("Documents", result["doc_count"])
                c2.metric("Chunks",    result["chunk_count"])

    elif ingest_mode == "Paste JSON":
        sample = json.dumps([
            {"id": "1", "title": "Artificial Intelligence", "content": "AI enables machines to mimic human intelligence.", "category": "AI"},
            {"id": "2", "title": "Deep Learning", "content": "Deep Learning uses neural networks with many layers.", "category": "ML"},
        ], indent=2)
        json_text = st.text_area("Paste JSON array of documents", value=sample, height=250)
        if st.button("⚡ Ingest JSON", use_container_width=False):
            try:
                records = json.loads(json_text)
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")
                records = None
            if records:
                with st.spinner("Ingesting..."):
                    result, err = api_post("/ingest", {"documents": records})
                if err:
                    st.error(err)
                else:
                    st.success(f"✅ {result['message']}")
                    c1, c2 = st.columns(2)
                    c1.metric("Documents", result["doc_count"])
                    c2.metric("Chunks",    result["chunk_count"])

    else:  # default documents.json
        st.info("The backend auto-loads `documents.json` from its working directory on startup. Click below to re-ingest it manually.")
        if st.button("⚡ Re-ingest documents.json", use_container_width=False):
            with st.spinner("Loading default documents..."):
                import pathlib
                # Search in multiple locations to handle different run directories
                possible_paths = [
                    pathlib.Path("documents.json"),                          # root
                    pathlib.Path(__file__).parent.parent / "documents.json", # ../documents.json
                    pathlib.Path(__file__).parent / "documents.json",        # frontend/documents.json
                ]
                json_path = next((p for p in possible_paths if p.exists()), None)
                if json_path:
                    records = json.loads(json_path.read_text())
                    result, err = api_post("/ingest", {"documents": records})
                    if err:
                        st.error(err)
                    else:
                        st.success(f"✅ {result['message']}")
                else:
                    st.error("documents.json not found. Please upload it manually using the 'Upload JSON file' option above.")

    st.markdown("---")
    st.markdown("""
<div class="card">
  <div class="card-title">Required JSON Format</div>
  <pre style="background:#0a0e1a;padding:1rem;border-radius:8px;font-size:0.82rem;color:#94a3b8;border:1px solid #1e2d4a;">[
  {
    "id": "1",
    "title": "Document Title",
    "content": "Document body text...",
    "category": "CategoryName"
  }
]</pre>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# TAB 3 — DOCUMENTS
# ══════════════════════════════════════════════════════════
with tab_docs:
    st.markdown("#### 📄 Document Browser")

    col_refresh, col_filter = st.columns([1, 3])
    with col_refresh:
        if st.button("🔄 Refresh", use_container_width=True):
            st.cache_data.clear()

    data, err = api_get("/documents")

    if err:
        st.error(err)
    elif data:
        cats = data.get("categories", [])
        with col_filter:
            filter_cat = st.multiselect("Filter by category", cats, default=cats)

        filtered_data, err2 = api_get("/documents", params={"category": filter_cat[0]} if len(filter_cat)==1 else None)
        docs_to_show = filtered_data["documents"] if filtered_data else []
        if len(filter_cat) > 1:
            docs_to_show = [d for d in data["documents"] if d.get("category","") in filter_cat]

        st.markdown(f"Showing **{len(docs_to_show)}** of **{data['total']}** documents")
        st.markdown("")

        for doc in docs_to_show:
            cat = doc.get("category","")
            badge_cls = "badge-blue" if cat=="AI" else "badge-green" if cat=="ML" else "badge-amber"
            st.markdown(f"""
<div class="doc-card">
  <div class="doc-meta">
    <strong style="color:#f1f5f9;">{doc.get('title','Untitled')}</strong>
    &nbsp;<span class="badge {badge_cls}">{cat}</span>
    &nbsp;<span class="badge badge-amber" style="color:#94a3b8;border-color:#334155;background:#0f172a;">ID {doc.get('id','')}</span>
  </div>
  <div class="doc-content">{doc.get('content','')}</div>
</div>
""", unsafe_allow_html=True)

        with st.expander("🔍 Raw JSON"):
            st.json(docs_to_show)
    else:
        st.info("No documents loaded. Go to the **📥 Ingest** tab to add documents.")


# ══════════════════════════════════════════════════════════
# TAB 4 — API DOCS
# ══════════════════════════════════════════════════════════
with tab_api:
    st.markdown("#### 🔌 FastAPI Endpoints")
    st.markdown("The FastAPI backend also exposes interactive docs at:")
    st.code("http://localhost:8000/docs     ← Swagger UI\nhttp://localhost:8000/redoc    ← ReDoc", language="bash")
    st.markdown("---")

    endpoints = [
        ("POST", "/ingest",       "Ingest a JSON array of documents",      '{"documents": [{...}]}'),
        ("POST", "/ingest/file",  "Upload a .json file directly",          "multipart/form-data"),
        ("POST", "/query",        "Run LangGraph RAG pipeline",            '{"query": "...", "model": "qwen3:8b", "top_k": 3}'),
        ("GET",  "/documents",    "List all documents (filter by category)", "?category=AI"),
        ("GET",  "/health",       "Check FAISS + Ollama status",           ""),
        ("DEL",  "/reset",        "Clear vector store and memory",         ""),
    ]

    for method, path, desc, payload in endpoints:
        color = "#4ade80" if method=="GET" else "#38bdf8" if method=="POST" else "#f87171"
        st.markdown(f"""
<div class="card" style="padding:1rem 1.2rem;margin-bottom:0.6rem;">
  <div style="display:flex;align-items:center;gap:0.8rem;margin-bottom:0.4rem;">
    <span style="color:{color};font-family:monospace;font-weight:700;font-size:0.78rem;">{method}</span>
    <span style="font-family:'Space Mono',monospace;color:#e2e8f0;font-size:0.88rem;">{path}</span>
  </div>
  <div style="color:#94a3b8;font-size:0.85rem;">{desc}</div>
  {"<div style='margin-top:0.4rem;font-family:monospace;font-size:0.75rem;color:#475569;'>" + payload + "</div>" if payload else ""}
</div>
""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
<div class="card">
  <div class="card-title">Quick cURL Test</div>
  <pre style="background:#0a0e1a;padding:1rem;border-radius:8px;font-size:0.78rem;color:#94a3b8;border:1px solid #1e2d4a;">
# Health check
curl http://localhost:8000/health

# Query
curl -X POST http://localhost:8000/query \\
  -H "Content-Type: application/json" \\
  -d '{"query": "What is Deep Learning?", "model": "qwen3:8b"}'

# Ingest file
curl -X POST http://localhost:8000/ingest/file \\
  -F "file=@documents.json"
  </pre>
</div>
""", unsafe_allow_html=True)
