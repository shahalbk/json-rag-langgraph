import json
import os
import time
from typing import List, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatOllama
from langchain.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from typing import TypedDict




app = FastAPI(
    title="RAG System API",
    description="JSON-based RAG with LangGraph + Ollama (qwen3:8b)",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


FAISS_PATH = "./faiss_index"
DOCS_STORE: List[dict] = []         
CHUNKS_COUNT: int = 0
retriever = None
embeddings = None




class QueryRequest(BaseModel):
    query: str
    ollama_url: str = "http://localhost:11434"
    model: str = "qwen3:8b"
    top_k: int = 3

class QueryResponse(BaseModel):
    query: str
    answer: str
    retrieved_docs: List[dict]
    doc_count: int
    chunk_count: int
    elapsed_ms: float

class IngestRequest(BaseModel):
    documents: List[dict]            

class IngestResponse(BaseModel):
    message: str
    doc_count: int
    chunk_count: int

class HealthResponse(BaseModel):
    status: str
    faiss_loaded: bool
    ollama_reachable: bool
    doc_count: int
    chunk_count: int



class RAGState(TypedDict):
    query: str
    retrieved_docs: List[Document]
    answer: str



def get_embeddings():
    global embeddings
    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    return embeddings


def records_to_documents(records: List[dict]) -> List[Document]:
    docs = []
    for r in records:
        doc = Document(
            page_content=f"{r['title']}: {r['content']}",
            metadata={
                "id": r["id"],
                "title": r["title"],
                "category": r["category"]
            }
        )
        docs.append(doc)
    return docs


def chunk_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(documents)


def build_vectorstore(chunks: List[Document]):
    global retriever
    emb = get_embeddings()
    vs = FAISS.from_documents(chunks, emb)
    vs.save_local(FAISS_PATH)
    retriever = vs.as_retriever(search_kwargs={"k": 3})
    return vs


def load_vectorstore_from_disk():
    global retriever
    emb = get_embeddings()
    vs = FAISS.load_local(FAISS_PATH, emb, allow_dangerous_deserialization=True)
    retriever = vs.as_retriever(search_kwargs={"k": 3})
    return vs


def build_rag_graph(ret, llm):
    def query_node(state: RAGState):
        return state

    def retriever_node(state: RAGState):
        docs = ret.invoke(state["query"])
        return {**state, "retrieved_docs": docs}

    def llm_node(state: RAGState):
        context = "\n\n".join([d.page_content for d in state["retrieved_docs"]])
        prompt = ChatPromptTemplate.from_template(
            """Answer the question ONLY using the provided context.
If the answer is not in the context, say:
'I cannot find this information in the provided documents.'

Context:
{context}

Question: {question}

Answer:"""
        )
        chain = prompt | llm
        response = chain.invoke({"context": context, "question": state["query"]})
        answer = response.content if hasattr(response, "content") else str(response)
        return {**state, "answer": answer}

    def no_docs_node(state: RAGState):
        return {**state, "answer": "No relevant documents found."}

    def route(state: RAGState):
        return "llm" if state.get("retrieved_docs") else "no_docs"

    g = StateGraph(RAGState)
    g.add_node("input_node", query_node)
    g.add_node("retrieve_node", retriever_node)
    g.add_node("generate_node", llm_node)
    g.add_node("fallback_node", no_docs_node)
    g.set_entry_point("input_node")
    g.add_edge("input_node", "retrieve_node")
    g.add_conditional_edges("retrieve_node", route, {"llm": "generate_node", "no_docs": "fallback_node"})
    g.add_edge("generate_node", END)
    g.add_edge("fallback_node", END)
    return g.compile()



@app.on_event("startup")
async def startup_event():
    global retriever
    if os.path.exists(FAISS_PATH):
        try:
            load_vectorstore_from_disk()
            print("[Startup] FAISS index loaded from disk.")
        except Exception as e:
            print(f"[Startup] Could not load FAISS: {e}")

    
    default_json = "documents.json"
    if os.path.exists(default_json) and not DOCS_STORE:
        with open(default_json) as f:
            records = json.load(f)
        DOCS_STORE.extend(records)
        print(f"[Startup] Loaded {len(DOCS_STORE)} docs from documents.json")



@app.get("/health", response_model=HealthResponse)
def health():
    """Check system health — FAISS status and Ollama reachability."""
    faiss_loaded = retriever is not None
    ollama_ok = False
    try:
        import httpx
        r = httpx.get("http://localhost:11434/api/tags", timeout=2)
        ollama_ok = r.status_code == 200
    except Exception:
        pass

    return HealthResponse(
        status="ok" if faiss_loaded else "no_index",
        faiss_loaded=faiss_loaded,
        ollama_reachable=ollama_ok,
        doc_count=len(DOCS_STORE),
        chunk_count=CHUNKS_COUNT,
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest):
    """Ingest JSON documents, chunk, embed, and store in FAISS."""
    global DOCS_STORE, CHUNKS_COUNT, retriever

    if not request.documents:
        raise HTTPException(status_code=400, detail="No documents provided.")

    required = {"id", "title", "content", "category"}
    for i, doc in enumerate(request.documents):
        missing = required - set(doc.keys())
        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"Document at index {i} missing fields: {missing}"
            )

    DOCS_STORE.clear()
    DOCS_STORE.extend(request.documents)

    documents = records_to_documents(request.documents)
    chunks = chunk_documents(documents)
    CHUNKS_COUNT = len(chunks)

    build_vectorstore(chunks)

    return IngestResponse(
        message=f"Successfully ingested {len(documents)} documents into FAISS.",
        doc_count=len(documents),
        chunk_count=CHUNKS_COUNT,
    )


@app.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)):
    """Upload a JSON file directly and ingest it."""
    global DOCS_STORE, CHUNKS_COUNT, retriever

    if not file.filename.endswith(".json"):
        raise HTTPException(status_code=400, detail="Only .json files are supported.")

    content = await file.read()
    try:
        records = json.loads(content)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}")

    DOCS_STORE.clear()
    DOCS_STORE.extend(records)

    documents = records_to_documents(records)
    chunks = chunk_documents(documents)
    CHUNKS_COUNT = len(chunks)
    build_vectorstore(chunks)

    return IngestResponse(
        message=f"Successfully ingested {len(documents)} documents from file.",
        doc_count=len(documents),
        chunk_count=CHUNKS_COUNT,
    )


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Run the LangGraph RAG pipeline and return a grounded answer."""
    global retriever

    if retriever is None:
        raise HTTPException(
            status_code=400,
            detail="No documents ingested yet. Call POST /ingest first."
        )

    retriever.search_kwargs["k"] = request.top_k

    llm = ChatOllama(
        model=request.model,
        temperature=0,
        base_url=request.ollama_url,
    )

    rag_app = build_rag_graph(retriever, llm)

    start = time.time()
    result = rag_app.invoke({
        "query": request.query,
        "retrieved_docs": [],
        "answer": ""
    })
    elapsed_ms = (time.time() - start) * 1000

    retrieved = result.get("retrieved_docs", [])
    serialized_docs = [
        {
            "content": doc.page_content,
            "title": doc.metadata.get("title", ""),
            "category": doc.metadata.get("category", ""),
            "id": doc.metadata.get("id", ""),
        }
        for doc in retrieved
    ]

    return QueryResponse(
        query=request.query,
        answer=result.get("answer", ""),
        retrieved_docs=serialized_docs,
        doc_count=len(DOCS_STORE),
        chunk_count=CHUNKS_COUNT,
        elapsed_ms=round(elapsed_ms, 2),
    )


@app.get("/documents")
def get_documents(category: Optional[str] = None):
    """Return all loaded documents, optionally filtered by category."""
    docs = DOCS_STORE
    if category:
        docs = [d for d in docs if d.get("category", "").lower() == category.lower()]
    categories = list(set(d.get("category", "") for d in DOCS_STORE))
    return {
        "total": len(docs),
        "categories": categories,
        "documents": docs
    }


@app.delete("/reset")
def reset():
    """Clear the vector store and document memory."""
    global DOCS_STORE, CHUNKS_COUNT, retriever
    DOCS_STORE.clear()
    CHUNKS_COUNT = 0
    retriever = None
    if os.path.exists(FAISS_PATH):
        import shutil
        shutil.rmtree(FAISS_PATH)
    return {"message": "Vector store and documents cleared."}
