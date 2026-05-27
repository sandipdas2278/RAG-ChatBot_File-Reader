"""
RAG Chatbot Backend  —  FastAPI + LangChain + ChromaDB + Ollama
================================================================
FIXES in this version:
  1. TXT / MD files now load with encoding fallback (utf-8 → latin-1)
  2. doc_registry persisted to JSON file — survives server restarts
  3. DELETE /documents/{doc_id}  — deletes from ChromaDB + disk
  4. DELETE /documents/all       — nukes entire ChromaDB + all upload files
  5. Chunk count shown correctly from persisted registry
  6. Better RAG prompt — no longer refuses when context exists

Run:  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import uuid
import time
import json
import shutil
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_core.documents import Document

try:
    from langchain_openai import OpenAIEmbeddings, ChatOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from langchain_groq import ChatGroq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False


# ── Configuration ─────────────────────────────────────────────────────────────
UPLOAD_DIR         = Path(os.getenv("UPLOAD_DIR", "uploads"))
CHROMA_DIR         = Path(os.getenv("CHROMA_DIR", "chroma_db"))
REGISTRY_FILE      = Path(os.getenv("REGISTRY_FILE", "doc_registry.json"))
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", os.getenv("EMBED_PROVIDER", "openai"))
LLM_PROVIDER       = os.getenv("LLM_PROVIDER", "openai")
LLM_MODEL          = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
OPENAI_API_KEY     = os.getenv("OPENAI_API_KEY", "")
GROQ_API_KEY       = os.getenv("GROQ_API_KEY", "")
CHUNK_SIZE         = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP      = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K              = int(os.getenv("TOP_K", "4"))

UPLOAD_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)


# ── Persistent document registry ──────────────────────────────────────────────
# Saved to JSON so it survives server restarts

def load_registry() -> dict:
    if REGISTRY_FILE.exists():
        try:
            return json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}

def save_registry(registry: dict):
    REGISTRY_FILE.write_text(
        json.dumps(registry, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

doc_registry: dict[str, dict] = load_registry()


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG Chatbot API",
    description="RAG pipeline — LangChain + ChromaDB + Ollama/OpenAI/Groq",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Provider factories ────────────────────────────────────────────────────────
def get_embeddings():
    if EMBEDDING_PROVIDER == "openai" and OPENAI_AVAILABLE and OPENAI_API_KEY:
        return OpenAIEmbeddings(api_key=OPENAI_API_KEY)
    return OllamaEmbeddings(model="nomic-embed-text")

def get_llm():
    if LLM_PROVIDER == "openai" and OPENAI_AVAILABLE and OPENAI_API_KEY:
        return ChatOpenAI(model=LLM_MODEL or "gpt-3.5-turbo", api_key=OPENAI_API_KEY, temperature=0.2)
    if LLM_PROVIDER == "groq" and GROQ_AVAILABLE and GROQ_API_KEY:
        return ChatGroq(model=LLM_MODEL or "llama3-8b-8192", groq_api_key=GROQ_API_KEY)
    return ChatOllama(model=LLM_MODEL or "mistral")

def get_vectorstore() -> Chroma:
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=get_embeddings(),
        collection_name="rag_collection",
    )


# ── Document loader with encoding fallback ────────────────────────────────────
# FIX: TXT files sometimes fail with utf-8; fallback to latin-1
def load_document(file_path: Path) -> list[Document]:
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return PyPDFLoader(str(file_path)).load()

    if suffix in (".txt", ".md"):
        # Try utf-8 first, then latin-1 (covers most Windows-created files)
        for enc in ("utf-8", "latin-1", "cp1252"):
            try:
                docs = TextLoader(str(file_path), encoding=enc).load()
                if docs:
                    return docs
            except Exception:
                continue
        raise ValueError(f"Could not decode '{file_path.name}'. Try saving it as UTF-8.")

    if suffix == ".csv":
        return CSVLoader(str(file_path)).load()

    raise ValueError(f"Unsupported file type '{suffix}'. Use PDF, TXT, MD, or CSV.")


# ── Text splitter ─────────────────────────────────────────────────────────────
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)


# ── RAG prompt ────────────────────────────────────────────────────────────────
# FIX: Removed overly restrictive "ONLY" instruction that caused refusals
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a knowledgeable assistant. Use the context below to answer the question.
Be thorough and detailed in your response. If the context is relevant, summarize and explain it clearly.
Only say you don't know if the context truly has no relevant information at all.

Context:
{context}

Question: {question}

Answer:""",
)


# ── Request / Response models ─────────────────────────────────────────────────
class ChatRequest(BaseModel):
    query: str
    top_k: Optional[int] = TOP_K
    session_id: Optional[str] = "default"

class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    chunks_retrieved: int
    latency_ms: int


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    try:
        vs = get_vectorstore()
        total_chunks = vs._collection.count()
    except Exception:
        total_chunks = 0
    return {
        "status": "ok",
        "llm_provider": LLM_PROVIDER,
        "llm_model": LLM_MODEL,
        "embedding_provider": EMBEDDING_PROVIDER,
        "total_chunks_indexed": total_chunks,
        "documents_registered": len(doc_registry),
    }


# ── Upload & ingest ───────────────────────────────────────────────────────────
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    allowed = {".pdf", ".txt", ".md", ".csv"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, f"Unsupported type '{suffix}'. Allowed: {', '.join(allowed)}")

    doc_id = str(uuid.uuid4())[:8]
    save_path = UPLOAD_DIR / f"{doc_id}_{file.filename}"

    content = await file.read()
    save_path.write_bytes(content)

    try:
        raw_docs = load_document(save_path)

        if not raw_docs:
            save_path.unlink(missing_ok=True)
            raise HTTPException(400, "Document appears to be empty or unreadable.")

        chunks = text_splitter.split_documents(raw_docs)

        if not chunks:
            save_path.unlink(missing_ok=True)
            raise HTTPException(400, "Could not split document into chunks. File may be empty.")

        for chunk in chunks:
            chunk.metadata["doc_id"] = doc_id
            chunk.metadata["source_file"] = file.filename

        vectorstore = get_vectorstore()
        vectorstore.add_documents(chunks)
        vectorstore.persist()

        doc_registry[doc_id] = {
            "id": doc_id,
            "filename": file.filename,
            "file_path": str(save_path),
            "chunks": len(chunks),
            "size_kb": round(len(content) / 1024, 1),
        }
        save_registry(doc_registry)

        return {
            "doc_id": doc_id,
            "filename": file.filename,
            "chunks_created": len(chunks),
            "message": "Document successfully ingested and indexed.",
        }

    except HTTPException:
        raise
    except Exception as exc:
        save_path.unlink(missing_ok=True)
        raise HTTPException(500, f"Ingestion failed: {str(exc)}")


# ── Chat ──────────────────────────────────────────────────────────────────────
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(400, "Query cannot be empty.")

    t_start = time.time()

    try:
        vectorstore = get_vectorstore()

        # FIX: Check if vector store has any content before querying
        total = vectorstore._collection.count()
        if total == 0:
            return ChatResponse(
                answer="No documents have been indexed yet. Please upload and ingest a document first.",
                sources=[],
                chunks_retrieved=0,
                latency_ms=int((time.time() - t_start) * 1000),
            )

        k = min(req.top_k or TOP_K, total)  # Don't request more chunks than exist

        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )

        qa_chain = RetrievalQA.from_chain_type(
            llm=get_llm(),
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": RAG_PROMPT},
        )

        result = qa_chain.invoke({"query": req.query})

        sources = list({
            doc.metadata.get("source_file", doc.metadata.get("source", "unknown"))
            for doc in result.get("source_documents", [])
        })

        return ChatResponse(
            answer=result["result"],
            sources=sources,
            chunks_retrieved=len(result.get("source_documents", [])),
            latency_ms=int((time.time() - t_start) * 1000),
        )

    except Exception as exc:
        raise HTTPException(500, f"Chat error: {str(exc)}")


# ── List documents ────────────────────────────────────────────────────────────
@app.get("/documents")
def list_documents():
    return {"documents": list(doc_registry.values())}


# ── Delete one document ───────────────────────────────────────────────────────
# FIX: Also deletes the file from disk
@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    if doc_id not in doc_registry:
        raise HTTPException(404, f"Document '{doc_id}' not found.")

    doc = doc_registry[doc_id]

    # 1. Remove chunks from ChromaDB
    try:
        vectorstore = get_vectorstore()
        vectorstore._collection.delete(where={"doc_id": doc_id})
        vectorstore.persist()
    except Exception as e:
        raise HTTPException(500, f"ChromaDB delete failed: {e}")

    # 2. Delete file from disk
    file_path = Path(doc.get("file_path", ""))
    if file_path.exists():
        file_path.unlink()

    # 3. Remove from registry
    doc_registry.pop(doc_id)
    save_registry(doc_registry)

    return {"message": f"'{doc['filename']}' deleted from vector store and disk."}


# ── DELETE ALL documents ──────────────────────────────────────────────────────
# FIX: New endpoint — wipes ChromaDB collection + all uploaded files + registry
@app.delete("/documents/all")
def delete_all_documents():
    """Wipe everything: ChromaDB collection, all uploaded files, registry."""
    errors = []

    # 1. Delete entire ChromaDB collection and recreate empty
    try:
        if CHROMA_DIR.exists():
            shutil.rmtree(str(CHROMA_DIR))
        CHROMA_DIR.mkdir(exist_ok=True)
    except Exception as e:
        errors.append(f"ChromaDB wipe failed: {e}")

    # 2. Delete all uploaded files from disk
    deleted_files = []
    try:
        for f in UPLOAD_DIR.iterdir():
            if f.is_file():
                f.unlink()
                deleted_files.append(f.name)
    except Exception as e:
        errors.append(f"File deletion failed: {e}")

    # 3. Clear registry
    doc_registry.clear()
    save_registry(doc_registry)

    if errors:
        raise HTTPException(500, f"Partial failure: {'; '.join(errors)}")

    return {
        "message": "All documents cleared successfully.",
        "files_deleted": deleted_files,
        "chromadb": "wiped and reset",
    }


# ── Chunk count (for sidebar display) ────────────────────────────────────────
@app.get("/chunks/count")
def chunk_count():
    try:
        vs = get_vectorstore()
        return {"count": vs._collection.count()}
    except Exception:
        return {"count": 0}