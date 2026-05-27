"""
RAG Pipeline - Core implementation
Handles: Document ingestion, embedding, vector store, retrieval, LLM response
"""

import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")
from typing import List, Optional

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
    WebBaseLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_core.documents import Document

import chromadb

# Configuration

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")   # groq | openai | ollama
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "openai")  # openai | ollama
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", os.path.join(_THIS_DIR, "chroma_db"))
COLLECTION_NAME = "rag_chatbot_docs"

# Prompt Template 

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an intelligent assistant. Use the following retrieved context to answer the user's question accurately and concisely.

If the answer is not found in the context, say "I don't have enough information to answer that based on the provided documents."

Context:
{context}

Question: {question}

Answer:"""
)


#  LLM Factory

def get_llm():
    """Return the configured LLM."""
    if LLM_PROVIDER == "groq":
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is not set in .env")
        return ChatGroq(
            api_key=GROQ_API_KEY,
            model_name="llama3-8b-8192",   # fast & free on Groq
            temperature=0.2,
        )
    elif LLM_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not set in .env")
        return ChatOpenAI(
            api_key=OPENAI_API_KEY,
            model_name="gpt-3.5-turbo",
            temperature=0.2,
        )
    elif LLM_PROVIDER == "ollama":
        return Ollama(base_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL)
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")


#  Embedding Factory 

def get_embeddings():
    """Return the configured embedding model."""
    if EMBED_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not set for embeddings")
        return OpenAIEmbeddings(api_key=OPENAI_API_KEY)
    elif EMBED_PROVIDER == "ollama":
        return OllamaEmbeddings(base_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL)
    else:
        raise ValueError(f"Unknown EMBED_PROVIDER: {EMBED_PROVIDER}")


#  Document Ingestion 

def load_documents(source_path: str, source_type: str = "auto") -> List[Document]:
    """
    Load documents from a file, directory, or URL.
    source_type: 'pdf' | 'txt' | 'dir' | 'url' | 'auto'
    """
    docs = []

    if source_type == "url" or (source_type == "auto" and source_path.startswith("http")):
        print(f"[Loader] Loading from URL: {source_path}")
        loader = WebBaseLoader(source_path)
        docs = loader.load()

    elif source_type == "pdf" or (source_type == "auto" and source_path.endswith(".pdf")):
        print(f"[Loader] Loading PDF: {source_path}")
        loader = PyPDFLoader(source_path)
        docs = loader.load()

    elif source_type == "txt" or (source_type == "auto" and source_path.endswith(".txt")):
        print(f"[Loader] Loading TXT: {source_path}")
        # Use plain Python to read — works on all OS/encodings
        with open(source_path, "rb") as f:
            raw_bytes = f.read()
        for encoding in ["utf-8", "utf-8-sig", "cp1252", "latin-1", "utf-16"]:
            try:
                text = raw_bytes.decode(encoding)
                docs = [Document(page_content=text, metadata={"source": source_path})]
                print(f"[Loader] Read with encoding: {encoding}")
                break
            except (UnicodeDecodeError, Exception):
                continue
        else:
            raise ValueError(f"Could not decode file: {source_path}")

    elif source_type == "dir" or (source_type == "auto" and Path(source_path).is_dir()):
        print(f"[Loader] Loading directory: {source_path}")
        loader = DirectoryLoader(source_path, glob="**/*.{pdf,txt}", show_progress=True)
        docs = loader.load()

    else:
        raise ValueError(f"Cannot auto-detect source type for: {source_path}")

    print(f"[Loader] Loaded {len(docs)} document(s)")
    return docs


def split_documents(docs: List[Document], chunk_size=800, chunk_overlap=100) -> List[Document]:
    """Split documents into chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(docs)
    print(f"[Splitter] Created {len(chunks)} chunks")
    return chunks


# Vector Store

def build_vector_store(chunks: List[Document]) -> Chroma:
    """Embed chunks and persist in ChromaDB."""
    embeddings = get_embeddings()
    print(f"[VectorStore] Building ChromaDB at '{CHROMA_PERSIST_DIR}'...")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
        collection_name=COLLECTION_NAME,
    )
    vectordb.persist()
    print(f"[VectorStore] Stored {vectordb._collection.count()} vectors")
    return vectordb


def load_vector_store() -> Optional[Chroma]:
    """Load existing ChromaDB if it exists."""
    if not Path(CHROMA_PERSIST_DIR).exists():
        return None
    embeddings = get_embeddings()
    print(f"[VectorStore] Loading existing ChromaDB from '{CHROMA_PERSIST_DIR}'")
    return Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )


def get_doc_count() -> int:
    """Return number of indexed document chunks."""
    if not Path(CHROMA_PERSIST_DIR).exists():
        return 0
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    try:
        col = client.get_collection(COLLECTION_NAME)
        return col.count()
    except Exception:
        return 0


def clear_vector_store():
    """Delete all indexed documents."""
    import shutil
    if Path(CHROMA_PERSIST_DIR).exists():
        shutil.rmtree(CHROMA_PERSIST_DIR)
        print("[VectorStore] Cleared all documents")


# RAG Chain 

def build_rag_chain(vectordb: Chroma) -> RetrievalQA:
    """Build the retrieval-augmented generation chain."""
    retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )
    llm = get_llm()
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )
    return chain


#  Ingest Helper 

def ingest(source_path: str, source_type: str = "auto") -> int:
    """Full ingestion pipeline: load → split → embed → store."""
    docs = load_documents(source_path, source_type)
    chunks = split_documents(docs)
    build_vector_store(chunks)
    return len(chunks)


# Query Helper 

def query(question: str) -> dict:
    """
    Run a RAG query.
    Returns: { answer, sources: [{page, source}] }
    """
    vectordb = load_vector_store()
    if vectordb is None or get_doc_count() == 0:
        return {
            "answer": "⚠️ No documents indexed yet. Please upload a document first.",
            "sources": [],
        }

    chain = build_rag_chain(vectordb)
    result = chain.invoke({"query": question})

    sources = []
    for doc in result.get("source_documents", []):
        sources.append({
            "page": doc.metadata.get("page", "N/A"),
            "source": doc.metadata.get("source", "Unknown"),
            "snippet": doc.page_content[:200],
        })

    return {
        "answer": result["result"],
        "sources": sources,
    }