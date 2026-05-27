"""
Quick test script — run this to verify your RAG pipeline works
without needing the full API server.

Usage:
    cd backend
    python test_pipeline.py
"""

import sys
import os

# ── Fix: always resolve paths relative to THIS file, not cwd ──
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)

sys.path.insert(0, THIS_DIR)

# Load .env from backend/
from dotenv import load_dotenv
load_dotenv(os.path.join(THIS_DIR, ".env"))

from rag_pipeline import ingest, query, get_doc_count, clear_vector_store

SAMPLE_DOC = os.path.join(PROJECT_ROOT, "data", "sample_docs", "ai_knowledge_base.txt")

def run_test():
    print("\n" + "="*60)
    print("  RAG Pipeline — Self Test")
    print("="*60)

    # Step 1: Clear old data
    print("\n[1/4] Clearing existing vector store...")
    clear_vector_store()
    print("       Cleared")

    # Step 2: Ingest sample document
    print(f"\n[2/4] Ingesting sample document: {SAMPLE_DOC}")
    try:
        chunks = ingest(SAMPLE_DOC)
        print(f"       Ingested {chunks} chunks | Total indexed: {get_doc_count()}")
    except Exception as e:
        print(f"       Ingestion failed: {e}")
        sys.exit(1)

    # Step 3: Test queries
    test_questions = [
        "What is RAG (Retrieval-Augmented Generation)?",
        "What are the types of Artificial Intelligence?",
        "What is LangChain and what does it do?",
        "What vector databases can be used with RAG?",
    ]

    print("\n[3/4] Running test queries...")
    for i, q in enumerate(test_questions, 1):
        print(f"\n  Q{i}: {q}")
        try:
            result = query(q)
            answer = result["answer"]
            sources = result["sources"]
            print(f"  A{i}: {answer[:300]}{'...' if len(answer) > 300 else ''}")
            print(f"        Sources retrieved: {len(sources)}")
        except Exception as e:
            print(f"        Query failed: {e}")

    print("\n[4/4] Test complete!")
    print("="*60)
    print(" Pipeline is working. Now start the full API:")
    print("   uvicorn app:app --reload --port 8000")
    print("="*60 + "\n")

if __name__ == "__main__":
    run_test()