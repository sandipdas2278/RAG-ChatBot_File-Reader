"""
RAG Chatbot  —  Streamlit Frontend  (v2 — fixed)
=================================================
FIXES:
  1. Clear Docs button calls DELETE /documents/all — wipes ChromaDB + disk files
  2. Chunk count refreshes live from /chunks/count
  3. Backend status shown in sidebar
  4. Better error messages

Run:  streamlit run streamlit_app.py
"""

import requests
import streamlit as st

API_BASE = "http://localhost:8000"

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    [data-testid="stSidebar"] { min-width: 310px; }
    .source-chip {
        display: inline-block; padding: 2px 10px; margin: 2px 2px 0 0;
        border-radius: 999px; font-size: 12px;
        background: #e8f4fd; color: #1a6fa8; border: 1px solid #b8d9f0;
    }
    .metric-item {
        font-size: 11px; color: #888;
        background: #f5f5f5; padding: 2px 8px;
        border-radius: 4px; display: inline-block; margin: 2px 2px 0 0;
    }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────
def get_chunk_count() -> int:
    try:
        r = requests.get(f"{API_BASE}/chunks/count", timeout=3)
        return r.json().get("count", 0) if r.ok else 0
    except Exception:
        return 0

def get_documents() -> list:
    try:
        r = requests.get(f"{API_BASE}/documents", timeout=3)
        return r.json().get("documents", []) if r.ok else []
    except Exception:
        return []

def backend_ok() -> bool:
    try:
        return requests.get(f"{API_BASE}/health", timeout=3).ok
    except Exception:
        return False


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧠 RAG Chatbot")
    st.caption("Powered by LangChain + LLMs")
    st.divider()

    # Backend status + live chunk count
    if backend_ok():
        chunk_count = get_chunk_count()
        st.success(f"🟢  {chunk_count} chunks indexed", icon=None)
        health = requests.get(f"{API_BASE}/health", timeout=3).json()
        st.caption(f"LLM: `{health.get('llm_provider','?')}` · Embed: `{health.get('embedding_provider','?')}`")
    else:
        st.error("🔴 Backend offline")
        st.code("cd backend\nuvicorn app:app --port 8000 --reload")

    st.divider()

    # ── Add Knowledge ──────────────────────────────────────────────────────────
    st.subheader("📁 Add Knowledge")

    tab_file, tab_url = st.tabs(["Upload File", "From URL"])

    with tab_file:
        uploaded_file = st.file_uploader(
            "Choose file",
            type=["pdf", "txt", "md", "csv"],
            label_visibility="collapsed",
        )
        if uploaded_file:
            st.caption(f"📄 {uploaded_file.name}  ({round(uploaded_file.size/1024,1)} KB)")
            if st.button("🧠 Ingest File", use_container_width=True, type="primary"):
                with st.spinner(f"Ingesting {uploaded_file.name}…"):
                    try:
                        resp = requests.post(
                            f"{API_BASE}/upload",
                            files={"file": (uploaded_file.name, uploaded_file.getvalue())},
                            timeout=180,
                        )
                        if resp.ok:
                            d = resp.json()
                            st.success(f"✅ {d['chunks_created']} chunks indexed!")
                            st.rerun()
                        else:
                            detail = resp.json().get("detail", resp.text)
                            st.error(f"❌ {detail}")
                    except requests.ConnectionError:
                        st.error("Cannot reach backend.")

    with tab_url:
        st.info("URL ingestion coming soon. Use file upload for now.", icon="ℹ️")

    st.divider()

    # ── Indexed documents list ─────────────────────────────────────────────────
    documents = get_documents()
    if documents:
        st.subheader(f"📚 Documents ({len(documents)})")
        for doc in documents:
            col_name, col_del = st.columns([4, 1])
            col_name.markdown(
                f"📄 **{doc['filename']}**  \n"
                f"`{doc['chunks']} chunks` · `{doc['size_kb']} KB`"
            )
            if col_del.button("🗑", key=f"del_{doc['id']}", help="Delete this document"):
                with st.spinner("Deleting…"):
                    try:
                        r = requests.delete(f"{API_BASE}/documents/{doc['id']}", timeout=15)
                        if r.ok:
                            st.success("Deleted!")
                        else:
                            st.error(r.json().get("detail", "Delete failed"))
                    except Exception as e:
                        st.error(str(e))
                st.rerun()

        st.divider()

    # ── Clear all / Clear chat ─────────────────────────────────────────────────
    col_clr_docs, col_clr_chat = st.columns(2)

    # FIX: This now calls DELETE /documents/all which clears ChromaDB + disk
    if col_clr_docs.button("🗑 Clear\nDocs", use_container_width=True, help="Delete ALL documents from ChromaDB and disk"):
        with st.spinner("Wiping all documents…"):
            try:
                r = requests.delete(f"{API_BASE}/documents/all", timeout=30)
                if r.ok:
                    st.success("✅ All docs cleared!")
                else:
                    st.error(r.json().get("detail", "Clear failed"))
            except Exception as e:
                st.error(str(e))
        st.rerun()

    if col_clr_chat.button("💬 Clear\nChat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    # ── Settings ───────────────────────────────────────────────────────────────
    st.subheader("⚙️ Settings")
    top_k        = st.slider("Top-K chunks", 1, 10, 4)
    show_sources = st.toggle("Show source citations", value=True)
    show_metrics = st.toggle("Show latency & chunk info", value=False)


# ── Main chat ──────────────────────────────────────────────────────────────────
st.title("🧠 RAG Chatbot")
st.caption("Ask anything about your uploaded documents")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "👋 Hello! I'm your RAG-powered chatbot.\n\n"
                "**Steps to get started:**\n"
                "1. Upload a document in the sidebar (PDF, TXT, MD, CSV)\n"
                "2. Click **Ingest File**\n"
                "3. Ask me anything about it!\n\n"
                "I'll retrieve relevant passages and answer with source citations."
            ),
        }
    ]

# Render history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if show_sources and msg.get("sources"):
            chips = "".join(f'<span class="source-chip">📄 {s}</span>' for s in msg["sources"])
            st.markdown(chips, unsafe_allow_html=True)
        if show_metrics and msg.get("latency_ms"):
            st.markdown(
                f'<span class="metric-item">⏱ {msg["latency_ms"]} ms</span>'
                f'<span class="metric-item">🔍 {msg.get("chunks_retrieved", 0)} chunks</span>',
                unsafe_allow_html=True,
            )

# Input
if user_query := st.chat_input("Ask a question about your documents…"):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer…"):
            try:
                resp = requests.post(
                    f"{API_BASE}/chat",
                    json={"query": user_query, "top_k": top_k},
                    timeout=180,
                )
                if resp.ok:
                    data       = resp.json()
                    answer     = data["answer"]
                    sources    = data.get("sources", [])
                    latency_ms = data.get("latency_ms", 0)
                    n_chunks   = data.get("chunks_retrieved", 0)
                else:
                    detail  = resp.json().get("detail", resp.text)
                    answer  = f"⚠️ Backend error: {detail}"
                    sources, latency_ms, n_chunks = [], 0, 0

            except requests.ConnectionError:
                answer = (
                    "⚠️ Cannot reach the backend.\n\n"
                    "Make sure it is running:\n"
                    "```\ncd backend\nuvicorn app:app --port 8000 --reload\n```"
                )
                sources, latency_ms, n_chunks = [], 0, 0
            except Exception as exc:
                answer = f"⚠️ Error: {exc}"
                sources, latency_ms, n_chunks = [], 0, 0

        st.markdown(answer)
        if show_sources and sources:
            chips = "".join(f'<span class="source-chip">📄 {s}</span>' for s in sources)
            st.markdown(chips, unsafe_allow_html=True)
        if show_metrics and latency_ms:
            st.markdown(
                f'<span class="metric-item">⏱ {latency_ms} ms</span>'
                f'<span class="metric-item">🔍 {n_chunks} chunks</span>',
                unsafe_allow_html=True,
            )

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "latency_ms": latency_ms,
        "chunks_retrieved": n_chunks,
    })