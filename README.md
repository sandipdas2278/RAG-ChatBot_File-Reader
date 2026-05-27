# 🧠 RAG Chatbot — LangChain + LLMs

> **Retrieval-Augmented Generation** chatbot that answers questions from your own documents using LangChain, ChromaDB, and your choice of LLM (Groq / OpenAI / Ollama).

---

## 📁 Project Structure

```
rag-chatbot/
├── backend/
│   ├── app.py               ← FastAPI REST API server
│   ├── rag_pipeline.py      ← Core RAG logic (ingest, embed, query)
│   ├── test_pipeline.py     ← Quick standalone test script
│   ├── requirements.txt     ← Python dependencies
│   └── .env.example         ← Environment variables template
│
├── frontend/
│   ├── streamlit_app.py     ← Streamlit chat UI
│   └── requirements.txt     ← Frontend dependencies
│
├── data/
│   └── sample_docs/
│       └── ai_knowledge_base.txt  ← Sample document for testing
│
└── README.md
```

---

## 🏗️ Architecture

```
User Query
    │
    ▼
[Streamlit UI]  ──HTTP──►  [FastAPI Backend]
                                │
                    ┌───────────▼───────────┐
                    │     RAG Pipeline       │
                    │                       │
                    │  1. Query Embedding   │
                    │  2. Vector Retrieval  │──► [ChromaDB]
                    │  3. Context Assembly  │
                    │  4. Prompt Augment    │
                    │  5. LLM Generation    │──► [Groq/OpenAI/Ollama]
                    └───────────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │  Answer + Sources      │
                    └───────────────────────┘
```

---

## ⚙️ Prerequisites

Make sure you have:
- **Python 3.10+** installed (`python --version`)
- **pip** package manager
- An API key from **Groq** (free) OR **OpenAI**

---

## 🚀 Step-by-Step Setup & Run

### STEP 1 — Clone / Navigate to the project

```bash
cd rag-chatbot
```

---

### STEP 2 — Create a Python Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate

# On Mac/Linux:
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt.

---

### STEP 3 — Install Backend Dependencies

```bash
cd backend
pip install -r requirements.txt
```

> ⏳ This takes 2–5 minutes. You'll see packages installing.

---

### STEP 4 — Configure Environment Variables

```bash
# Copy the example file
cp .env.example .env

# Open .env and fill in your API keys
# On Windows: notepad .env
# On Mac/Linux: nano .env  OR  code .env
```

**Edit `.env`:**

```env
# Choose your LLM provider
LLM_PROVIDER=groq          # groq | openai | ollama

# Choose embedding provider
EMBED_PROVIDER=openai      # openai | ollama

# Groq API Key (Free at https://console.groq.com)
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxx

# OpenAI API Key (for embeddings — needed even with Groq LLM)
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
```

> 💡 **Tip:** Even if you use Groq as LLM, you still need OpenAI for embeddings (unless you set `EMBED_PROVIDER=ollama`).

---

### STEP 5 — Test the Pipeline (Optional but Recommended)

```bash
# Still inside the backend/ directory
python test_pipeline.py
```

**Expected output:**
```
============================================================
  RAG Pipeline — Self Test
============================================================
[1/4] Clearing existing vector store...  ✅
[2/4] Ingesting sample document...       ✅ Ingested 18 chunks
[3/4] Running test queries...
  Q1: What is RAG?
  A1: RAG is a technique that enhances LLM responses by...
      📚 Sources retrieved: 4
[4/4] Test complete!  ✅ Pipeline is working.
```

If you see answers with sources — **your setup is correct!**

---

### STEP 6 — Start the Backend API

```bash
# Inside the backend/ directory
uvicorn app:app --reload --port 8000
```

**Expected output:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete.
```

✅ API is live at: **http://localhost:8000**
✅ API docs at: **http://localhost:8000/docs**

---

### STEP 7 — Install & Start the Streamlit Frontend

Open a **new terminal window**, activate your venv:

```bash
# New terminal
cd rag-chatbot/frontend

# Activate venv again in this terminal
# Windows:
..\venv\Scripts\activate
# Mac/Linux:
source ../venv/bin/activate

# Install frontend dependencies
pip install -r requirements.txt

# Start Streamlit
streamlit run streamlit_app.py
```

**Expected output:**
```
  You can now view your Streamlit app in your browser.
  Local URL: http://localhost:8501
```

✅ Open **http://localhost:8501** in your browser!

---

### STEP 8 — Use the Chatbot

1. In the **sidebar**, click "Upload File" and upload a PDF or TXT
2. Click **"📥 Ingest File"** — wait for success message
3. Type your question in the chat box
4. Get answers with **source references**!

---

## 🧪 API Endpoints Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/status` | Indexed chunks, LLM info |
| POST | `/ingest/file` | Upload PDF/TXT to index |
| POST | `/ingest/url` | Index a web page |
| POST | `/query` | Ask a question |
| DELETE | `/clear` | Clear all documents |

**Test via curl:**
```bash
# Check status
curl http://localhost:8000/status

# Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?"}'

# Ingest a URL
curl -X POST http://localhost:8000/ingest/url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://en.wikipedia.org/wiki/LangChain"}'
```

---

## 🔧 Switching LLM Provider

### Option A: Groq (Recommended — Free & Fast)
```env
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...
```
Get free key: https://console.groq.com

### Option B: OpenAI GPT
```env
LLM_PROVIDER=openai
EMBED_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

### Option C: Ollama (100% Local, No API Key)
```bash
# First install Ollama: https://ollama.com
ollama pull mistral
```
```env
LLM_PROVIDER=ollama
EMBED_PROVIDER=ollama
OLLAMA_MODEL=mistral
OLLAMA_BASE_URL=http://localhost:11434
```

---

## ❌ Common Errors & Fixes

### Error: `GROQ_API_KEY is not set`
→ Make sure your `.env` file exists in the `backend/` folder and has the correct key.

### Error: `ModuleNotFoundError: No module named 'langchain'`
→ Run `pip install -r requirements.txt` inside the `backend/` folder with your venv activated.

### Error: `Connection refused` in frontend
→ Make sure the backend is running (`uvicorn app:app --reload --port 8000`) in a separate terminal.

### Error: `chromadb` version conflict
→ Run: `pip install chromadb==0.5.0 --force-reinstall`

### Error during PDF ingestion: `pypdf error`
→ Run: `pip install pypdf --upgrade`

---

## 📊 RAG Pipeline Flow (Detailed)

```
INGESTION (one-time):
Document → Load → Split into chunks → Generate embeddings → Store in ChromaDB

QUERY (each question):
Question → Embed question → Search ChromaDB for top-4 similar chunks
→ Build augmented prompt: [context chunks + question]
→ Send to LLM → Return answer + source documents
```

---

## 🎓 Project Deliverables Summary

| Deliverable | File |
|-------------|------|
| Problem Description | This README |
| RAG Pipeline | `backend/rag_pipeline.py` |
| REST API | `backend/app.py` |
| Chatbot UI | `frontend/streamlit_app.py` |
| Test Script | `backend/test_pipeline.py` |
| Sample Knowledge Base | `data/sample_docs/ai_knowledge_base.txt` |
| Configuration | `backend/.env.example` |

---

*Built with LangChain · ChromaDB · FastAPI · Streamlit*
