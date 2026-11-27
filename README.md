# unloq_assignment — Norvane Motors Customer Support RAG Chatbot

A simple, interview-ready Retrieval-Augmented Generation (RAG) customer support chatbot built with **Python**, **LangChain**, **ChromaDB**, **BM25**, **Google Gemini**, and **Streamlit**.

## Project Structure

```text
unloq-assignment/
├── Automotive Knowledge Base.pdf   # Customer-facing product knowledge base
├── app.py                          # Streamlit chat UI & conversation history
├── rag.py                          # PDF loading, chunking, ChromaDB, BM25 + EnsembleRetriever, Gemini QA
├── requirements.txt                # Project dependencies
├── .env                            # Local environment variables (gitignored)
├── .env.example                    # Example environment template
├── .gitignore
├── README.md
├── chroma_db/                      # Persistent ChromaDB vector store (auto-created)
└── .venv/                          # Python virtual environment (gitignored)
```

## Architecture & Request Flow

1. **PDF Auto-Detection & Ingestion (`rag.py`)**
   - Automatically detects the uploaded PDF in the root folder without hardcoding its filename.
   - Loads pages via `PyPDFLoader`, converts page numbers to 1-based (`page 1`, `page 2`), and splits them using `RecursiveCharacterTextSplitter`.
   - Computes a SHA-256 hash (`chroma_db/index_state.json`) so unchanged PDFs are loaded directly from persistent `chroma_db/` without re-embedding, and changed PDFs automatically trigger a clean rebuild.
2. **Hybrid Retrieval (`rag.py`)**
   - **Semantic search:** ChromaDB vector similarity search (`GoogleGenerativeAIEmbeddings`).
   - **Keyword search:** LangChain `BM25Retriever` over the exact same PDF chunks.
   - **Fusion:** LangChain `EnsembleRetriever` (`weights=[0.5, 0.5]`) combines both ranked lists using Reciprocal Rank Fusion.
3. **Conversational Q&A & Grounding (`rag.py`)**
   - Rewrites follow-up questions (e.g., *"What is its battery capacity?"*) into standalone queries using recent chat history.
   - Answers strictly from retrieved PDF chunks via `ChatGoogleGenerativeAI` with inline and footer citations (`Source: <filename>, page <number>`).
   - If documentation does not confirm an answer, refuses to guess and enables a **"Talk to a person"** mock support handoff button in `app.py`.

## Setup Instructions

### 1. Activate the virtual environment

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If dependencies are not installed yet:

```powershell
pip install -r requirements.txt
```

### 2. Configure `.env`

Fill in your Gemini credentials in `.env` (copied from `.env.example`):

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
```

### 3. Run the Streamlit application

```powershell
streamlit run app.py
```
