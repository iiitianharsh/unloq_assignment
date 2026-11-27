"""Simple Hybrid RAG pipeline using LangChain, ChromaDB, BM25, and Gemini."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langchain.retrievers import EnsembleRetriever
except ImportError:
    from langchain_classic.retrievers import EnsembleRetriever

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
CHROMA_DIR = BASE_DIR / "chroma_db"
STATE_FILE = CHROMA_DIR / "index_state.json"
COLLECTION_NAME = "automotive_kb"

SYSTEM_PROMPT = """You are a helpful, accurate automotive customer support assistant.

Follow these strict rules for every response:
1. Answer ONLY using the provided PDF Context below. Never use outside knowledge, and never invent specifications, prices, features, or warranty details.
2. Answer EVERY part and sub-question of the customer's request using ALL relevant facts across the retrieved chunks. Do not skip details that appear in the context.
3. When comparing trims or variants, clearly distinguish standard features (shared across all trims/variants) from trim-specific or optional features, including all relevant safety, infotainment, drivetrain, and pricing details present in the context.
4. Distinguish clearly between three different cases:
   - Explicitly confirmed facts (including approximate/WLTP figures and their stated conditions): report the exact documented figures and conditions.
   - Explicitly documented exclusions or restrictions (e.g., "not approved", "not available", "optional extra"): state this clearly as a confirmed specification from the documentation. NEVER treat an explicitly documented "not approved" or "not available" status as missing/unknown documentation.
   - Information genuinely NOT mentioned in the retrieved context: state clearly that it is not specified or not mentioned in the product documentation, never treat an unmentioned feature as confirmed absent, share any closely related documented facts if helpful, and offer to connect the customer with customer support.
5. If a question is only partially answerable, answer every supported part completely and clearly identify which specific part cannot be confirmed from the documentation.
6. Do not guess even if the customer insists.
7. Keep the answer natural and well-structured. Do NOT write "Source:" or page numbers inside the answer text itself.
8. End your response with these two metadata lines on separate lines at the very end:
   PAGES_USED: <comma-separated page numbers actually used, e.g. 1, 2, or none>
   SUPPORT_NEEDED: <yes if any requested detail could not be confirmed from the documentation, otherwise no>

PDF Context:
{context}"""


def find_pdfs(directory: Path = BASE_DIR) -> list[Path]:
    """Return all PDF files found in the workspace root without hardcoding names."""
    return sorted(directory.glob("*.pdf"))


def get_env_config() -> tuple[dict[str, str], list[str]]:
    """Load Gemini configuration from .env and report any missing variables."""
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=True)

    config = {
        "GEMINI_API_KEY": os.getenv("GEMINI_API_KEY", "").strip(),
        "GEMINI_MODEL": os.getenv("GEMINI_MODEL", "").strip(),
        "GEMINI_EMBEDDING_MODEL": os.getenv("GEMINI_EMBEDDING_MODEL", "").strip(),
    }
    missing = [key for key, value in config.items() if not value]
    return config, missing


def compute_file_hash(file_path: Path) -> str:
    """Return SHA-256 hash of a file so unchanged PDFs are not re-embedded."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_and_split_pdf(
    pdf_path: Path, chunk_size: int = 1000, chunk_overlap: int = 250
) -> list[Document]:
    """Load a PDF with PyPDFLoader, preserve 1-based page numbers, and split into chunks."""
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()

    # PyPDFLoader stores 0-based page numbers; convert to 1-based for customer citations.
    for doc in pages:
        zero_based_page = int(doc.metadata.get("page", 0))
        doc.metadata["page"] = zero_based_page + 1
        doc.metadata["source"] = pdf_path.name

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(pages)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
    return chunks


def _read_index_state() -> dict[str, Any] | None:
    """Read saved ingestion metadata if it exists."""
    if not STATE_FILE.exists():
        return None
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_index_state(
    pdf_path: Path,
    file_hash: str,
    embedding_model: str,
    chunk_count: int,
    chunk_size: int = 1000,
) -> None:
    """Save ingestion metadata so repeated startups skip unchanged PDFs."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    state = {
        "filename": pdf_path.name,
        "file_hash": file_hash,
        "embedding_model": embedding_model,
        "chunk_count": chunk_count,
        "chunk_size": chunk_size,
    }
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def initialize_vectorstore_and_chunks(
    pdf_path: Path,
    api_key: str,
    embedding_model: str,
) -> tuple[Chroma, list[Document], bool]:
    """Build or load persistent ChromaDB and return (vectorstore, chunks, rebuilt).

    Rebuilds automatically only when ChromaDB is missing or the PDF content changed.
    """
    embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model, api_key=api_key)
    current_hash = compute_file_hash(pdf_path)
    saved_state = _read_index_state()

    needs_rebuild = (
        not CHROMA_DIR.exists()
        or saved_state is None
        or saved_state.get("filename") != pdf_path.name
        or saved_state.get("file_hash") != current_hash
        or saved_state.get("embedding_model") != embedding_model
        or saved_state.get("chunk_size") != 1000
    )

    if needs_rebuild:
        if CHROMA_DIR.exists():
            # Delete via Chroma client rather than rmtree to avoid Windows file-lock errors.
            client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            try:
                client.delete_collection(name=COLLECTION_NAME)
            except Exception:
                pass
        chunks = load_and_split_pdf(pdf_path)
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=COLLECTION_NAME,
            persist_directory=str(CHROMA_DIR),
        )
        _write_index_state(pdf_path, current_hash, embedding_model, len(chunks))
        return vectorstore, chunks, True

    # Reuse persisted ChromaDB and load the exact same chunks for BM25.
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    stored = vectorstore.get(include=["documents", "metadatas"])
    chunks = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(stored.get("documents", []), stored.get("metadatas", []))
    ]
    if not chunks:
        chunks = load_and_split_pdf(pdf_path)
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=COLLECTION_NAME,
            persist_directory=str(CHROMA_DIR),
        )
        _write_index_state(pdf_path, current_hash, embedding_model, len(chunks))
        return vectorstore, chunks, True

    return vectorstore, chunks, False


def build_hybrid_retriever(
    vectorstore: Chroma,
    chunks: list[Document],
    k: int = 10,
) -> EnsembleRetriever:
    """Combine ChromaDB semantic search and BM25 keyword search via EnsembleRetriever."""
    effective_k = min(k, max(1, len(chunks)))
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": effective_k})
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = effective_k

    return EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.5, 0.5],
    )


def _extract_text(content: Any) -> str:
    """Extract plain text whether LangChain returns a string or Gemini content blocks."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
            if not isinstance(item, dict) or item.get("type", "text") == "text"
        ]
        return "".join(parts).strip()
    return str(content or "").strip()


def rewrite_followup_question(
    question: str,
    chat_history: list[dict[str, str]],
    llm: ChatGoogleGenerativeAI,
) -> str:
    """Use recent conversation turns to turn a follow-up into a standalone question."""
    if not chat_history:
        return question

    recent_turns = "\n".join(
        f"{msg['role'].capitalize()}: {msg['content']}"
        for msg in chat_history[-6:]
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the customer's latest question into a clear standalone question "
                "using the conversation history so it includes any implied vehicle or trim. "
                "If it is already standalone, return it unchanged. Output ONLY the rewritten question.",
            ),
            (
                "human",
                "Conversation history:\n{history}\n\nLatest question: {question}",
            ),
        ]
    )
    chain = prompt | llm
    response = chain.invoke({"history": recent_turns, "question": question})
    rewritten = _extract_text(response.content)
    return rewritten or question


def format_sources(docs: list[Document]) -> list[str]:
    """Extract sorted unique 'Source: <file>, page <n>' citations from retrieved chunks."""
    seen: set[tuple[str, int]] = set()
    for doc in docs:
        source = str(doc.metadata.get("source", "Document"))
        page = int(doc.metadata.get("page", 1))
        seen.add((source, page))

    ordered = sorted(seen, key=lambda item: (item[0], item[1]))
    return [f"Source: {source}, page {page}" for source, page in ordered]


def _parse_answer_and_sources(
    raw_answer: str, retrieved_docs: list[Document]
) -> tuple[str, list[str], bool]:
    """Extract clean answer text, cited PDF page(s), and human-support flag."""
    valid_pages_by_source = {
        int(doc.metadata.get("page", 1)): str(doc.metadata.get("source", "Document"))
        for doc in retrieved_docs
    }

    cited_pages: list[int] = []
    pages_match = re.search(r"PAGES_USED\s*:\s*([^\n]+)", raw_answer, flags=re.IGNORECASE)
    if pages_match:
        for num_str in re.findall(r"\d+", pages_match.group(1)):
            page_num = int(num_str)
            if page_num in valid_pages_by_source and page_num not in cited_pages:
                cited_pages.append(page_num)

    support_match = re.search(
        r"SUPPORT_NEEDED\s*:\s*(yes|no)", raw_answer, flags=re.IGNORECASE
    )

    # Remove metadata tags and any stray inline/trailing "Source(s):" text.
    clean_answer = re.sub(
        r"\s*PAGES_USED\s*:[^\n]*", "", raw_answer, flags=re.IGNORECASE
    )
    clean_answer = re.sub(
        r"\s*SUPPORT_NEEDED\s*:[^\n]*", "", clean_answer, flags=re.IGNORECASE
    )
    clean_answer = re.sub(
        r"[ \t]*\(?Sources?\s*:[^)\n]*page\s+\d+[^)\n]*\)?\.?",
        "",
        clean_answer,
        flags=re.IGNORECASE,
    ).strip()

    if support_match:
        needs_support = support_match.group(1).lower() == "yes"
    else:
        needs_support = _needs_human_support(clean_answer)

    if needs_support and not cited_pages:
        return clean_answer, [], True

    if not cited_pages and not needs_support:
        return clean_answer, format_sources(retrieved_docs), False

    sources = [
        f"Source: {valid_pages_by_source[p]}, page {p}"
        for p in sorted(cited_pages)
    ]
    return clean_answer, sources, needs_support


def _needs_human_support(answer_text: str) -> bool:
    """Fallback detector when SUPPORT_NEEDED tag is absent."""
    lower = answer_text.lower()
    markers = (
        "not mentioned in",
        "not specified in",
        "cannot confirm",
        "can't confirm",
        "not covered in",
    )
    return any(marker in lower for marker in markers)


def answer_question(
    question: str,
    chat_history: list[dict[str, str]],
    retriever: EnsembleRetriever,
    api_key: str,
    model_name: str,
) -> dict[str, Any]:
    """Run conversational hybrid RAG: rewrite follow-up, retrieve context, and generate answer."""
    llm = ChatGoogleGenerativeAI(model=model_name, api_key=api_key)

    # 1. Contextualize follow-up questions using recent chat turns.
    standalone_question = rewrite_followup_question(question, chat_history, llm)

    # 2. Retrieve relevant PDF chunks using hybrid semantic + BM25 search.
    retrieved_docs = retriever.invoke(standalone_question)

    # Sort chunks into document reading order so split table headers stay aligned.
    retrieved_docs = sorted(
        retrieved_docs,
        key=lambda d: (int(d.metadata.get("page", 1)), int(d.metadata.get("chunk_index", 0))),
    )

    # 3. Format retrieved chunks with their source filename and 1-based page number.
    context_blocks = []
    for doc in retrieved_docs:
        source = doc.metadata.get("source", "Document")
        page = doc.metadata.get("page", 1)
        context_blocks.append(
            f"[Source: {source}, page {page}]\n{doc.page_content}"
        )
    context_text = "\n\n".join(context_blocks)

    # 4. Generate a strictly grounded answer using the retrieved context only.
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                "Recent conversation:\n{history}\n\nCustomer question: {question}",
            ),
        ]
    )
    history_text = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in chat_history[-6:]
    ) or "None"

    chain = prompt | llm
    response = chain.invoke(
        {
            "context": context_text,
            "history": history_text,
            "question": question,
        }
    )
    raw_answer = _extract_text(response.content)

    answer_text, sources, needs_support = _parse_answer_and_sources(
        raw_answer=raw_answer,
        retrieved_docs=retrieved_docs,
    )

    return {
        "answer": answer_text,
        "standalone_question": standalone_question,
        "sources": sources,
        "needs_human_support": needs_support,
    }
