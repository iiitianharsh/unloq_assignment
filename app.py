"""Streamlit chat interface for the Norvane Motors Automotive Support RAG Chatbot."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from rag import (
    answer_question,
    build_hybrid_retriever,
    find_pdfs,
    get_env_config,
    initialize_vectorstore_and_chunks,
)

st.set_page_config(page_title="Norvane Motors Customer Support", page_icon="🚗")


@st.cache_resource(show_spinner="Loading PDF knowledge base and building search index...")
def load_rag_components(pdf_path_str: str, api_key: str, embedding_model: str):
    """Initialize ChromaDB and the hybrid EnsembleRetriever once per PDF/config."""
    pdf_path = Path(pdf_path_str)
    vectorstore, chunks, rebuilt = initialize_vectorstore_and_chunks(
        pdf_path=pdf_path,
        api_key=api_key,
        embedding_model=embedding_model,
    )
    retriever = build_hybrid_retriever(vectorstore=vectorstore, chunks=chunks)
    return retriever, len(chunks), rebuilt


def main() -> None:
    """Render the Norvane Motors customer support chat application."""
    st.title("Norvane Motors Customer Support")
    st.caption(
        "Ask questions about Norvane vehicles, specifications, charging, warranty, and pricing."
    )

    # 1. Detect uploaded PDF(s) without hardcoding filenames.
    pdfs = find_pdfs()
    if not pdfs:
        st.error(
            "No PDF file was found in the project folder. Please add a knowledge base PDF and refresh."
        )
        st.stop()

    if len(pdfs) == 1:
        selected_pdf = pdfs[0]
    else:
        selected_name = st.sidebar.selectbox(
            "Multiple PDFs detected. Choose one to use:",
            [p.name for p in pdfs],
        )
        selected_pdf = next(p for p in pdfs if p.name == selected_name)

    # 2. Validate .env configuration.
    config, missing = get_env_config()
    if missing:
        st.error(
            "Missing required configuration in `.env`: "
            + ", ".join(f"`{var}`" for var in missing)
            + ". Please fill these values in `.env` and restart or refresh the app."
        )
        st.stop()

    # 3. Initialize ChromaDB + BM25 hybrid retriever (cached across reruns).
    try:
        retriever, chunk_count, rebuilt = load_rag_components(
            pdf_path_str=str(selected_pdf),
            api_key=config["GEMINI_API_KEY"],
            embedding_model=config["GEMINI_EMBEDDING_MODEL"],
        )
    except Exception as exc:
        st.error(
            f"Failed to initialize the knowledge base index for `{selected_pdf.name}`: {exc}"
        )
        st.stop()

    with st.sidebar:
        st.subheader("Knowledge Base")
        st.write(f"**Document:** `{selected_pdf.name}`")
        st.write(f"**Chunks indexed:** {chunk_count}")
        st.write(f"**Index status:** {'Rebuilt' if rebuilt else 'Loaded from ChromaDB'}")
        st.write(f"**LLM Model:** `{config['GEMINI_MODEL']}`")

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.support_requested = False
            st.rerun()

    # 4. Initialize conversation history in Streamlit session state.
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "support_requested" not in st.session_state:
        st.session_state.support_requested = False

    # 5. Render existing chat history.
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                for src in msg.get("sources", []):
                    st.caption(src)
                if msg.get("needs_human_support"):
                    if st.button("Talk to a person", key=f"support_btn_{idx}"):
                        st.session_state.support_requested = True

    if st.session_state.support_requested:
        st.success(
            "Your request has been forwarded to our customer support team. "
            "A representative will assist you."
        )

    # 6. Accept new customer question.
    user_question = st.chat_input("Ask a question about Norvane Motors vehicles...")
    if user_question:
        st.session_state.support_requested = False
        history_snapshot = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]

        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Searching product documentation..."):
                try:
                    result = answer_question(
                        question=user_question,
                        chat_history=history_snapshot,
                        retriever=retriever,
                        api_key=config["GEMINI_API_KEY"],
                        model_name=config["GEMINI_MODEL"],
                    )
                except Exception as exc:
                    st.error(f"Error generating response: {exc}")
                    return

            st.markdown(result["answer"])
            for src in result["sources"]:
                st.caption(src)

            msg_index = len(st.session_state.messages)
            if result["needs_human_support"]:
                if st.button("Talk to a person", key=f"support_btn_{msg_index}"):
                    st.session_state.support_requested = True
                    st.success(
                        "Your request has been forwarded to our customer support team. "
                        "A representative will assist you."
                    )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
                "needs_human_support": result["needs_human_support"],
            }
        )


if __name__ == "__main__":
    main()
