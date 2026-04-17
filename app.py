"""
Visual RAG demo app for the workshop.

Run:
    streamlit run app.py
"""
import os
import time
from pathlib import Path

import sys
import streamlit as st
from dotenv import load_dotenv

_IMPORT_ERROR: str | None = None
try:
    from langchain_chroma import Chroma
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
except ModuleNotFoundError as exc:
    _IMPORT_ERROR = (
        f"Missing dependency: {exc.name or 'required package'}\n\n"
        f"You launched Streamlit with `{sys.executable}`, which doesn't have "
        "the workshop dependencies installed.\n\n"
        "Fix: run Streamlit from the workshop venv instead.\n\n"
        "    source .venv/bin/activate\n"
        "    python -m pip install -r requirements.txt\n"
        "    python -m streamlit run app.py\n"
    )

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

INDEX_DIR = str(BASE_DIR / "chroma_index")
PROMPT_PATH = BASE_DIR / "prompts" / "system_prompt.md"
EMBED_MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2:free"
LLM_MODEL = "openai/gpt-oss-20b:free"

LANG_BY_EXT = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".md": "markdown",
    ".rst": "markdown",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
}


def get_api_key() -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY not set. Copy .env.example to .env and add your key."
        )
    return api_key


@st.cache_resource(show_spinner=False)
def get_store_and_llm():
    api_key = get_api_key()
    embeddings = OpenAIEmbeddings(
        model=EMBED_MODEL,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        default_headers={"HTTP-Referer": "http://localhost", "X-Title": "AI Jam RAG"},
        tiktoken_enabled=False,
        check_embedding_ctx_length=False,
        model_kwargs={"encoding_format": "float"},
    )
    store = Chroma(persist_directory=INDEX_DIR, embedding_function=embeddings)
    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        default_headers={"HTTP-Referer": "http://localhost", "X-Title": "AI Jam RAG"},
    )
    return store, llm


@st.cache_resource(show_spinner=False)
def get_answer_chain():
    if not PROMPT_PATH.exists():
        raise RuntimeError(
            f"Prompt file not found: {PROMPT_PATH}. "
            "Create it or restore workshop/prompts/system_prompt.md."
        )
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
    prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", "{input}")]
    )
    _, llm = get_store_and_llm()
    return prompt | llm


def lang_for(source: str) -> str | None:
    return LANG_BY_EXT.get(Path(source).suffix.lower())


def retrieve(store, query: str, mode: str, k: int, fetch_k: int, lambda_mult: float):
    """Return (docs, scores, score_label). scores may contain None for MMR."""
    if mode == "MMR":
        docs = store.max_marginal_relevance_search(
            query, k=k, fetch_k=fetch_k, lambda_mult=lambda_mult
        )
        return docs, [None] * len(docs), "rank"
    try:
        results = store.similarity_search_with_relevance_scores(query, k=k)
        return [d for d, _ in results], [s for _, s in results], "relevance"
    except Exception:
        results = store.similarity_search_with_score(query, k=k)
        return [d for d, _ in results], [s for _, s in results], "distance"


def build_context(docs) -> str:
    return "\n\n".join(
        f"[rank={i} source={d.metadata.get('source', '?')}]\n{d.page_content}"
        for i, d in enumerate(docs, start=1)
    )


def render_retrieval(turn: dict, show_chunks: bool) -> None:
    docs = turn["docs"]
    scores = turn["scores"]
    score_label = turn["score_label"]
    header = (
        f"Retrieval — {len(docs)} chunks · "
        f"{turn['retrieve_ms']:.0f} ms retrieve · {turn['llm_ms']:.0f} ms LLM"
    )
    with st.expander(header):
        rows = []
        for i, (doc, score) in enumerate(zip(docs, scores), start=1):
            rows.append(
                {
                    "rank": i,
                    score_label: "—" if score is None else round(float(score), 4),
                    "source": doc.metadata.get("source", "?"),
                    "chars": len(doc.page_content),
                }
            )
        st.dataframe(rows, use_container_width=True, hide_index=True)

        if show_chunks:
            for i, doc in enumerate(docs, start=1):
                src = doc.metadata.get("source", "?")
                with st.container(border=True):
                    st.caption(f"#{i} · {src}")
                    st.code(doc.page_content[:1500], language=lang_for(src))

        sources = sorted({d.metadata.get("source", "?") for d in docs})
        st.caption("Sources")
        st.code("\n".join(sources), language=None)


def render_sidebar() -> dict:
    st.sidebar.header("Retrieval")
    mode = st.sidebar.radio("Mode", ["Similarity", "MMR"], index=1, horizontal=True)
    k = st.sidebar.slider("Top-K", min_value=1, max_value=30, value=8)
    if mode == "MMR":
        fetch_k = st.sidebar.slider(
            "fetch_k (candidate pool)", min_value=5, max_value=100, value=30
        )
        lambda_mult = st.sidebar.slider(
            "λ (1.0 = relevance, 0.0 = diversity)",
            min_value=0.0, max_value=1.0, value=0.5, step=0.05,
        )
    else:
        fetch_k = 30
        lambda_mult = 0.5
    show_chunks = st.sidebar.checkbox("Show chunk text", value=True)

    st.sidebar.divider()
    if st.sidebar.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.sidebar.divider()
    st.sidebar.caption("About")
    st.sidebar.caption(f"Embed · `{EMBED_MODEL}`")
    st.sidebar.caption(f"LLM · `{LLM_MODEL}`")

    return {
        "mode": mode,
        "k": k,
        "fetch_k": fetch_k,
        "lambda_mult": lambda_mult,
        "show_chunks": show_chunks,
    }


def render():
    st.set_page_config(page_title="AI Jam RAG Visual Demo", layout="wide")
    st.title("AI Jam RAG Visual Demo")
    st.caption("Ask questions about your indexed codebase and inspect retrieval live.")

    if _IMPORT_ERROR:
        st.error(_IMPORT_ERROR)
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []

    cfg = render_sidebar()

    for turn in st.session_state.messages:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn["role"] == "assistant" and turn.get("docs"):
                render_retrieval(turn, cfg["show_chunks"])

    q = st.chat_input("Ask about the codebase...")
    if not q:
        if not st.session_state.messages:
            st.info("Enter a question to start.")
        return

    try:
        store, _ = get_store_and_llm()
        answer_chain = get_answer_chain()
    except Exception as exc:
        st.error(str(exc))
        return

    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving..."):
            t0 = time.time()
            docs, scores, score_label = retrieve(
                store, q, cfg["mode"], cfg["k"], cfg["fetch_k"], cfg["lambda_mult"]
            )
            retrieve_ms = (time.time() - t0) * 1000.0

        if not docs:
            msg = (
                "No documents were retrieved from the index. Run "
                "`python vectorize.py ../repo` from the workshop folder to "
                "build/update `workshop/chroma_index`."
            )
            st.error(msg)
            st.session_state.messages.append({"role": "assistant", "content": msg})
            return

        context = build_context(docs)
        with st.spinner("Generating answer..."):
            t1 = time.time()
            response = answer_chain.invoke({"context": context, "input": q})
            llm_ms = (time.time() - t1) * 1000.0

        answer = response.content
        st.markdown(answer)
        turn = {
            "role": "assistant",
            "content": answer,
            "docs": docs,
            "scores": scores,
            "score_label": score_label,
            "retrieve_ms": retrieve_ms,
            "llm_ms": llm_ms,
        }
        render_retrieval(turn, cfg["show_chunks"])
        st.session_state.messages.append(turn)


if __name__ == "__main__":
    render()
