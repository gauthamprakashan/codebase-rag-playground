"""
Chat with the vectorized codebase. Loads the Chroma index from ./chroma_index.

Usage:
    python chat.py
"""
import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

INDEX_DIR = str(BASE_DIR / "chroma_index")
PROMPT_PATH = BASE_DIR / "prompts" / "system_prompt.md"
EMBED_MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2:free"
LLM_MODEL = "openai/gpt-oss-20b:free"

api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise SystemExit("Set OPENROUTER_API_KEY in .env (copy .env.example to .env first)")

print("Loading index...")
embeddings = OpenAIEmbeddings(
    model=EMBED_MODEL,
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "http://localhost",
        "X-Title": "AI Jam RAG",
    },
    tiktoken_enabled=False,
    check_embedding_ctx_length=False,
    model_kwargs={"encoding_format": "float"},
)
store = Chroma(persist_directory=INDEX_DIR, embedding_function=embeddings)
retriever = store.as_retriever(search_kwargs={"k": 5})

llm = ChatOpenAI(
    model=LLM_MODEL,
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "http://localhost",
        "X-Title": "AI Jam RAG",
    },
)

if not PROMPT_PATH.exists():
    raise SystemExit(f"Prompt file not found: {PROMPT_PATH}")

system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

answer_chain = prompt | llm

print('Ready. Ask questions about the codebase. Type "exit" to quit.\n')
while True:
    try:
        q = input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        break
    if not q or q.lower() == "exit":
        break

    docs = retriever.invoke(q)
    context = "\n\n".join(
        f"[{d.metadata.get('source', '?')}]\n{d.page_content}" for d in docs
    )
    response = answer_chain.invoke({"context": context, "input": q})

    print(f"\nAssistant: {response.content}\n")
    sources = sorted({d.metadata.get("source", "?") for d in docs})
    print(f"Sources: {', '.join(sources)}\n")
