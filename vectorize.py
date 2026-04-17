"""
Vectorize a codebase into a local Chroma index for RAG.

Usage:
    python vectorize.py <path-to-codebase>     # defaults to ../repo
"""
import os
import shutil
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

EXTENSIONS = [
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".go",
    ".rs",
    ".md",
    ".rst",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
]
INDEX_DIR = str(BASE_DIR / "chroma_index")
EMBED_MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2:free"

MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "1500"))
EMBED_BATCH_SIZE = 32


def load_codebase(path: str):
    documents = []
    for ext in EXTENSIONS:
        loader = DirectoryLoader(
            path,
            glob=f"**/*{ext}",
            loader_cls=TextLoader,
            loader_kwargs={"autodetect_encoding": True},
            use_multithreading=True,
            silent_errors=True,
        )
        docs = loader.load()
        if docs:
            print(f"  {ext}: {len(docs)} files")
        documents.extend(docs)
    return documents


def chunk(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\nclass ", "\n\ndef ", "\n\nfunction ", "\n\n", "\n", " "],
    )
    return splitter.split_documents(documents)


def main():
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit(
            "Set OPENROUTER_API_KEY in .env (copy .env.example to .env first)"
        )

    path = sys.argv[1] if len(sys.argv) > 1 else str(BASE_DIR.parent / "repo")
    if not Path(path).exists():
        print(f"Error: '{path}' does not exist")
        sys.exit(1)

    if Path(INDEX_DIR).exists():
        print(f"Removing existing index at {INDEX_DIR}...")
        shutil.rmtree(INDEX_DIR)

    print(f"Loading files from {path}...")
    docs = load_codebase(path)
    if not docs:
        print("No files found. Check the path or add extensions to EXTENSIONS.")
        sys.exit(1)
    print(f"Loaded {len(docs)} files\n")

    print("Chunking...")
    chunks = chunk(docs)
    print(f"Created {len(chunks)} chunks")

    if MAX_CHUNKS > 0 and len(chunks) > MAX_CHUNKS:
        print(
            f"Capping at {MAX_CHUNKS} chunks for the demo "
            f"(adjust MAX_CHUNKS in .env if needed).\n"
        )
        chunks = chunks[:MAX_CHUNKS]
    else:
        print()

    print(f"Embedding via OpenRouter ({EMBED_MODEL})...")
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
        chunk_size=EMBED_BATCH_SIZE,
        model_kwargs={"encoding_format": "float"},
    )

    t0 = time.time()
    store = Chroma(persist_directory=INDEX_DIR, embedding_function=embeddings)
    for i in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[i:i + EMBED_BATCH_SIZE]
        store.add_documents(batch)
        print(f"  embedded {min(i + EMBED_BATCH_SIZE, len(chunks))}/{len(chunks)} chunks", flush=True)
    print(f"Done in {time.time() - t0:.1f}s")
    print(f"\nIndex saved to {INDEX_DIR}")
    print("Next: python chat.py")


if __name__ == "__main__":
    main()
