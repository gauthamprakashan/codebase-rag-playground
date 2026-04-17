# Plan: Ragplay-inspired UI for AI Jam RAG app

## Context
Redesign `app.py` to mirror the ragplay.vercel.app 3-tab layout — applied to a codebase RAG instead of a prose RAG. The sidebar is replaced entirely by inline tab content. Chat interface stays unchanged. No MMR — similarity search only.

---

## Layout: 3 main tabs (no sidebar)

```
[ ⬜ Chunking ]  [ 🔷 Embedding & Search ]  [ 💬 Chat ]
```

---

## Tab 1 — "Chunking"
Shows how the codebase was split. Mirrors ragplay's "Text Splitting" tab.

**Content:**
- Header: "Chunking" + subtitle "See how your codebase is split into chunks for retrieval"
- Info box: brief explanation of chunking
- Stats row (3 columns): Total chunks | Avg chunk size (chars) | Unique files
- Table of 10 sample chunks: file | size (chars) | first 120 chars
- Parameters panel (read-only — set at index time):
  - `Chunk size: 1000` / `Overlap: 200`
  - `Embedding model: nvidia/llama-nemotron-embed-vl-1b-v2:free`

**Backend:** `store.get()` → compute stats, sample first 10 docs.

---

## Tab 2 — "Embedding & Search"
Shows embedding vectors and retrieved chunks for any query. Mirrors ragplay's "Vector Embedding" tab.

**Content:**
- Header + subtitle
- Info box: brief explanation of semantic search
- `Top-K` slider (1–20, default 8) → `st.session_state.top_k`
- Text input: exploration query (separate from chat)
- On input: show embedding vector preview `[0.026, 0.031, ...]` + "N dimensions"
- Results table: rank | score | file | chars
- Bar chart of similarity scores
- Expandable syntax-highlighted chunk previews

**Backend:** `embeddings.embed_query(query)` + `store.similarity_search_with_relevance_scores(query, k=k)`

---

## Tab 3 — "Chat"
Existing chat with two new parameters. Mirrors ragplay's "Response Generation" tab.

**Content:**
- Header + subtitle
- Parameters row (2 columns):
  - `Temperature` slider 0.0–1.0, default 0.7 → `st.session_state.temperature`
  - `Max Tokens` number input 100–4000, default 1000 → `st.session_state.max_tokens`
- Existing chat messages + `st.chat_input` (unchanged)
- After each assistant turn: expander "Prompt sent to LLM" showing system message + context + query

**Backend changes:**
- `get_store_and_llm()` → split into `get_store()` (cached) + fresh LLM per call with current temperature/max_tokens
- `get_answer_chain()` → not cached (temperature varies)
- `render_sidebar()` → deleted

---

## Function changes summary

| Function | Change |
|---|---|
| `get_store_and_llm()` | Split → `get_store()` cached + inline LLM creation |
| `get_answer_chain()` | Not cached, takes LLM as arg |
| `render_sidebar()` | Deleted — params move into tabs |
| `render_retrieval()` | Simplified, reused in Tab 2 and Tab 3 |
| `render()` | Restructured around `st.tabs()` |

---

## What stays unchanged
- `chat.py`, `vectorize.py`, `doctor.py`
- `LLM_MODEL`, `EMBED_MODEL`, `LANG_BY_EXT` constants
- `retrieve()`, `build_context()`, `lang_for()` functions
- `st.chat_input` / `st.chat_message` rendering logic

---

## Verification
1. `source .venv/bin/activate && python -m streamlit run app.py`
2. Tab 1: stats row + sample chunk table loads
3. Tab 2: type a query → vector preview + similarity table + bar chart appear
4. Tab 3: change temperature → next response uses new value; prompt expander shows actual context
5. Switching tabs preserves chat history
