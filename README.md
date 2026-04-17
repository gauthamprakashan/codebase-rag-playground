# Workshop Runtime

Follow this exact order.

## 1) Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `OPENROUTER_API_KEY` inside `.env`.

## 2) Validate

```bash
python doctor.py
```

## 3) Index

```bash
python vectorize.py ../repo
```

## 4) Launch UI

```bash
python -m streamlit run app.py
```

## Files

- `vectorize.py`: ingestion/chunking/embedding.
- `app.py`: visual RAG UI.
- `chat.py`: terminal fallback.
- `doctor.py`: setup validator.
- `prompts/system_prompt.md`: shared system prompt.
- `showcase_queries.md`: retrieval demo prompts.
