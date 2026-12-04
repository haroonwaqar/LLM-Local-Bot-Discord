# PrivateOps Assistant

Self-hosted Discord LLM assistant: private-doc RAG with citations, optional web search, local Ollama inference. Proof-of-concept for privacy- and cost-conscious deployments (laptop → OpenAI-compatible production backend).

## Stack
- **Inference:** Ollama (OpenAI-compatible `/v1`)
- **Models:** `llama3.1:8b` chat, `llama3.2:1b` router, `nomic-embed-text` embeddings
- **RAG:** Chroma + local docs (`data/docs`)
- **History:** SQLite
- **API:** FastAPI (`src/api.py`)
- **Client:** Discord (`discord_bot.py`)
- **Web search:** Tavily (optional)

## Setup (Mac)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill BOT_TOKEN, Tavily_API

ollama pull llama3.1:8b
ollama pull llama3.2:1b
ollama pull nomic-embed-text

PYTHONPATH=. python -m src.rag.ingest
PYTHONPATH=. python discord_bot.py
# Optional API: PYTHONPATH=. uvicorn src.api:app --reload --port 8000
```

## Evals (Phase 3)

Frozen set: `evals/cases.json` (42 cases). Re-run:

```bash
PYTHONPATH=. python -m evals.run
# writes evals/results/latest.md and latest.json
```

### Latest numbers (MacBook Air M4 16GB, Ollama)

| Metric | Value |
|---|---|
| Router accuracy | 0.976 |
| Retrieval Hit@4 | 1.0 |
| Retrieval MRR@4 | 0.979 |
| RAG answer keyword accuracy | 0.958 |
| Abstain accuracy | 1.0 |
| Refuse accuracy | 1.0 |
| Latency p50 / p95 | ~880 ms / ~3.8 s |

### Known failures
- Tiny corpus (2 sample docs / 3 chunks) inflates Hit@4 — real corpora need harder retrieval cases.
- Router still leans on keyword heuristics; ambiguous phrasing can mis-route (`llama3.2:1b` alone is unreliable).
- Abstain uses a cosine-distance gate; borderline doc overlap can still leak weak answers.
- Web-search answer quality is not in the frozen harness (avoids Tavily cost); only intent is scored.

## Intents
`CHAT` | `RAG` | `WEB_SEARCH` | `REFUSE`

## Layout
```
src/           assistant, router, llm client, history, api, rag/, tools/
evals/         cases.json + run.py
data/docs/     put .md / .pdf / .txt here
```