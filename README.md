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

# Ollama models
ollama pull llama3.1:8b
ollama pull llama3.2:1b
ollama pull nomic-embed-text

# Index private docs
PYTHONPATH=. python -m src.rag.ingest

# Run Discord bot
PYTHONPATH=. python discord_bot.py

# Optional API
PYTHONPATH=. uvicorn src.api:app --reload --port 8000
```

## Intents
Router labels: `CHAT` | `RAG` | `WEB_SEARCH` | `REFUSE`

Example RAG questions after ingest:
- "What is our remote work policy?"
- "How do expense reimbursements work?"

## Layout
```
src/
  assistant.py   # orchestration
  router.py      # intent classification
  llm_client.py  # OpenAI-compatible Ollama client
  history.py     # SQLite
  api.py         # FastAPI
  rag/           # ingest + Chroma
  tools/         # web search
data/docs/       # put .md / .pdf / .txt here
```
