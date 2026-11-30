# Internal FAQ (Sample)

## What LLM does PrivateOps use?
The laptop prototype uses Ollama with llama3.1:8b for chat and llama3.2:1b for intent routing. Embeddings use nomic-embed-text.

## Where is conversation history stored?
History is stored locally in SQLite at data/history.db. It is not sent to third-party LLM APIs.

## How do I ask about company policy?
Ask in natural language, for example: "What is our remote work policy?" The assistant retrieves from private docs and cites the source filename.
