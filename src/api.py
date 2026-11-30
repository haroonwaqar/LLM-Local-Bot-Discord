from fastapi import FastAPI
from pydantic import BaseModel

from src.assistant import ask
from src.rag.ingest import ingest_docs

app = FastAPI(title="PrivateOps Assistant", version="0.1.0")


class ChatRequest(BaseModel):
    user_id: str
    message: str


class ChatResponse(BaseModel):
    reply: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(body: ChatRequest):
    return ChatResponse(reply=ask(body.message, body.user_id))


@app.post("/ingest")
def ingest_endpoint():
    return ingest_docs()
