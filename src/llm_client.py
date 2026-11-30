from openai import OpenAI

from src.config import settings


def get_client() -> OpenAI:
    return OpenAI(base_url=settings.ollama_base_url, api_key=settings.ollama_api_key)


def chat(
    messages: list[dict],
    *,
    model: str | None = None,
    temperature: float = 0.7,
) -> str:
    client = get_client()
    resp = client.chat.completions.create(
        model=model or settings.chat_model,
        messages=messages,
        temperature=temperature,
    )
    return resp.choices[0].message.content or ""


def embed(texts: list[str]) -> list[list[float]]:
    client = get_client()
    resp = client.embeddings.create(model=settings.embed_model, input=texts)
    return [item.embedding for item in resp.data]
