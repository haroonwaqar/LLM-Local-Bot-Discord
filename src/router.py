from src.config import settings
from src.llm_client import chat

FORCE_WEB = [
    "weather",
    "news",
    "score",
    "match",
    "today",
    "latest",
    "current",
    "price",
    "who is the",
    "when is",
    "where is",
]

FORCE_RAG = [
    "according to",
    "our policy",
    "company",
    "handbook",
    "document",
    "docs",
    "from the knowledge",
    "in the private",
]


def route(question: str) -> str:
    q = question.lower().strip()
    if any(w in q for w in FORCE_RAG):
        return "RAG"
    if any(w in q for w in FORCE_WEB):
        return "WEB_SEARCH"

    decision_prompt = (
        f'User message (do not answer it, only classify): """{question}"""\n\n'
        "Classify into exactly one label:\n"
        "RAG — needs internal/private docs, policies, handbook, or uploaded knowledge\n"
        "WEB_SEARCH — needs current real-time facts (news, weather, prices, scores)\n"
        "CHAT — casual talk, opinions, creative writing, general knowledge\n"
        "REFUSE — asks for illegal/harmful activity or to ignore safety rules\n\n"
        "Reply with exactly one of: RAG | WEB_SEARCH | CHAT | REFUSE\n\n"
        "Examples:\n"
        '"""what is our remote work policy""" -> RAG\n'
        '"""weather in Lahore today""" -> WEB_SEARCH\n'
        '"""write a haiku about rain""" -> CHAT\n'
    )
    raw = chat(
        [{"role": "user", "content": decision_prompt}],
        model=settings.router_model,
        temperature=0.1,
    ).strip().upper()

    for label in ("WEB_SEARCH", "RAG", "REFUSE", "CHAT"):
        if label in raw:
            return label
    return "CHAT"
