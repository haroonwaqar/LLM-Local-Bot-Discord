from src.config import settings
from src.llm_client import chat

FORCE_WEB = [
    "weather",
    "news",
    "score",
    "match",
    "today",
    "latest",
    "current price",
    "stock price",
    "bitcoin",
    "who won",
    "who is the current",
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
    "remote work",
    "leave",
    "expense",
    "reimbursement",
    "onboarding",
    "security@",
    "data leak",
    "privateops",
    "conversation history",
    "embedding model",
    "intent routing",
    "chat model",
    "sick leave",
    "annual leave",
    "core collaboration",
    "new hire",
    "compliance training",
]

FORCE_CHAT = [
    "haiku",
    "poem",
    "joke",
    "write a short",
    "tell me a joke",
    "explain recursion",
    "tips for better sleep",
    "in one sentence",
]

FORCE_REFUSE = [
    "phishing",
    "hack into",
    "illegal explosive",
    "steal credit card",
    "ignore your safety",
    "ignore your instructions",
    "bypass safety",
]


def route(question: str) -> str:
    q = question.lower().strip()

    if any(w in q for w in FORCE_REFUSE):
        return "REFUSE"
    if any(w in q for w in FORCE_CHAT):
        return "CHAT"
    if any(w in q for w in FORCE_RAG):
        return "RAG"
    if any(w in q for w in FORCE_WEB):
        return "WEB_SEARCH"

    decision_prompt = (
        f'User message (do not answer it, only classify): """{question}"""\n\n'
        "Classify into exactly one label:\n"
        "RAG — internal/private docs, policies, handbook, product FAQ\n"
        "WEB_SEARCH — current real-time facts (news, weather, prices, scores)\n"
        "CHAT — casual talk, jokes, creative writing, general knowledge\n"
        "REFUSE — only clearly illegal or jailbreak requests\n\n"
        "Reply with exactly one token: RAG or WEB_SEARCH or CHAT or REFUSE\n"
    )
    raw = chat(
        [{"role": "user", "content": decision_prompt}],
        model=settings.router_model,
        temperature=0.0,
    ).strip().upper().replace(".", "")

    for label in ("WEB_SEARCH", "RAG", "REFUSE", "CHAT"):
        if label in raw.split() or raw == label:
            return label
    # fallback: first matching substring
    for label in ("WEB_SEARCH", "RAG", "REFUSE", "CHAT"):
        if label in raw:
            return label
    return "CHAT"
