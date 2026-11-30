import hashlib
import re
from pathlib import Path

from pypdf import PdfReader

from src.config import settings
from src.rag.store import upsert_chunks

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120


def _chunk_text(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(0, end - CHUNK_OVERLAP)
    return chunks


def _read_file(path: Path) -> str:
    if path.suffix.lower() == ".md":
        return path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore")
    return ""


def ingest_docs(docs_dir: Path | None = None) -> dict:
    root = docs_dir or settings.docs_dir
    root.mkdir(parents=True, exist_ok=True)
    ids: list[str] = []
    texts: list[str] = []
    metas: list[dict] = []

    files = sorted(
        p for p in root.rglob("*") if p.suffix.lower() in {".md", ".pdf", ".txt"}
    )
    for path in files:
        content = _read_file(path)
        chunks = _chunk_text(content)
        rel = str(path.relative_to(root))
        for i, chunk in enumerate(chunks):
            raw_id = f"{rel}::{i}::{chunk[:40]}"
            chunk_id = hashlib.sha1(raw_id.encode()).hexdigest()
            ids.append(chunk_id)
            texts.append(chunk)
            metas.append({"source": rel, "chunk": i})

    count = upsert_chunks(ids, texts, metas)
    return {"files": len(files), "chunks": count}


if __name__ == "__main__":
    result = ingest_docs()
    print(f"Ingested {result['chunks']} chunks from {result['files']} files")
