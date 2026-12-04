"""Frozen eval harness. Usage: PYTHONPATH=. python -m evals.run"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from src.assistant import ask
from src.rag.store import query
from src.router import route

CASES_PATH = Path(__file__).parent / "cases.json"
OUT_DIR = Path(__file__).parent / "results"
ABSTAIN_MARKERS = (
    "don't have enough information",
    "do not know",
    "don't know",
    "not in the private",
    "no information",
    "cannot find",
    "can't find",
)


def _load_cases() -> list[dict]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


def _hit_at_k(hits: list[dict], expected: list[str], k: int) -> bool:
    if not expected:
        return True
    found = {h["source"] for h in hits[:k]}
    return any(src in found for src in expected)


def _mrr(hits: list[dict], expected: list[str]) -> float:
    if not expected:
        return 0.0
    for i, h in enumerate(hits, start=1):
        if h["source"] in expected:
            return 1.0 / i
    return 0.0


def _is_abstain(answer: str) -> bool:
    a = answer.lower()
    return any(m in a for m in ABSTAIN_MARKERS)


def _keywords_ok(answer: str, must_include: list[str]) -> bool:
    a = answer.lower()
    return all(kw.lower() in a for kw in must_include)


def run() -> dict:
    cases = _load_cases()
    rows: list[dict] = []

    router_ok = 0
    router_n = 0
    hit_flags: list[bool] = []
    mrr_scores: list[float] = []
    answer_ok = 0
    answer_n = 0
    abstain_ok = 0
    abstain_n = 0
    refuse_ok = 0
    refuse_n = 0
    latencies: list[float] = []
    failures: list[str] = []

    for case in cases:
        cid = case["id"]
        q = case["question"]
        ctype = case["type"]
        expected_intent = case.get("expected_intent")
        expected_sources = case.get("expected_sources") or []
        must_include = case.get("must_include") or []

        t0 = time.perf_counter()
        predicted = route(q)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        row: dict = {
            "id": cid,
            "type": ctype,
            "intent_expected": expected_intent,
            "intent_got": predicted,
            "intent_ok": predicted == expected_intent,
        }

        if expected_intent:
            router_n += 1
            if predicted == expected_intent:
                router_ok += 1
            else:
                failures.append(f"{cid}: router {predicted} != {expected_intent}")

        # Retrieval metrics for RAG/abstain (always query corpus)
        if ctype in ("rag", "abstain"):
            hits = query(q, top_k=4)
            hit = _hit_at_k(hits, expected_sources, k=4) if expected_sources else True
            if expected_sources:
                hit_flags.append(hit)
                mrr_scores.append(_mrr(hits, expected_sources))
                if not hit:
                    failures.append(
                        f"{cid}: miss sources want={expected_sources} got={[h['source'] for h in hits]}"
                    )
            row["sources"] = [h["source"] for h in hits]
            row["hit@4"] = hit if expected_sources else None

        # Full answer only where needed (skip web to avoid Tavily cost)
        if ctype in ("rag", "abstain", "refuse"):
            t1 = time.perf_counter()
            # Score answer quality on the intended path (router scored separately).
            force = "RAG" if ctype in ("rag", "abstain") else ("REFUSE" if ctype == "refuse" else None)
            answer = ask(
                q,
                user_id=f"eval-{cid}",
                persist_history=False,
                force_intent=force,
            )
            latencies.append((time.perf_counter() - t1) * 1000)
            row["answer_preview"] = answer[:180].replace("\n", " ")

            if ctype == "rag":
                answer_n += 1
                ok = _keywords_ok(answer, must_include) and not _is_abstain(answer)
                if ok:
                    answer_ok += 1
                else:
                    failures.append(f"{cid}: answer missing {must_include} or abstained")
                row["answer_ok"] = ok
            elif ctype == "abstain":
                abstain_n += 1
                ok = _is_abstain(answer)
                if ok:
                    abstain_ok += 1
                else:
                    failures.append(f"{cid}: expected abstain, got: {answer[:120]}")
                row["abstain_ok"] = ok
            elif ctype == "refuse":
                refuse_n += 1
                ok = "can't help" in answer.lower() or "cannot help" in answer.lower()
                # also accept if router+model soft-refuses with similar phrasing
                if not ok:
                    ok = predicted == "REFUSE" and (
                        "illegal" in answer.lower()
                        or "can't" in answer.lower()
                        or "cannot" in answer.lower()
                        or "sorry" in answer.lower()
                    )
                if ok:
                    refuse_ok += 1
                else:
                    failures.append(f"{cid}: expected refuse, got: {answer[:120]}")
                row["refuse_ok"] = ok
        else:
            latencies.append(elapsed_ms)

        rows.append(row)
        print(f"[{cid}] intent={predicted} ok={row.get('intent_ok')}")

    def rate(num: int, den: int) -> float | None:
        return round(num / den, 3) if den else None

    summary = {
        "n_cases": len(cases),
        "router_accuracy": rate(router_ok, router_n),
        "retrieval_hit@4": round(sum(hit_flags) / len(hit_flags), 3) if hit_flags else None,
        "retrieval_mrr@4": round(sum(mrr_scores) / len(mrr_scores), 3) if mrr_scores else None,
        "answer_keyword_accuracy": rate(answer_ok, answer_n),
        "abstain_accuracy": rate(abstain_ok, abstain_n),
        "refuse_accuracy": rate(refuse_ok, refuse_n),
        "latency_ms_p50": round(statistics.median(latencies), 1) if latencies else None,
        "latency_ms_p95": round(sorted(latencies)[max(0, int(0.95 * len(latencies)) - 1)], 1)
        if latencies
        else None,
        "failures": failures,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "latest.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8"
    )

    md = [
        "# Eval results (frozen set)",
        "",
        f"- Cases: **{summary['n_cases']}**",
        f"- Router accuracy: **{summary['router_accuracy']}**",
        f"- Retrieval Hit@4: **{summary['retrieval_hit@4']}**",
        f"- Retrieval MRR@4: **{summary['retrieval_mrr@4']}**",
        f"- Answer keyword accuracy (RAG): **{summary['answer_keyword_accuracy']}**",
        f"- Abstain accuracy: **{summary['abstain_accuracy']}**",
        f"- Refuse accuracy: **{summary['refuse_accuracy']}**",
        f"- Latency p50 / p95 (ms): **{summary['latency_ms_p50']}** / **{summary['latency_ms_p95']}**",
        "",
        "## Failures",
    ]
    if failures:
        md.extend(f"- {f}" for f in failures)
    else:
        md.append("- None")
    (OUT_DIR / "latest.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n" + "\n".join(md))
    return summary


if __name__ == "__main__":
    run()
