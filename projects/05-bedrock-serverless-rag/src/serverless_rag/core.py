"""Pure-Python RAG primitives (no numpy, so the Lambda package stays tiny)."""

from __future__ import annotations

import math
import re

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_CITATION = re.compile(r"\[(\d+)\]")


def chunk_text(text: str, max_chars: int = 1000, overlap_chars: int = 150) -> list[str]:
    """Paragraph-first chunking; paragraphs longer than ``max_chars`` are split by sentence."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            units.append(paragraph)
        else:
            units.extend(s for s in _SENTENCE.split(paragraph) if s)

    chunks: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + len(unit) + 2 > max_chars:
            chunks.append(current)
            current = current[-overlap_chars:].lstrip() + "\n\n" + unit if overlap_chars else unit
        else:
            current = f"{current}\n\n{unit}" if current else unit
    if current:
        chunks.append(current)
    return chunks


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def top_k(query: list[float], chunks: list[dict], k: int) -> list[dict]:
    scored = [{**c, "score": cosine(query, c["embedding"])} for c in chunks]
    return sorted(scored, key=lambda c: -c["score"])[:k]


SYSTEM_PROMPT = """You are a helpful assistant that answers questions using only the numbered sources provided.
Cite sources inline like [1] or [2][3]. If the sources do not contain the answer, say you don't know.
Keep answers short and specific."""


def build_user_prompt(question: str, contexts: list[dict]) -> str:
    sources = "\n\n".join(
        f"[{n}] ({c['source']})\n{c['text']}" for n, c in enumerate(contexts, start=1)
    )
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def cited_sources(answer: str, contexts: list[dict]) -> list[dict]:
    numbers = dict.fromkeys(int(n) for n in _CITATION.findall(answer))
    return [
        {"number": n, "source": contexts[n - 1]["source"], "chunk_id": contexts[n - 1]["id"]}
        for n in numbers
        if 1 <= n <= len(contexts)
    ]
