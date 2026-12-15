"""Grounded answer generation with inline citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from bedrock_kit import ChatModel, user_message

from hybrid_rag.retriever import RetrievedChunk

NO_ANSWER = "I don't know based on the available documents."

SYSTEM = f"""You answer questions for heavy-equipment dealers using only the provided sources.

Rules:
- Use only facts stated in the sources. Do not use outside knowledge.
- Cite every factual sentence with the source number in square brackets, e.g. [2]. Use multiple citations like [1][3] when needed.
- Be concise: 1-4 sentences. Include exact numbers, limits, and part names from the sources.
- If the sources do not contain the answer, reply exactly: "{NO_ANSWER}" """

_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Answer:
    question: str
    text: str
    contexts: list[RetrievedChunk]
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)

    @property
    def refused(self) -> bool:
        return NO_ANSWER.lower().rstrip(".") in self.text.lower()


def format_sources(contexts: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[{n}] {rc.chunk.title} > {rc.chunk.section}\n{rc.chunk.text}"
        for n, rc in enumerate(contexts, start=1)
    )


class AnswerGenerator:
    def __init__(self, llm: ChatModel) -> None:
        self.llm = llm

    def generate(self, question: str, contexts: list[RetrievedChunk]) -> Answer:
        if not contexts:
            return Answer(question, NO_ANSWER, contexts)
        prompt = f"Sources:\n\n{format_sources(contexts)}\n\nQuestion: {question}"
        text = self.llm.converse([user_message(prompt)], system=SYSTEM, max_tokens=500).text.strip()

        cited, invalid = [], []
        for number in dict.fromkeys(int(n) for n in _CITATION.findall(text)):
            if 1 <= number <= len(contexts):
                cited.append(contexts[number - 1].chunk.id)
            else:
                invalid.append(number)
        return Answer(question, text, contexts, cited, invalid)
