"""Markdown loading and structure-aware chunking."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


@dataclass
class Document:
    doc_id: str
    title: str
    text: str


@dataclass
class Chunk:
    id: str
    doc_id: str
    section_id: str
    title: str
    section: str
    text: str

    @property
    def embedding_text(self) -> str:
        # Contextual header: a section like "Exclusions" is ambiguous without its document title.
        return f"{self.title} > {self.section}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def load_corpus(directory: Path) -> list[Document]:
    docs = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        match = re.search(r"^#\s+(.*)$", text, re.MULTILINE)
        docs.append(
            Document(
                doc_id=path.stem, title=match.group(1).strip() if match else path.stem, text=text
            )
        )
    return docs


def _split_long(text: str, max_chars: int, overlap_sentences: int) -> list[str]:
    sentences = _SENTENCE.split(text)
    pieces, current = [], []
    for sentence in sentences:
        if current and len(" ".join(current + [sentence])) > max_chars:
            pieces.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
        current.append(sentence)
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_document(doc: Document, max_chars: int = 900, overlap_sentences: int = 1) -> list[Chunk]:
    """Split on headings first so chunks follow the author's structure, then by sentence if too long."""
    matches = list(_HEADING.finditer(doc.text))
    sections: list[tuple[str, str]] = []
    for i, match in enumerate(matches):
        if len(match.group(1)) == 1:
            continue
        end = matches[i + 1].start() if i + 1 < len(matches) else len(doc.text)
        body = doc.text[match.end() : end].strip()
        if body:
            sections.append((match.group(2).strip(), body))
    if not sections:
        sections = [(doc.title, _HEADING.sub("", doc.text).strip())]

    chunks = []
    for heading, body in sections:
        section_id = f"{doc.doc_id}#{slugify(heading)}"
        pieces = _split_long(" ".join(body.split()), max_chars, overlap_sentences)
        for n, piece in enumerate(pieces):
            chunk_id = section_id if len(pieces) == 1 else f"{section_id}-{n + 1}"
            chunks.append(Chunk(chunk_id, doc.doc_id, section_id, doc.title, heading, piece))
    return chunks
