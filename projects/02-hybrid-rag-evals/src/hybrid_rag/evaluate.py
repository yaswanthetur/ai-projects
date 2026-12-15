"""Retrieval and generation evaluation.

Retrieval metrics are deterministic and compare ranking strategies (an ablation). Generation
metrics use an LLM judge for faithfulness and correctness, plus deterministic citation checks.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from bedrock_kit import ChatModel, Embedder, extract_json, user_message

from hybrid_rag.generate import format_sources
from hybrid_rag.index import HybridIndex
from hybrid_rag.pipeline import RAGPipeline
from hybrid_rag.retriever import HybridRetriever, Reranker


def load_dataset(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


@dataclass
class RetrievalScores:
    name: str
    hit_at_1: float
    hit_at_k: float
    mrr: float
    k: int


def score_ranking(retrieved_sections: list[str], relevant: set[str]) -> tuple[bool, bool, float]:
    rank = next((i for i, s in enumerate(retrieved_sections, start=1) if s in relevant), None)
    return rank == 1, rank is not None, (1.0 / rank) if rank else 0.0


def retrieval_eval(
    index: HybridIndex,
    embedder: Embedder,
    dataset: list[dict],
    k: int = 5,
    reranker: Reranker | None = None,
) -> list[RetrievalScores]:
    answerable = [d for d in dataset if d["relevant"]]
    configs = [
        ("BM25 only", "bm25", None),
        ("Vector only", "vector", None),
        ("Hybrid (RRF)", "hybrid", None),
    ]
    if reranker is not None:
        configs.append(("Hybrid + rerank", "hybrid", reranker))

    results = []
    for name, mode, rr in configs:
        retriever = HybridRetriever(index, embedder, reranker=rr, mode=mode, top_k=k)
        hits1, hitsk, rr_scores = [], [], []
        for item in answerable:
            sections = [c.chunk.section_id for c in retriever.retrieve(item["question"])]
            h1, hk, mrr = score_ranking(sections, set(item["relevant"]))
            hits1.append(h1)
            hitsk.append(hk)
            rr_scores.append(mrr)
        n = len(answerable)
        results.append(RetrievalScores(name, sum(hits1) / n, sum(hitsk) / n, sum(rr_scores) / n, k))
    return results


FAITHFULNESS_PROMPT = """You are grading a RAG system. List each factual claim in the ANSWER and decide whether the SOURCES support it.
Return JSON only: {{"claims": [{{"claim": "...", "supported": true}}]}}. If the answer is a refusal with no claims, return {{"claims": []}}.

SOURCES:
{sources}

ANSWER:
{answer}"""

CORRECTNESS_PROMPT = """Compare the ANSWER to the REFERENCE for the QUESTION. Score 1 if it contains the key facts of the reference,
0.5 if partially correct, 0 if wrong or missing. Extra correct detail is fine.
Return JSON only: {{"score": 0 | 0.5 | 1, "reason": "..."}}

QUESTION: {question}
REFERENCE: {reference}
ANSWER: {answer}"""


def generation_eval(pipeline: RAGPipeline, judge: ChatModel, dataset: list[dict]) -> dict:
    records = []
    for item in dataset:
        answer = pipeline.query(item["question"])
        answerable = bool(item["relevant"])
        record = {
            "id": item["id"],
            "question": item["question"],
            "answer": answer.text,
            "refused": answer.refused,
        }

        if answerable and not answer.refused:
            verdict = extract_json(
                judge.converse(
                    [
                        user_message(
                            FAITHFULNESS_PROMPT.format(
                                sources=format_sources(answer.contexts), answer=answer.text
                            )
                        )
                    ],
                    max_tokens=800,
                ).text
            )
            claims = verdict.get("claims", [])
            record["faithfulness"] = (
                (sum(bool(c.get("supported")) for c in claims) / len(claims)) if claims else 1.0
            )
            grade = extract_json(
                judge.converse(
                    [
                        user_message(
                            CORRECTNESS_PROMPT.format(
                                question=item["question"],
                                reference=item["reference"],
                                answer=answer.text,
                            )
                        )
                    ],
                    max_tokens=300,
                ).text
            )
            record["correctness"] = float(grade.get("score", 0))
            relevant = set(item["relevant"])
            cited_sections = [
                next((c.chunk.section_id for c in answer.contexts if c.chunk.id == cid), cid)
                for cid in answer.citations
            ]
            record["citation_precision"] = (
                sum(s in relevant for s in cited_sections) / len(cited_sections)
                if cited_sections
                else 0.0
            )
            record["has_citation"] = bool(answer.citations) and not answer.invalid_citations
        elif answerable:
            record.update(
                faithfulness=None, correctness=0.0, citation_precision=None, has_citation=False
            )
        record["refusal_correct"] = answer.refused == (not answerable)
        records.append(record)
        print(f"{item['id']}: {answer.text[:100]!r}")

    def mean(key: str) -> float:
        values = [r[key] for r in records if r.get(key) is not None]
        return round(statistics.mean(values), 3) if values else 0.0

    summary = {
        "questions": len(records),
        "faithfulness": mean("faithfulness"),
        "answer_correctness": mean("correctness"),
        "citation_precision": mean("citation_precision"),
        "answers_with_valid_citations": mean("has_citation"),
        "refusal_accuracy": mean("refusal_correct"),
    }
    return {"summary": summary, "records": records}


def write_report(
    retrieval: list[RetrievalScores], generation: dict | None, out_dir: Path, meta: dict
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# RAG evaluation results", ""]
    lines += [f"- {k}: `{v}`" for k, v in meta.items()]
    k = retrieval[0].k if retrieval else 5
    lines += [
        "",
        "## Retrieval (section-level relevance)",
        "",
        f"| Strategy | Hit@1 | Hit@{k} | MRR |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {r.name} | {r.hit_at_1:.1%} | {r.hit_at_k:.1%} | {r.mrr:.3f} |" for r in retrieval
    ]
    if generation:
        s = generation["summary"]
        lines += [
            "",
            "## Generation (LLM-as-judge + deterministic checks)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Faithfulness (claims supported by sources) | {s['faithfulness']:.1%} |",
            f"| Answer correctness vs reference | {s['answer_correctness']:.1%} |",
            f"| Citation precision | {s['citation_precision']:.1%} |",
            f"| Answers with valid citations | {s['answers_with_valid_citations']:.1%} |",
            f'| Refusal accuracy (answers vs. says "I don\'t know") | {s["refusal_accuracy"]:.1%} |',
        ]
    report = {"meta": meta, "retrieval": [r.__dict__ for r in retrieval], "generation": generation}
    (out_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    path = out_dir / "results.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
