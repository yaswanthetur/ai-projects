# 02 · Hybrid RAG with Evaluation

A question-answering system over equipment manuals and dealer policies that combines **keyword (BM25)** and
**semantic (Titan embeddings)** retrieval, fuses them with **reciprocal rank fusion**, optionally **reranks** with
Cohere Rerank on Bedrock, and generates **answers with inline citations**. It refuses when the sources don't
contain the answer. An evaluation harness measures every stage.

## How it works

```mermaid
flowchart LR
    D[Markdown docs] --> C[Heading-aware chunking<br/>+ contextual headers]
    C --> I[(Index<br/>BM25 + vectors)]
    Q[Question] --> B[BM25 top-20]
    Q --> V[Vector top-20]
    I --> B & V
    B & V --> F[Reciprocal rank fusion]
    F --> RR[Rerank<br/>Cohere on Bedrock, optional]
    RR --> G[Claude: answer with citations<br/>or refuse]
```

| Component | File | Notes |
|---|---|---|
| Chunking | `documents.py` | Splits on markdown headings first, then by sentence with overlap; each chunk is embedded with its `Title > Section` header so short sections keep their context |
| BM25 | `bm25.py` | Okapi BM25 from scratch; tokenizer keeps codes like `H-214` intact |
| Index | `index.py` | NumPy vectors + chunk store, persisted to `.index/` |
| Retrieval | `retriever.py` | `bm25` / `vector` / `hybrid` modes, RRF (k=60), pluggable reranker |
| Generation | `generate.py` | Numbered sources, mandatory citations, exact refusal string, citation parsing and validation |
| Evaluation | `evaluate.py`, `evals/dataset.jsonl` | 26 answerable questions with section-level labels plus 2 unanswerable ones |

## Run it

```bash
uv sync --all-packages
cd projects/02-hybrid-rag-evals

# Needs Bedrock access (see docs/aws-setup.md)
uv run hybrid-rag ingest
uv run hybrid-rag ask "What does fault code H-214 mean?"
RERANKER=bedrock uv run hybrid-rag eval      # writes evals/results.md
uv run hybrid-rag serve                      # POST http://127.0.0.1:8002/query

# Offline retrieval-only evaluation (no AWS)
EMBEDDINGS_PROVIDER=hashing uv run hybrid-rag eval --retrieval-only
```

## Evaluation

| Stage | Metric | How |
|---|---|---|
| Retrieval | Hit@1, Hit@5, MRR | Deterministic; compared across BM25-only, vector-only, hybrid, and hybrid + rerank (ablation) |
| Generation | Faithfulness | LLM judge extracts claims and checks each against the retrieved sources |
| Generation | Answer correctness | LLM judge compares to a reference answer (0 / 0.5 / 1) |
| Citations | Citation precision, valid-citation rate | Deterministic: cited chunks must exist and belong to a relevant section |
| Safety | Refusal accuracy | Answers answerable questions; says "I don't know" for unanswerable ones |

The dataset mixes keyword-heavy questions ("fault code H-214", "fuse F17") where BM25 shines with
paraphrased ones ("GPS tracking switched off" → *telematics disabled*) where embeddings win. That mix is why hybrid retrieval beats either method alone.

## Tests

```bash
uv run pytest projects/02-hybrid-rag-evals/tests
```

## Design decisions

- **RRF instead of score blending.** BM25 and cosine scores live on different scales; rank fusion needs no tuning.
- **Section-level relevance labels.** Labels survive re-chunking, so you can tune chunk size without relabeling.
- **Refusal is a feature.** Unanswerable questions are part of the eval set, so a model that guesses gets penalized.
