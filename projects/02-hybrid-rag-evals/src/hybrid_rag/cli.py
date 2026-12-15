from __future__ import annotations

import argparse
import os

from hybrid_rag.pipeline import CORPUS_DIR, INDEX_DIR, PROJECT_DIR, RAGPipeline, build_index


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag", description="Hybrid RAG with evaluation on Amazon Bedrock"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="Chunk and embed the corpus into a local index")
    ask = sub.add_parser("ask", help="Ask a question")
    ask.add_argument("question")
    ev = sub.add_parser("eval", help="Run the evaluation suite")
    ev.add_argument("--retrieval-only", action="store_true", help="Skip LLM generation and judging")
    serve = sub.add_parser("serve", help="Start the FastAPI server")
    serve.add_argument("--port", type=int, default=8002)
    args = parser.parse_args()

    if args.command == "ingest":
        from bedrock_kit import get_embedder

        index = build_index(CORPUS_DIR, get_embedder())
        index.save(INDEX_DIR)
        print(f"Indexed {len(index.chunks)} chunks into {INDEX_DIR}")
    elif args.command == "ask":
        answer = RAGPipeline.from_env().query(args.question)
        print(f"\n{answer.text}\n")
        for n, rc in enumerate(answer.contexts, start=1):
            print(f"  [{n}] {rc.chunk.id}  (score {rc.score:.3f})")
    elif args.command == "eval":
        from bedrock_kit import get_chat_model

        from hybrid_rag.evaluate import generation_eval, load_dataset, retrieval_eval, write_report
        from hybrid_rag.retriever import BedrockReranker

        pipeline = RAGPipeline.from_env()
        dataset = load_dataset(PROJECT_DIR / "evals" / "dataset.jsonl")
        retriever = pipeline.retriever
        reranker = retriever.reranker or (
            BedrockReranker() if os.getenv("RERANKER") == "bedrock" else None
        )
        retrieval = retrieval_eval(retriever.index, retriever.embedder, dataset, reranker=reranker)
        for r in retrieval:
            print(f"{r.name:<18} hit@1={r.hit_at_1:.1%} hit@{r.k}={r.hit_at_k:.1%} mrr={r.mrr:.3f}")
        generation = (
            None if args.retrieval_only else generation_eval(pipeline, get_chat_model(), dataset)
        )
        meta = {
            "embedder": retriever.index.embedder_name,
            "chat_model": os.getenv("BEDROCK_CHAT_MODEL", "default"),
            "reranker": type(reranker).__name__ if reranker else "none",
            "questions": len(dataset),
        }
        print(
            f"Report written to {write_report(retrieval, generation, PROJECT_DIR / 'evals', meta)}"
        )
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("hybrid_rag.api:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
