from pathlib import Path

import pytest
from bedrock_kit import ChatResponse, FakeChat, HashingEmbedder
from fastapi.testclient import TestClient
from hybrid_rag.api import create_app
from hybrid_rag.bm25 import BM25, tokenize
from hybrid_rag.documents import Document, chunk_document, load_corpus
from hybrid_rag.evaluate import generation_eval, load_dataset, retrieval_eval, score_ranking
from hybrid_rag.generate import NO_ANSWER, AnswerGenerator
from hybrid_rag.index import HybridIndex
from hybrid_rag.pipeline import CORPUS_DIR, PROJECT_DIR, RAGPipeline, build_index
from hybrid_rag.retriever import HybridRetriever, RetrievedChunk, reciprocal_rank_fusion

DATASET = load_dataset(PROJECT_DIR / "evals" / "dataset.jsonl")


@pytest.fixture(scope="module")
def embedder():
    return HashingEmbedder()


@pytest.fixture(scope="module")
def index(embedder):
    return build_index(CORPUS_DIR, embedder)


def test_chunking_follows_headings():
    doc = Document("demo", "Demo", "# Demo\n\n## First part\nAlpha.\n\n## Second part\nBeta.")
    chunks = chunk_document(doc)
    assert [c.id for c in chunks] == ["demo#first-part", "demo#second-part"]
    assert chunks[0].embedding_text.startswith("Demo > First part")


def test_long_sections_split_with_overlap():
    body = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = chunk_document(Document("d", "D", f"# D\n\n## Long\n{body}"), max_chars=300)
    assert len(chunks) > 1
    assert all(c.section_id == "d#long" for c in chunks)
    assert chunks[0].text.split(". ")[-1].rstrip(".") in chunks[1].text


def test_every_dataset_label_exists_in_corpus(index):
    sections = {c.section_id for c in index.chunks}
    for item in DATASET:
        assert set(item["relevant"]) <= sections, item["id"]


def test_bm25_prefers_exact_terms():
    bm25 = BM25(["fault code H-214 pump sensor", "track tension sag", "warranty claim portal"])
    scores = bm25.scores("what is H-214")
    assert scores.index(max(scores)) == 0
    assert "h-214" in tokenize("Fault H-214")


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    assert [item for item, _ in fused][:2] == [1, 3]


def test_hybrid_retrieval_finds_keyword_question(index, embedder):
    retriever = HybridRetriever(index, embedder, mode="hybrid", top_k=3)
    top = retriever.retrieve("What does fault code H-214 mean?")
    assert top[0].chunk.section_id == "hydraulic-troubleshooting#fault-code-h-214"


def test_reranker_reorders(index, embedder):
    class ReverseReranker:
        def rerank(self, query, texts, top_k):
            return [(i, 1.0 - i / 100) for i in reversed(range(len(texts)))][:top_k]

    plain = HybridRetriever(index, embedder, top_k=20).retrieve("warranty")
    reranked = HybridRetriever(index, embedder, reranker=ReverseReranker(), top_k=3).retrieve(
        "warranty"
    )
    assert reranked[0].chunk.id == plain[-1].chunk.id


def test_index_round_trip(tmp_path: Path, index):
    index.save(tmp_path)
    loaded = HybridIndex.load(tmp_path)
    assert [c.id for c in loaded.chunks] == [c.id for c in index.chunks]
    assert loaded.vectors.shape == index.vectors.shape


def test_generator_parses_citations(index):
    contexts = [RetrievedChunk(c, 1.0) for c in index.chunks[:3]]
    answer = AnswerGenerator(FakeChat(["Fact one [1]. Fact two [3][1]. Bogus [9]."])).generate(
        "q", contexts
    )
    assert answer.citations == [contexts[0].chunk.id, contexts[2].chunk.id]
    assert answer.invalid_citations == [9]
    assert not answer.refused


def test_generator_refusal(index):
    answer = AnswerGenerator(FakeChat([NO_ANSWER])).generate(
        "q", [RetrievedChunk(index.chunks[0], 1.0)]
    )
    assert answer.refused


def test_score_ranking():
    assert score_ranking(["a", "b", "c"], {"b"}) == (False, True, 0.5)
    assert score_ranking(["a"], {"z"}) == (False, False, 0.0)


def test_retrieval_eval_runs_offline(index, embedder):
    results = retrieval_eval(index, embedder, DATASET, k=5)
    assert [r.name for r in results] == ["BM25 only", "Vector only", "Hybrid (RRF)"]
    hybrid = results[-1]
    assert hybrid.hit_at_k >= 0.6


def test_generation_eval_with_fake_judge(index, embedder):
    def responder(messages, system, tools):
        prompt = messages[0]["content"][0]["text"]
        if prompt.startswith("You are grading"):
            return '{"claims": [{"claim": "x", "supported": true}]}'
        if prompt.startswith("Compare the ANSWER"):
            return '{"score": 1, "reason": "ok"}'
        return NO_ANSWER if "list price" in prompt or "phone number" in prompt else "Answer [1]."

    pipeline = RAGPipeline(index, embedder, FakeChat(responder=responder))
    report = generation_eval(pipeline, FakeChat(responder=responder), DATASET[:3] + DATASET[-2:])
    assert report["summary"]["faithfulness"] == 1.0
    assert report["summary"]["refusal_accuracy"] == 1.0


def test_api(index, embedder):
    pipeline = RAGPipeline(index, embedder, FakeChat([ChatResponse(text="Twelve months [1].")]))
    client = TestClient(create_app(pipeline_factory=lambda: pipeline))
    response = client.post("/query", json={"question": "How long is the warranty?"})
    body = response.json()
    assert response.status_code == 200
    assert body["citations"] and body["sources"][0]["number"] == 1


def test_corpus_loads():
    docs = load_corpus(CORPUS_DIR)
    assert len(docs) == 8 and all(d.title for d in docs)
