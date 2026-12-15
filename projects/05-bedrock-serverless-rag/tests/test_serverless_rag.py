import io
import json

import pytest
from serverless_rag import aws, ingest, query
from serverless_rag.core import chunk_text, cited_sources, cosine, top_k


class FakeS3:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.etags: dict[str, str] = {}

    def put(self, key, body: bytes):
        self.objects[key] = body
        self.etags[key] = str(hash(body))

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key]), "ETag": f'"{self.etags[Key]}"'}

    def put_object(self, Bucket, Key, Body, ContentType=None):
        self.put(Key, Body)

    def delete_object(self, Bucket, Key):
        self.objects.pop(Key, None)
        self.etags.pop(Key, None)

    def get_paginator(self, name):
        s3 = self

        class Paginator:
            def paginate(self, Bucket, Prefix):
                yield {
                    "Contents": [
                        {"Key": k, "ETag": f'"{s3.etags[k]}"'}
                        for k in sorted(s3.objects)
                        if k.startswith(Prefix)
                    ]
                }

        return Paginator()


class FakeDynamo:
    def __init__(self):
        self.items = []

    def put_item(self, TableName, Item):
        self.items.append(Item)

    def query(
        self, TableName, KeyConditionExpression, ExpressionAttributeValues, ScanIndexForward, Limit
    ):
        session = ExpressionAttributeValues[":s"]["S"]
        matches = [i for i in self.items if i["session_id"]["S"] == session]
        matches.sort(key=lambda i: int(i["ts"]["N"]), reverse=not ScanIndexForward)
        return {"Items": matches[:Limit]}


def keyword_embedding(text: str) -> list[float]:
    vocab = ["warranty", "months", "oil", "hydraulic", "track", "telematics"]
    lowered = text.lower()
    return [float(lowered.count(word)) + 0.01 for word in vocab]


@pytest.fixture
def fakes(monkeypatch):
    s3, dynamo = FakeS3(), FakeDynamo()
    clients = {"s3": s3, "dynamodb": dynamo}
    conversations = []

    def fake_converse(system, messages, max_tokens=600):
        conversations.append(messages)
        return "Coverage is 12 months [1].", {"inputTokens": 100, "outputTokens": 8}

    monkeypatch.setattr(aws, "client", lambda service: clients[service])
    monkeypatch.setattr(aws, "embed", keyword_embedding)
    monkeypatch.setattr(aws, "converse", fake_converse)
    monkeypatch.setenv("BUCKET", "bucket")
    monkeypatch.setenv("TABLE", "sessions")
    monkeypatch.setenv("API_KEY", "secret")
    query._INDEX_CACHE.clear()
    return s3, dynamo, conversations


def s3_event(key, name="ObjectCreated:Put"):
    return {
        "Records": [
            {"eventName": name, "s3": {"bucket": {"name": "bucket"}, "object": {"key": key}}}
        ]
    }


def api_event(body, key="secret"):
    return {"headers": {"X-Api-Key": key}, "body": json.dumps(body)}


# --- core -----------------------------------------------------------------------


def test_chunking_respects_size_and_overlap():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(10))
    chunks = chunk_text(text, max_chars=500, overlap_chars=50)
    assert len(chunks) > 1
    assert all(len(c) <= 500 + 60 for c in chunks)


def test_similarity_and_ranking():
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    chunks = [{"id": "a", "embedding": [0.0, 1.0]}, {"id": "b", "embedding": [1.0, 0.1]}]
    assert top_k([1.0, 0.0], chunks, 1)[0]["id"] == "b"


def test_cited_sources_ignores_out_of_range():
    contexts = [{"source": "docs/a.md", "id": "docs/a.md#0"}]
    assert cited_sources("x [1] y [7]", contexts) == [
        {"number": 1, "source": "docs/a.md", "chunk_id": "docs/a.md#0"}
    ]


# --- ingest -----------------------------------------------------------------------


def test_ingest_writes_index(fakes):
    s3, _, _ = fakes
    s3.put(
        "docs/warranty.md",
        b"# Warranty\n\nCoverage is 12 months.\n\nWarranty claims within 30 days.",
    )
    result = ingest.handler(s3_event("docs/warranty.md"), None)

    assert result["processed"][0]["chunks"] >= 1
    index = json.loads(s3.objects["index/warranty.md.json"])
    assert index["source"] == "docs/warranty.md"
    assert len(index["chunks"][0]["embedding"]) == 6


def test_ingest_skips_unsupported_and_handles_delete(fakes):
    s3, _, _ = fakes
    assert ingest.handler(s3_event("docs/photo.png"), None) == {"processed": []}
    s3.put("index/old.md.json", b"{}")
    ingest.handler(s3_event("docs/old.md", "ObjectRemoved:Delete"), None)
    assert "index/old.md.json" not in s3.objects


def test_ingest_decodes_url_encoded_keys(fakes):
    s3, _, _ = fakes
    s3.put("docs/oil change.md", b"Change oil every 250 hours.")
    ingest.handler(s3_event("docs/oil+change.md"), None)
    assert "index/oil change.md.json" in s3.objects


# --- query ------------------------------------------------------------------------


def test_query_requires_api_key(fakes):
    assert (
        query.handler(api_event({"question": "hi there"}, key="wrong"), None)["statusCode"] == 401
    )


def test_query_validates_body(fakes):
    assert (
        query.handler({"headers": {"x-api-key": "secret"}, "body": "not json"}, None)["statusCode"]
        == 400
    )
    assert query.handler(api_event({"question": "x"}), None)["statusCode"] == 400


def test_query_end_to_end_with_memory(fakes):
    s3, dynamo, conversations = fakes
    s3.put(
        "docs/warranty.md", b"Warranty coverage is 12 months.\n\nWarranty claims within 30 days."
    )
    s3.put("docs/track.md", b"Track sag should be 30 to 40 mm.")
    ingest.handler(s3_event("docs/warranty.md"), None)
    ingest.handler(s3_event("docs/track.md"), None)

    first = json.loads(
        query.handler(api_event({"question": "How many months of warranty?"}), None)["body"]
    )
    assert first["answer"] == "Coverage is 12 months [1]."
    assert first["sources"][0]["source"] == "docs/warranty.md"
    assert len(dynamo.items) == 1

    query.handler(
        api_event({"question": "And for claims?", "session_id": first["session_id"]}), None
    )
    second_messages = conversations[-1]
    assert second_messages[0]["content"][0]["text"] == "How many months of warranty?"
    assert second_messages[1]["role"] == "assistant"


def test_query_cache_reloads_changed_and_drops_deleted_index(fakes):
    s3, _, _ = fakes
    s3.put(
        "index/a.md.json",
        json.dumps(
            {"chunks": [{"id": "a#0", "source": "a", "text": "x", "embedding": [1.0]}]}
        ).encode(),
    )
    assert len(query.load_chunks("bucket", "index/")) == 1
    s3.put("index/a.md.json", json.dumps({"chunks": []}).encode())
    assert query.load_chunks("bucket", "index/") == []
    s3.delete_object("bucket", "index/a.md.json")
    assert query.load_chunks("bucket", "index/") == [] and query._INDEX_CACHE == {}


def test_query_with_empty_index(fakes):
    body = json.loads(query.handler(api_event({"question": "anything at all"}), None)["body"])
    assert "No documents" in body["answer"]
