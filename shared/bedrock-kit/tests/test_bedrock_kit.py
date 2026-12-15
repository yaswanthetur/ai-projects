import io
import json

import numpy as np
import pytest
from bedrock_kit import (
    BedrockChat,
    BedrockEmbedder,
    FakeChat,
    HashingEmbedder,
    ToolCall,
    cosine_similarity,
    extract_code_block,
    extract_json,
    tool_results_message,
    user_message,
)


class StubRuntime:
    def __init__(self):
        self.kwargs = None

    def converse(self, **kwargs):
        self.kwargs = kwargs
        return {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"text": "Checking."},
                        {"toolUse": {"toolUseId": "t1", "name": "lookup", "input": {"id": 7}}},
                    ],
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
        }

    def invoke_model(self, modelId, body):
        dims = json.loads(body)["dimensions"]
        return {"body": io.BytesIO(json.dumps({"embedding": [1.0] + [0.0] * (dims - 1)}).encode())}


def test_bedrock_chat_parses_text_and_tool_calls():
    stub = StubRuntime()
    chat = BedrockChat(model_id="test-model", client=stub)
    tools = [{"toolSpec": {"name": "lookup", "description": "d", "inputSchema": {"json": {}}}}]

    response = chat.converse([user_message("hi")], system="be brief", tools=tools)

    assert response.text == "Checking."
    assert response.tool_calls == [ToolCall(id="t1", name="lookup", input={"id": 7})]
    assert response.stop_reason == "tool_use"
    assert stub.kwargs["system"] == [{"text": "be brief"}]
    assert stub.kwargs["toolConfig"] == {"tools": tools}


def test_bedrock_embedder_shapes_output():
    vectors = BedrockEmbedder(client=StubRuntime(), dimensions=256).embed(["a", "b"])
    assert vectors.shape == (2, 256)


def test_hashing_embedder_is_deterministic_and_lexical():
    embedder = HashingEmbedder()
    a, b, c = embedder.embed(
        ["hydraulic pump failure", "hydraulic pumps failing", "holiday schedule"]
    )
    assert np.allclose(embedder.embed(["hydraulic pump failure"])[0], a)
    assert float(a @ b) > float(a @ c)


def test_cosine_similarity_handles_zero_rows():
    scores = cosine_similarity(np.array([1.0, 0.0]), np.array([[1.0, 0.0], [0.0, 0.0]]))
    assert scores.tolist() == [1.0, 0.0]


def test_fake_chat_replays_and_records():
    fake = FakeChat(["one", "two"])
    assert fake.converse([user_message("a")]).text == "one"
    assert fake.converse([user_message("b")]).text == "two"
    assert len(fake.calls) == 2
    with pytest.raises(AssertionError):
        fake.converse([user_message("c")])


def test_extract_helpers():
    assert extract_code_block("x\n```sql\nSELECT 1\n```", "sql") == "SELECT 1"
    assert extract_json('Sure! {"route": "parts"} hope that helps') == {"route": "parts"}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_tool_results_message_format():
    message = tool_results_message([("t1", {"ok": True}, False), ("t2", "boom", True)])
    first, second = message["content"]
    assert first["toolResult"]["content"] == [{"json": {"ok": True}}]
    assert second["toolResult"]["status"] == "error"
