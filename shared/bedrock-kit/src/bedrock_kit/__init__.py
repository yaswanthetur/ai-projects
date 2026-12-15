"""Shared Amazon Bedrock helpers used by every project in this repo."""

from bedrock_kit.chat import (
    BedrockChat,
    ChatModel,
    ChatResponse,
    ToolCall,
    assistant_message,
    get_chat_model,
    tool_results_message,
    tool_spec,
    user_message,
)
from bedrock_kit.embeddings import (
    BedrockEmbedder,
    Embedder,
    HashingEmbedder,
    cosine_similarity,
    get_embedder,
)
from bedrock_kit.fakes import FakeChat
from bedrock_kit.utils import extract_code_block, extract_json

__all__ = [
    "BedrockChat",
    "BedrockEmbedder",
    "ChatModel",
    "ChatResponse",
    "Embedder",
    "FakeChat",
    "HashingEmbedder",
    "ToolCall",
    "assistant_message",
    "cosine_similarity",
    "extract_code_block",
    "extract_json",
    "get_chat_model",
    "get_embedder",
    "tool_results_message",
    "tool_spec",
    "user_message",
]
