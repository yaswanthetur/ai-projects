# bedrock-kit

Small shared library used by every project:

- `BedrockChat`: Bedrock **Converse API** wrapper with tool use, adaptive retries, and token usage.
- `BedrockEmbedder`: **Titan Text Embeddings v2**, parallel requests, normalized vectors.
- `FakeChat` / `HashingEmbedder`: deterministic offline stand-ins for tests and CI.
- `extract_json` / `extract_code_block`: robust parsing of model output.

Select providers with `LLM_PROVIDER=bedrock|fake` and `EMBEDDINGS_PROVIDER=bedrock|hashing`.
