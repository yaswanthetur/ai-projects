"""Optional adapter for Amazon Bedrock Guardrails (``ApplyGuardrail`` API).

Plug it into :class:`promptshield.guard.Guardrail` via ``external=`` to layer managed content
filters, denied topics, and contextual grounding checks on top of the local guards.
"""

from __future__ import annotations

import os
from typing import Any


class BedrockGuardrail:
    def __init__(
        self,
        guardrail_id: str,
        version: str = "DRAFT",
        region: str | None = None,
        client: Any | None = None,
    ):
        self.guardrail_id = guardrail_id
        self.version = version
        if client is None:
            import boto3

            client = boto3.client("bedrock-runtime", region_name=region or os.getenv("AWS_REGION"))
        self.client = client

    def check(self, text: str, source: str) -> str | None:
        """Return a reason string if the guardrail intervened, else ``None``."""
        response = self.client.apply_guardrail(
            guardrailIdentifier=self.guardrail_id,
            guardrailVersion=self.version,
            source=source,
            content=[{"text": {"text": text}}],
        )
        if response.get("action") != "GUARDRAIL_INTERVENED":
            return None
        reasons = []
        for assessment in response.get("assessments", []):
            for policy, details in assessment.items():
                if isinstance(details, dict):
                    reasons.append(policy)
        return f"Bedrock Guardrail intervened ({', '.join(reasons) or 'policy'})"

    @classmethod
    def from_env(cls) -> BedrockGuardrail | None:
        guardrail_id = os.getenv("BEDROCK_GUARDRAIL_ID")
        return (
            cls(guardrail_id, os.getenv("BEDROCK_GUARDRAIL_VERSION", "DRAFT"))
            if guardrail_id
            else None
        )
