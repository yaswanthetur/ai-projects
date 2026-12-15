from __future__ import annotations

from promptshield.bedrock_guardrail import BedrockGuardrail
from promptshield.guard import Guardrail
from promptshield.injection import (
    HeuristicInjectionDetector,
    HybridInjectionDetector,
    InjectionDetector,
    LLMInjectionClassifier,
)


def build_detector(mode: str) -> InjectionDetector:
    heuristic = HeuristicInjectionDetector()
    if mode == "heuristic":
        return heuristic
    from bedrock_kit import get_chat_model

    classifier = LLMInjectionClassifier(get_chat_model())
    if mode == "llm":
        return classifier
    if mode == "hybrid":
        return HybridInjectionDetector(heuristic, classifier)
    raise ValueError(f"Unknown mode {mode!r}; use heuristic, llm, or hybrid")


def build_guardrail(mode: str = "heuristic") -> Guardrail:
    return Guardrail(injection=build_detector(mode), external=BedrockGuardrail.from_env())
