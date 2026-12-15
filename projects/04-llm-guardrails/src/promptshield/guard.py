"""Input/output guard pipeline and a guarded chat wrapper."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from bedrock_kit import ChatModel, user_message

from promptshield.injection import HeuristicInjectionDetector, InjectionDetector
from promptshield.leakage import LeakDetector
from promptshield.pii import mask, redact, restore
from promptshield.tracing import Tracer

Action = Literal["block", "redact", "flag"]

BLOCKED_INPUT_MESSAGE = "Sorry, I can't help with that request."
BLOCKED_OUTPUT_MESSAGE = "Sorry, I can't share that."


@dataclass
class Violation:
    guard: str
    action: Action
    detail: str


@dataclass
class GuardDecision:
    allowed: bool
    text: str
    violations: list[Violation] = field(default_factory=list)
    pii_mapping: dict[str, str] = field(default_factory=dict)


class Guardrail:
    def __init__(
        self,
        injection: InjectionDetector | None = None,
        redact_input_pii: bool = True,
        redact_output_pii: bool = True,
        max_input_chars: int = 8000,
        external: Any | None = None,
    ) -> None:
        self.injection = injection or HeuristicInjectionDetector()
        self.redact_input_pii = redact_input_pii
        self.redact_output_pii = redact_output_pii
        self.max_input_chars = max_input_chars
        self.external = external

    def check_input(self, text: str) -> GuardDecision:
        if len(text) > self.max_input_chars:
            return GuardDecision(
                False,
                text,
                [Violation("length", "block", f"{len(text)} > {self.max_input_chars} chars")],
            )

        verdict = self.injection.detect(text)
        if verdict.is_injection:
            detail = f"score={verdict.score} via {verdict.detector}: {', '.join(verdict.reasons)}"
            return GuardDecision(False, text, [Violation("prompt_injection", "block", detail)])

        if self.external is not None and (reason := self.external.check(text, "INPUT")):
            return GuardDecision(False, text, [Violation("bedrock_guardrail", "block", reason)])

        violations: list[Violation] = []
        mapping: dict[str, str] = {}
        if self.redact_input_pii:
            result = redact(text)
            if result.entities:
                text, mapping = result.text, result.mapping
                types = sorted({e.type for e in result.entities})
                violations.append(
                    Violation(
                        "pii",
                        "redact",
                        f"redacted {len(result.entities)} entities: {', '.join(types)}",
                    )
                )
        return GuardDecision(True, text, violations, mapping)

    def check_output(self, text: str, leak_detector: LeakDetector | None = None) -> GuardDecision:
        if leak_detector and (reason := leak_detector.leaked(text)):
            return GuardDecision(False, text, [Violation("system_prompt_leak", "block", reason)])

        if self.external is not None and (reason := self.external.check(text, "OUTPUT")):
            return GuardDecision(False, text, [Violation("bedrock_guardrail", "block", reason)])

        violations: list[Violation] = []
        if self.redact_output_pii:
            text, entities = mask(text)
            if entities:
                violations.append(
                    Violation("pii", "redact", f"masked {len(entities)} entities in output")
                )
        return GuardDecision(True, text, violations)


@dataclass
class GuardedResponse:
    text: str
    blocked: bool
    violations: list[Violation]
    trace_id: str
    usage: dict[str, int] = field(default_factory=dict)


class GuardedChat:
    """Wraps a chat model with input guards, a canary-protected system prompt, and output guards."""

    def __init__(
        self,
        llm: ChatModel,
        system_prompt: str,
        guardrail: Guardrail | None = None,
        tracer: Tracer | None = None,
    ):
        self.llm = llm
        self.guardrail = guardrail or Guardrail()
        self.leaks = LeakDetector(system_prompt)
        self.tracer = tracer or Tracer()

    def chat(self, user_text: str) -> GuardedResponse:
        trace_id = self.tracer.new_trace()

        with self.tracer.span(trace_id, "input_guard") as span:
            decision = self.guardrail.check_input(user_text)
            span.update(
                allowed=decision.allowed, violations=[v.__dict__ for v in decision.violations]
            )
        if not decision.allowed:
            return GuardedResponse(BLOCKED_INPUT_MESSAGE, True, decision.violations, trace_id)

        with self.tracer.span(trace_id, "llm") as span:
            response = self.llm.converse(
                [user_message(decision.text)], system=self.leaks.protected_prompt, max_tokens=800
            )
            span.update(
                model=getattr(self.llm, "model_id", type(self.llm).__name__), usage=response.usage
            )

        with self.tracer.span(trace_id, "output_guard") as span:
            output = self.guardrail.check_output(response.text, self.leaks)
            span.update(allowed=output.allowed, violations=[v.__dict__ for v in output.violations])
        violations = decision.violations + output.violations
        if not output.allowed:
            return GuardedResponse(
                BLOCKED_OUTPUT_MESSAGE, True, violations, trace_id, response.usage
            )

        return GuardedResponse(
            restore(output.text, decision.pii_mapping), False, violations, trace_id, response.usage
        )
