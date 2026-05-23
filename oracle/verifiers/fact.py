"""Fact claim verifier — uses Opus 4.7's deep reasoning to detect hallucinations.

This is the verifier that benefits MOST from Opus 4.7. The model is asked to:
1. Reason step-by-step about the claim
2. Consider counter-evidence and edge cases
3. Issue a calibrated confidence score
4. Provide a correction if wrong

Opus 4.7's reasoning depth produces meaningfully more accurate verdicts than
smaller models on multi-fact and reasoning-chain claims.
"""
from __future__ import annotations

import json
import re
import time
from typing import TYPE_CHECKING

from ..types import Claim, VerificationResult, Verdict

if TYPE_CHECKING:
    from anthropic import Anthropic


_VERIFY_PROMPT = """You are a rigorous fact-checker. Verify whether the following claim is correct.

CLAIM:
"{claim}"

{context_section}

INSTRUCTIONS:
1. Reason step-by-step before judging. Consider:
   - Is the claim precise enough to be falsifiable?
   - What would make it true? What would make it false?
   - Are there counter-examples or edge cases?
   - What is the most-likely source of error if the claim is wrong?
2. Issue ONE of: CORRECT, INCORRECT, UNVERIFIABLE, UNCERTAIN
   - CORRECT: claim is true with high confidence
   - INCORRECT: claim contradicts known facts
   - UNVERIFIABLE: claim cannot be checked from available information
   - UNCERTAIN: evidence is mixed or ambiguous
3. Confidence: 0.0 (no idea) to 1.0 (certain)
4. If INCORRECT, provide a CORRECTION — the accurate version of the claim.

Return ONLY this JSON (no other text):
{{
  "reasoning": "<your step-by-step reasoning, 2-5 sentences>",
  "verdict": "<CORRECT|INCORRECT|UNVERIFIABLE|UNCERTAIN>",
  "confidence": <0.0-1.0>,
  "correction": "<the correct claim, or null if not applicable>"
}}"""


class FactVerifier:
    """Verify factual / logical claims using Opus 4.7's deep reasoning."""

    def __init__(
        self,
        client: "Anthropic",
        model: str = "claude-opus-4-7",
        context_documents: list[str] | None = None,
        max_thinking_tokens: int = 8000,
    ):
        self.client = client
        self.model = model
        self.context_documents = context_documents or []
        self.max_thinking_tokens = max_thinking_tokens

    def add_context(self, doc: str) -> None:
        self.context_documents.append(doc)

    def verify(self, claim: Claim) -> VerificationResult:
        start = time.perf_counter()

        context_section = ""
        if self.context_documents:
            joined = "\n\n---\n\n".join(self.context_documents)[:50_000]
            context_section = f"GROUNDING CONTEXT (the only authoritative source for this verification):\n{joined}\n"

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                thinking={"type": "enabled", "budget_tokens": self.max_thinking_tokens},
                messages=[{
                    "role": "user",
                    "content": _VERIFY_PROMPT.format(
                        claim=claim.text,
                        context_section=context_section,
                    ),
                }],
            )
        except Exception as e:
            return VerificationResult(
                claim=claim, verdict=Verdict.UNVERIFIABLE, confidence=0.0,
                evidence=f"Verifier call failed: {e}",
                runtime_ms=int((time.perf_counter() - start) * 1000),
            )

        # Extract the text block (thinking block is separate)
        text_blocks = [b for b in response.content if getattr(b, "type", None) == "text"]
        raw = text_blocks[0].text if text_blocks else ""  # type: ignore

        parsed = self._parse(raw)
        if parsed is None:
            return VerificationResult(
                claim=claim, verdict=Verdict.UNVERIFIABLE, confidence=0.0,
                evidence=f"Verifier returned unparseable response: {raw[:300]}",
                runtime_ms=int((time.perf_counter() - start) * 1000),
            )

        verdict_str = parsed.get("verdict", "UNVERIFIABLE").upper()
        try:
            verdict = Verdict(verdict_str.lower())
        except ValueError:
            verdict = Verdict.UNVERIFIABLE

        return VerificationResult(
            claim=claim,
            verdict=verdict,
            confidence=float(parsed.get("confidence", 0.5)),
            evidence=parsed.get("reasoning", ""),
            correction=parsed.get("correction") or None,
            runtime_ms=int((time.perf_counter() - start) * 1000),
        )

    @staticmethod
    def _parse(raw: str) -> dict | None:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
