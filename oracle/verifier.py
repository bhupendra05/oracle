"""Main Oracle verifier — orchestrates claim extraction + per-type verification."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .extractors import ClaimExtractor
from .types import (
    Claim, ClaimType, VerificationResult, VerifiedResponse, Verdict, VerifyMode,
)
from .verifiers import CitationVerifier, CodeVerifier, FactVerifier, MathVerifier

if TYPE_CHECKING:
    from anthropic import Anthropic

logger = logging.getLogger("oracle")


class Oracle:
    """The main entry point — verify any LLM output for hallucinations.

    Example:
        >>> from anthropic import Anthropic
        >>> from oracle import Oracle
        >>> oracle = Oracle(client=Anthropic())
        >>> result = oracle.verify(
        ...     llm_output="Python was created in 1995. Also 2+2=5.",
        ...     mode="auto",
        ... )
        >>> result.has_hallucinations
        True
        >>> for c in result.incorrect_claims:
        ...     print(c.claim.text, "->", c.correction)
    """

    def __init__(
        self,
        client: "Anthropic | None" = None,
        model: str = "claude-opus-4-7",
        code_timeout_seconds: float = 5.0,
        max_thinking_tokens: int = 8000,
    ):
        self.client = client
        self.model = model
        self.extractor = ClaimExtractor(client=client, model=model)
        self.math_v = MathVerifier()
        self.code_v = CodeVerifier(timeout_seconds=code_timeout_seconds)
        self.citation_v = CitationVerifier()
        self.fact_v: FactVerifier | None = (
            FactVerifier(client=client, model=model, max_thinking_tokens=max_thinking_tokens)
            if client is not None else None
        )

    def verify(
        self,
        llm_output: str,
        context: list[str] | str | None = None,
        mode: VerifyMode = "auto",
    ) -> VerifiedResponse:
        """Verify all claims in an LLM output.

        Args:
            llm_output: The raw text produced by the LLM
            context: Source document(s) for grounding (required for `rag` mode)
            mode: 'rag' (require grounding), 'code', 'math', 'agent', or 'auto'
        """
        # Set up context
        if context:
            ctx_list = [context] if isinstance(context, str) else list(context)
            self.citation_v.context_documents = ctx_list
            if self.fact_v is not None:
                self.fact_v.context_documents = ctx_list

        # Extract claims (skip LLM extraction in math/code modes for speed)
        use_llm = mode in ("auto", "rag", "agent") and self.client is not None
        claims = self.extractor.extract(llm_output, use_llm=use_llm)
        logger.info(f"Extracted {len(claims)} claims from output")

        # Verify each claim by type
        results: list[VerificationResult] = []
        for claim in claims:
            try:
                results.append(self._verify_one(claim, mode))
            except Exception as e:
                logger.exception(f"Verifier crashed on claim: {claim.text[:50]}")
                results.append(VerificationResult(
                    claim=claim, verdict=Verdict.UNVERIFIABLE, confidence=0.0,
                    evidence=f"Internal verifier error: {e}",
                ))

        return self._aggregate(llm_output, results)

    # ── Routing ──────────────────────────────────────────────────────────────
    def _verify_one(self, claim: Claim, mode: VerifyMode) -> VerificationResult:
        if claim.type == ClaimType.MATH:
            return self.math_v.verify(claim)
        if claim.type == ClaimType.CODE:
            return self.code_v.verify(claim)
        if claim.type == ClaimType.CITATION:
            return self.citation_v.verify(claim)
        if claim.type in (ClaimType.FACT, ClaimType.LOGIC):
            if self.fact_v is None:
                return VerificationResult(
                    claim=claim, verdict=Verdict.UNVERIFIABLE, confidence=0.0,
                    evidence="No Anthropic client provided — cannot verify fact claims",
                )
            return self.fact_v.verify(claim)
        return VerificationResult(
            claim=claim, verdict=Verdict.UNVERIFIABLE, confidence=0.0,
            evidence=f"No verifier for claim type {claim.type}",
        )

    # ── Aggregation ──────────────────────────────────────────────────────────
    @staticmethod
    def _aggregate(text: str, results: list[VerificationResult]) -> VerifiedResponse:
        incorrect = [r for r in results if r.verdict == Verdict.INCORRECT]

        verifiable = [r for r in results if r.verdict != Verdict.UNVERIFIABLE]
        if not verifiable:
            confidence = 0.5  # no info
        else:
            # Confidence = mean of correct-claim confidences, penalized by incorrect ratio
            correct = [r for r in verifiable if r.verdict == Verdict.CORRECT]
            correct_score = (sum(r.confidence for r in correct) / len(correct)) if correct else 0.0
            incorrect_penalty = len(incorrect) / len(verifiable)
            confidence = max(0.0, correct_score * (1 - incorrect_penalty))

        if not results:
            summary = "No verifiable claims found."
        elif not incorrect:
            summary = f"✓ All {len(verifiable)} verifiable claim(s) check out."
        else:
            issues = ", ".join(f"{r.claim.type.value}" for r in incorrect[:3])
            summary = (
                f"⚠ {len(incorrect)} hallucination(s) detected "
                f"({issues}{'...' if len(incorrect) > 3 else ''}). "
                f"Total claims: {len(results)} ({len(verifiable)} verifiable)."
            )

        return VerifiedResponse(
            text=text,
            confidence=confidence,
            claims=results,
            incorrect_claims=incorrect,
            summary=summary,
        )
