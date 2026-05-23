"""Citation claim verifier — checks quotes against provided context documents."""
from __future__ import annotations

import re
import time
from difflib import SequenceMatcher

from ..types import Claim, VerificationResult, Verdict


def _normalize(text: str) -> str:
    """Lowercase + collapse whitespace + strip punctuation for fuzzy matching."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class CitationVerifier:
    """Verify that quoted text actually appears in the provided context.

    Uses two-stage matching:
    1. Exact substring search (normalized)
    2. Fuzzy match with SequenceMatcher for near-quotes (paraphrased citations)
    """

    EXACT_MATCH_THRESHOLD = 0.95
    FUZZY_MATCH_THRESHOLD = 0.80

    def __init__(self, context_documents: list[str] | None = None):
        self.context_documents = context_documents or []

    def add_context(self, doc: str) -> None:
        self.context_documents.append(doc)

    def verify(self, claim: Claim) -> VerificationResult:
        start = time.perf_counter()
        quoted = claim.metadata.get("quoted_text", "")

        if not self.context_documents:
            return VerificationResult(
                claim=claim, verdict=Verdict.UNVERIFIABLE, confidence=0.0,
                evidence="No context documents provided to verify against",
                runtime_ms=int((time.perf_counter() - start) * 1000),
            )

        if len(quoted.strip()) < 20:
            return VerificationResult(
                claim=claim, verdict=Verdict.UNVERIFIABLE, confidence=0.0,
                evidence="Quoted text too short to verify (< 20 chars)",
                runtime_ms=int((time.perf_counter() - start) * 1000),
            )

        quoted_norm = _normalize(quoted)

        # Stage 1: exact substring
        for doc in self.context_documents:
            if quoted_norm in _normalize(doc):
                return VerificationResult(
                    claim=claim, verdict=Verdict.CORRECT, confidence=0.95,
                    evidence=f"Exact quote found in context (length: {len(quoted)} chars)",
                    runtime_ms=int((time.perf_counter() - start) * 1000),
                )

        # Stage 2: fuzzy windowed match
        best_score, best_match = self._fuzzy_match(quoted_norm)

        if best_score >= self.EXACT_MATCH_THRESHOLD:
            return VerificationResult(
                claim=claim, verdict=Verdict.CORRECT, confidence=best_score,
                evidence=f"Near-exact match (similarity={best_score:.2f}):\n  Source: {best_match[:200]}",
                runtime_ms=int((time.perf_counter() - start) * 1000),
            )

        if best_score >= self.FUZZY_MATCH_THRESHOLD:
            return VerificationResult(
                claim=claim, verdict=Verdict.UNCERTAIN, confidence=best_score,
                evidence=f"Paraphrased match (similarity={best_score:.2f}):\n  Source: {best_match[:200]}",
                runtime_ms=int((time.perf_counter() - start) * 1000),
            )

        return VerificationResult(
            claim=claim, verdict=Verdict.INCORRECT, confidence=1.0 - best_score,
            evidence=f"Quote NOT found in any context document (best match score: {best_score:.2f}). "
                     f"This appears to be a hallucinated citation.",
            correction=None,
            runtime_ms=int((time.perf_counter() - start) * 1000),
        )

    def _fuzzy_match(self, quoted_norm: str) -> tuple[float, str]:
        """Slide a window over each doc looking for the best match."""
        best_score = 0.0
        best_snippet = ""
        window_size = len(quoted_norm)
        step = max(1, window_size // 4)

        for doc in self.context_documents:
            doc_norm = _normalize(doc)
            if window_size > len(doc_norm):
                score = SequenceMatcher(None, quoted_norm, doc_norm).ratio()
                if score > best_score:
                    best_score, best_snippet = score, doc[:500]
                continue

            for i in range(0, len(doc_norm) - window_size + 1, step):
                window = doc_norm[i:i + window_size]
                score = SequenceMatcher(None, quoted_norm, window).ratio()
                if score > best_score:
                    best_score, best_snippet = score, doc[i:i + window_size + 100]
                if score >= 0.99:
                    return best_score, best_snippet

        return best_score, best_snippet
