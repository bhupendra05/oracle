"""oracle — Catch LLM hallucinations before your users do.

Quick start:
    >>> from anthropic import Anthropic
    >>> from oracle import Oracle
    >>> oracle = Oracle(client=Anthropic())
    >>> result = oracle.verify(llm_output, context=source_docs)
    >>> if result.has_hallucinations:
    ...     for c in result.incorrect_claims:
    ...         print(c.claim.text, "→", c.correction)
"""
from .types import (
    Claim, ClaimType, VerificationResult, VerifiedResponse, Verdict,
)
from .verifier import Oracle
from .wrap import verified_call

__version__ = "0.1.0"
__all__ = [
    "Oracle",
    "verified_call",
    "Claim", "ClaimType", "Verdict",
    "VerificationResult", "VerifiedResponse",
]
