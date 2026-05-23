"""Type definitions for oracle verification results."""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class ClaimType(str, Enum):
    CODE     = "code"      # "this code returns X" / "this function does Y"
    MATH     = "math"      # "2+2=4" / "sqrt(16)=4"
    CITATION = "citation"  # "the document says X" / "according to source Y"
    FACT     = "fact"      # "Python was created in 1991"
    LOGIC    = "logic"     # multi-step reasoning conclusions


class Verdict(str, Enum):
    CORRECT     = "correct"
    INCORRECT   = "incorrect"
    UNVERIFIABLE = "unverifiable"
    UNCERTAIN   = "uncertain"


class Claim(BaseModel):
    """A single verifiable claim extracted from LLM output."""
    text:        str = Field(description="The exact claim as stated")
    type:        ClaimType
    span:        tuple[int, int] = Field(description="(start, end) char offsets in source")
    context:     Optional[str] = Field(default=None, description="Surrounding text for context")
    metadata:    dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Result of verifying a single claim."""
    claim:       Claim
    verdict:     Verdict
    confidence:  float = Field(ge=0.0, le=1.0)
    evidence:    str = Field(description="Why we reached this verdict")
    correction:  Optional[str] = Field(default=None, description="The correct version, if known")
    runtime_ms:  int = 0


class VerifiedResponse(BaseModel):
    """Final result returned to the caller."""
    text:              str = Field(description="Original LLM output")
    confidence:        float = Field(ge=0.0, le=1.0, description="Overall confidence")
    claims:            list[VerificationResult]
    incorrect_claims:  list[VerificationResult] = Field(default_factory=list)
    summary:           str = Field(description="Human-readable verification summary")

    @property
    def is_trustworthy(self) -> bool:
        """True if no incorrect claims and confidence above threshold."""
        return len(self.incorrect_claims) == 0 and self.confidence >= 0.7

    @property
    def has_hallucinations(self) -> bool:
        return len(self.incorrect_claims) > 0


VerifyMode = Literal["rag", "code", "math", "agent", "auto"]
