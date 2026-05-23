"""Wrap any LLM call with automatic verification + optional self-correction.

Use case: drop into existing OpenAI / Anthropic calls without rewriting the app.

    from oracle import verified_call

    response = verified_call(
        client=Anthropic(),
        verifier=oracle,
        messages=[...],
        model="claude-opus-4-7",
        retry_on_hallucination=True,
        max_retries=2,
    )
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from .types import VerifiedResponse

if TYPE_CHECKING:
    from anthropic import Anthropic
    from .verifier import Oracle

logger = logging.getLogger("oracle.wrap")


_CORRECTION_PROMPT = """Your previous response contained verifiable errors:

{errors}

Please reply again with these corrections applied. Be precise — only revise the incorrect claims; keep correct content unchanged.

Original question:
{question}"""


def verified_call(
    client: "Anthropic",
    verifier: "Oracle",
    messages: list[dict[str, Any]],
    model: str = "claude-opus-4-7",
    context: list[str] | str | None = None,
    retry_on_hallucination: bool = False,
    max_retries: int = 2,
    confidence_threshold: float = 0.7,
    **kwargs: Any,
) -> tuple[str, VerifiedResponse]:
    """Call the Anthropic API and verify the response.

    Returns (final_text, VerifiedResponse). If `retry_on_hallucination=True`,
    re-prompts the model with the verifier's feedback up to `max_retries` times.
    """
    attempt = 0
    last_response: VerifiedResponse | None = None
    current_messages = list(messages)
    original_question = current_messages[-1]["content"] if current_messages else ""

    while attempt <= max_retries:
        response = client.messages.create(
            model=model,
            messages=current_messages,
            max_tokens=kwargs.pop("max_tokens", 4096),
            **kwargs,
        )
        text = "".join(
            getattr(b, "text", "") for b in response.content
            if getattr(b, "type", None) == "text"
        )

        verified = verifier.verify(text, context=context)
        last_response = verified

        logger.info(
            f"Attempt {attempt + 1}: confidence={verified.confidence:.2f}, "
            f"hallucinations={len(verified.incorrect_claims)}"
        )

        if verified.is_trustworthy or verified.confidence >= confidence_threshold:
            return text, verified

        if not retry_on_hallucination or attempt >= max_retries:
            return text, verified

        # Build correction prompt and retry
        errors_text = "\n".join(
            f"  - Claim: {r.claim.text}\n    Issue: {r.evidence}"
            + (f"\n    Correction: {r.correction}" if r.correction else "")
            for r in verified.incorrect_claims
        )
        current_messages = list(messages) + [
            {"role": "assistant", "content": text},
            {
                "role": "user",
                "content": _CORRECTION_PROMPT.format(
                    errors=errors_text, question=original_question,
                ),
            },
        ]
        attempt += 1

    return text, last_response  # type: ignore
