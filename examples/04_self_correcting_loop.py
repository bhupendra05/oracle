"""Example: self-correcting LLM call — re-prompt with verifier feedback.

Pattern: use `verified_call()` to wrap any Anthropic call. If the verifier
catches hallucinations, the model is re-prompted with the specific errors
and asked to revise. Up to `max_retries` cycles.
"""
import os

from anthropic import Anthropic

from oracle import Oracle, verified_call

client = Anthropic()
oracle = Oracle(client=client, model="claude-opus-4-7")

question = "What is 247 * 389? Also, when was the Linux kernel first released?"

text, verification = verified_call(
    client=client,
    verifier=oracle,
    messages=[{"role": "user", "content": question}],
    model="claude-opus-4-7",
    retry_on_hallucination=True,
    max_retries=2,
    confidence_threshold=0.8,
)

print("Final answer:")
print(text)
print()
print(f"Confidence: {verification.confidence:.2f}")
print(f"Hallucinations caught and corrected: {len(verification.incorrect_claims)}")
print(f"Summary: {verification.summary}")
