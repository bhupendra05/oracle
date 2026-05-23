"""Example: catch arithmetic hallucinations without any API key."""
from oracle import Oracle

# No client needed for math + code claims
oracle = Oracle(client=None)

llm_output = """
Let me solve this step by step.
First, 17 * 23 = 391.
Then, sqrt(144) = 12.
Adding: 391 + 12 = 405.
Therefore, the final answer is 403.
Bonus: 100 / 4 = 25.
"""

result = oracle.verify(llm_output, mode="math")

print(f"Trustworthy: {result.is_trustworthy}")
print(f"Confidence:  {result.confidence:.2f}")
print(f"Summary:     {result.summary}\n")

for r in result.claims:
    sym = "✓" if r.verdict.value == "correct" else "✗"
    print(f"  {sym} {r.claim.text}  →  {r.evidence}")
    if r.correction:
        print(f"      correction: {r.correction}")
