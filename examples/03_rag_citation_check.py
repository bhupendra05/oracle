"""Example: catch a RAG bot that fabricates citations.

This is the killer use case — the verifier proves the bot is quoting things
that DO NOT EXIST in the source document.
"""
from oracle import Oracle

source_doc = """
Python is a high-level, interpreted programming language created by Guido van Rossum
and first released in 1991. The language emphasizes code readability with its use of
significant indentation. Python is dynamically typed and garbage-collected.

Major versions: Python 2.0 was released in 2000. Python 3.0 was released in 2008
and is not backwards-compatible with Python 2.

The latest Python release is Python 3.12.
"""

# Imagine a RAG bot returned this — note the fabricated quote at the end.
llm_output = '''
According to the document, "Python is a high-level, interpreted programming language
created by Guido van Rossum and first released in 1991."

The document also states that "Python was specifically designed to compete with
Java in enterprise environments." It mentions Python 3.0 was released in 2008.
'''

oracle = Oracle(client=None)  # citation verifier doesn't need a client
result = oracle.verify(llm_output, context=source_doc, mode="rag")

print(f"Trustworthy: {result.is_trustworthy}")
print(f"Summary: {result.summary}\n")

for r in result.claims:
    sym = {"correct": "✓", "incorrect": "✗", "uncertain": "?", "unverifiable": "•"}[r.verdict.value]
    print(f"  {sym} [{r.claim.type.value}] {r.claim.text[:80]}")
    print(f"      {r.evidence[:200]}\n")
