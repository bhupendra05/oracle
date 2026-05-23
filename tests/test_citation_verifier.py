"""Tests for citation verifier — catches fabricated quotes."""
from oracle import Oracle


SOURCE = """
Python is a high-level, interpreted programming language created by Guido van Rossum
and first released in 1991. It emphasizes code readability with significant indentation.
"""


def test_catches_fabricated_citation():
    text = '''The doc says "Python was designed to replace Java in 2003." It is wrong.'''
    oracle = Oracle(client=None)
    result = oracle.verify(text, context=SOURCE, mode="rag")
    assert result.has_hallucinations, "should catch fabricated citation"


def test_passes_real_citation():
    text = '''The doc says "Python is a high-level, interpreted programming language created by Guido van Rossum".'''
    oracle = Oracle(client=None)
    result = oracle.verify(text, context=SOURCE, mode="rag")
    # at least one claim should be CORRECT
    correct = [r for r in result.claims if r.verdict.value == "correct"]
    assert len(correct) >= 1
