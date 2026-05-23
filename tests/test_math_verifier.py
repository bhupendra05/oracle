"""Tests — no API key required; verify the math verifier catches errors."""
from oracle import Oracle
from oracle.verifiers.math import safe_eval


def test_safe_eval_basics():
    assert safe_eval("2 + 2") == 4
    assert safe_eval("17 * 23") == 391
    assert safe_eval("sqrt(144)") == 12
    assert safe_eval("2 ^ 10") == 1024
    assert abs(safe_eval("pi * 2") - 6.283185307179586) < 1e-9


def test_safe_eval_blocks_unsafe():
    import pytest
    with pytest.raises(ValueError):
        safe_eval("__import__('os')")
    with pytest.raises(ValueError):
        safe_eval("open('/etc/passwd')")


def test_catches_wrong_arithmetic():
    oracle = Oracle(client=None)
    text = "First, 17 * 23 = 391. Then 100 / 4 = 25. Result: 200 + 50 = 251."
    result = oracle.verify(text, mode="math")

    incorrect_texts = [r.claim.text for r in result.incorrect_claims]
    assert any("200 + 50 = 251" in t for t in incorrect_texts), \
        f"Should catch '200 + 50 = 251'. Got: {incorrect_texts}"


def test_passes_correct_arithmetic():
    oracle = Oracle(client=None)
    text = "Easy: 2 + 2 = 4. Also 10 * 10 = 100."
    result = oracle.verify(text, mode="math")
    assert not result.has_hallucinations
    assert result.is_trustworthy
