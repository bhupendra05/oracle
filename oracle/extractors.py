"""Extract verifiable claims from LLM output using Opus 4.7."""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from .types import Claim, ClaimType

if TYPE_CHECKING:
    from anthropic import Anthropic


# Regex patterns for fast-path claim detection (no LLM call needed)
_PATTERNS = {
    # arithmetic: "2+2=4", "5 * 3 = 15", "sqrt(16) = 4"
    "arithmetic": re.compile(
        r"(\d+(?:\.\d+)?\s*[\+\-\*\/\^%]\s*\d+(?:\.\d+)?(?:\s*[\+\-\*\/\^%]\s*\d+(?:\.\d+)?)*)\s*=\s*(-?\d+(?:\.\d+)?)"
    ),
    # code block: ```python ... ```
    "code_block": re.compile(r"```(\w+)?\n(.*?)```", re.DOTALL),
    # quote: "..." or 'attributed' phrases
    "quote": re.compile(r'"([^"]{20,500})"'),
}


_EXTRACTION_PROMPT = """You are a precision claim extractor. Read the LLM output below and extract every verifiable factual claim it makes.

A "verifiable claim" is a specific assertion that can be checked as true or false. Skip opinions, hedges ("might", "could"), and meta-commentary.

For each claim, classify the type:
- code: claims about what code does, returns, or behavior of programs
- math: arithmetic, equations, numerical computations
- citation: quotes attributed to a source, references to documents
- fact: real-world facts (dates, names, definitions, statistics)
- logic: multi-step reasoning conclusions

Return ONLY valid JSON:
{{"claims": [{{"text": "<exact claim>", "type": "<type>", "context": "<1-sentence surrounding context>"}}, ...]}}

LLM OUTPUT:
---
{text}
---"""


class ClaimExtractor:
    """Extract verifiable claims from text. Uses regex fast-path + Opus 4.7 fallback."""

    def __init__(self, client: "Anthropic | None" = None, model: str = "claude-opus-4-7"):
        self.client = client
        self.model = model

    def extract(self, text: str, use_llm: bool = True) -> list[Claim]:
        claims: list[Claim] = []
        claims.extend(self._regex_extract(text))
        if use_llm and self.client is not None:
            claims.extend(self._llm_extract(text, exclude_spans=[c.span for c in claims]))
        return self._dedupe(claims)

    # ── Regex fast path ──────────────────────────────────────────────────────
    def _regex_extract(self, text: str) -> list[Claim]:
        out: list[Claim] = []

        for m in _PATTERNS["arithmetic"].finditer(text):
            out.append(Claim(
                text=m.group(0),
                type=ClaimType.MATH,
                span=(m.start(), m.end()),
                metadata={"expression": m.group(1).strip(), "asserted_result": m.group(2).strip()},
            ))

        for m in _PATTERNS["code_block"].finditer(text):
            lang = (m.group(1) or "python").lower()
            if lang not in ("python", "py", "javascript", "js", "bash", "sh"):
                continue
            out.append(Claim(
                text=m.group(0),
                type=ClaimType.CODE,
                span=(m.start(), m.end()),
                metadata={"language": lang, "code": m.group(2)},
            ))

        for m in _PATTERNS["quote"].finditer(text):
            out.append(Claim(
                text=m.group(0),
                type=ClaimType.CITATION,
                span=(m.start(), m.end()),
                metadata={"quoted_text": m.group(1)},
            ))

        return out

    # ── LLM extraction (Opus 4.7) ────────────────────────────────────────────
    def _llm_extract(self, text: str, exclude_spans: list[tuple[int, int]]) -> list[Claim]:
        if self.client is None:
            return []

        response = self.client.messages.create(
            model=self.model,
            max_tokens=2000,
            messages=[{"role": "user", "content": _EXTRACTION_PROMPT.format(text=text)}],
        )
        raw = response.content[0].text  # type: ignore

        try:
            json_str = re.search(r"\{.*\}", raw, re.DOTALL)
            if not json_str:
                return []
            data = json.loads(json_str.group(0))
        except json.JSONDecodeError:
            return []

        out: list[Claim] = []
        for item in data.get("claims", []):
            claim_text = item.get("text", "")
            if not claim_text:
                continue
            # Find span in original
            idx = text.find(claim_text)
            span = (idx, idx + len(claim_text)) if idx >= 0 else (0, 0)
            if self._overlaps(span, exclude_spans):
                continue
            try:
                ctype = ClaimType(item.get("type", "fact"))
            except ValueError:
                ctype = ClaimType.FACT
            out.append(Claim(
                text=claim_text,
                type=ctype,
                span=span,
                context=item.get("context"),
            ))
        return out

    @staticmethod
    def _overlaps(span: tuple[int, int], existing: list[tuple[int, int]]) -> bool:
        s, e = span
        return any(not (e <= a or s >= b) for a, b in existing)

    @staticmethod
    def _dedupe(claims: list[Claim]) -> list[Claim]:
        seen: set[str] = set()
        out: list[Claim] = []
        for c in claims:
            key = f"{c.type.value}:{c.text[:100]}"
            if key in seen:
                continue
            seen.add(key)
            out.append(c)
        return out
