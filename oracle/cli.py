"""oracle CLI — verify LLM outputs from the command line.

Usage:
    echo "Python was created in 1995. And 2+2=5." | oracle verify
    oracle verify --file response.txt --context source.pdf.txt
    oracle verify --text "Some claim" --strict
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="oracle",
        description="Verify LLM outputs for hallucinations using Claude Opus 4.7",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("verify", help="Verify an LLM output")
    v.add_argument("--text", help="The LLM output to verify")
    v.add_argument("--file", type=Path, help="Read LLM output from file")
    v.add_argument(
        "--context", type=Path, action="append", default=[],
        help="Context file (repeatable)",
    )
    v.add_argument(
        "--mode", choices=["auto", "rag", "code", "math", "agent"], default="auto",
    )
    v.add_argument("--json", action="store_true", help="Output JSON")
    v.add_argument(
        "--strict", action="store_true",
        help="Exit non-zero if any hallucination found",
    )
    v.add_argument(
        "--model", default=os.getenv("ORACLE_MODEL", "claude-opus-4-7"),
    )
    v.add_argument(
        "--no-llm", action="store_true",
        help="Skip Anthropic API (regex/code/math only — fast, no API key needed)",
    )

    args = parser.parse_args(argv)

    if args.cmd == "verify":
        return _cmd_verify(args)
    return 1


def _cmd_verify(args: argparse.Namespace) -> int:
    # Resolve input
    if args.text:
        text = args.text
    elif args.file:
        text = args.file.read_text()
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        print("ERROR: pass --text, --file, or pipe input via stdin", file=sys.stderr)
        return 2

    # Load context
    context = [p.read_text() for p in args.context] if args.context else None

    # Build Oracle
    from .verifier import Oracle
    client = None
    if not args.no_llm:
        try:
            from anthropic import Anthropic
            client = Anthropic()
        except ImportError:
            print("WARN: anthropic SDK not installed; falling back to --no-llm mode", file=sys.stderr)
        except Exception as e:
            print(f"WARN: could not init Anthropic client ({e}); falling back to --no-llm", file=sys.stderr)

    oracle = Oracle(client=client, model=args.model)
    result = oracle.verify(text, context=context, mode=args.mode)

    # Output
    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        _pretty_print(result)

    return 1 if (args.strict and result.has_hallucinations) else 0


def _pretty_print(result) -> None:
    """Pretty terminal output."""
    GREEN, RED, YELLOW, GRAY, BOLD, RESET = (
        "\033[32m", "\033[31m", "\033[33m", "\033[90m", "\033[1m", "\033[0m"
    )
    if not sys.stdout.isatty():
        GREEN = RED = YELLOW = GRAY = BOLD = RESET = ""

    print(f"\n{BOLD}━━━ Oracle Verification Report ━━━{RESET}")
    print(f"Confidence:    {_bar(result.confidence)} {result.confidence:.2f}")
    print(f"Trustworthy:   {GREEN if result.is_trustworthy else RED}{result.is_trustworthy}{RESET}")
    print(f"Summary:       {result.summary}\n")

    if not result.claims:
        print(f"{GRAY}(no claims extracted){RESET}")
        return

    print(f"{BOLD}Claims:{RESET}")
    for i, c in enumerate(result.claims, 1):
        if c.verdict.value == "correct":
            sym, color = "✓", GREEN
        elif c.verdict.value == "incorrect":
            sym, color = "✗", RED
        elif c.verdict.value == "uncertain":
            sym, color = "?", YELLOW
        else:
            sym, color = "•", GRAY
        truncated = c.claim.text.replace("\n", " ")[:80]
        print(f"  {color}{sym}{RESET} [{c.claim.type.value:8}] {truncated}")
        print(f"      {GRAY}{c.evidence[:200]}{RESET}")
        if c.correction:
            print(f"      {YELLOW}→ Correction: {c.correction[:200]}{RESET}")
    print()


def _bar(score: float, width: int = 20) -> str:
    filled = int(score * width)
    return "[" + "█" * filled + "·" * (width - filled) + "]"


if __name__ == "__main__":
    sys.exit(main())
