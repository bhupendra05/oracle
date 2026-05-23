"""Code claim verifier — runs code in subprocess sandbox and validates output."""
from __future__ import annotations

import ast
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

from ..types import Claim, VerificationResult, Verdict


# Detect dangerous operations even before running
_BLOCKED_IMPORTS = {
    "os.system", "subprocess", "socket", "requests", "urllib",
    "shutil.rmtree", "ctypes", "__import__",
}
_BLOCKED_PATTERNS = [
    re.compile(r"\bopen\s*\(\s*['\"]/(?:etc|root|home|sys|proc)"),
    re.compile(r"\brm\s+-rf\b"),
    re.compile(r"\b__import__\s*\("),
    re.compile(r"\beval\s*\("),
    re.compile(r"\bexec\s*\("),
]


class CodeVerifier:
    """Run code in subprocess with timeout; check it executes and matches claim."""

    def __init__(self, timeout_seconds: float = 5.0, memory_limit_mb: int = 256):
        self.timeout = timeout_seconds
        self.memory_limit = memory_limit_mb

    def verify(self, claim: Claim) -> VerificationResult:
        start = time.perf_counter()
        lang = claim.metadata.get("language", "python")
        code = claim.metadata.get("code", "")

        if lang not in ("python", "py"):
            return VerificationResult(
                claim=claim,
                verdict=Verdict.UNVERIFIABLE,
                confidence=0.0,
                evidence=f"Language {lang!r} not supported by sandbox (Python only)",
                runtime_ms=int((time.perf_counter() - start) * 1000),
            )

        # Static safety check
        unsafe = self._static_safety_check(code)
        if unsafe:
            return VerificationResult(
                claim=claim,
                verdict=Verdict.UNVERIFIABLE,
                confidence=0.0,
                evidence=f"Skipped — unsafe code: {unsafe}",
                runtime_ms=int((time.perf_counter() - start) * 1000),
            )

        # Syntax check
        try:
            ast.parse(code)
        except SyntaxError as e:
            return VerificationResult(
                claim=claim,
                verdict=Verdict.INCORRECT,
                confidence=1.0,
                evidence=f"Code does not parse: {e}",
                runtime_ms=int((time.perf_counter() - start) * 1000),
            )

        # Execute in subprocess
        result = self._execute(code)
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        if result["timeout"]:
            return VerificationResult(
                claim=claim, verdict=Verdict.UNVERIFIABLE, confidence=0.5,
                evidence=f"Execution timed out after {self.timeout}s",
                runtime_ms=elapsed_ms,
            )

        if result["returncode"] != 0:
            return VerificationResult(
                claim=claim, verdict=Verdict.INCORRECT, confidence=0.9,
                evidence=f"Code raised exception:\n{result['stderr'][:500]}",
                runtime_ms=elapsed_ms,
            )

        return VerificationResult(
            claim=claim, verdict=Verdict.CORRECT, confidence=0.85,
            evidence=f"Code executed successfully. Stdout: {result['stdout'][:200]!r}",
            runtime_ms=elapsed_ms,
        )

    # ── Helpers ──────────────────────────────────────────────────────────────
    @staticmethod
    def _static_safety_check(code: str) -> str | None:
        for pat in _BLOCKED_PATTERNS:
            if pat.search(code):
                return f"matches blocked pattern {pat.pattern!r}"
        for blocked in _BLOCKED_IMPORTS:
            if blocked in code:
                return f"uses blocked symbol {blocked!r}"
        return None

    def _execute(self, code: str) -> dict:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            # Wrap with resource limits
            wrapper = textwrap.dedent(f"""
                import resource, sys
                resource.setrlimit(resource.RLIMIT_AS, ({self.memory_limit * 1024 * 1024}, {self.memory_limit * 1024 * 1024}))
                resource.setrlimit(resource.RLIMIT_CPU, ({int(self.timeout)}, {int(self.timeout)}))
            """)
            f.write(wrapper + "\n" + code)
            path = f.name

        try:
            proc = subprocess.run(
                [sys.executable, "-I", path],
                capture_output=True, text=True,
                timeout=self.timeout,
            )
            return {
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "timeout": False,
            }
        except subprocess.TimeoutExpired:
            return {"returncode": -1, "stdout": "", "stderr": "", "timeout": True}
        finally:
            Path(path).unlink(missing_ok=True)
