"""Math claim verifier — runs the expression and compares with asserted result."""
from __future__ import annotations

import ast
import math
import operator
import time
from typing import Any

from ..types import Claim, VerificationResult, Verdict

# Safe operators only — no eval()
_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARYOPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_NAMES = {
    "pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf,
    "sqrt": math.sqrt, "log": math.log, "log2": math.log2, "log10": math.log10,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp,
    "abs": abs, "round": round, "floor": math.floor, "ceil": math.ceil,
    "factorial": math.factorial, "gcd": math.gcd, "min": min, "max": max,
}


class SafeMathEvaluator(ast.NodeVisitor):
    """AST-walking evaluator — no eval, no exec, no attribute access."""

    def visit_Expression(self, node: ast.Expression) -> Any:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> Any:
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant: {node.value!r}")

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")
        return op(self.visit(node.left), self.visit(node.right))

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        op = _UNARYOPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")
        return op(self.visit(node.operand))

    def visit_Name(self, node: ast.Name) -> Any:
        if node.id in _NAMES:
            return _NAMES[node.id]
        raise ValueError(f"Unknown name: {node.id}")

    def visit_Call(self, node: ast.Call) -> Any:
        func = self.visit(node.func)
        if not callable(func):
            raise ValueError(f"Not callable: {func!r}")
        args = [self.visit(a) for a in node.args]
        return func(*args)

    def generic_visit(self, node: ast.AST) -> Any:
        raise ValueError(f"Unsupported node: {type(node).__name__}")


def safe_eval(expression: str) -> float | int:
    """Evaluate a math expression safely. Raises ValueError on bad input."""
    expression = expression.replace("^", "**")  # accept caret as power
    tree = ast.parse(expression, mode="eval")
    return SafeMathEvaluator().visit(tree)


class MathVerifier:
    """Verify arithmetic claims by computing them."""

    REL_TOLERANCE = 1e-6
    ABS_TOLERANCE = 1e-9

    def verify(self, claim: Claim) -> VerificationResult:
        start = time.perf_counter()
        expr = claim.metadata.get("expression", "")
        asserted_str = claim.metadata.get("asserted_result", "")

        try:
            computed = safe_eval(expr)
            asserted = float(asserted_str)
            close = math.isclose(
                computed, asserted,
                rel_tol=self.REL_TOLERANCE, abs_tol=self.ABS_TOLERANCE,
            )
            if close:
                return VerificationResult(
                    claim=claim,
                    verdict=Verdict.CORRECT,
                    confidence=1.0,
                    evidence=f"Computed: {expr} = {computed}, matches asserted {asserted}",
                    runtime_ms=int((time.perf_counter() - start) * 1000),
                )
            return VerificationResult(
                claim=claim,
                verdict=Verdict.INCORRECT,
                confidence=1.0,
                evidence=f"Computed: {expr} = {computed}, but claim states {asserted}",
                correction=f"{expr} = {computed}",
                runtime_ms=int((time.perf_counter() - start) * 1000),
            )
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as e:
            return VerificationResult(
                claim=claim,
                verdict=Verdict.UNVERIFIABLE,
                confidence=0.0,
                evidence=f"Could not parse expression: {e}",
                runtime_ms=int((time.perf_counter() - start) * 1000),
            )
