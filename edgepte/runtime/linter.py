"""AST-based linting and repair for Python tool calls."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any


FORBIDDEN_IMPORT_ROOTS = {
    "os",
    "pathlib",
    "requests",
    "shutil",
    "socket",
    "subprocess",
    "sys",
    "urllib",
}


@dataclass
class LintResult:
    """Result of linting and optional repair."""

    ok: bool
    code: str
    original_code: str
    repaired: bool = False
    rejected: bool = False
    has_print: bool = False
    parse_error: str | None = None
    repair_reason: str | None = None
    violations: list[str] = field(default_factory=list)

    def to_metrics(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "repaired": self.repaired,
            "rejected": self.rejected,
            "has_print": self.has_print,
            "parse_error": self.parse_error,
            "repair_reason": self.repair_reason,
            "violations": self.violations,
            "original_code_chars": len(self.original_code),
            "final_code_chars": len(self.code),
        }


class _PrintDetector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.has_print = False

    def visit_Call(self, node: ast.Call) -> Any:
        func = node.func
        if isinstance(func, ast.Name) and func.id == "print":
            self.has_print = True
        elif isinstance(func, ast.Attribute) and func.attr == "print":
            self.has_print = True
        self.generic_visit(node)


class _ImportGuard(ast.NodeVisitor):
    def __init__(self) -> None:
        self.violations: list[str] = []

    def visit_Import(self, node: ast.Import) -> Any:
        for alias in node.names:
            root = alias.name.split(".", 1)[0]
            if root in FORBIDDEN_IMPORT_ROOTS:
                self.violations.append(f"forbidden import: {alias.name}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> Any:
        root = (node.module or "").split(".", 1)[0]
        if root in FORBIDDEN_IMPORT_ROOTS:
            self.violations.append(f"forbidden import-from: {node.module}")
        self.generic_visit(node)


def has_visible_print(tree: ast.AST) -> bool:
    detector = _PrintDetector()
    detector.visit(tree)
    return detector.has_print


def import_violations(tree: ast.AST) -> list[str]:
    guard = _ImportGuard()
    guard.visit(tree)
    return guard.violations


def _target_source(code: str, target: ast.AST) -> str | None:
    if isinstance(target, ast.Name):
        return target.id
    return ast.get_source_segment(code, target)


def repair_no_print(code: str, tree: ast.Module | None = None) -> tuple[str, str]:
    """Inject a visible print for common no-output code shapes."""
    tree = tree or ast.parse(code)
    if not tree.body:
        return "print(None)", "empty code"

    last = tree.body[-1]
    expression = None
    reason = "locals summary"
    if isinstance(last, ast.Expr):
        expression = ast.get_source_segment(code, last.value)
        reason = "wrapped last expression in print"
    elif isinstance(last, ast.Assign) and last.targets:
        expression = _target_source(code, last.targets[0])
        reason = "printed last assignment target"
    elif isinstance(last, ast.AnnAssign) and last.target:
        expression = _target_source(code, last.target)
        reason = "printed last annotated assignment target"
    elif isinstance(last, ast.AugAssign):
        expression = _target_source(code, last.target)
        reason = "printed last augmented assignment target"

    if not expression:
        expression = "{k: v for k, v in locals().items() if not k.startswith('_')}"
    return code.rstrip() + f"\nprint({expression})", reason


def lint_python_tool_code(
    code: str,
    mode: str = "off",
    reject_forbidden_imports: bool = False,
) -> LintResult:
    """Lint and optionally repair Python tool code.

    Modes:
      - off: do not parse or modify.
      - observe: parse and report, but do not modify.
      - repair: repair no-print code when safe.
      - reject: reject parse errors, forbidden imports, and no-print code.
    """
    mode = (mode or "off").lower()
    if mode == "off":
        return LintResult(ok=True, code=code, original_code=code)

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return LintResult(
            ok=mode not in {"reject", "repair"},
            code=code,
            original_code=code,
            rejected=mode == "reject",
            parse_error=f"{exc.__class__.__name__}: {exc}",
            violations=["syntax_error"],
        )

    violations = import_violations(tree) if reject_forbidden_imports else []
    has_print = has_visible_print(tree)

    if violations and mode == "reject":
        return LintResult(
            ok=False,
            code=code,
            original_code=code,
            rejected=True,
            has_print=has_print,
            violations=violations,
        )

    if has_print:
        return LintResult(
            ok=True,
            code=code,
            original_code=code,
            has_print=True,
            violations=violations,
        )

    if mode == "repair":
        repaired_code, reason = repair_no_print(code, tree)
        return LintResult(
            ok=True,
            code=repaired_code,
            original_code=code,
            repaired=True,
            has_print=False,
            repair_reason=reason,
            violations=violations,
        )

    if mode == "reject":
        return LintResult(
            ok=False,
            code=code,
            original_code=code,
            rejected=True,
            has_print=False,
            repair_reason="missing visible print",
            violations=violations + ["missing_print"],
        )

    return LintResult(
        ok=True,
        code=code,
        original_code=code,
        has_print=False,
        violations=violations,
    )
