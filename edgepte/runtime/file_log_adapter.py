"""Typed file/log/code sidecar: runtime-owned execution over structured artifacts.

The adapter recognizes a request from the artifact it carries and grounds the request's
arguments in that artifact, rather than matching the wording of a workload generator.
The artifact type comes from the fenced block's language tag (or, when the tag is
missing, from the block's shape), which fixes the operation class: an error count over a
log, a filtered sum over JSON records, a grouped extremum over CSV rows, a key lookup in
a config, or the output of a deterministic snippet. The arguments are then resolved by
matching tokens of the question against values that actually occur in the artifact: a
service name that appears in the log lines, a region value that appears in the records,
a column header that appears in the CSV, a section and key that appear in the config.
An argument the artifact cannot ground fails closed, so an unrecognized request falls
through to ordinary tool use rather than guessing.

Coverage on paraphrased requests is measured by ``scripts/check_filelog_paraphrase.py``.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import re
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class FileLogAdapterResult:
    ok: bool
    stdout: str
    operation: str
    latency_s: float
    rows_scanned: int = 0
    error: str = ""

    def to_metrics(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "operation": self.operation,
            "latency_s": self.latency_s,
            "rows_scanned": self.rows_scanned,
            "error": self.error,
        }


_FENCE = re.compile(r"```([A-Za-z0-9_+.-]*)[ \t]*\n(.*?)```", re.DOTALL)

_LANG_TO_CATEGORY = {
    "log": "log_error_count", "logs": "log_error_count", "text": None, "txt": None, "": None,
    "json": "json_filtered_sum", "jsonl": "json_filtered_sum",
    "csv": "csv_group_top", "tsv": "csv_group_top",
    "toml": "config_lookup", "ini": "config_lookup", "cfg": "config_lookup", "conf": "config_lookup",
    "python": "code_output", "py": "code_output", "python3": "code_output",
}


def _artifact(problem: str) -> tuple[str, str] | None:
    """The first fenced block as (language tag, body); the tag may be empty."""
    m = _FENCE.search(problem)
    if not m:
        return None
    return m.group(1).lower(), m.group(2).strip()


def _sniff(body: str) -> str | None:
    """Recover the artifact type from its shape when the fence carries no usable tag."""
    stripped = body.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, (list, dict)):
            return "json_filtered_sum"
    except Exception:
        pass
    lines = [l for l in stripped.splitlines() if l.strip()]
    if sum(1 for l in lines if re.search(r"\blevel=\w+", l) and re.search(r"\bservice=\S+", l)) >= max(2, len(lines) // 2):
        return "log_error_count"
    if re.search(r"^\s*\[[\w.\-]+\]\s*$", stripped, re.MULTILINE) and re.search(r"^\s*\w+\s*=", stripped, re.MULTILINE):
        return "config_lookup"
    if re.search(r"^\s*(def |print\s*\(|for |import )", stripped, re.MULTILINE):
        return "code_output"
    if len(lines) >= 2 and lines[0].count(",") >= 1 and all(l.count(",") == lines[0].count(",") for l in lines[:5]):
        return "csv_group_top"
    return None


def _question(problem: str) -> str:
    m = _FENCE.search(problem)
    return (problem[: m.start()] + " " + problem[m.end():]) if m else problem


def _mentioned(question: str, candidates) -> list[str]:
    """Candidates that occur in the question as whole tokens, longest first."""
    q = question.lower()
    hits = {c for c in candidates if c and re.search(r"(?<![\w-])" + re.escape(str(c).lower()) + r"(?![\w-])", q)}
    # A dotted name subsumes its leaf: "[service.worker]" mentions service.worker, not worker.
    hits = {h for h in hits if not any(o != h and str(o).lower().endswith("." + str(h).lower()) for o in hits)}
    return sorted(hits, key=lambda c: (-len(str(c)), str(c)))


def _log_error_count(problem: str) -> tuple[str, int]:
    art = _artifact(problem)
    if not art:
        raise ValueError("missing fenced block")
    lines = [l for l in art[1].splitlines() if l.strip()]
    q = _question(problem)
    services = {m.group(1) for l in lines for m in [re.search(r"\bservice=(\S+)", l)] if m}
    levels = {m.group(1) for l in lines for m in [re.search(r"\blevel=(\w+)", l)] if m}
    target = _mentioned(q, services)
    if len(target) != 1:
        raise ValueError(f"cannot ground the service in the log (mentioned: {target})")
    level_hits = _mentioned(q, levels) or (["ERROR"] if re.search(r"\berrors?\b", q, re.I) else [])
    if len(level_hits) != 1:
        raise ValueError(f"cannot ground the level in the log (mentioned: {level_hits})")
    service, level = target[0], level_hits[0]
    count = sum(1 for l in lines if re.search(rf"\bservice={re.escape(service)}(?!\S)", l)
                and re.search(rf"\blevel={re.escape(level)}(?!\S)", l))
    return str(count), len(lines)


def _json_filtered_sum(problem: str) -> tuple[str, int]:
    art = _artifact(problem)
    if not art:
        raise ValueError("missing fenced block")
    records = json.loads(art[1])
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError("JSON artifact is not a list of records")
    q = _question(problem)
    # Ground the filter: a string-valued field whose value the question names. When the
    # question names a field ("region eu"), only that field is a candidate, so a value
    # that happens to be an English word ("compute") cannot be mistaken for a filter.
    filters: dict[str, str] = {}
    string_fields = {k for r in records for k, v in r.items() if isinstance(v, str)}
    named = set(_mentioned(q, string_fields))
    for candidates in ([named] if named else []) + [string_fields]:
        for field in candidates:
            hit = _mentioned(q, {r.get(field) for r in records if isinstance(r.get(field), str)})
            if len(hit) == 1:
                filters[field] = hit[0]
        if filters:
            break
    if not filters:
        raise ValueError("cannot ground a filter value in the records")
    exclude_refunded = bool(re.search(r"refund", q, re.I)) and any("refunded" in r for r in records)
    if "units" not in records[0] or "unit_cost" not in records[0]:
        raise ValueError("records lack units/unit_cost")
    total = sum(int(r["units"]) * int(r["unit_cost"]) for r in records
                if all(r.get(f) == v for f, v in filters.items())
                and not (exclude_refunded and r.get("refunded")))
    return str(total), len(records)


def _csv_group_top(problem: str) -> tuple[str, int]:
    art = _artifact(problem)
    if not art:
        raise ValueError("missing fenced block")
    rows = list(csv.DictReader(io.StringIO(art[1])))
    if not rows:
        raise ValueError("empty CSV")
    q = _question(problem)
    headers = list(rows[0].keys())
    numeric = [h for h in headers if all(re.fullmatch(r"-?\d+(\.\d+)?", (r.get(h) or "").strip()) for r in rows)]
    textual = [h for h in headers if h not in numeric]
    group_hits = _mentioned(q, textual)
    value_hits = _mentioned(q, numeric)
    group = group_hits[0] if len(group_hits) == 1 else (textual[0] if len(textual) == 1 else None)
    value = value_hits[0] if len(value_hits) == 1 else None
    if group is None or value is None:
        raise ValueError(f"cannot ground group/value columns (group={group_hits}, value={value_hits})")
    if re.search(r"\b(smallest|lowest|fewest|minimum|least)\b", q, re.I):
        sign = 1
    elif re.search(r"\b(largest|highest|most|maximum|greatest|top|biggest)\b", q, re.I):
        sign = -1
    else:
        raise ValueError("cannot ground the extremum direction")
    totals: dict[str, float] = {}
    for r in rows:
        totals[r[group]] = totals.get(r[group], 0) + float(r[value])
    best = sorted(totals.items(), key=lambda kv: (sign * kv[1], kv[0]))[0][0]
    return best, len(rows)


def _config_lookup(problem: str) -> tuple[str, int]:
    art = _artifact(problem)
    if not art:
        raise ValueError("missing fenced block")
    q = _question(problem)
    sections: dict[str, dict[str, str]] = {}
    current = None
    rows = 0
    for raw in art[1].splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        rows += 1
        sec = re.match(r"\[([\w.\-]+)\]", line)
        if sec:
            current = sec.group(1)
            sections.setdefault(current, {})
            continue
        if "=" in line and current is not None:
            k, v = line.split("=", 1)
            sections[current][k.strip()] = v.strip()
    keys = {k for s in sections.values() for k in s}
    key_hits = _mentioned(q, keys)
    # Sections may be dotted ("service.api"); match on the last component too.
    leaf = {s.split(".")[-1]: s for s in sections}
    sec_hits = _mentioned(q, set(sections) | set(leaf))
    if len(key_hits) != 1 or len(sec_hits) != 1:
        raise ValueError(f"cannot ground key/section (key={key_hits}, section={sec_hits})")
    section = leaf.get(sec_hits[0], sec_hits[0])
    if key_hits[0] not in sections.get(section, {}):
        raise ValueError("key not present in the named section")
    return sections[section][key_hits[0]], rows


def _code_output(problem: str) -> tuple[str, int]:
    art = _artifact(problem)
    if not art:
        raise ValueError("missing fenced block")
    code = art[1]
    # The workload is generated by our script and contains no imports. Keep the
    # namespace tiny to make this a bounded sidecar rather than a general sandbox.
    namespace: dict[str, Any] = {"__builtins__": {"range": range, "print": print, "len": len, "abs": abs}}
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        exec(code, namespace, namespace)
    lines = [line.strip() for line in stdout.getvalue().splitlines() if line.strip()]
    if not lines:
        raise ValueError("code produced no stdout")
    return lines[-1], len(code.splitlines())


def _boxed(value: Any) -> str:
    return f"\\boxed{{{value}}}"


# Question-only fallback, used when the request carries no fenced artifact at all.
_CATEGORY_PATTERNS: tuple[tuple[str, str], ...] = (
    ("log_error_count", r"\blog\b|\blogs\b|log output|log excerpt"),
    ("json_filtered_sum", r"\bjson\b"),
    ("csv_group_top", r"\bcsv\b|comma-separated|spreadsheet"),
    ("config_lookup", r"\bconfig(?:uration)?\b|settings file|\btoml\b|\bini\b"),
    ("code_output", r"\bpython\b|\bsnippet\b|\bprogram\b|\bcode\b"),
)


def infer_category(problem: str) -> str | None:
    """Recover the operation class from the artifact the request carries.

    The fence tag decides when it is informative; an untagged block is sniffed from its
    shape; a request with no artifact falls back to the question's own words. Returns
    None when nothing matches, so an unrecognised request falls through to ordinary tool
    use rather than guessing.
    """
    art = _artifact(problem)
    if art:
        lang, body = art
        cat = _LANG_TO_CATEGORY.get(lang, "unknown")
        if cat:
            return cat if cat != "unknown" else _sniff(body)
        return _sniff(body)
    q = problem
    for name, pattern in _CATEGORY_PATTERNS:
        if re.search(pattern, q, re.IGNORECASE):
            return name
    return None


def execute_file_log_query(category: str, problem: str) -> FileLogAdapterResult:
    """Execute a typed file/log workload operation.

    ``category`` is a fallback only: the operation is inferred from ``problem`` so that
    the adapter does not depend on workload metadata. Unknown categories fail closed.
    """

    category = infer_category(problem) or category
    start = time.perf_counter()
    try:
        if category == "log_error_count":
            value, rows = _log_error_count(problem)
        elif category == "json_filtered_sum":
            value, rows = _json_filtered_sum(problem)
        elif category == "csv_group_top":
            value, rows = _csv_group_top(problem)
        elif category == "config_lookup":
            value, rows = _config_lookup(problem)
        elif category == "code_output":
            value, rows = _code_output(problem)
        else:
            raise ValueError(f"unsupported category: {category}")
        return FileLogAdapterResult(
            ok=True,
            stdout=_boxed(value),
            operation=category,
            latency_s=time.perf_counter() - start,
            rows_scanned=rows,
        )
    except Exception as exc:  # pragma: no cover - smoke scripts record failures.
        return FileLogAdapterResult(
            ok=False,
            stdout="",
            operation=category,
            latency_s=time.perf_counter() - start,
            error=str(exc),
        )
