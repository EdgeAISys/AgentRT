"""Runtime-owned payload construction for exact computations.

The parser recognizes a request by the mathematical objects it contains and the
operation words around them, after normalizing notation, rather than by matching a
sentence. A request is first normalized (Unicode super/subscripts, LaTeX macros and
matrix environments, Python-style operators, common English phrasings of powers and
moduli are rewritten to one canonical form), then structured objects are extracted
(matrix literals, fraction terms, binomial terms, summation bounds, recurrence
definitions, integer lists), and finally the operation is decided from the objects
present plus a small lexicon of operation words. The result is a typed plan rendered as
a short Python program; execution still goes through the normal python_tool path, so
the linter, the output guard and the budget accounting remain in effect.

Recognition fails closed: when the objects do not determine one operation, the parser
returns None and the request falls through to ordinary admission. Coverage is measured,
not asserted: ``scripts/check_synth_paraphrase.py`` reports it on held-out paraphrases
and ``scripts/verify_route_gating.py`` checks that Math500 requests never route here.
"""

from __future__ import annotations

import ast
import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class SynthesizedToolCode:
    """A synthesized Python tool payload plus an auditable route label."""

    code: str
    kind: str


# ----------------------------------------------------------------------------- normalize

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")

_LATEX_SIMPLE = [
    (r"\\left|\\right|\\displaystyle|\\,|\\;|\\!|\\quad|\\qquad|\\text\{[^}]*\}", " "),
    (r"\\bmod", " mod "),
    (r"\\pmod\s*\{([^}]*)\}", r" mod \1 "),
    (r"\\pmod\s*(\d+)", r" mod \1 "),
    (r"\\gcd", "gcd"),
    (r"\\det", "det"),
    (r"\\sum", "sum"),
    (r"\\cdot|\\times", "*"),
    (r"\\binom\s*\{([^}]*)\}\s*\{([^}]*)\}", r"C(\1,\2)"),
    (r"\\frac\s*\{([^}]*)\}\s*\{([^}]*)\}", r"\1/\2"),
    (r"\\\{", "{"),
    (r"\\\}", "}"),
    (r"\\\(|\\\)|\\\[|\\\]|\$", " "),
]

_ENGLISH = [
    (r"\braised to the (?:power|exponent)(?: of)?\b", "^"),
    (r"\bto the power(?: of)?\b", "^"),
    (r"\bto the (\d+)(?:st|nd|rd|th) power\b", r"^ \1"),
    (r"\bmodulo\b", " mod "),
    (r"\bcongruent to\b", " = "),
    (r"\\?\bmod\b\.?", " mod "),
    (r"\*\*", "^"),
    (r"\bchoose\b", " choose "),
]


def _matrix_env(match: re.Match) -> str:
    body = match.group(2)
    rows = [r for r in re.split(r"\\\\", body) if r.strip()]
    parsed = []
    for row in rows:
        cells = [c.strip() for c in row.split("&")]
        parsed.append("[" + ", ".join(cells) + "]")
    return "[" + ", ".join(parsed) + "]"


def normalize(text: str) -> str:
    t = str(text or "")
    # Superscript digit runs become ^digits before NFKC (which would flatten them).
    t = re.sub(r"([⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "^" + m.group(1).translate(_SUPERSCRIPTS), t)
    t = re.sub(r"([₀₁₂₃₄₅₆₇₈₉]+)", lambda m: "_" + m.group(1).translate(_SUBSCRIPTS), t)
    t = unicodedata.normalize("NFKC", t)
    t = t.replace("−", "-").replace("–", "-").replace("×", "x").replace("·", "*").replace("≡", "=")
    t = t.replace("Σ", "sum").replace("∑", "sum").replace("≥", ">=").replace("≤", "<=")
    t = re.sub(r"\\begin\{(bmatrix|pmatrix|matrix|vmatrix)\}(.*?)\\end\{\1\}", _matrix_env, t, flags=re.DOTALL)
    for pat, rep in _LATEX_SIMPLE:
        t = re.sub(pat, rep, t)
    t = t.replace("\\\\", " ")
    for pat, rep in _ENGLISH:
        t = re.sub(pat, rep, t, flags=re.IGNORECASE)
    t = re.sub(r"\s+", " ", t).strip()
    return t


# ------------------------------------------------------------------------------ objects

_NESTED_LIST = re.compile(r"\[\s*\[[^\[\]]*\](?:\s*,\s*\[[^\[\]]*\])*\s*\]")
_MATLAB = re.compile(r"\[\s*(-?\d+(?:\s+-?\d+)*(?:\s*;\s*-?\d+(?:\s+-?\d+)*)+)\s*\]")


def _matrices(t: str) -> list[tuple[int, list[list[int]]]]:
    """Every square-or-rectangular integer matrix literal in the text, with its position."""
    found: list[tuple[int, list[list[int]]]] = []
    for m in _NESTED_LIST.finditer(t):
        try:
            value = ast.literal_eval(m.group(0))
        except Exception:
            continue
        if (isinstance(value, list) and value and all(isinstance(r, list) and r for r in value)
                and all(isinstance(x, int) for r in value for x in r)
                and len({len(r) for r in value}) == 1):
            found.append((m.start(), value))
    for m in _MATLAB.finditer(t):
        rows = [[int(x) for x in r.split()] for r in m.group(1).split(";") if r.strip()]
        if rows and len({len(r) for r in rows}) == 1:
            found.append((m.start(), rows))
    found.sort()
    return found


_INT = r"-?\d+"


def _ints(s: str) -> list[int]:
    return [int(x) for x in re.findall(_INT, s)]


def _strip_thousands(s: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)


# --------------------------------------------------------------------------- recognizers

def _matrix_product_entry(t: str, mats) -> SynthesizedToolCode | None:
    if len(mats) < 2:
        return None
    low = t.lower()
    if not re.search(r"\bproduct\b|\bab\b|\btimes\b|multiply|a\s*\*\s*b|\(ab\)|a b\b", low):
        return None
    m = (re.search(r"row\s*(\d+)\s*(?:,|and)?\s*column\s*(\d+)", low)
         or re.search(r"\(ab\)_\{?\s*(\d+)\s*,\s*(\d+)\s*\}?", low)
         or re.search(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*(?:entry|element|position|of)", low)
         or re.search(r"(?:entry|element|position)[^()\[\]]{0,25}\(\s*(\d+)\s*,\s*(\d+)\s*\)", low))
    if not m:
        return None
    row, col = int(m.group(1)) - 1, int(m.group(2)) - 1
    # A is the matrix introduced as A if labelled, else the first one.
    a_pos = [p for p, _ in mats]
    la = re.search(r"\ba\s*=", low)
    lb = re.search(r"\bb\s*=", low)
    if la and lb:
        a = min(mats, key=lambda pm: abs(pm[0] - la.end()))[1]
        b = min(mats, key=lambda pm: abs(pm[0] - lb.end()))[1]
    else:
        a, b = mats[0][1], mats[1][1]
    if a is b or not (0 <= row < len(a)) or not (0 <= col < len(b[0])) or len(a[0]) != len(b):
        return None
    return SynthesizedToolCode(
        f"A = {a!r}\nB = {b!r}\nr = {row}\nc = {col}\n"
        "print(sum(A[r][t] * B[t][c] for t in range(len(B))))",
        "matrix_product_entry",
    )


def _determinant(t: str, mats) -> SynthesizedToolCode | None:
    if len(mats) != 1:
        return None
    low = t.lower()
    if not re.search(r"determinant|\bdet\b|\|\s*m\s*\|", low):
        return None
    matrix = mats[0][1]
    if len(matrix) != len(matrix[0]):
        return None
    return SynthesizedToolCode(
        "m = " + repr(matrix) + "\n"
        "def det(a):\n"
        "    if len(a) == 1:\n"
        "        return a[0][0]\n"
        "    return sum(((-1) ** c) * a[0][c] * det([row[:c] + row[c+1:] for row in a[1:]]) for c in range(len(a)))\n"
        "print(det(m))",
        "determinant",
    )


_BOUNDS = [
    r"sum_\{?\s*(?P<v>[a-z])\s*=\s*(?P<lo>\d+)\s*\}?\s*\^\s*\{?\s*(?P<hi>\d+)\s*\}?",
    r"\b(?P<v>[a-z])\s*=\s*(?P<lo>\d+)\s*(?:,\s*\d+\s*)*,?\s*(?:\.\.\.|…|\.\.|to|through)\s*,?\s*(?P<hi>\d+)",
    r"\b(?P<v>[a-z])\s+(?:from|between)\s+(?P<lo>\d+)\s+(?:to|and)\s+(?P<hi>\d+)",
    r"(?:from|between)\s+(?P<lo>\d+)\s+(?:to|and)\s+(?P<hi>\d+)",
    r"over\s+(?P<v>[a-z])\s*=\s*(?P<lo>\d+)",
]


def _bounds(t: str, var_hint: str | None = None) -> tuple[str | None, int, int] | None:
    low = t.lower()
    for pat in _BOUNDS:
        m = re.search(pat, low)
        if m:
            gd = m.groupdict()
            v = gd.get("v")
            hi = gd.get("hi")
            if hi is None:
                # "over i = 1, 2, ..., n" form: take the last integer of the enumeration
                tail = low[m.end():]
                mm = re.match(r"\s*(?:,\s*\d+\s*)*,?\s*(?:\.\.\.|…|\.\.)\s*,?\s*(\d+)", tail)
                if not mm:
                    continue
                hi = mm.group(1)
            return v, int(gd["lo"]), int(hi)
    return None


def _binomial_prefix_sum(t: str) -> SynthesizedToolCode | None:
    low = t.lower()
    terms = re.findall(r"\b(?:c|binom)\s*\(\s*(\d+)\s*,\s*([a-z]|\d+)\s*\)", low)
    choose = re.findall(r"\b(\d+)\s+choose\s+([a-z]|\d+)\b", low)
    terms = terms + choose
    if not terms or "[asy]" in low:
        return None
    ns = {int(n) for n, _ in terms}
    if len(ns) != 1:
        return None
    n = ns.pop()
    ks = [k for _, k in terms]
    if all(k.isdigit() for k in ks):
        # Explicit expansion C(n,0) + C(n,1) + ... + C(n,K): at least two terms joined by +.
        if len(ks) < 2 or not re.search(r"\b(?:c|binom)\s*\(\s*\d+\s*,\s*\d+\s*\)\s*\+\s*(?:\.\.\.\s*\+\s*)?(?:c|binom)\s*\(", low):
            return None
        lo, hi = min(int(k) for k in ks), max(int(k) for k in ks)
    else:
        var = next(k for k in ks if not k.isdigit())
        b = _bounds(t, var)
        if not b:
            return None
        v, lo, hi = b
        if v not in (None, var):
            return None
    if not re.search(r"\bsum|add|total|Σ|\+", low):
        return None
    return SynthesizedToolCode(
        "import math\n"
        f"print(sum(math.comb({n}, k) for k in range({lo}, {hi} + 1)))",
        "binomial_prefix_sum",
    )


def _safe_poly(expr: str, var: str) -> str | None:
    """Return a Python expression for an integer polynomial in ``var``, or None."""
    e = expr.strip()
    e = e.replace("^", "**")
    e = re.sub(rf"(\d)\s*(?=\(|{var}\b)", r"\1*", e)      # 3i -> 3*i, 2(i+1) -> 2*(i+1)
    e = re.sub(rf"\b{var}\s*(?=\()", f"{var}*", e)         # i(i+1) -> i*(i+1)
    e = re.sub(r"\)\s*(?=\(|\d|[a-z])", ")*", e)           # )( -> )*(
    try:
        tree = ast.parse(e, mode="eval")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.expr_context,
                             ast.Add, ast.Sub, ast.Mult, ast.Pow, ast.USub, ast.UAdd, ast.Mod)):
            continue
        if isinstance(node, ast.Name) and node.id == var:
            continue
        return None
    return e


def _modular_polynomial_sum(t: str) -> SynthesizedToolCode | None:
    low = t.lower()
    if not re.search(r"\bsum|add|total|residues|\+\s*(?:\.\.\.|…)\s*\+", low) or not re.search(r"\bmod\b|%", low):
        return None
    b = _bounds(t)
    if not b:
        # Expanded form: f(1) + f(2) + ... + f(N), with f defined elsewhere in the request.
        fx = re.search(r"\b([a-z])\((\d+)\)\s*\+\s*[a-z]\(\d+\)\s*\+\s*(?:\.\.\.|…)\s*\+\s*[a-z]\((\d+)\)", low)
        if not fx:
            return None
        b = (None, int(fx.group(2)), int(fx.group(3)))
    var, lo, hi = b
    # The summand: a parenthesised polynomial followed by mod m, or "f(i) = (...) mod m".
    m = re.search(r"\(\s*([^()]*?[a-z][^()]*?)\s*\)\s*(?:mod|%)\s*(\d+)", low)
    if not m:
        m = re.search(r"(?:residues? of|of)\s+([^()]*?[a-z][^()]*?)\s+(?:mod|%)\s*(\d+)", low)
    if not m:
        return None
    expr, mod = m.group(1), int(m.group(2))
    vars_in = set(re.findall(r"\b([a-z])\b", expr))
    if len(vars_in) != 1:
        return None
    v = vars_in.pop()
    if var and var != v:
        return None
    py = _safe_poly(expr, v)
    if py is None:
        return None
    return SynthesizedToolCode(
        f"print(sum((({py}) % {mod}) for {v} in range({lo}, {hi} + 1)))",
        "modular_polynomial_sum",
    )


def _modular_power(t: str) -> SynthesizedToolCode | None:
    low = _strip_thousands(t.lower())
    m = re.search(r"pow\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", low)
    if m:
        base, exp, mod = map(int, m.groups())
        return SynthesizedToolCode(f"print(pow({base}, {exp}, {mod}))", "modular_power")
    if re.search(r"\bsum\b|\bsigma\b|c\s*\(|\[\[", low):
        return None
    power = r"\(?\s*(\d+)\s*\)?\s*\^\s*[\({]?\s*(\d+)\s*[\)}]?\s*\)?"
    # "b^e mod m", "b^e (mod m)", "b^e, modulo m", "... = b^e mod m"
    m = re.search(power + r"\s*,?\s*(?:\(\s*)?(?:\bmod\b|%)\s*\(?\s*(\d+)", low)
    if not m:
        # "remainder when b^e is divided by m", "remainder of b^e when divided by m"
        m = re.search(r"remainder\s+(?:of|when)\s+" + power + r"\s*(?:is|when)?\s*(?:is\s+)?divided by\s*\(?\s*(\d+)", low)
    if not m:
        # "b^e divided by m" with nothing else in between
        m = re.search(power + r"\s+(?:is\s+)?divided by\s*\(?\s*(\d+)", low)
    if not m:
        return None
    base, exp, mod = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if len(re.findall(r"\^", low)) != 1:
        return None
    return SynthesizedToolCode(f"print(pow({base}, {exp}, {mod}))", "modular_power")


_TERM = r"a\s*(?:_\s*\{?\s*@I@\s*\}?|\(\s*@I@\s*\)|\[\s*@I@\s*\])"


def _term(i: str) -> str:
    return _TERM.replace("@I@", i)


def _linear_recurrence(t: str) -> SynthesizedToolCode | None:
    low = t.lower().replace(" ", "")
    a0 = re.search(_term("0") + r"=(-?\d+)", low)
    a1 = re.search(_term("1") + r"=(-?\d+)", low)
    if not (a0 and a1):
        return None
    prev = _term(r"\(?n-1\)?")
    prev2 = _term(r"\(?n-2\)?")
    rel = re.search(_term("n") + r"=(-?\d*)\*?" + prev + r"([+-]\d*)\*?" + prev2 + r"([+-]\d+)?", low)
    if not rel:
        return None
    c1 = int(rel.group(1)) if rel.group(1) not in ("", "-") else (-1 if rel.group(1) == "-" else 1)
    c2s = rel.group(2)
    c2 = int(c2s) if c2s not in ("+", "-") else (1 if c2s == "+" else -1)
    c0 = int(rel.group(3)) if rel.group(3) else 0
    targets = [int(x) for x in re.findall(r"a(?:_\{?|\(|\[)(\d+)[\]\)}]?(?!=)", low) if int(x) > 1]
    if not targets:
        return None
    n = targets[-1]
    return SynthesizedToolCode(
        f"n = {n}\na0 = {int(a0.group(1))}\na1 = {int(a1.group(1))}\n"
        "x, y = a0, a1\n"
        "for _ in range(2, n + 1):\n"
        f"    x, y = y, {c1} * y + {c2} * x + {c0}\n"
        "print(y if n else x)",
        "linear_recurrence",
    )


def _gcd(t: str) -> SynthesizedToolCode | None:
    low = t.lower()
    m = re.search(r"\bgcd\s*\(([^)]*)\)", low)
    if m:
        if not re.fullmatch(r"[\d\s,]+", m.group(1)):
            return None
        values = _ints(m.group(1))
    else:
        m = re.search(r"(?:greatest common divisor|highest common factor|\bhcf\b|\bgcd\b|largest (?:integer|number) that divides(?: all of)?)\s+(?:of\s+)?(?:the\s+(?:three|two|four)?\s*integers\s+)?((?:\d+\s*(?:,\s*and|,|and)?\s*)+)", low)
        if not m:
            return None
        values = _ints(m.group(1))
    if len(values) < 2 or re.search(r"[a-z]\s*[+\-*]\s*\d|\d\s*[a-z]\b", low):
        return None
    return SynthesizedToolCode(
        "import math\n"
        f"values = {values!r}\n"
        "g = values[0]\n"
        "for value in values[1:]:\n"
        "    g = math.gcd(g, value)\n"
        "print(g)",
        "gcd",
    )


def _fraction_sum(t: str) -> SynthesizedToolCode | None:
    low = t.lower()
    if re.search(r"\bmod\b|%|\^|c\s*\(|\[\[|matrix|gcd", low):
        return None
    if not re.search(r"fraction|lowest terms|simplest form|reduced|simplif|\bsum\b|\badd\b", low):
        return None
    if re.search(r"sequence|series|(?<!lowest )\bterms?\b|ratio|geometric|arithmetic|\.\.\.|…|\bdots\b|ldots|\bn\b", low):
        return None
    terms = re.findall(r"(-?\d+)\s*/\s*(\d+)", low)
    if len(terms) < 2:
        return None
    frac = r"-?\d+\s*/\s*\d+"
    run = re.search(frac + r"(?:\s*(?:\+|,|,?\s*and)\s*" + frac + r")+", low)
    if not run or len(re.findall(frac, run.group(0))) != len(terms):
        return None
    if "+" not in run.group(0) and not re.search(r"\badd\b|\bsum\b|total", low):
        return None
    return SynthesizedToolCode(
        "from fractions import Fraction\n"
        "total = Fraction(0, 1)\n"
        + "\n".join(f"total += Fraction({num}, {den})" for num, den in terms)
        + "\nprint(f'{total.numerator}/{total.denominator}' if total.denominator != 1 else total.numerator)",
        "fraction_sum",
    )


def synthesize_python_tool_code(problem: str) -> SynthesizedToolCode | None:
    """Return deterministic Python code for a recognizable exact-compute request, else None."""
    t = normalize(problem)
    if not t:
        return None
    mats = _matrices(t)
    for recognizer in (
        lambda: _matrix_product_entry(t, mats),
        lambda: _determinant(t, mats),
        lambda: _binomial_prefix_sum(t),
        lambda: _modular_polynomial_sum(t),
        lambda: _modular_power(t),
        lambda: _linear_recurrence(t),
        lambda: _gcd(t),
        lambda: _fraction_sum(t),
    ):
        out = recognizer()
        if out is not None:
            return out
    return None
