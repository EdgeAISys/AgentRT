"""Paraphrase templates for the exact-computation plans of ``build_mixed_workload.py``.

Two banks. ``DEV`` was written alongside the semantic parser and used to develop it.
``HELDOUT`` was written after the parser was frozen (see the git history: the parser
commit precedes the commit that adds the held-out bank) and is used only to measure
coverage. Both render the *same plan* as the generator, so a paraphrased request differs
from the original in surface form only: identical parameters, identical answer.

Every template is a function ``params -> str``. Templates deliberately vary notation
(plain text, LaTeX, Unicode, MATLAB-style matrices, Python-style operators), sentence
form (imperative, interrogative, declarative), and word order.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

Template = Callable[[Dict[str, Any]], str]


def _bmatrix(m: list[list[int]]) -> str:
    rows = r" \\ ".join(" & ".join(str(x) for x in row) for row in m)
    return r"\begin{bmatrix} " + rows + r" \end{bmatrix}"


def _pmatrix(m: list[list[int]]) -> str:
    rows = r" \\ ".join(" & ".join(str(x) for x in row) for row in m)
    return r"\begin{pmatrix} " + rows + r" \end{pmatrix}"


def _matlab(m: list[list[int]]) -> str:
    return "[" + "; ".join(" ".join(str(x) for x in row) for row in m) + "]"


def _rows_prose(m: list[list[int]]) -> str:
    return "; ".join("(" + ", ".join(str(x) for x in row) + ")" for row in m)


def _plus(terms: list[tuple[int, int]]) -> str:
    return " + ".join(f"{n}/{d}" for n, d in terms)


def _latex_fracs(terms: list[tuple[int, int]]) -> str:
    return " + ".join(rf"\frac{{{n}}}{{{d}}}" for n, d in terms)


def _comma(terms: list[tuple[int, int]]) -> str:
    parts = [f"{n}/{d}" for n, d in terms]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _poly(c: list[int], var: str = "i", style: str = "plain") -> str:
    a, b, k = c
    if style == "plain":
        return f"{var}^2 + {b}{var} + {k}" if a == 1 else f"{a}{var}^2 + {b}{var} + {k}"
    if style == "unicode":
        return f"{var}² + {b}{var} + {k}" if a == 1 else f"{a}{var}² + {b}{var} + {k}"
    if style == "python":
        return f"{var}**2 + {b}*{var} + {k}" if a == 1 else f"{a}*{var}**2 + {b}*{var} + {k}"
    if style == "star":
        return f"{var}^2 + {b}*{var} + {k}" if a == 1 else f"{a}*{var}^2 + {b}*{var} + {k}"
    raise ValueError(style)


def _thousands(n: int) -> str:
    return f"{n:,}"


DEV: Dict[str, List[Template]] = {
    "modular_power": [
        lambda p: f"What is {p['base']}^{p['exp']} mod {p['mod']}?",
        lambda p: f"Find the remainder when {p['base']}^{p['exp']} is divided by {p['mod']}.",
        lambda p: f"Compute {p['base']} raised to the power {p['exp']}, modulo {p['mod']}.",
        lambda p: rf"Evaluate ${p['base']}^{{{p['exp']}}} \bmod {p['mod']}$ exactly.",
        lambda p: f"Calculate pow({p['base']}, {p['exp']}, {p['mod']}), i.e. {p['base']}**{p['exp']} % {p['mod']}.",
        lambda p: f"Using modular exponentiation, determine {p['base']}^{p['exp']} (mod {p['mod']}).",
        lambda p: f"Which integer between 0 and {p['mod'] - 1} is congruent to {p['base']}^{p['exp']} modulo {p['mod']}?",
        lambda p: f"Reduce {_thousands(p['base'])} to the power {_thousands(p['exp'])} modulo {_thousands(p['mod'])}.",
    ],
    "binomial_prefix_sum": [
        lambda p: f"Add up the binomial coefficients C({p['n']}, k) for k from 0 to {p['k0']}.",
        lambda p: rf"What is $\sum_{{k=0}}^{{{p['k0']}}} \binom{{{p['n']}}}{{k}}$?",
        lambda p: f"Compute Σ_{{k=0}}^{{{p['k0']}}} C({p['n']}, k) exactly.",
        lambda p: "Find the exact value of " + " + ".join(f"C({p['n']},{k})" for k in range(p['k0'] + 1)) + ".",
        lambda p: f"Sum the binomial coefficients {p['n']} choose k over k = 0, 1, ..., {p['k0']}.",
        lambda p: f"Evaluate the partial sum sum_{{k=0}}^{{{p['k0']}}} C({p['n']}, k) of row {p['n']} of Pascal's triangle.",
        lambda p: rf"Compute the exact integer value of \sum_{{k=0}}^{{{p['k0']}}} \binom{{{p['n']}}}{{k}}.",
        lambda p: f"Give the total of binom({p['n']}, k) for k between 0 and {p['k0']} inclusive.",
    ],
    "determinant": [
        lambda p: f"What is the determinant of {p['matrix']}?",
        lambda p: f"Compute det({p['matrix']}).",
        lambda p: f"Find the determinant of the 4x4 matrix {p['matrix']}.",
        lambda p: f"Evaluate the determinant of the matrix ${_bmatrix(p['matrix'])}$.",
        lambda p: f"Let M = {p['matrix']}. Compute det(M) exactly.",
        lambda p: f"Calculate |M| for the 4×4 matrix M = {p['matrix']}.",
        lambda p: f"Determine the determinant of the square matrix {_matlab(p['matrix'])}.",
        lambda p: f"The matrix {p['matrix']} is 4 by 4. What is its determinant?",
    ],
    "matrix_product_entry": [
        lambda p: f"Let A = {p['a']} and B = {p['b']}. What is the ({p['row']},{p['col']}) entry of AB?",
        lambda p: f"With A = {p['a']} and B = {p['b']}, compute the entry in row {p['row']}, column {p['col']} of the product AB.",
        lambda p: f"Given A={p['a']}, B={p['b']}, find (AB)_{{{p['row']},{p['col']}}}.",
        lambda p: f"Multiply A = {p['a']} by B = {p['b']} and report the element at position ({p['row']}, {p['col']}) of the result.",
        lambda p: f"For the matrices A = {p['a']} and B = {p['b']}, compute the ({p['row']}, {p['col']}) entry of A·B.",
        lambda p: f"Take A = {p['a']} and B = {p['b']}. What number sits in row {p['row']} and column {p['col']} of A times B?",
        lambda p: f"If A = {_bmatrix(p['a'])} and B = {_bmatrix(p['b'])}, what is the ({p['row']},{p['col']}) element of the matrix product A B?",
    ],
    "linear_recurrence": [
        lambda p: f"Let a_0 = {p['a0']}, a_1 = {p['a1']}, and a_n = {p['c1']} a_{{n-1}} + {p['c2']} a_{{n-2}} + {p['c0']} for n ≥ 2. Find a_{{{p['n']}}}.",
        lambda p: f"A sequence satisfies a(0)={p['a0']}, a(1)={p['a1']}, a(n)={p['c1']}a(n-1)+{p['c2']}a(n-2)+{p['c0']}. What is a({p['n']})?",
        lambda p: f"Define the recurrence a_n = {p['c1']}a_{{n-1}} + {p['c2']}a_{{n-2}} + {p['c0']} with a_0={p['a0']} and a_1={p['a1']}. Compute a_{p['n']}.",
        lambda p: f"Given a_0={p['a0']}, a_1={p['a1']} and a_n={p['c1']}*a_(n-1)+{p['c2']}*a_(n-2)+{p['c0']}, evaluate a_{{{p['n']}}} exactly.",
        lambda p: f"The sequence (a_n) has initial terms a_0 = {p['a0']}, a_1 = {p['a1']} and follows a_n = {p['c1']} a_{{n-1}} + {p['c2']} a_{{n-2}} + {p['c0']}. Determine the value of a_{{{p['n']}}}.",
        lambda p: f"With a[0]={p['a0']}, a[1]={p['a1']}, and a[n]={p['c1']}*a[n-1]+{p['c2']}*a[n-2]+{p['c0']}, what is a[{p['n']}]?",
        lambda p: f"Consider $a_0={p['a0']}$, $a_1={p['a1']}$, $a_n={p['c1']}a_{{n-1}}+{p['c2']}a_{{n-2}}+{p['c0']}$. Compute $a_{{{p['n']}}}$.",
    ],
    "gcd": [
        lambda p: f"What is the greatest common divisor of {p['values'][0]}, {p['values'][1]} and {p['values'][2]}?",
        lambda p: f"Find gcd({p['values'][0]}, {p['values'][1]}, {p['values'][2]}).",
        lambda p: f"Compute the GCD of the three integers {p['values'][0]}, {p['values'][1]}, {p['values'][2]}.",
        lambda p: rf"Determine $\gcd({p['values'][0]}, {p['values'][1]}, {p['values'][2]})$.",
        lambda p: f"What is the largest integer that divides all of {p['values'][0]}, {p['values'][1]}, and {p['values'][2]}?",
        lambda p: f"Calculate the highest common factor of {p['values'][0]}, {p['values'][1]} and {p['values'][2]}.",
        lambda p: f"gcd({p['values'][0]}, {p['values'][1]}, {p['values'][2]}) = ?",
    ],
    "fraction_sum": [
        lambda p: f"What is {_plus(p['terms'])} as a fraction in lowest terms?",
        lambda p: f"Add the fractions {_comma(p['terms'])} and give the result in simplest form.",
        lambda p: f"Compute {_plus(p['terms'])} exactly, as a reduced fraction.",
        lambda p: f"Evaluate ${_latex_fracs(p['terms'])}$ and simplify.",
        lambda p: f"Sum {_plus(p['terms'])}. Express the answer as a fully reduced fraction.",
        lambda p: f"Find the exact value of the sum {_plus(p['terms'])}, in lowest terms.",
        lambda p: f"Simplify {_plus(p['terms'])} to a single reduced fraction.",
    ],
    "modular_polynomial_sum": [
        lambda p: f"Compute Σ_{{i=1}}^{{{p['n']}}} (({_poly(p['coeffs'], 'i', 'unicode')}) mod {p['mod']}).",
        lambda p: f"For i from 1 to {p['n']}, take ({_poly(p['coeffs'])}) mod {p['mod']} and add up all the values. What is the total?",
        lambda p: rf"What is $\sum_{{i=1}}^{{{p['n']}}} \left(({_poly(p['coeffs'])}) \bmod {p['mod']}\right)$?",
        lambda p: f"Sum ({_poly(p['coeffs'], 'i', 'star')}) % {p['mod']} over i = 1, 2, ..., {p['n']}.",
        lambda p: f"Evaluate the sum over i from 1 to {p['n']} of (({_poly(p['coeffs'])}) modulo {p['mod']}).",
        lambda p: f"Let f(i) = ({_poly(p['coeffs'])}) mod {p['mod']}. Compute f(1) + f(2) + ... + f({p['n']}).",
        lambda p: f"Add the residues of {_poly(p['coeffs'])} modulo {p['mod']} for every integer i from 1 to {p['n']}.",
    ],
}

# Written after the parser was frozen at commit 34a4ce2 and not used to change it.
# Deliberately different vocabulary and structure from DEV; a few templates use
# phrasings the parser is not expected to handle, so that coverage is measured, not
# engineered.
HELDOUT: Dict[str, List[Template]] = {
    "modular_power": [
        lambda p: f"Determine the least non-negative residue of {p['base']}^{p['exp']} modulo {p['mod']}.",
        lambda p: f"If you divide {p['base']} to the {p['exp']}th power by {p['mod']}, what remainder is left?",
        lambda p: f"Compute ({p['base']}**{p['exp']}) % {p['mod']} in exact integer arithmetic.",
        lambda p: rf"We need ${p['base']}^{{{p['exp']}}} \pmod{{{p['mod']}}}$. What is it?",
        lambda p: f"Modular exponentiation: base {p['base']}, exponent {p['exp']}, modulus {p['mod']}. Give the result.",
        lambda p: f"What's {p['base']}^{p['exp']} reduced mod {p['mod']}?",
        lambda p: f"Find the remainder of the division of {p['base']}^{p['exp']} by {p['mod']}.",
    ],
    "binomial_prefix_sum": [
        lambda p: "How much is " + " + ".join(f"C({p['n']},{k})" for k in range(min(2, p['k0']) + 1)) + f" + ⋯ + C({p['n']},{p['k0']})?",
        lambda p: rf"Total the first {p['k0'] + 1} entries of row {p['n']} of Pascal's triangle, i.e. \sum_{{k=0}}^{{{p['k0']}}} \binom{{{p['n']}}}{{k}}.",
        lambda p: f"Let S = Σ_{{k=0}}^{{{p['k0']}}} ({p['n']} choose k). Find S.",
        lambda p: f"Compute the cumulative binomial sum sum_{{k=0..{p['k0']}}} C({p['n']}, k).",
        lambda p: f"Add together binom({p['n']}, k) as k runs from 0 up to {p['k0']}.",
        lambda p: f"What is the sum of the binomial coefficients {p['n']} choose 0 through {p['n']} choose {p['k0']}?",
    ],
    "determinant": [
        lambda p: f"Work out det(M) where M = {p['matrix']}.",
        lambda p: f"Find |A| (the determinant) for A = ${_pmatrix(p['matrix'])}$.",
        lambda p: f"The 4-by-4 matrix {p['matrix']} has what determinant?",
        lambda p: f"Given the matrix rows {_rows_prose(p['matrix'])}, compute its determinant.",
        lambda p: f"Evaluate the determinant of {_matlab(p['matrix'])}.",
        lambda p: f"det {p['matrix']} = ?",
    ],
    "matrix_product_entry": [
        lambda p: f"Let A = {p['a']}, B = {p['b']}, and C = AB. What is C[{p['row']}][{p['col']}] (1-indexed)?",
        lambda p: f"Compute the ({p['row']}, {p['col']}) entry of the product of A = {p['a']} and B = {p['b']}.",
        lambda p: f"For A = {p['a']} and B = {p['b']}, what is the entry at row {p['row']}, column {p['col']} of AB?",
        lambda p: f"Multiply the matrices A={p['a']} and B={p['b']}; report entry ({p['row']},{p['col']}) of AB.",
        lambda p: f"What is (A B)_{{{p['row']}{p['col']}}} for A = ${_pmatrix(p['a'])}$ and B = ${_pmatrix(p['b'])}$?",
        lambda p: f"Take the matrix product AB with A = {p['a']} and B = {p['b']}. Give the element in row {p['row']} and column {p['col']}.",
    ],
    "linear_recurrence": [
        lambda p: f"Suppose a_0={p['a0']}, a_1={p['a1']}, and for n≥2, a_n = {p['c1']}a_{{n-1}} + {p['c2']}a_{{n-2}} + {p['c0']}. Evaluate a_{{{p['n']}}}.",
        lambda p: f"Iterate the recurrence a(n) = {p['c1']}·a(n−1) + {p['c2']}·a(n−2) + {p['c0']} from a(0)={p['a0']}, a(1)={p['a1']} and report a({p['n']}).",
        lambda p: f"The terms of a sequence obey a_n={p['c1']}a_{{n-1}}+{p['c2']}a_{{n-2}}+{p['c0']}, starting from a_0={p['a0']} and a_1={p['a1']}. What is the value of the term a_{{{p['n']}}}?",
        lambda p: f"Starting values a_0 = {p['a0']} and a_1 = {p['a1']}; rule a_n = {p['c1']} a_{{n-1}} + {p['c2']} a_{{n-2}} + {p['c0']}. Determine a_{p['n']}.",
        lambda p: f"With initial conditions a[0] = {p['a0']}, a[1] = {p['a1']} and recurrence a[n] = {p['c1']}a[n-1] + {p['c2']}a[n-2] + {p['c0']}, calculate a[{p['n']}].",
        lambda p: f"Let a_0={p['a0']} and a_1={p['a1']}. Each further term satisfies a_n = {p['c1']}a_{{n-1}} + {p['c2']}a_{{n-2}} + {p['c0']}. What is a_{{{p['n']}}}?",
    ],
    "gcd": [
        lambda p: f"Determine the largest positive integer dividing each of {p['values'][0]}, {p['values'][1]} and {p['values'][2]}.",
        lambda p: rf"What is $\gcd({p['values'][0]},\,{p['values'][1]},\,{p['values'][2]})$?",
        lambda p: f"Find the GCD: gcd({p['values'][0]}, {p['values'][1]}, {p['values'][2]}).",
        lambda p: f"Compute the greatest common factor of the numbers {p['values'][0]}, {p['values'][1]}, {p['values'][2]}.",
        lambda p: f"Evaluate gcd({p['values'][0]}, gcd({p['values'][1]}, {p['values'][2]})).",
        lambda p: f"Three integers: {p['values'][0]}, {p['values'][1]}, {p['values'][2]}. What is their greatest common divisor?",
    ],
    "fraction_sum": [
        lambda p: f"Reduce the sum {_plus(p['terms'])} to lowest terms.",
        lambda p: f"What is the value of ${_latex_fracs(p['terms'])}$, written as a reduced fraction?",
        lambda p: f"Add up these fractions and simplify: {_plus(p['terms'])}.",
        lambda p: f"Express {_plus(p['terms'])} as a single fraction p/q with gcd(p, q) = 1.",
        lambda p: f"Sum the fractions {_comma(p['terms'])}. Give the answer in simplest form.",
        lambda p: f"Compute exactly: {_plus(p['terms'])}. Answer with a fraction in lowest terms.",
    ],
    "modular_polynomial_sum": [
        lambda p: f"Evaluate ∑_{{i=1}}^{{{p['n']}}} [ ({_poly(p['coeffs'])}) mod {p['mod']} ].",
        lambda p: f"For each integer i between 1 and {p['n']}, compute ({_poly(p['coeffs'], 'i', 'unicode')}) modulo {p['mod']}; then add all these residues together. What is the sum?",
        lambda p: f"Let g(i) denote ({_poly(p['coeffs'])}) mod {p['mod']}. Find g(1) + g(2) + … + g({p['n']}).",
        lambda p: f"Compute the total of (({_poly(p['coeffs'])}) mod {p['mod']}) as i ranges over 1, 2, …, {p['n']}.",
        lambda p: f"Sum_{{i=1}}^{{{p['n']}}} (({_poly(p['coeffs'], 'i', 'plain').replace(' ', '')}) % {p['mod']}) = ?",
        lambda p: f"Add the values of ({_poly(p['coeffs'])}) mod {p['mod']} for i = 1, 2, 3, ..., {p['n']}.",
    ],
}

# The ten paraphrases from the original coverage probe (scripts/check_synth_paraphrase.py
# as committed before the parser rewrite). They were written before this work and the
# parser reached 0 of 10 on them, so they are a fixed, pre-registered held-out case.
ORIGINAL_PROBE_PARAPHRASES: List[Tuple[str, str, str]] = [
    ("modular_power", "What is 7919 raised to the power 4241, modulo 104729?", str(pow(7919, 4241, 104729))),
    ("modular_power", "Find 7919^4241 mod 104729 exactly.", str(pow(7919, 4241, 104729))),
    ("binomial_prefix_sum", "Add up the binomial coefficients C(1078, k) for k from 0 to 10.",
     str(sum(__import__("math").comb(1078, k) for k in range(11)))),
    ("binomial_prefix_sum", "Compute the exact integer value of sum_{k=0}^{10} C(1078, k).",
     str(sum(__import__("math").comb(1078, k) for k in range(11)))),
    ("determinant", "Compute the determinant of the 4x4 matrix [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 17]].", "0"),
    ("determinant", "What is the determinant of [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 17]]?", "0"),
    ("gcd", "Compute the greatest common divisor of 987654321, 123456789 and 555555555.",
     str(__import__("math").gcd(__import__("math").gcd(987654321, 123456789), 555555555))),
    ("gcd", "What is gcd(987654321, 123456789, 555555555)?",
     str(__import__("math").gcd(__import__("math").gcd(987654321, 123456789), 555555555))),
    ("modular_polynomial_sum", "Sum (i^2 + 3i + 7) mod 97 for i = 1 to 3239.",
     str(sum((i * i + 3 * i + 7) % 97 for i in range(1, 3240)))),
    ("modular_polynomial_sum", "Compute the exact value of sum_{i=1}^{3239} ((i^2 + 3i + 7) mod 97).",
     str(sum((i * i + 3 * i + 7) % 97 for i in range(1, 3240)))),
]


def render(plan: Dict[str, Any], bank: Dict[str, List[Template]], template_id: int) -> str:
    templates = bank[plan["kind"]]
    return templates[template_id % len(templates)](plan["params"])
