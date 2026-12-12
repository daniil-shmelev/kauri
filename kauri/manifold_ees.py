# Copyright 2026 Daniil Shmelev
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================

"""Symbolic order-condition generation for manifold EES methods."""

from __future__ import annotations

import sympy

from .core.basis import EMPTY_ORDERED_FOREST, OrderedForest, PlanarTree, _BasisElement
from .gentrees import planar_trees_of_order, planar_trees_up_to_order, validate_order
from .hopf.maps import sign_factor
from .hopf.mkw import mkw
from .rk import _elementary_symbolic


def _extract_symbols(conditions):
    if not conditions:
        return []
    return sorted(
        set().union(*(c.free_symbols for c in conditions if c != 0)),
        key=str,
    )


def symbolic_cf_params(s: int, J: int, explicit: bool = True):
    """Create symbolic SymPy parameters ``(a, betas)`` for a CF method."""
    a = sympy.Matrix(s, s, lambda i, j: sympy.symbols(f"a{i}{j}"))
    if explicit:
        for i in range(s):
            for j in range(i, s):
                a[i, j] = 0
    betas = [[sympy.symbols(f"beta{idx}{i}") for i in range(s)] for idx in range(J)]
    return a, betas


def _shuffle_sym_value(x: _BasisElement, tree_func):
    if x is EMPTY_ORDERED_FOREST:
        return sympy.sympify(tree_func(x))
    if type(x) is OrderedForest:
        trees = x._trees
        if not trees:
            return sympy.sympify(tree_func(EMPTY_ORDERED_FOREST))
        val = sympy.Integer(1)
        for t in trees:
            val *= sympy.sympify(tree_func(t))
        k = len(trees)
        if k > 1:
            val = val / sympy.factorial(k)
        return val
    return sympy.sympify(tree_func(x))


def _sym_coproduct_eval(x: _BasisElement, left_fn, right_fn):
    """Symbolic MKW convolution ``(left_fn * right_fn)(x)``."""
    if x is EMPTY_ORDERED_FOREST:
        return sympy.sympify(left_fn(x)) * sympy.sympify(right_fn(x))
    cp = mkw.coproduct(x)
    result = sympy.Integer(0)
    for tensor, c in cp._terms.items():
        left, right = tensor._factors  # type: ignore[attr-defined]
        result += c * sympy.sympify(left_fn(left)) * sympy.sympify(right_fn(right))
    return sympy.expand(result)


def symbolic_lb_character(
    tree: PlanarTree | OrderedForest,
    a: sympy.Matrix,
    betas: list[list],
    s: int,
    J: int,
    *,
    _b_mats: list[sympy.Matrix] | None = None,
) -> sympy.Expr:
    """Compute the symbolic LB-series character ``alpha(tree)`` via MKW convolution."""
    if _b_mats is None:
        _b_mats = [sympy.Matrix([betas[idx]]) for idx in range(J)]

    ew_funcs = [
        (
            lambda x, b_idx=_b_mats[idx]: _shuffle_sym_value(
                x, lambda t, b=b_idx: _elementary_symbolic(t, a, b, s)
            )
        )
        for idx in range(J)
    ]

    if J == 1:
        return sympy.expand(ew_funcs[0](tree))

    current = ew_funcs[0]
    for idx in range(1, J):
        prev, outer = current, ew_funcs[idx]
        current = lambda t, _p=prev, _o=outer: _sym_coproduct_eval(t, _o, _p)  # noqa: E731
    return sympy.expand(current(tree))


def _build_alpha_cache(max_order: int, a, betas, s: int, J: int):
    b_mats = [sympy.Matrix([betas[idx]]) for idx in range(J)]
    alpha_cache: dict[_BasisElement, sympy.Expr] = {}
    sign_cache: dict[_BasisElement, int] = {}
    for n in range(max_order + 1):
        for tree in planar_trees_of_order(n):
            alpha_cache[tree] = symbolic_lb_character(tree, a, betas, s, J, _b_mats=b_mats)
            sign_cache[tree] = sign_factor(tree)
    return alpha_cache, sign_cache


def forward_conditions(
    max_order: int,
    alpha_cache: dict[_BasisElement, sympy.Expr],
) -> list[sympy.Expr]:
    """Forward order conditions ``alpha(tau) - 1 / tau! = 0`` for ``1 <= |tau| <= max_order``."""
    conds = []
    for n in range(1, max_order + 1):
        for tree in planar_trees_of_order(n):
            alpha_val = alpha_cache[tree]
            exact_val = sympy.Rational(1, tree.factorial())
            c = sympy.simplify(alpha_val - exact_val)
            if c != 0:
                conds.append(c)
    return conds


def antisymmetry_conditions(
    max_order: int,
    alpha_cache: dict[_BasisElement, sympy.Expr],
    sign_cache: dict[_BasisElement, int],
) -> list[sympy.Expr]:
    """Antisymmetry conditions ``((sign . alpha) *_MKW alpha)(tau) = 0``."""
    sign_alpha_cache = {k: sign_cache[k] * v for k, v in alpha_cache.items()}

    def _alpha(x):
        return _shuffle_sym_value(x, alpha_cache.__getitem__)

    def _sign_alpha(x):
        return _shuffle_sym_value(x, sign_alpha_cache.__getitem__)

    conds = []
    for n in range(1, max_order + 1):
        for tree in planar_trees_of_order(n):
            c = sympy.simplify(_sym_coproduct_eval(tree, _sign_alpha, _alpha))
            if c != 0:
                conds.append(c)
    return conds


def generate_conditions(
    forward_order: int,
    antisymmetric_order: int,
    s: int,
    J: int,
    explicit: bool = True,
) -> dict:
    """Generate the full polynomial system for a manifold-EES(p, q) method."""
    a, betas = symbolic_cf_params(s, J, explicit)
    max_order = max(forward_order, antisymmetric_order)
    alpha_cache, sign_cache = _build_alpha_cache(max_order, a, betas, s, J)

    fc = forward_conditions(forward_order, alpha_cache)
    ac = antisymmetry_conditions(antisymmetric_order, alpha_cache, sign_cache)
    all_conds = fc + ac
    syms = _extract_symbols(all_conds)

    return {
        "forward": fc,
        "antisymmetry": ac,
        "all": all_conds,
        "a": a,
        "betas": betas,
        "symbols": syms,
    }


def groebner_basis(conditions, symbols=None, order: str = "grevlex"):
    """Thin wrapper around :func:`sympy.groebner`."""
    if not conditions:
        return []
    if symbols is None:
        symbols = _extract_symbols(conditions)
    return sympy.groebner(conditions, *symbols, order=order)


def mathematica_export(conditions) -> str:
    """Export conditions as Mathematica ``Solve`` input."""
    eqs = [sympy.mathematica_code(c) + " == 0" for c in conditions]
    return "Solve[{" + ", ".join(eqs) + "}]"


def verify_conditions(conditions, substitutions) -> tuple[bool, int, sympy.Expr]:
    """Verify all conditions are satisfied under *substitutions*."""
    for i, cond in enumerate(conditions):
        val = sympy.simplify(cond.subs(substitutions))
        if val != 0:
            return False, i, val
    return True, -1, sympy.Integer(0)


def verify_ees_character(phi, order: int, tol: float = 1e-10) -> bool:
    """Check whether a character satisfies ``(sign . phi) *_MKW phi = epsilon`` up to *order*."""
    validate_order(order, allow_zero=False)

    def _phi_tree(t):
        return sympy.expand(sympy.sympify(phi(t)))

    def _phi_sign_tree(t):
        return sympy.expand(sign_factor(t) * sympy.sympify(phi(t)))

    def _phi(x):
        return _shuffle_sym_value(x, _phi_tree)

    def _phi_sign(x):
        return _shuffle_sym_value(x, _phi_sign_tree)

    for tree in planar_trees_up_to_order(order):
        if tree is EMPTY_ORDERED_FOREST:
            continue
        residual = sympy.simplify(sympy.expand(_sym_coproduct_eval(tree, _phi_sign, _phi)))
        if residual == 0:
            continue
        try:
            if abs(complex(residual)) < tol:
                continue
        except (TypeError, ValueError):
            pass
        return False
    return True
