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

"""Symbolic manipulation and evaluation of truncated B-series on unlabelled trees."""

from __future__ import annotations

import itertools
from functools import cache

try:
    import sympy as sp
except ImportError:
    sp = None

from .core.basis import EMPTY_FOREST, Forest, Tree
from .core.scalars import is_scalar
from .gentrees import trees_up_to_order
from .hopf.maps import Map


def _require_sympy() -> None:
    if sp is None:
        raise ImportError("B-series requires sympy. Install with: pip install kauri[full]")


def _check_f_y(f, y) -> None:
    if not isinstance(y, sp.Matrix):
        raise TypeError(f"y must be of type sympy.Matrix, not {type(y).__name__}.")
    if not isinstance(f, sp.Matrix):
        raise TypeError(f"The vector field f must be of type sympy.Matrix, not {type(f).__name__}.")
    if not (f.shape[1] == 1 and y.shape[1] == 1 and f.shape[0] == y.shape[0]):
        raise ValueError(
            f"f and y must be column vectors of matching shape (d, 1); "
            f"got f={f.shape} and y={y.shape}."
        )
    allowed_symbols = set(y)
    f_symbols = set().union(*(expr.free_symbols for expr in f))
    if not f_symbols <= allowed_symbols:
        raise ValueError(
            "The vector field f contains unknown symbols not in y. "
            "Add constants with derivative 0 or time with derivative 1."
        )


@cache
def _elementary_differential(
    tree: Tree | Forest,
    f: sp.ImmutableDenseMatrix,
    y_vars: sp.ImmutableDenseMatrix,
):
    if tree is EMPTY_FOREST:
        return y_vars
    children = tree._children  # type: ignore[union-attr]
    if not children:
        return f

    sub_diffs = tuple(_elementary_differential(ch, f, y_vars) for ch in children)
    result = sp.zeros(*sp.shape(y_vars))
    dim = len(y_vars)
    k = len(children)

    for idx in itertools.product(range(dim), repeat=k):
        term = f
        for i in idx:
            term = sp.diff(term, y_vars[i])
        for j, i in enumerate(idx):
            term *= sub_diffs[j][i]
        result += term

    return result


def elementary_differential(
    tree: Tree | Forest,
    f: sp.Matrix,
    y: sp.Matrix,
) -> sp.Matrix:
    """Return the elementary differential ``F(tree)(y)`` of vector field *f*.

    ``EMPTY_FOREST`` yields ``y`` and ``Tree([])`` yields ``f(y)``.
    """
    _require_sympy()
    if tree is not EMPTY_FOREST:
        if type(tree) is not Tree:
            raise TypeError(f"tree must be a Tree or EMPTY_FOREST, not {type(tree).__name__}.")
        if tree.colors() > 1:
            raise ValueError("Tree passed to elementary_differential must be unlabelled.")
    _check_f_y(f, y)
    return _elementary_differential(tree, sp.ImmutableDenseMatrix(f), sp.ImmutableDenseMatrix(y))


class BSeries:
    """Symbolic truncated B-series on unlabelled trees for ``dy/ds = f(y)``."""

    def __init__(self, y, f, weights: Map, order: int) -> None:
        _require_sympy()
        if not isinstance(weights, Map):
            raise TypeError(f"weights must be a Map, not {type(weights).__name__}.")
        if type(order) is not int:
            raise TypeError(f"order must be an int, not {type(order).__name__}.")
        if order < 0:
            raise ValueError(f"order cannot be negative, got {order}.")

        _check_f_y(f, y)

        self.f = f
        self.y = y
        self.f_imm = sp.ImmutableDenseMatrix(f)
        self.y_imm = sp.ImmutableDenseMatrix(y)
        self.h = sp.symbols("h")
        self.order = order
        self.weights = weights
        self.dim = len(y)
        self.symbolic_expr = sp.zeros(*sp.shape(y))
        for t in trees_up_to_order(order):
            self.symbolic_expr = self.symbolic_expr + (
                self.h ** t.nodes()
                * weights(t)
                * _elementary_differential(t, self.f_imm, self.y_imm)
                / t.sigma()
            )

    def __call__(self, y: list, h: int | float) -> list[float]:
        """Evaluate the truncated B-series at *y* and step size *h*."""
        if not isinstance(y, list):
            raise ValueError(f"y must be a list, not {type(y).__name__}.")
        if len(y) != self.dim:
            raise ValueError(f"Expected y of length {self.dim}, got {len(y)}.")
        if not is_scalar(h):
            raise ValueError(f"h must be a numeric scalar, not {type(h).__name__}.")

        out = self.symbolic_expr.subs(self.h, h)
        for i in range(self.dim):
            out = out.subs(self.y[i], y[i])
        return [float(x) for x in out]

    def series(self) -> sp.MatrixBase:
        """Return the truncated B-series as a SymPy Matrix."""
        return self.symbolic_expr

    def __repr__(self) -> str:
        return repr(self.symbolic_expr)
