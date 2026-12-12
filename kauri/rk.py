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

"""Runge-Kutta schemes, symbolic elementary weights, and order conditions."""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable
from typing import Any

try:
    import matplotlib.pyplot as plt
    import numpy as np
    import sympy
    from scipy.optimize import root as _scipy_root
    from tqdm import tqdm
except ImportError:
    np = sympy = _scipy_root = plt = tqdm = None

from .core.basis import (
    EMPTY_FOREST,
    EMPTY_ORDERED_FOREST,
    Forest,
    OrderedForest,
    PlanarTree,
    Tree,
    _ForestBase,
    _TreeBase,
)
from .core.linear import LinearCombination
from .core.scalars import is_scalar
from .gentrees import planar_trees_of_order, trees_of_order
from .hopf.bck import bck
from .hopf.cem import cem
from .hopf.maps import Map, sign, sign_factor
from .hopf.nck import nck


def _require_full() -> None:
    if np is None:
        raise ImportError(
            "This feature requires additional dependencies. Install with: pip install kauri[full]"
        )


def _check_planar_order(char_func, tol: float, limit: int) -> int:
    """Check classical order of *char_func* on ordered trees."""
    n = 0
    while True:
        for t in planar_trees_of_order(n):
            if abs(char_func(t) - 1.0 / t.factorial()) > tol:
                return n - 1
        if n >= limit:
            raise RuntimeError(f"Order equals or exceeds limit of {limit}")
        n += 1


def _check_planar_antisymmetric_order(defect_func, tol: float, limit: int) -> int:
    """Check antisymmetric order of *defect_func* on ordered trees."""
    n = 0
    while True:
        for t in planar_trees_of_order(n):
            expected = 1 if t is EMPTY_ORDERED_FOREST else 0
            if abs(defect_func(t) - expected) > tol:
                return n - 1
        if n >= limit:
            raise RuntimeError(f"Order equals or exceeds limit of {limit}")
        n += 1


def _internal_symbolic(i: int, tree: _TreeBase, a, b, s: int):
    return sum(a[i, j] * _derivative_symbolic(j, tree, a, b, s) for j in range(s))


def _derivative_symbolic(i: int, tree: _TreeBase | _ForestBase, a, b, s: int):
    if isinstance(tree, _ForestBase) and not tree._trees:
        return 1
    children = tree._children  # type: ignore[union-attr]
    if not children:
        return 1
    out = 1
    for ch in children:
        out *= _internal_symbolic(i, ch, a, b, s)
    return out


def _elementary_symbolic(tree: _TreeBase | _ForestBase, a, b, s: int):
    if isinstance(tree, _ForestBase) and not tree._trees:
        return 1
    children = tree._children  # type: ignore[union-attr]
    if not children:
        return sum(b)
    return sum(b[i] * _derivative_symbolic(i, tree, a, b, s) for i in range(s))


def _rk_symbolic_weight(tree, s: int, explicit: bool = False, a_mask=None, b_mask=None):
    if a_mask is None:
        a_mask = [[1 for _ in range(s)] for _ in range(s)]
    else:
        a_mask = [list(row) for row in a_mask]
    if b_mask is None:
        b_mask = [1 for _ in range(s)]
    else:
        b_mask = list(b_mask)
    if explicit:
        for i in range(s):
            for j in range(i, s):
                a_mask[i][j] = 0

    a = sympy.Matrix(s, s, lambda i, j: sympy.symbols(f"a{i}{j}"))
    b = sympy.Matrix(1, s, lambda i, j: sympy.symbols(f"b{j}"))

    for i in range(s):
        for j in range(s):
            if not a_mask[i][j]:
                a[i, j] = 0

    for i in range(s):
        if not b_mask[i]:
            b[i] = 0

    return _elementary_symbolic(tree, a, b, s)


def _validate_rk_expr(t: Any) -> None:
    if is_scalar(t):
        return
    if isinstance(t, (Tree, PlanarTree, Forest, OrderedForest)):
        return
    if isinstance(t, LinearCombination) and t._domain in (None, "forest", "ordered_forest"):
        return
    raise TypeError(
        "t must be a Tree, PlanarTree, Forest, OrderedForest, LinearCombination, or scalar, "
        f"not {type(t).__name__}."
    )


def rk_symbolic_weight(
    t: Tree | PlanarTree | Forest | OrderedForest | LinearCombination | int | float,
    s: int,
    explicit: bool = False,
    a_mask: list | None = None,
    b_mask: list | None = None,
    mathematica_code: bool = False,
    rationalise: bool = True,
):
    """Return the elementary weight of *t* as a SymPy expression (or Mathematica string)."""
    _validate_rk_expr(t)
    if type(s) is not int:
        raise TypeError(f"Number of stages s must be an int, not {type(s).__name__}.")
    if not isinstance(explicit, bool):
        raise TypeError(f"explicit must be a bool, not {type(explicit).__name__}.")
    if a_mask is not None and not isinstance(a_mask, list):
        raise TypeError(f"a_mask must be a list or None, not {type(a_mask).__name__}.")
    if b_mask is not None and not isinstance(b_mask, list):
        raise TypeError(f"b_mask must be a list or None, not {type(b_mask).__name__}.")
    if not isinstance(mathematica_code, bool):
        raise TypeError(f"mathematica_code must be a bool, not {type(mathematica_code).__name__}.")
    if not isinstance(rationalise, bool):
        raise TypeError(f"rationalise must be a bool, not {type(rationalise).__name__}.")

    _require_full()
    t_ = t * EMPTY_FOREST if is_scalar(t) else t
    weight_map = Map(lambda x: _rk_symbolic_weight(x, s, explicit, a_mask, b_mask))
    out = weight_map(t_)

    if rationalise:
        out = sympy.nsimplify(out, tolerance=1e-10, rational=True)

    if mathematica_code:
        out = sympy.mathematica_code(out)
    return out


def rk_order_cond(
    t: Tree | PlanarTree | Forest | OrderedForest,
    s: int,
    explicit: bool = False,
    a_mask: list | None = None,
    b_mask: list | None = None,
    mathematica_code: bool = False,
    rationalise: bool = True,
):
    """Return the Runge-Kutta order condition ``Phi(t) - 1 / t!`` as a SymPy expression."""
    _require_full()
    if not isinstance(t, (Tree, PlanarTree, Forest, OrderedForest)):
        raise TypeError(
            f"t must be a Tree, PlanarTree, Forest, or OrderedForest, not {type(t).__name__}."
        )
    return rk_symbolic_weight(
        t - 1.0 / t.factorial(), s, explicit, a_mask, b_mask, mathematica_code, rationalise
    )


class RK:
    """A Runge-Kutta method specified by its Butcher tableau ``(A, b)``."""

    def __init__(self, a, b, name: str | None = None) -> None:
        valid_types = (list, np.ndarray) if np is not None else (list,)
        if not isinstance(a, valid_types):
            raise TypeError(f"a must be a list or array, not {type(a).__name__}.")
        if not isinstance(b, valid_types):
            raise TypeError(f"b must be a list or array, not {type(b).__name__}.")

        self.name = name
        self.s = len(b)
        if len(a) != self.s or len(a[0]) != self.s:
            raise ValueError(
                "Parameter 'a' must be a square s x s matrix and b a vector of length s."
            )

        self.a = a
        self.b = b
        self.c = [sum(a[i][j] for j in range(self.s)) for i in range(self.s)]
        self.explicit = self._check_explicit()
        self.deriv_dict: dict[tuple[int, Any], Any] = {}

    def __repr__(self) -> str:
        rows = ",\n".join(repr(self.a[i]) for i in range(self.s))
        return f"[{rows}]\n{self.b!r}"

    def _check_explicit(self) -> bool:
        for i in range(self.s):
            for j in range(i, self.s):
                if self.a[i][j]:
                    return False
        return True

    def _inverse(self) -> RK:
        b_inv = [-self.b[i] for i in range(self.s)]
        a_inv = [[self.a[i][j] - self.b[j] for j in range(self.s)] for i in range(self.s)]
        return RK(a_inv, b_inv)

    def reverse(self) -> RK:
        """Return the RK scheme with reversed step size ``(-A, -b)``."""
        return RK(
            [[-self.a[i][j] for j in range(self.s)] for i in range(self.s)],
            [-self.b[i] for i in range(self.s)],
        )

    def adjoint(self) -> RK:
        """Return the adjoint Runge-Kutta method."""
        b_adj = [self.b[self.s - 1 - j] for j in range(self.s)]
        a_adj = [
            [self.b[self.s - 1 - j] - self.a[self.s - 1 - i][self.s - j - 1] for j in range(self.s)]
            for i in range(self.s)
        ]
        return RK(a_adj, b_adj)

    def _explicit_step(self, y0, t0, f, h):
        k = [None] * self.s
        for i in range(self.s):
            y_stage = y0 + h * sum(self.a[i][j] * k[j] for j in range(i))
            k[i] = f(t0 + self.c[i] * h, y_stage)
        return y0 + h * sum(self.b[i] * k[i] for i in range(self.s))

    def _implicit_step(self, y0, t0, f, h, tol=1e-10, max_iter=100):
        y0 = np.array(y0)
        dim = len(y0)
        k0 = np.tile(f(t0, y0), self.s)

        def G(K_flat):
            K = K_flat.reshape((self.s, dim))
            G_vec = []
            for i in range(self.s):
                y_stage = y0 + h * sum(self.a[i][j] * K[j] for j in range(self.s))
                t_stage = t0 + self.c[i] * h
                G_vec.append(K[i] - f(t_stage, y_stage))
            return np.concatenate(G_vec)

        sol = _scipy_root(G, k0, method="hybr", tol=tol, options={"maxfev": max_iter})
        if not sol.success:
            warnings.warn(f"Implicit RK solver failed: {sol.message}", stacklevel=2)
        K = sol.x.reshape((self.s, dim))
        return y0 + h * sum(self.b[i] * K[i] for i in range(self.s))

    def step(
        self,
        y0: list | np.ndarray,
        t0: float,
        f: Callable[[float, Any], Any],
        h: float,
        tol: float = 1e-10,
        max_iter: int = 100,
    ):
        """Run one step of the Runge-Kutta method."""
        _require_full()
        if not isinstance(y0, (list, np.ndarray)):
            raise TypeError(f"y0 must be a list or array, not {type(y0).__name__}.")
        if not isinstance(t0, float):
            raise TypeError(f"t0 must be a float, not {type(t0).__name__}.")
        if not callable(f):
            raise TypeError("f must be callable.")
        if not isinstance(h, float):
            raise TypeError(f"h must be a float, not {type(h).__name__}.")
        if not isinstance(tol, float):
            raise TypeError(f"tol must be a float, not {type(tol).__name__}.")
        if type(max_iter) is not int:
            raise TypeError(f"max_iter must be an int, not {type(max_iter).__name__}.")

        def f_(t_, y_):
            return np.array(f(t_, y_))

        y0_ = np.array(y0).copy()
        if self.explicit:
            return self._explicit_step(y0_, t0, f_, h)
        return self._implicit_step(y0_, t0, f_, h, tol, max_iter)

    def run(
        self,
        y0: list | np.ndarray,
        t0: float,
        t_end: float,
        f: Callable[[float, Any], Any],
        n: int,
        tol: float = 1e-10,
        max_iter: int = 100,
        plot: bool = False,
        plot_dims: list | np.ndarray | None = None,
        plot_kwargs: dict | None = None,
    ) -> tuple[list, list]:
        """Run *n* steps of the Runge-Kutta method from *t0* to *t_end*."""
        _require_full()
        if not isinstance(y0, (list, np.ndarray)):
            raise TypeError(f"y0 must be a list or array, not {type(y0).__name__}.")
        if not isinstance(t0, float):
            raise TypeError(f"t0 must be a float, not {type(t0).__name__}.")
        if not isinstance(t_end, float):
            raise TypeError(f"t_end must be a float, not {type(t_end).__name__}.")
        if not callable(f):
            raise TypeError("f must be callable.")
        if type(n) is not int:
            raise TypeError(f"n must be an int, not {type(n).__name__}.")
        if n <= 0:
            raise ValueError(f"n must be a positive integer, got {n}.")
        if not isinstance(tol, float):
            raise TypeError(f"tol must be a float, not {type(tol).__name__}.")
        if type(max_iter) is not int:
            raise TypeError(f"max_iter must be an int, not {type(max_iter).__name__}.")
        if not isinstance(plot, bool):
            raise TypeError(f"plot must be a bool, not {type(plot).__name__}.")
        if plot_dims is not None and not isinstance(plot_dims, (list, np.ndarray)):
            raise TypeError(f"plot_dims must be a list or array, not {type(plot_dims).__name__}.")
        if plot_kwargs is not None and not isinstance(plot_kwargs, dict):
            raise TypeError(f"plot_kwargs must be a dict, not {type(plot_kwargs).__name__}.")

        if plot_kwargs is None:
            plot_kwargs = {}
        if plot_dims is None:
            plot_dims = list(range(len(y0)))

        def f_(t_, y_):
            return np.array(f(t_, y_))

        y0_ = np.array(y0).copy()
        t_vals = [t0]
        y_vals = [y0_]
        t = t0
        y = y0_.copy()
        h = (t_end - t0) / n

        step_func = (
            (lambda y_, t_: self._explicit_step(y_, t_, f_, h))
            if self.explicit
            else (lambda y_, t_: self._implicit_step(y_, t_, f_, h, tol, max_iter))
        )

        for _ in tqdm(range(n)):
            y = step_func(y, t)
            t += h
            t_vals.append(t)
            y_vals.append(copy.deepcopy(y))

        if plot:
            plt.plot(t_vals, np.array(y_vals)[:, plot_dims], **plot_kwargs)

        return t_vals, y_vals

    def __mul__(self, other: RK) -> RK:
        """Return the composition of two RK schemes."""
        if not isinstance(other, RK):
            raise TypeError(f"Cannot compose RK with {type(other).__name__}.")
        s1, a1, b1 = other.s, other.a, other.b
        s2, a2, b2 = self.s, self.a, self.b
        a = [[a1[i][j] for j in range(s1)] + [0 for _ in range(s2)] for i in range(s1)]
        a += [[b1[j] for j in range(s1)] + [a2[i][j] for j in range(s2)] for i in range(s2)]
        b = list(b1) + list(b2)
        return RK(a, b)

    def __pow__(self, exponent: int) -> RK:
        """Return the compositional power of the RK scheme."""
        if type(exponent) is not int:
            raise TypeError(f"RK power exponent must be an int, not {type(exponent).__name__}.")
        if exponent == 0:
            return RK([[0]], [0])
        if exponent < 0:
            base = self._inverse()
            expn = -exponent
        else:
            base = copy.deepcopy(self)
            expn = exponent
        out = base
        for _ in range(expn - 1):
            out = out * base
        return out

    def _internal_weights(self, i: int, tree: _TreeBase):
        return sum(self.a[i][j] * self._derivative_weights(j, tree) for j in range(self.s))

    def _derivative_weights(self, i: int, tree: _TreeBase):
        key = (i, tree)
        cached = self.deriv_dict.get(key)
        if cached is not None:
            return cached
        out = 1
        for ch in tree._children:
            out *= self._internal_weights(i, ch)
        self.deriv_dict[key] = out
        return out

    def _elementary_weights(self, tree: _TreeBase | _ForestBase):
        if isinstance(tree, _ForestBase) and not tree._trees:
            return 1
        return sum(self.b[i] * self._derivative_weights(i, tree) for i in range(self.s))  # type: ignore[arg-type]

    def elementary_weights_map(self) -> Map:
        """Return the elementary weights character of this RK scheme (bound to ``bck``)."""
        return bck.character(self._elementary_weights)

    def modified_equation_map(self) -> Map:
        """Return the modified vector field character ``log_CEM(phi)``."""
        return cem.modified_equation(self.elementary_weights_map())

    def order(self, tol: float = 1e-10, limit: int = 10) -> int:
        """Return the classical order of the RK scheme."""
        if not isinstance(tol, float):
            raise TypeError(f"tol must be a float, not {type(tol).__name__}.")
        n = 0
        while True:
            for t in trees_of_order(n):
                if abs(self._elementary_weights(t) - 1.0 / t.factorial()) > tol:
                    return n - 1
            if n >= limit:
                raise RuntimeError(f"Order equals or exceeds limit of {limit}")
            n += 1

    def antisymmetric_order(self, tol: float = 1e-10, limit: int = 10) -> int:
        """Return the antisymmetric order of the RK scheme (BCK Hopf algebra)."""
        if not isinstance(tol, float):
            raise TypeError(f"tol must be a float, not {type(tol).__name__}.")
        ew = self.elementary_weights_map()
        m = (ew & sign) * ew
        n = 0
        while True:
            for t in trees_of_order(n):
                expected = 1 if t is EMPTY_FOREST else 0
                if abs(m(t) - expected) > tol:
                    return n - 1
            if n >= limit:
                raise RuntimeError(f"Order equals or exceeds limit of {limit}")
            n += 1

    def planar_order(self, tol: float = 1e-10, limit: int = 10) -> int:
        """Return the order of the RK scheme on ordered (planar) trees."""
        if not isinstance(tol, float):
            raise TypeError(f"tol must be a float, not {type(tol).__name__}.")
        return _check_planar_order(self._elementary_weights, tol, limit)

    def planar_antisymmetric_order(self, tol: float = 1e-10, limit: int = 10) -> int:
        """Return the antisymmetric order of the RK scheme on ordered trees (NCK)."""
        if not isinstance(tol, float):
            raise TypeError(f"tol must be a float, not {type(tol).__name__}.")
        ew = nck.character(self._elementary_weights)
        sign_ew = nck.character(lambda t: sign_factor(t) * ew(t))
        m = sign_ew * ew
        return _check_planar_antisymmetric_order(m, tol, limit)
