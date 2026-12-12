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

"""Commutator-free (CF) Lie group integrators."""

from __future__ import annotations

from functools import cache
from math import factorial

from .core.basis import EMPTY_ORDERED_FOREST, OrderedForest, PlanarTree
from .hopf.maps import Map, sign_factor
from .hopf.mkw import mkw
from .rk import RK, _check_planar_antisymmetric_order, _check_planar_order, _elementary_symbolic


class CFMethod:
    """A commutator-free Lie group integrator with *s* stages and *J* exponentials."""

    def __init__(self, a, betas, name: str | None = None) -> None:
        if not betas:
            raise ValueError("At least one exponential required.")
        self.s = len(betas[0])
        self.J = len(betas)
        if len(a) != self.s or any(len(row) != self.s for row in a):
            raise ValueError(
                f"Coefficient matrix A must be {self.s}x{self.s}, matching beta vector length."
            )
        for idx, beta in enumerate(betas):
            if len(beta) != self.s:
                raise ValueError(f"betas[{idx}] has length {len(beta)}, expected {self.s}.")
        self.a = a
        self.betas = betas
        self.name = name
        self.b = [sum(betas[idx][i] for idx in range(self.J)) for i in range(self.s)]
        self._lb_character: Map | None = None
        self._symbolic_lb_character: Map | None = None
        self._symmetry_defect: Map | None = None

    def projected_rk(self) -> RK:
        """Return the projected RK method with ``b = sum_l beta_l``."""
        return RK(self.a, self.b, name=f"{self.name} (projected)" if self.name else None)

    def exponential_rk(self, idx: int) -> RK:
        """Return the RK method ``(A, beta_idx)`` for the *idx*-th exponential (0-indexed)."""
        return RK(self.a, self.betas[idx])

    def lb_character(self) -> Map:
        """Return the MKW-bound Lie-Butcher series character ``alpha_J *_MKW ... *_MKW alpha_1``."""
        if self._lb_character is not None:
            return self._lb_character
        exp_maps = [
            mkw.character(self.exponential_rk(idx)._elementary_weights) for idx in range(self.J)
        ]
        result = exp_maps[0]
        for idx in range(1, self.J):
            result = exp_maps[idx] * result
        self._lb_character = result
        return result

    def symbolic_lb_character(self) -> Map:
        """Return the exact SymPy symbolic Lie-Butcher series character (bound to ``mkw``)."""
        if self._symbolic_lb_character is not None:
            return self._symbolic_lb_character

        import sympy

        a_sym = sympy.Matrix(
            self.s,
            self.s,
            lambda i, j: sympy.nsimplify(self.a[i][j], rational=True),
        )
        exp_maps: list[Map] = []
        for idx in range(self.J):
            b_l = sympy.Matrix(
                1,
                self.s,
                lambda _, i, idx=idx: sympy.nsimplify(self.betas[idx][i], rational=True),
            )
            memo: dict = {}

            def tree_fn(t, b_l=b_l, memo=memo):
                if t not in memo:
                    memo[t] = sympy.expand(_elementary_symbolic(t, a_sym, b_l, self.s))
                return memo[t]

            exp_maps.append(mkw.character(tree_fn))

        result = exp_maps[0]
        for idx in range(1, self.J):
            result = exp_maps[idx] * result
        self._symbolic_lb_character = result
        return result

    def symmetry_defect_map(self) -> Map:
        """Return the MKW symmetry defect ``D = (sign . alpha) *_MKW alpha``."""
        if self._symmetry_defect is not None:
            return self._symmetry_defect
        alpha = self.lb_character()
        sign_alpha = Map(
            lambda x: sign_factor(x) * alpha(x),
            algebra=mkw,
            extension="basis",
        )
        self._symmetry_defect = sign_alpha * alpha
        return self._symmetry_defect

    def planar_order(self, tol: float = 1e-10, limit: int = 10) -> int:
        """Return the classical order of the CF method on ordered trees."""
        return _check_planar_order(self.lb_character(), tol, limit)

    def planar_antisymmetric_order(self, tol: float = 1e-10, limit: int = 10) -> int:
        """Return the planar antisymmetric order of the CF method."""
        return _check_planar_antisymmetric_order(self.symmetry_defect_map(), tol, limit)


class ReusedStageCFMethod:
    """Low-storage reused-stage commutator-free Lie group integrator."""

    def __init__(self, a, b, name: str | None = None) -> None:
        if not b:
            raise ValueError("At least one exponential required.")
        if len(a) != len(b) - 1:
            raise ValueError(
                "Low-storage reused-stage coefficients must satisfy len(a) = len(b) - 1."
            )
        self.A = list(a)
        self.B = list(b)
        self.s = len(self.B)
        self.name = name
        self._lb_character: Map | None = None
        self._symbolic_lb_character: Map | None = None
        self._symmetry_defect: Map | None = None

    def _owren_rows(self, a_coeffs, b_coeffs):
        zero = b_coeffs[0] * 0
        one = zero + 1
        rows: list[list[list]] = [[] for _ in range(self.s + 1)]
        prefix: list[list] = []
        stage = [zero for _ in range(self.s)]
        stage[0] = one

        for i, coeff in enumerate(b_coeffs):
            prefix.append([coeff * weight for weight in stage])
            if i + 1 < self.s:
                rows[i + 1] = list(prefix)
                stage = [a_coeffs[i] * weight for weight in stage]
                stage[i + 1] = stage[i + 1] + one

        rows[self.s] = list(prefix)
        return rows, zero, one

    def _build_lb_character(self, a_coeffs, b_coeffs) -> Map:
        rows, zero, one = self._owren_rows(a_coeffs, b_coeffs)
        final_row = self.s

        @cache
        def g(row_index: int, exp_count: int, tree: PlanarTree):
            children = tree._children
            if not children:
                return one
            if exp_count == 0:
                return zero
            total = zero
            for split in range(len(children) + 1):
                left = PlanarTree._make_canonical(children[:split], 0)
                right = PlanarTree._make_canonical(children[split:], 0)
                total = total + (
                    g(row_index, exp_count - 1, left) * exp_character(row_index, exp_count, right)
                )
            return total

        @cache
        def exp_character(row_index: int, exp_count: int, tree: PlanarTree):
            children = tree._children
            if not children:
                return one
            total = one
            for ch in children:
                total = total * vector_field(row_index, exp_count, ch)  # type: ignore[arg-type]
            return total / factorial(len(children))

        @cache
        def vector_field(row_index: int, exp_count: int, tree: PlanarTree):
            coeffs = rows[row_index][exp_count - 1]
            total = zero
            for stage_index, coeff in enumerate(coeffs):
                total = total + coeff * g(stage_index, len(rows[stage_index]), tree)
            return total

        def _char(x):
            if x is EMPTY_ORDERED_FOREST:
                return one
            if type(x) is OrderedForest:
                if not x._trees:
                    return one
                grafted = PlanarTree._make_canonical(x._trees, 0)
                return g(final_row, len(rows[final_row]), grafted)
            grafted = PlanarTree._make_canonical((x,), 0)
            return g(final_row, len(rows[final_row]), grafted)

        return Map(_char, algebra=mkw, extension="basis")

    def projected_rk(self) -> RK:
        """Return the projected RK tableau induced by the low-storage recurrence."""
        zero = self.B[0] * 0
        one = zero + 1
        rows = [[zero for _ in range(self.s)] for _ in range(self.s)]
        cumulative = [zero for _ in range(self.s)]
        stage = [zero for _ in range(self.s)]
        stage[0] = one

        for i, coeff in enumerate(self.B):
            cumulative = [c + coeff * w for c, w in zip(cumulative, stage)]
            if i + 1 < self.s:
                rows[i + 1] = list(cumulative)
                stage = [self.A[i] * w for w in stage]
                stage[i + 1] = stage[i + 1] + one

        return RK(rows, cumulative, name=f"{self.name} (projected)" if self.name else None)

    def lb_character(self) -> Map:
        """Return the numerical MKW-bound LB character of the reused-stage method."""
        if self._lb_character is None:
            self._lb_character = self._build_lb_character(self.A, self.B)
        return self._lb_character

    def symbolic_lb_character(self) -> Map:
        """Return the exact SymPy MKW-bound LB character of the reused-stage method."""
        if self._symbolic_lb_character is not None:
            return self._symbolic_lb_character
        import sympy

        a_sym = [sympy.nsimplify(x, rational=True) for x in self.A]
        b_sym = [sympy.nsimplify(x, rational=True) for x in self.B]
        self._symbolic_lb_character = self._build_lb_character(a_sym, b_sym)
        return self._symbolic_lb_character

    def symmetry_defect_map(self) -> Map:
        """Return the MKW/LB symmetry defect ``D = (sign . alpha) *_MKW alpha``."""
        if self._symmetry_defect is None:
            alpha = self.lb_character()
            sign_alpha = Map(
                lambda x: sign_factor(x) * alpha(x),
                algebra=mkw,
                extension="basis",
            )
            self._symmetry_defect = sign_alpha * alpha
        return self._symmetry_defect

    def planar_order(self, tol: float = 1e-10, limit: int = 10) -> int:
        return _check_planar_order(self.lb_character(), tol, limit)

    def planar_antisymmetric_order(self, tol: float = 1e-10, limit: int = 10) -> int:
        return _check_planar_antisymmetric_order(self.symmetry_defect_map(), tol, limit)
