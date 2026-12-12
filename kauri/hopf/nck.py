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

"""The non-commutative Connes-Kreimer (NCK) Hopf algebra on planar forests."""

from __future__ import annotations

from functools import cache
from typing import Any

from ..core.basis import (
    EMPTY_ORDERED_FOREST,
    OrderedForest,
    PlanarTree,
    Tensor,
    _BasisElement,
    _canonical_basis,
)
from ..core.linear import LinearCombination
from .algebra import HopfAlgebra


def _mul_ordered_basis(a: _BasisElement, b: _BasisElement) -> _BasisElement:
    if a is EMPTY_ORDERED_FOREST:
        return b
    if b is EMPTY_ORDERED_FOREST:
        return a
    return OrderedForest._make(a.trees + b.trees)  # type: ignore[attr-defined]


@cache
def _nck_coproduct_tree_terms(
    t: PlanarTree,
) -> tuple[tuple[_BasisElement, _BasisElement, int], ...]:
    """Return ``((left, right, coeff), ...)`` for ``Delta_NCK(t)``."""
    children = t._children
    if not children:
        return ((EMPTY_ORDERED_FOREST, t, 1), (t, EMPTY_ORDERED_FOREST, 1))

    prod: dict[tuple[_BasisElement, tuple[PlanarTree, ...]], int] = {(EMPTY_ORDERED_FOREST, ()): 1}
    for ch in children:
        ch_terms = _nck_coproduct_tree_terms(ch)
        next_prod: dict[tuple[_BasisElement, tuple[PlanarTree, ...]], int] = {}
        for (l1, r1), c1 in prod.items():
            for l2, r2, c2 in ch_terms:
                nl = _canonical_basis(_mul_ordered_basis(l1, l2))
                nr = r1 if r2 is EMPTY_ORDERED_FOREST else (r1 + (r2,))  # type: ignore[operator]
                key = (nl, nr)
                next_prod[key] = next_prod.get(key, 0) + c1 * c2
        prod = next_prod

    color = t._color
    acc: dict[tuple[_BasisElement, _BasisElement], int] = {(t, EMPTY_ORDERED_FOREST): 1}
    for (left, r_children), coeff in prod.items():
        right = PlanarTree._make(r_children, color)
        key2 = (left, right)
        acc[key2] = acc.get(key2, 0) + coeff
    return tuple((left, right, c) for (left, right), c in acc.items())


@cache
def _nck_coproduct_basis(b: _BasisElement) -> LinearCombination:
    if b is EMPTY_ORDERED_FOREST:
        return LinearCombination._from_dict(
            {Tensor._make((EMPTY_ORDERED_FOREST, EMPTY_ORDERED_FOREST)): 1},
            "tensor",
            clean=True,
        )
    if type(b) is PlanarTree:
        terms = _nck_coproduct_tree_terms(b)
        return LinearCombination._from_dict(
            {Tensor._make((left, right)): c for left, right, c in terms},
            "tensor",
            clean=True,
        )
    # Multiplicative over ordered concatenation: Delta(t1 ... tk) = Delta(t1) ... Delta(tk)
    trees = b._trees  # type: ignore[attr-defined]
    acc: dict[tuple[_BasisElement, _BasisElement], int] = {
        (EMPTY_ORDERED_FOREST, EMPTY_ORDERED_FOREST): 1
    }
    for t in trees:
        t_terms = _nck_coproduct_tree_terms(t)
        next_acc: dict[tuple[_BasisElement, _BasisElement], int] = {}
        for (l1, r1), c1 in acc.items():
            for l2, r2, c2 in t_terms:
                key = (
                    _canonical_basis(_mul_ordered_basis(l1, l2)),
                    _canonical_basis(_mul_ordered_basis(r1, r2)),
                )
                next_acc[key] = next_acc.get(key, 0) + c1 * c2
        acc = next_acc
    return LinearCombination._from_dict(
        {Tensor._make((left, right)): c for (left, right), c in acc.items()},
        "tensor",
        clean=True,
    )


@cache
def _nck_antipode_tree(t: PlanarTree) -> LinearCombination:
    if not t._children:
        return LinearCombination._from_dict({t: -1}, "ordered_forest", clean=True)
    terms = _nck_coproduct_tree_terms(t)
    acc: dict[_BasisElement, Any] = {t: -1}
    for left, right, c in terms:
        if left is EMPTY_ORDERED_FOREST or right is EMPTY_ORDERED_FOREST:
            continue
        s_left = _nck_antipode_forest_basis(left)
        for sl_basis, sl_coeff in s_left._terms.items():
            prod = _canonical_basis(_mul_ordered_basis(sl_basis, right))
            nv = acc.get(prod, 0) - c * sl_coeff
            if nv == 0:
                acc.pop(prod, None)
            else:
                acc[prod] = nv
    return LinearCombination._from_dict(acc, "ordered_forest", clean=True)


def _nck_antipode_forest_basis(b: _BasisElement) -> LinearCombination:
    """Anti-homomorphic antipode: ``S(t1 ... tk) = S(tk) ... S(t1)``."""
    if b is EMPTY_ORDERED_FOREST:
        return LinearCombination._from_dict({EMPTY_ORDERED_FOREST: 1}, "ordered_forest", clean=True)
    if type(b) is PlanarTree:
        return _nck_antipode_tree(b)
    trees = b._trees  # type: ignore[attr-defined]
    res = _nck_antipode_tree(trees[-1])
    for i in range(len(trees) - 2, -1, -1):
        res = res * _nck_antipode_tree(trees[i])
    return res


class NCKHopfAlgebra(HopfAlgebra):
    """The non-commutative Connes-Kreimer Hopf algebra on ordered planar forests."""

    name = "NCK"
    domain = "ordered_forest"
    is_commutative = False
    is_cocommutative = False
    antipode_is_anti = True
    default_extension = "concat"
    unit = EMPTY_ORDERED_FOREST

    def clear_cache(self) -> None:
        super().clear_cache()
        _nck_coproduct_tree_terms.cache_clear()
        _nck_coproduct_basis.cache_clear()
        _nck_antipode_tree.cache_clear()

    def _product_basis(self, a: _BasisElement, b: _BasisElement) -> _BasisElement:
        return _canonical_basis(_mul_ordered_basis(a, b))

    def _counit_basis(self, b: _BasisElement) -> int:
        return 1 if b is EMPTY_ORDERED_FOREST else 0

    def _coproduct_basis(self, b: _BasisElement) -> LinearCombination:
        return _nck_coproduct_basis(b)

    def _antipode_basis(self, b: _BasisElement) -> LinearCombination:
        return _nck_antipode_forest_basis(b)


nck = NCKHopfAlgebra()

__all__ = ["NCKHopfAlgebra", "nck"]
