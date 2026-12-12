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

"""The Butcher-Connes-Kreimer (BCK) Hopf algebra on non-planar rooted trees."""

from __future__ import annotations

from functools import cache
from typing import Any

from ..core.basis import (
    EMPTY_FOREST,
    Forest,
    Tensor,
    Tree,
    _BasisElement,
    _canonical_basis,
)
from ..core.linear import LinearCombination
from .algebra import HopfAlgebra


def _mul_forest_basis(a: _BasisElement, b: _BasisElement) -> _BasisElement:
    if a is EMPTY_FOREST:
        return b
    if b is EMPTY_FOREST:
        return a
    return Forest._make(a.trees + b.trees)  # type: ignore[attr-defined]


@cache
def _bck_coproduct_tree_terms(t: Tree) -> tuple[tuple[_BasisElement, _BasisElement, int], ...]:
    """Return ``((left, right, coeff), ...)`` for ``Delta_BCK(t)``."""
    children = t._children
    if not children:
        return ((EMPTY_FOREST, t, 1), (t, EMPTY_FOREST, 1))

    # Multiply child coproducts directly in a plain dict:
    # key = (left_basis, right_child_tuple) -> coeff
    prod: dict[tuple[_BasisElement, tuple[Tree, ...]], int] = {(EMPTY_FOREST, ()): 1}
    for ch in children:
        ch_terms = _bck_coproduct_tree_terms(ch)
        next_prod: dict[tuple[_BasisElement, tuple[Tree, ...]], int] = {}
        for (l1, r1), c1 in prod.items():
            for l2, r2, c2 in ch_terms:
                nl = _canonical_basis(_mul_forest_basis(l1, l2))
                nr = r1 if r2 is EMPTY_FOREST else (r1 + (r2,))  # type: ignore[operator]
                key = (nl, nr)
                next_prod[key] = next_prod.get(key, 0) + c1 * c2
        prod = next_prod

    color = t._color
    acc: dict[tuple[_BasisElement, _BasisElement], int] = {(t, EMPTY_FOREST): 1}
    for (left, r_children), coeff in prod.items():
        right = Tree._make(r_children, color)
        key2 = (left, right)
        acc[key2] = acc.get(key2, 0) + coeff
    return tuple((left, right, c) for (left, right), c in acc.items())


@cache
def _bck_coproduct_basis(b: _BasisElement) -> LinearCombination:
    if b is EMPTY_FOREST:
        return LinearCombination._from_dict(
            {Tensor._make((EMPTY_FOREST, EMPTY_FOREST)): 1}, "tensor", clean=True
        )
    if type(b) is Tree:
        terms = _bck_coproduct_tree_terms(b)
        return LinearCombination._from_dict(
            {Tensor._make((left, right)): c for left, right, c in terms},
            "tensor",
            clean=True,
        )
    # Multi-tree Forest: multiplicative extension Delta(t1 ... tk) = Delta(t1) ... Delta(tk)
    trees = b._trees  # type: ignore[attr-defined]
    acc: dict[tuple[_BasisElement, _BasisElement], int] = {(EMPTY_FOREST, EMPTY_FOREST): 1}
    for t in trees:
        t_terms = _bck_coproduct_tree_terms(t)
        next_acc: dict[tuple[_BasisElement, _BasisElement], int] = {}
        for (l1, r1), c1 in acc.items():
            for l2, r2, c2 in t_terms:
                key = (
                    _canonical_basis(_mul_forest_basis(l1, l2)),
                    _canonical_basis(_mul_forest_basis(r1, r2)),
                )
                next_acc[key] = next_acc.get(key, 0) + c1 * c2
        acc = next_acc
    return LinearCombination._from_dict(
        {Tensor._make((left, right)): c for (left, right), c in acc.items()},
        "tensor",
        clean=True,
    )


@cache
def _bck_antipode_tree(t: Tree) -> LinearCombination:
    if not t._children:
        return LinearCombination._from_dict({t: -1}, "forest", clean=True)
    terms = _bck_coproduct_tree_terms(t)
    acc: dict[_BasisElement, Any] = {t: -1}
    for left, right, c in terms:
        if left is EMPTY_FOREST or right is EMPTY_FOREST:
            continue
        s_left = _bck_antipode_forest_basis(left)
        for sl_basis, sl_coeff in s_left._terms.items():
            prod = _canonical_basis(_mul_forest_basis(sl_basis, right))
            nv = acc.get(prod, 0) - c * sl_coeff
            if nv == 0:
                acc.pop(prod, None)
            else:
                acc[prod] = nv
    return LinearCombination._from_dict(acc, "forest", clean=True)


def _bck_antipode_forest_basis(b: _BasisElement) -> LinearCombination:
    if b is EMPTY_FOREST:
        return LinearCombination._from_dict({EMPTY_FOREST: 1}, "forest", clean=True)
    if type(b) is Tree:
        return _bck_antipode_tree(b)
    trees = b._trees  # type: ignore[attr-defined]
    res = _bck_antipode_tree(trees[0])
    for i in range(1, len(trees)):
        res = res * _bck_antipode_tree(trees[i])
    return res


class BCKHopfAlgebra(HopfAlgebra):
    """The Butcher-Connes-Kreimer Hopf algebra on non-planar forests."""

    name = "BCK"
    domain = "forest"
    is_commutative = True
    is_cocommutative = False
    antipode_is_anti = False
    default_extension = "concat"
    unit = EMPTY_FOREST

    def clear_cache(self) -> None:
        super().clear_cache()
        _bck_coproduct_tree_terms.cache_clear()
        _bck_coproduct_basis.cache_clear()
        _bck_antipode_tree.cache_clear()

    def _product_basis(self, a: _BasisElement, b: _BasisElement) -> _BasisElement:
        return _canonical_basis(_mul_forest_basis(a, b))

    def _counit_basis(self, b: _BasisElement) -> int:
        return 1 if b is EMPTY_FOREST else 0

    def _coproduct_basis(self, b: _BasisElement) -> LinearCombination:
        return _bck_coproduct_basis(b)

    def _antipode_basis(self, b: _BasisElement) -> LinearCombination:
        return _bck_antipode_forest_basis(b)


bck = BCKHopfAlgebra()

__all__ = ["BCKHopfAlgebra", "bck"]
