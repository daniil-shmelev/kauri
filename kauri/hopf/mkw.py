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

"""The Munthe-Kaas-Wright (MKW) Hopf algebra on ordered planar forests."""

from __future__ import annotations

import itertools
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


def _basis_from_trees(trees: tuple[PlanarTree, ...]) -> _BasisElement:
    k = len(trees)
    if k == 0:
        return EMPTY_ORDERED_FOREST
    if k == 1:
        return trees[0]
    return OrderedForest._make_canonical(trees)


@cache
def _shuffle_trees_dict(
    trees1: tuple[PlanarTree, ...],
    trees2: tuple[PlanarTree, ...],
) -> tuple[tuple[_BasisElement, int], ...]:
    """Return ``((basis_element, multiplicity), ...)`` for the shuffle product of two tuples."""
    m = len(trees1)
    n = len(trees2)
    if m == 0:
        return ((_basis_from_trees(trees2), 1),)
    if n == 0:
        return ((_basis_from_trees(trees1), 1),)

    total = m + n
    acc: dict[_BasisElement, int] = {}
    for positions in itertools.combinations(range(total), m):
        pos_set = set(positions)
        merged: list[PlanarTree] = []
        i1 = 0
        i2 = 0
        for k in range(total):
            if k in pos_set:
                merged.append(trees1[i1])
                i1 += 1
            else:
                merged.append(trees2[i2])
                i2 += 1
        key = OrderedForest._make_canonical(tuple(merged))
        acc[key] = acc.get(key, 0) + 1
    return tuple(acc.items())


def _shuffle_acc_with_trees(
    acc: dict[_BasisElement, int],
    trees: tuple[PlanarTree, ...],
) -> dict[_BasisElement, int]:
    """Shuffle every basis element in *acc* with *trees*, returning a fresh dict."""
    if not trees:
        return acc
    out: dict[_BasisElement, int] = {}
    for b, c in acc.items():
        for sb, sc in _shuffle_trees_dict(b.trees, trees):  # type: ignore[attr-defined]
            out[sb] = out.get(sb, 0) + c * sc
    return out


@cache
def _mkw_coproduct_tree_terms(
    t: PlanarTree,
) -> tuple[tuple[_BasisElement, _BasisElement, int], ...]:
    """Left-admissible-cuts coproduct ``Delta_MKW(t)`` as ``((left, right, coeff), ...)``."""
    children = t._children
    if not children:
        return ((EMPTY_ORDERED_FOREST, t, 1), (t, EMPTY_ORDERED_FOREST, 1))

    color = t._color
    k = len(children)
    child_internal: list[list[tuple[_BasisElement, PlanarTree, int]]] = []
    for ch in children:
        cp = _mkw_coproduct_tree_terms(ch)  # type: ignore[arg-type]
        internal = [(left, right, c) for left, right, c in cp if right is not EMPTY_ORDERED_FOREST]  # type: ignore[misc]
        child_internal.append(internal)  # type: ignore[arg-type]

    acc: dict[tuple[_BasisElement, _BasisElement], int] = {(t, EMPTY_ORDERED_FOREST): 1}

    for m in range(k + 1):
        prefix_trees: tuple[PlanarTree, ...] = children[:m]  # type: ignore[assignment]
        remaining = child_internal[m:]
        if not remaining:
            right_leaf = PlanarTree._make_canonical((), color)
            left_prefix = _basis_from_trees(prefix_trees)
            key = (left_prefix, right_leaf)
            acc[key] = acc.get(key, 0) + 1
            continue

        for picks in itertools.product(*remaining):
            coeff = 1
            right_children: list[PlanarTree] = []
            sh_acc: dict[_BasisElement, int] = {picks[0][0]: 1}
            coeff *= picks[0][2]
            right_children.append(picks[0][1])

            for idx in range(1, len(picks)):
                l_i, r_i, c_i = picks[idx]
                coeff *= c_i
                right_children.append(r_i)
                sh_acc = _shuffle_acc_with_trees(sh_acc, l_i.trees)  # type: ignore[attr-defined]

            if prefix_trees:
                sh_acc = _shuffle_acc_with_trees(sh_acc, prefix_trees)

            right = PlanarTree._make_canonical(tuple(right_children), color)
            for sf, sc in sh_acc.items():
                key = (sf, right)
                acc[key] = acc.get(key, 0) + coeff * sc

    return tuple((left, right, c) for (left, right), c in acc.items())


@cache
def _mkw_coproduct_forest_terms(
    trees: tuple[PlanarTree, ...],
) -> tuple[tuple[_BasisElement, _BasisElement, int], ...]:
    """MKW forest coproduct via ``(id @ B_-) (Delta(B_+(w)) - B_+(w) @ 1)``."""
    if not trees:
        return ((EMPTY_ORDERED_FOREST, EMPTY_ORDERED_FOREST, 1),)
    if len(trees) == 1:
        return _mkw_coproduct_tree_terms(trees[0])

    parent = PlanarTree._make_canonical(trees, 0)
    parent_terms = _mkw_coproduct_tree_terms(parent)
    acc: dict[tuple[_BasisElement, _BasisElement], int] = {}
    for left, right, c in parent_terms:
        if right is EMPTY_ORDERED_FOREST and left == parent:
            continue
        if right is EMPTY_ORDERED_FOREST:
            new_right: _BasisElement = EMPTY_ORDERED_FOREST
        else:
            new_right = _basis_from_trees(right._children)  # type: ignore[attr-defined]
        key = (left, new_right)
        acc[key] = acc.get(key, 0) + c
    return tuple((left, right, c) for (left, right), c in acc.items())


@cache
def _mkw_coproduct_basis(b: _BasisElement) -> LinearCombination:
    if b is EMPTY_ORDERED_FOREST:
        return LinearCombination._from_dict(
            {Tensor._make((EMPTY_ORDERED_FOREST, EMPTY_ORDERED_FOREST)): 1},
            "tensor",
            clean=True,
        )
    if type(b) is PlanarTree:
        terms = _mkw_coproduct_tree_terms(b)
    else:
        terms = _mkw_coproduct_forest_terms(b._trees)  # type: ignore[attr-defined]
    return LinearCombination._from_dict(
        {Tensor._make((left, right)): c for left, right, c in terms},
        "tensor",
        clean=True,
    )


@cache
def _mkw_antipode_basis(b: _BasisElement) -> LinearCombination:
    if b is EMPTY_ORDERED_FOREST:
        return LinearCombination._from_dict({EMPTY_ORDERED_FOREST: 1}, "ordered_forest", clean=True)
    if type(b) is PlanarTree:
        if not b._children:
            return LinearCombination._from_dict({b: -1}, "ordered_forest", clean=True)
        terms = _mkw_coproduct_tree_terms(b)
    else:
        terms = _mkw_coproduct_forest_terms(b._trees)  # type: ignore[attr-defined]

    acc: dict[_BasisElement, Any] = {b: -1}
    for left, right, c in terms:
        if left is EMPTY_ORDERED_FOREST or right is EMPTY_ORDERED_FOREST:
            continue
        s_left = _mkw_antipode_basis(left)
        right_trees = right.trees  # type: ignore[attr-defined]
        for sl_basis, sl_coeff in s_left._terms.items():
            scale = -c * sl_coeff
            for sf, sc in _shuffle_trees_dict(sl_basis.trees, right_trees):  # type: ignore[attr-defined]
                nv = acc.get(sf, 0) + scale * sc
                if nv == 0:
                    acc.pop(sf, None)
                else:
                    acc[sf] = nv
    return LinearCombination._from_dict(acc, "ordered_forest", clean=True)


class MKWHopfAlgebra(HopfAlgebra):
    """The Munthe-Kaas-Wright Hopf algebra ``(OF, shuffle, Delta_MKW)``."""

    name = "MKW"
    domain = "ordered_forest"
    is_commutative = True
    is_cocommutative = False
    antipode_is_anti = False
    default_extension = "shuffle"
    unit = EMPTY_ORDERED_FOREST

    def clear_cache(self) -> None:
        super().clear_cache()
        _shuffle_trees_dict.cache_clear()
        _mkw_coproduct_tree_terms.cache_clear()
        _mkw_coproduct_forest_terms.cache_clear()
        _mkw_coproduct_basis.cache_clear()
        _mkw_antipode_basis.cache_clear()

    def _product_basis(self, a: _BasisElement, b: _BasisElement) -> LinearCombination:
        terms = _shuffle_trees_dict(a.trees, b.trees)  # type: ignore[attr-defined]
        return LinearCombination._from_dict(dict(terms), "ordered_forest", clean=True)

    def shuffle_product(self, a: Any, b: Any) -> Any:
        """Alias for :meth:`product`, computing the commutative shuffle product."""
        return self.product(a, b)

    def _counit_basis(self, b: _BasisElement) -> int:
        return 1 if b is EMPTY_ORDERED_FOREST else 0

    def _coproduct_basis(self, b: _BasisElement) -> LinearCombination:
        return _mkw_coproduct_basis(_canonical_basis(b))

    def _antipode_basis(self, b: _BasisElement) -> LinearCombination:
        return _mkw_antipode_basis(_canonical_basis(b))


mkw = MKWHopfAlgebra()

__all__ = ["MKWHopfAlgebra", "mkw"]
