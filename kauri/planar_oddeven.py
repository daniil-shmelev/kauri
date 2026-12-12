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

"""Odd-even decomposition of the identity in the NCK (planar) Hopf algebra."""

from __future__ import annotations

from functools import cache
from typing import Any

from .core.basis import EMPTY_ORDERED_FOREST, PlanarTree, _BasisElement, _canonical_basis
from .core.linear import LinearCombination
from .hopf.maps import Map, sign_factor
from .hopf.nck import (
    _mul_ordered_basis,
    _nck_antipode_forest_basis,
    _nck_coproduct_tree_terms,
    nck,
)

__all__ = ["id_sqrt", "minus", "plus"]


def _apply_planar_id_sqrt_forest(b: _BasisElement) -> LinearCombination:
    if b is EMPTY_ORDERED_FOREST:
        return LinearCombination._from_dict({EMPTY_ORDERED_FOREST: 1}, "ordered_forest", clean=True)
    if type(b) is PlanarTree:
        return _planar_id_sqrt_tree(b)
    trees = b._trees  # type: ignore[attr-defined]
    res = _planar_id_sqrt_tree(trees[0])
    for i in range(1, len(trees)):
        res = res * _planar_id_sqrt_tree(trees[i])
    return res


@cache
def _planar_id_sqrt_tree(t: PlanarTree) -> LinearCombination:
    if not t._children:
        return LinearCombination._from_dict({t: 0.5}, "ordered_forest", clean=True)

    terms = _nck_coproduct_tree_terms(t)
    acc: dict[_BasisElement, Any] = {t: 0.5}
    for left, right, c in terms:
        if left is EMPTY_ORDERED_FOREST or right is EMPTY_ORDERED_FOREST:
            continue
        s_left = _apply_planar_id_sqrt_forest(left)
        s_right = _planar_id_sqrt_tree(right)  # type: ignore[arg-type]
        scale = -0.5 * c
        for bl, cl in s_left._terms.items():
            for br, cr in s_right._terms.items():
                prod = _canonical_basis(_mul_ordered_basis(bl, br))
                nv = acc.get(prod, 0.0) + scale * cl * cr
                if nv == 0.0:
                    acc.pop(prod, None)
                else:
                    acc[prod] = nv
    return LinearCombination._from_dict(acc, "ordered_forest", clean=True)


def _planar_id_sqrt_basis(b: _BasisElement) -> LinearCombination:
    if b._domain != "ordered_forest":
        raise TypeError(
            f"planar_oddeven.id_sqrt expects a PlanarTree or OrderedForest, "
            f"got {type(b).__name__}. Use oddeven.id_sqrt for Tree / Forest."
        )
    return _apply_planar_id_sqrt_forest(_canonical_basis(b))


@cache
def _planar_minus_tree(t: PlanarTree) -> LinearCombination:
    # minus(t) = mu o (S_bar @ id) o Delta(id_sqrt(t)), using nck.coproduct on LinearCombination!
    sq = _planar_id_sqrt_tree(t)
    cp = nck.coproduct(sq)
    acc: dict[_BasisElement, Any] = {}
    for tensor, c in cp._terms.items():
        left, right = tensor._factors  # type: ignore[attr-defined]
        s_left = _nck_antipode_forest_basis(left)
        scale = c * sign_factor(left)
        for bl, cl in s_left._terms.items():
            prod = _canonical_basis(_mul_ordered_basis(bl, right))
            nv = acc.get(prod, 0.0) + scale * cl
            if nv == 0.0:
                acc.pop(prod, None)
            else:
                acc[prod] = nv
    return LinearCombination._from_dict(acc, "ordered_forest", clean=True)


def _planar_minus_forest(b: _BasisElement) -> LinearCombination:
    if b is EMPTY_ORDERED_FOREST:
        return LinearCombination._from_dict({EMPTY_ORDERED_FOREST: 1}, "ordered_forest", clean=True)
    if type(b) is PlanarTree:
        return _planar_minus_tree(b)
    trees = b._trees  # type: ignore[attr-defined]
    res = _planar_minus_tree(trees[0])
    for i in range(1, len(trees)):
        res = res * _planar_minus_tree(trees[i])
    return res


def _planar_minus_basis(b: _BasisElement) -> LinearCombination:
    if b._domain != "ordered_forest":
        raise TypeError(
            f"planar_oddeven.minus expects a PlanarTree or OrderedForest, got {type(b).__name__}. "
            "Use oddeven.minus for Tree / Forest."
        )
    return _planar_minus_forest(_canonical_basis(b))


@cache
def _planar_plus_tree(t: PlanarTree) -> LinearCombination:
    # Recursive factorisation Id = Id^+ . Id^- in NCK:
    # plus(t) = t - minus(t) - sum' plus(left) . minus(right)
    terms = _nck_coproduct_tree_terms(t)
    acc: dict[_BasisElement, Any] = {t: 1.0}
    m_t = _planar_minus_tree(t)
    for mb, mc in m_t._terms.items():
        nv = acc.get(mb, 0.0) - mc
        if nv == 0.0:
            acc.pop(mb, None)
        else:
            acc[mb] = nv

    for left, right, c in terms:
        if left is EMPTY_ORDERED_FOREST or right is EMPTY_ORDERED_FOREST:
            continue
        p_left = _planar_plus_forest(left)
        m_right = _planar_minus_tree(right)  # type: ignore[arg-type]
        for pl_b, pl_c in p_left._terms.items():
            for mr_b, mr_c in m_right._terms.items():
                prod = _canonical_basis(_mul_ordered_basis(pl_b, mr_b))
                nv = acc.get(prod, 0.0) - c * pl_c * mr_c
                if nv == 0.0:
                    acc.pop(prod, None)
                else:
                    acc[prod] = nv
    return LinearCombination._from_dict(acc, "ordered_forest", clean=True)


def _planar_plus_forest(b: _BasisElement) -> LinearCombination:
    if b is EMPTY_ORDERED_FOREST:
        return LinearCombination._from_dict({EMPTY_ORDERED_FOREST: 1}, "ordered_forest", clean=True)
    if type(b) is PlanarTree:
        return _planar_plus_tree(b)
    trees = b._trees  # type: ignore[attr-defined]
    res = _planar_plus_tree(trees[0])
    for i in range(1, len(trees)):
        res = res * _planar_plus_tree(trees[i])
    return res


def _planar_plus_basis(b: _BasisElement) -> LinearCombination:
    if b._domain != "ordered_forest":
        raise TypeError(
            f"planar_oddeven.plus expects a PlanarTree or OrderedForest, got {type(b).__name__}. "
            "Use oddeven.plus for Tree / Forest."
        )
    return _planar_plus_forest(_canonical_basis(b))


id_sqrt = Map(_planar_id_sqrt_basis, algebra=nck, extension="basis")
"""Square root of the identity ``Id^{1/2}`` in the NCK convolution algebra."""

minus = Map(_planar_minus_basis, algebra=nck, extension="basis")
"""Odd (minus) component of the identity in the NCK Hopf algebra."""

plus = Map(_planar_plus_basis, algebra=nck, extension="basis")
"""Even (plus) component of the identity in the NCK Hopf algebra."""
