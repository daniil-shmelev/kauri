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

"""Odd-even decomposition of the identity in the BCK Hopf algebra."""

from __future__ import annotations

from functools import cache
from typing import Any

from .core.basis import EMPTY_FOREST, Tree, _BasisElement, _canonical_basis
from .core.linear import LinearCombination
from .hopf.bck import (
    _bck_antipode_forest_basis,
    _bck_coproduct_tree_terms,
    _mul_forest_basis,
    bck,
)
from .hopf.maps import Map, sign_factor

__all__ = ["id_sqrt", "minus", "plus"]


def _apply_id_sqrt_forest(b: _BasisElement) -> LinearCombination:
    if b is EMPTY_FOREST:
        return LinearCombination._from_dict({EMPTY_FOREST: 1}, "forest", clean=True)
    if type(b) is Tree:
        return _id_sqrt_tree(b)
    trees = b._trees  # type: ignore[attr-defined]
    res = _id_sqrt_tree(trees[0])
    for i in range(1, len(trees)):
        res = res * _id_sqrt_tree(trees[i])
    return res


@cache
def _id_sqrt_tree(t: Tree) -> LinearCombination:
    if not t._children:
        return LinearCombination._from_dict({t: 0.5}, "forest", clean=True)

    # Mid-terms of Delta(t): (Id * Id)(t) - 2*t = sum' left * right
    terms = _bck_coproduct_tree_terms(t)
    acc: dict[_BasisElement, Any] = {t: 0.5}
    for left, right, c in terms:
        if left is EMPTY_FOREST or right is EMPTY_FOREST:
            continue
        # id_sqrt(left * right) = id_sqrt(left) * id_sqrt(right)
        s_left = _apply_id_sqrt_forest(left)
        s_right = _id_sqrt_tree(right)  # type: ignore[arg-type]
        scale = -0.5 * c
        for bl, cl in s_left._terms.items():
            for br, cr in s_right._terms.items():
                prod = _canonical_basis(_mul_forest_basis(bl, br))
                nv = acc.get(prod, 0.0) + scale * cl * cr
                if nv == 0.0:
                    acc.pop(prod, None)
                else:
                    acc[prod] = nv
    return LinearCombination._from_dict(acc, "forest", clean=True)


def _id_sqrt_basis(b: _BasisElement) -> LinearCombination:
    if b._domain != "forest":
        raise TypeError(
            f"oddeven.id_sqrt expects a Tree or Forest, got {type(b).__name__}. "
            "Use planar_oddeven.id_sqrt for PlanarTree / OrderedForest."
        )
    return _apply_id_sqrt_forest(_canonical_basis(b))


@cache
def _minus_tree(t: Tree) -> LinearCombination:
    # minus(t) = mu o (sign o S @ id) o Delta(id_sqrt(t))
    sq = _id_sqrt_tree(t)
    acc: dict[_BasisElement, Any] = {}
    for basis, coeff in sq._terms.items():
        cp = bck._coproduct_basis(basis)
        for tensor, c_cp in cp._terms.items():
            left, right = tensor._factors  # type: ignore[attr-defined]
            s_left = _bck_antipode_forest_basis(left)
            scale = coeff * c_cp * sign_factor(left)
            for bl, cl in s_left._terms.items():
                prod = _canonical_basis(_mul_forest_basis(bl, right))
                nv = acc.get(prod, 0.0) + scale * cl
                if nv == 0.0:
                    acc.pop(prod, None)
                else:
                    acc[prod] = nv
    return LinearCombination._from_dict(acc, "forest", clean=True)


def _minus_forest(b: _BasisElement) -> LinearCombination:
    if b is EMPTY_FOREST:
        return LinearCombination._from_dict({EMPTY_FOREST: 1}, "forest", clean=True)
    if type(b) is Tree:
        return _minus_tree(b)
    trees = b._trees  # type: ignore[attr-defined]
    res = _minus_tree(trees[0])
    for i in range(1, len(trees)):
        res = res * _minus_tree(trees[i])
    return res


def _minus_basis(b: _BasisElement) -> LinearCombination:
    if b._domain != "forest":
        raise TypeError(
            f"oddeven.minus expects a Tree or Forest, got {type(b).__name__}. "
            "Use planar_oddeven.minus for PlanarTree / OrderedForest."
        )
    return _minus_forest(_canonical_basis(b))


@cache
def _plus_tree(t: Tree) -> LinearCombination:
    # plus = id * (minus o S)
    terms = _bck_coproduct_tree_terms(t)
    acc: dict[_BasisElement, Any] = {}
    for left, right, c in terms:
        s_right = _bck_antipode_forest_basis(right)
        for sr_basis, sr_coeff in s_right._terms.items():
            m_sr = _minus_forest(sr_basis)
            scale = c * sr_coeff
            for mb, mc in m_sr._terms.items():
                prod = _canonical_basis(_mul_forest_basis(left, mb))
                nv = acc.get(prod, 0.0) + scale * mc
                if nv == 0.0:
                    acc.pop(prod, None)
                else:
                    acc[prod] = nv
    return LinearCombination._from_dict(acc, "forest", clean=True)


def _plus_forest(b: _BasisElement) -> LinearCombination:
    if b is EMPTY_FOREST:
        return LinearCombination._from_dict({EMPTY_FOREST: 1}, "forest", clean=True)
    if type(b) is Tree:
        return _plus_tree(b)
    trees = b._trees  # type: ignore[attr-defined]
    res = _plus_tree(trees[0])
    for i in range(1, len(trees)):
        res = res * _plus_tree(trees[i])
    return res


def _plus_basis(b: _BasisElement) -> LinearCombination:
    if b._domain != "forest":
        raise TypeError(
            f"oddeven.plus expects a Tree or Forest, got {type(b).__name__}. "
            "Use planar_oddeven.plus for PlanarTree / OrderedForest."
        )
    return _plus_forest(_canonical_basis(b))


id_sqrt = Map(_id_sqrt_basis, algebra=bck, extension="basis")
"""Square root of the identity ``Id^{1/2}`` in the BCK convolution algebra."""

minus = Map(_minus_basis, algebra=bck, extension="basis")
"""Odd (minus) component of the identity in the BCK Hopf algebra."""

plus = Map(_plus_basis, algebra=bck, extension="basis")
"""Even (plus) component of the identity in the BCK Hopf algebra."""
