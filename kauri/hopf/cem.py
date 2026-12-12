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

"""The Calaque-Ebrahimi-Fard-Manchon (CEM) extraction-contraction Hopf algebra."""

from __future__ import annotations

import itertools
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
from .maps import Map, exact_weights

_BULLET = Tree._make_canonical((), 0)


def _cem_unit_reduce_basis(b: _BasisElement) -> _BasisElement:
    """Reduce single-node trees (of any color) as the unit ``Tree([])`` of CEM."""
    if b is EMPTY_FOREST:
        return _BULLET
    if type(b) is Tree:
        return _BULLET if not b._children else b
    # Forest
    kept = tuple(t for t in b._trees if t._children)  # type: ignore[attr-defined]
    if not kept:
        return _BULLET
    if len(kept) == 1:
        return kept[0]
    return Forest._make_canonical(kept)


def _cem_unit_reduce_value(val: Any) -> Any:
    if isinstance(val, _BasisElement):
        return _cem_unit_reduce_basis(val)
    if isinstance(val, LinearCombination):
        if not val._terms or val._domain != "forest":
            return val
        acc: dict[_BasisElement, Any] = {}
        for b, c in val._terms.items():
            rb = _cem_unit_reduce_basis(b)
            nv = acc.get(rb, 0) + c
            if nv == 0:
                acc.pop(rb, None)
            else:
                acc[rb] = nv
        return LinearCombination._from_dict(acc, "forest", clean=True)
    return val


def _cem_mul_basis(a: _BasisElement, b: _BasisElement) -> _BasisElement:
    ra = _cem_unit_reduce_basis(a)
    rb = _cem_unit_reduce_basis(b)
    if ra is _BULLET:
        return rb
    if rb is _BULLET:
        return ra
    return _canonical_basis(Forest._make(ra.trees + rb.trees))  # type: ignore[attr-defined]


@cache
def _cem_coproduct_helper(t: Tree) -> tuple[tuple[Tree, tuple[Tree, ...], Tree], ...]:
    """Recursive edge-contraction enumeration for a non-empty tree *t*.

    Each returned triple ``(root_comp, detached_trees, contracted_tree)``
    represents one choice of edges to contract:

    - ``root_comp``: the extracted subtree containing *t*'s root (needed by
      parent recursion when the edge above *t* is contracted).
    - ``detached_trees``: all other extracted subtrees from *t*.
    - ``contracted_tree``: the quotient tree obtained by contracting the
      chosen edges (keeping each root's color).
    """
    children = t._children
    if not children:
        return ((t, (), t),)

    color = t._color
    child_results = tuple(_cem_coproduct_helper(ch) for ch in children)
    k = len(children)

    out: list[tuple[Tree, tuple[Tree, ...], Tree]] = []
    for edges in itertools.product((0, 1), repeat=k):
        for picks in itertools.product(*child_results):
            root_comp_children: list[Tree] = []
            detached: list[Tree] = []
            contracted_children: list[Tree] = []
            for edge, (rc, det, q) in zip(edges, picks):
                if edge:
                    root_comp_children.append(rc)
                    if det:
                        detached.extend(det)
                    if q._children:
                        contracted_children.extend(q._children)
                else:
                    detached.append(rc)
                    if det:
                        detached.extend(det)
                    contracted_children.append(q)
            new_rc = Tree._make(tuple(root_comp_children), color)
            new_q = Tree._make(tuple(contracted_children), color)
            out.append((new_rc, tuple(detached), new_q))
    return tuple(out)


@cache
def _cem_coproduct_tree_raw(t: Tree) -> LinearCombination:
    """Raw CEM coproduct preserving colored single-node factors (for convolution)."""
    if not t._children:
        return LinearCombination._from_dict({Tensor._make((t, t)): 1}, "tensor", clean=True)
    acc: dict[_BasisElement, int] = {}
    for rc, det, q in _cem_coproduct_helper(t):
        left = _canonical_basis(Forest._make((rc,) + det))
        key = Tensor._make((left, q))
        acc[key] = acc.get(key, 0) + 1
    return LinearCombination._from_dict(acc, "tensor", clean=True)


@cache
def _cem_coproduct_tree_reduced(t: Tree) -> LinearCombination:
    """Unit-reduced CEM coproduct (single-node trees of all colors reduce to ``Tree([])``)."""
    if not t._children:
        return LinearCombination._from_dict(
            {Tensor._make((_BULLET, _BULLET)): 1}, "tensor", clean=True
        )
    acc: dict[_BasisElement, int] = {}
    for rc, det, q in _cem_coproduct_helper(t):
        kept = tuple(x for x in (rc,) + det if x._children)
        if not kept:
            left: _BasisElement = _BULLET
        elif len(kept) == 1:
            left = kept[0]
        else:
            left = Forest._make(kept)
        right = _BULLET if not q._children else q
        key = Tensor._make((left, right))
        acc[key] = acc.get(key, 0) + 1
    return LinearCombination._from_dict(acc, "tensor", clean=True)


def _cem_coproduct_forest(b: _BasisElement, *, raw: bool) -> LinearCombination:
    if b is EMPTY_FOREST:
        return LinearCombination._from_dict(
            {Tensor._make((_BULLET, _BULLET)): 1}, "tensor", clean=True
        )
    if type(b) is Tree:
        return _cem_coproduct_tree_raw(b) if raw else _cem_coproduct_tree_reduced(b)
    trees = b._trees  # type: ignore[attr-defined]
    fn = _cem_coproduct_tree_raw if raw else _cem_coproduct_tree_reduced
    res = fn(trees[0])
    for i in range(1, len(trees)):
        nxt = fn(trees[i])
        acc: dict[_BasisElement, Any] = {}
        for t1, c1 in res._terms.items():
            l1, r1 = t1._factors  # type: ignore[attr-defined]
            for t2, c2 in nxt._terms.items():
                l2, r2 = t2._factors  # type: ignore[attr-defined]
                if raw:
                    nl = _canonical_basis(Forest._make(l1.trees + l2.trees))  # type: ignore[attr-defined]
                    nr = _canonical_basis(Forest._make(r1.trees + r2.trees))  # type: ignore[attr-defined]
                else:
                    nl = _cem_mul_basis(l1, l2)
                    nr = _cem_mul_basis(r1, r2)
                key = Tensor._make((nl, nr))
                acc[key] = acc.get(key, 0) + c1 * c2
        res = LinearCombination._from_dict(acc, "tensor", clean=True)
    return res


@cache
def _cem_antipode_tree(t: Tree) -> LinearCombination:
    if not t._children:
        return LinearCombination._from_dict({_BULLET: 1}, "forest", clean=True)
    cp = _cem_coproduct_tree_reduced(t)
    acc: dict[_BasisElement, Any] = {t: -1}
    for tensor, c in cp._terms.items():
        branches, subtree = tensor._factors  # type: ignore[attr-defined]
        if branches == t or subtree == t:
            continue
        s_sub = _cem_antipode_tree(subtree)  # type: ignore[arg-type]
        for sb, sc in s_sub._terms.items():
            prod = _cem_mul_basis(sb, branches)
            nv = acc.get(prod, 0) - c * sc
            if nv == 0:
                acc.pop(prod, None)
            else:
                acc[prod] = nv
    return LinearCombination._from_dict(acc, "forest", clean=True)


def _cem_antipode_basis(b: _BasisElement) -> LinearCombination:
    if b is EMPTY_FOREST:
        return LinearCombination._from_dict({_BULLET: 1}, "forest", clean=True)
    if type(b) is Tree:
        return _cem_antipode_tree(b)
    trees = b._trees  # type: ignore[attr-defined]
    res = _cem_antipode_tree(trees[0])
    for i in range(1, len(trees)):
        nxt = _cem_antipode_tree(trees[i])
        acc: dict[_BasisElement, Any] = {}
        for b1, c1 in res._terms.items():
            for b2, c2 in nxt._terms.items():
                prod = _cem_mul_basis(b1, b2)
                nv = acc.get(prod, 0) + c1 * c2
                if nv == 0:
                    acc.pop(prod, None)
                else:
                    acc[prod] = nv
        res = LinearCombination._from_dict(acc, "forest", clean=True)
    return res


class CEMHopfAlgebra(HopfAlgebra):
    """The Calaque-Ebrahimi-Fard-Manchon Hopf algebra for B-series substitution."""

    name = "CEM"
    domain = "forest"
    is_commutative = True
    is_cocommutative = False
    antipode_is_anti = False
    default_extension = "concat"
    unit = _BULLET

    def clear_cache(self) -> None:
        super().clear_cache()
        _cem_coproduct_helper.cache_clear()
        _cem_coproduct_tree_raw.cache_clear()
        _cem_coproduct_tree_reduced.cache_clear()
        _cem_antipode_tree.cache_clear()

    def _degree(self, b: _BasisElement) -> int:
        if b is EMPTY_FOREST:
            return 0
        # Grading in CEM is number of edges = |V| - #trees
        return b.nodes() - len(b.trees)  # type: ignore[attr-defined]

    def _product_basis(self, a: _BasisElement, b: _BasisElement) -> _BasisElement:
        return _cem_mul_basis(a, b)

    def _counit_basis(self, b: _BasisElement) -> int:
        if b is EMPTY_FOREST:
            return 1
        if type(b) is Tree:
            return 1 if not b._children else 0
        # Forest of only single-node trees reduces to unit
        return 1 if all(not t._children for t in b._trees) else 0  # type: ignore[attr-defined]

    def _coproduct_basis(self, b: _BasisElement) -> LinearCombination:
        return _cem_coproduct_forest(b, raw=False)

    def _convolution_coproduct(self, b: _BasisElement) -> LinearCombination:
        return _cem_coproduct_forest(b, raw=True)

    def _postprocess_convolve(self, value: Any) -> Any:
        return _cem_unit_reduce_value(value)

    def _antipode_basis(self, b: _BasisElement) -> LinearCombination:
        return _cem_antipode_basis(b)

    def convolve(self, f: Map, g: Map) -> Map:
        """CEM substitution convolution ``(f *_CEM g)(t)``.

        On ``EMPTY_FOREST`` returns ``g(EMPTY_FOREST)`` (matching Chartier-Hairer-Vilmart
        B-series substitution conventions where the empty tree coefficient is preserved).
        """
        raw_conv = super().convolve(f, g)
        gb = self.bind(g)

        def _cem_conv(b: _BasisElement) -> Any:
            if b is EMPTY_FOREST:
                return gb._eval_basis(EMPTY_FOREST)
            return raw_conv._eval_basis(b)

        return Map(_cem_conv, algebra=self, extension="basis")

    # ── B-series backward error analysis operations ─────────────────────

    def exp(self, phi: Map) -> Map:
        """B-series substitution exponential ``exp(phi) = phi *_CEM e``."""
        return self.convolve(phi, exact_weights)

    def log(self, phi: Map) -> Map:
        """B-series substitution logarithm ``log(phi) = phi *_CEM e^{*(-1)}``."""
        e_inv = exact_weights & self.antipode
        return self.convolve(phi, e_inv)

    def modified_equation(self, phi: Map) -> Map:
        """Modified vector field character ``phi_tilde = log(phi)``."""
        return self.log(phi)

    def preprocessed_integrator(self, phi: Map) -> Map:
        """Preprocessed integrator character ``e *_CEM phi^{*(-1)}``."""
        phi_inv = self.bind(phi) & self.antipode
        return self.convolve(exact_weights, phi_inv)


cem = CEMHopfAlgebra()

__all__ = ["CEMHopfAlgebra", "cem"]
