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

"""The planar Grossman-Larson (PGL) Hopf algebra on planar rooted trees."""

from __future__ import annotations

import itertools
from collections import defaultdict
from functools import cache

from ..core.basis import PlanarTree, _BasisElement
from ..core.linear import LinearCombination
from .gl import _BaseGLHopfAlgebra


def _interleave(
    existing: tuple[PlanarTree, ...],
    new: list[PlanarTree],
):
    """Yield all order-preserving interleavings of *existing* and *new*."""
    m = len(existing)
    p = len(new)
    if p == 0:
        yield existing
        return
    if m == 0:
        yield tuple(new)
        return
    total = m + p
    for positions in itertools.combinations(range(total), p):
        pos_set = set(positions)
        merged: list[PlanarTree] = []
        ei = 0
        ni = 0
        for idx in range(total):
            if idx in pos_set:
                merged.append(new[ni])
                ni += 1
            else:
                merged.append(existing[ei])
                ei += 1
        yield tuple(merged)


def _pgl_graft_node(
    node: PlanarTree,
    vertex_branches: dict[int, list[PlanarTree]],
    current_idx: int,
) -> tuple[list[PlanarTree], int]:
    """Recursively graft branches at pre-order indices of *node* with all planar interleavings."""
    new_branches = vertex_branches.get(current_idx)
    next_idx = current_idx + 1

    child_option_lists: list[list[PlanarTree]] = []
    for ch in node._children:
        options, next_idx = _pgl_graft_node(ch, vertex_branches, next_idx)  # type: ignore[arg-type]
        child_option_lists.append(options)

    color = node._color
    if not child_option_lists:
        if not new_branches:
            return [node], next_idx
        return [PlanarTree._make_canonical(tuple(new_branches), color)], next_idx

    results: list[PlanarTree] = []
    if not new_branches:
        for combo in itertools.product(*child_option_lists):
            results.append(PlanarTree._make_canonical(combo, color))
    else:
        for combo in itertools.product(*child_option_lists):
            for interleaved in _interleave(combo, new_branches):
                results.append(PlanarTree._make_canonical(interleaved, color))
    return results, next_idx


@cache
def _pgl_product_trees(s: PlanarTree, t: PlanarTree) -> LinearCombination:
    """Compute the planar GL grafting product ``s ._PGL t`` directly on ``PlanarTree`` objects."""
    branches = t._children
    k = len(branches)
    if k == 0:
        return LinearCombination._from_dict({s: 1}, "ordered_forest", clean=True)
    n = s._nodes
    acc: dict[_BasisElement, int] = {}
    for assignment in itertools.combinations_with_replacement(range(n), k):
        vb: dict[int, list[PlanarTree]] = defaultdict(list)
        for i, v in enumerate(assignment):
            vb[v].append(branches[i])  # type: ignore[arg-type]
        trees, _ = _pgl_graft_node(s, vb, 0)
        for tr in trees:
            acc[tr] = acc.get(tr, 0) + 1
    return LinearCombination._from_dict(acc, "ordered_forest", clean=True)


class PGLHopfAlgebra(_BaseGLHopfAlgebra):
    """The planar Grossman-Larson Hopf algebra on planar rooted trees."""

    name = "PGL"
    domain = "ordered_forest"
    _tree_cls = PlanarTree
    unit = PlanarTree._make_canonical((), 0)

    def clear_cache(self) -> None:
        super().clear_cache()
        _pgl_product_trees.cache_clear()

    def _product_basis(self, a: _BasisElement, b: _BasisElement) -> LinearCombination:
        return _pgl_product_trees(
            self._validate_tree(a, "product"),  # type: ignore[arg-type]
            self._validate_tree(b, "product"),  # type: ignore[arg-type]
        )


pgl = PGLHopfAlgebra()

__all__ = ["PGLHopfAlgebra", "pgl"]
