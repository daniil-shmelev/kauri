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

"""The Grossman-Larson (GL) Hopf algebra and shared GL/PGL base class."""

from __future__ import annotations

import itertools
from collections import defaultdict
from functools import cache
from typing import Any, ClassVar

from ..core.basis import Tensor, Tree, _BasisElement, _TreeBase
from ..core.linear import LinearCombination
from ..core.scalars import is_scalar
from .algebra import HopfAlgebra
from .maps import Map, ident


def _gl_graft_node(
    node: Tree,
    vertex_branches: dict[int, list[Tree]],
    current_idx: int,
) -> tuple[Tree, int]:
    """Recursively graft branches at pre-order vertex indices of *node*."""
    new_branches = vertex_branches.get(current_idx)
    next_idx = current_idx + 1
    processed: list[Tree] = []
    for ch in node._children:
        new_ch, next_idx = _gl_graft_node(ch, vertex_branches, next_idx)  # type: ignore[arg-type]
        processed.append(new_ch)
    if new_branches:
        processed.extend(new_branches)
    if not new_branches and tuple(processed) == node._children:
        return node, next_idx
    return Tree._make(tuple(processed), node._color), next_idx


@cache
def _gl_product_trees(s: Tree, t: Tree) -> LinearCombination:
    """Compute the GL grafting product ``s ._GL t`` directly on ``Tree`` objects."""
    branches = t._children
    k = len(branches)
    if k == 0:
        return LinearCombination._from_dict({s: 1}, "forest", clean=True)
    n = s._nodes
    acc: dict[_BasisElement, int] = {}
    for assignment in itertools.product(range(n), repeat=k):
        vb: dict[int, list[Tree]] = defaultdict(list)
        for i, v in enumerate(assignment):
            vb[v].append(branches[i])  # type: ignore[arg-type]
        grafted, _ = _gl_graft_node(s, vb, 0)
        acc[grafted] = acc.get(grafted, 0) + 1
    return LinearCombination._from_dict(acc, "forest", clean=True)


class _BaseGLHopfAlgebra(HopfAlgebra):
    """Shared implementation for non-planar GL and planar PGL Hopf algebras."""

    _tree_cls: ClassVar[type[_TreeBase]]
    is_commutative = False
    is_cocommutative = True
    antipode_is_anti = True
    default_extension = "basis"

    def __init__(self) -> None:
        super().__init__()
        self._coproduct_cache: dict[_TreeBase, LinearCombination] = {}

    def clear_cache(self) -> None:
        super().clear_cache()
        self._coproduct_cache.clear()

    def _validate_tree(self, x: Any, op_name: str) -> _TreeBase:
        if type(x) is self._tree_cls:
            return x
        raise TypeError(
            f"{self.name}.{op_name} requires a non-empty {self._tree_cls.__name__}, "
            f"got {type(x).__name__}."
        )

    def _validate_element(self, x: Any, op_name: str) -> None:
        if type(x) is self._tree_cls:
            return
        if isinstance(x, LinearCombination):
            if not x._terms:
                return
            if x._domain != self.domain:
                raise TypeError(
                    f"{self.name}.{op_name} expects {self._tree_cls.__name__} or "
                    f"LinearCombination over {self._tree_cls.__name__}, got domain {x._domain!r}."
                )
            for b in x._terms:
                if type(b) is not self._tree_cls:
                    raise TypeError(
                        f"{self.name}.{op_name} requires non-empty {self._tree_cls.__name__} "
                        f"basis elements, got {type(b).__name__}."
                    )
            return
        raise TypeError(
            f"{self.name}.{op_name} expects {self._tree_cls.__name__} or LinearCombination, "
            f"got {type(x).__name__}."
        )

    def _validate_basis_for_coalgebra(self, b: _BasisElement, op_name: str) -> _BasisElement:
        return self._validate_tree(b, op_name)

    def _degree(self, b: _BasisElement) -> int:
        # Grading in GL/PGL is number of edges = |V| - 1
        return b.nodes() - 1

    def _counit_basis(self, b: _BasisElement) -> int:
        t = self._validate_tree(b, "counit")
        return 1 if not t._children else 0

    def _coproduct_basis(self, b: _BasisElement) -> LinearCombination:
        t = self._validate_tree(b, "coproduct")
        cached = self._coproduct_cache.get(t)
        if cached is not None:
            return cached

        children = t._children
        k = len(children)
        color = t._color
        tcls = self._tree_cls

        acc: dict[_BasisElement, int] = {}
        for mask in itertools.product((0, 1), repeat=k):
            left_ch = tuple(children[i] for i in range(k) if mask[i])
            right_ch = tuple(children[i] for i in range(k) if not mask[i])
            lt = tcls._make_canonical(left_ch, color)
            rt = tcls._make_canonical(right_ch, color)
            key = Tensor._make((lt, rt))
            acc[key] = acc.get(key, 0) + 1

        res = LinearCombination._from_dict(acc, "tensor", clean=True)
        self._coproduct_cache[t] = res
        return res

    def _antipode_basis(self, b: _BasisElement) -> LinearCombination:
        t = self._validate_tree(b, "antipode")
        cached = self._antipode_cache.get(t)
        if cached is not None:
            return cached
        if not t._children:
            res = LinearCombination._from_dict({t: 1}, self.domain, clean=True)
            self._antipode_cache[t] = res
            return res

        cp = self._coproduct_basis(t)
        acc: dict[_BasisElement, Any] = {t: -1}
        for tensor, c in cp._terms.items():
            left, right = tensor._factors  # type: ignore[attr-defined]
            if left == t or right == t:
                continue
            s_left = self._antipode_basis(left)
            for sl_tree, sl_coeff in s_left._terms.items():
                prod = self._product_basis(sl_tree, right)
                scale = -c * sl_coeff
                for p_tree, p_coeff in prod._terms.items():  # type: ignore[union-attr]
                    nv = acc.get(p_tree, 0) + scale * p_coeff
                    if nv == 0:
                        acc.pop(p_tree, None)
                    else:
                        acc[p_tree] = nv
        res = LinearCombination._from_dict(acc, self.domain, clean=True)
        self._antipode_cache[t] = res
        return res

    def _conv_inverse(self, f: Map) -> Map:
        if f is ident:
            return self.antipode
        fb = self.bind(f)
        val = fb._eval_basis(self.unit)
        if not is_scalar(val):
            raise TypeError(
                f"{self.name}.map_power with negative exponent requires a scalar-valued map "
                f"(or ident), got {type(val).__name__} on the unit tree."
            )
        return super()._conv_inverse(f)


class GLHopfAlgebra(_BaseGLHopfAlgebra):
    """The non-planar Grossman-Larson Hopf algebra on rooted trees."""

    name = "GL"
    domain = "forest"
    _tree_cls = Tree
    unit = Tree._make_canonical((), 0)

    def clear_cache(self) -> None:
        super().clear_cache()
        _gl_product_trees.cache_clear()

    def _product_basis(self, a: _BasisElement, b: _BasisElement) -> LinearCombination:
        return _gl_product_trees(
            self._validate_tree(a, "product"),  # type: ignore[arg-type]
            self._validate_tree(b, "product"),  # type: ignore[arg-type]
        )


gl = GLHopfAlgebra()

__all__ = ["GLHopfAlgebra", "_BaseGLHopfAlgebra", "gl"]
