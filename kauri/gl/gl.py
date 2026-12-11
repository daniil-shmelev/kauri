# Copyright 2025 Daniil Shmelev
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

"""
The Grossman-Larson Hopf algebra module
"""

from __future__ import annotations

from collections import defaultdict
from functools import cache
from itertools import product as iter_product
from typing import Any

from .._gl_common import (
    gl_antipode_step,
    gl_coproduct_impl,
    gl_counit_impl,
    gl_map_power,
    gl_map_product,
    gl_product_dispatch,
    gl_product_linear,
)
from ..maps import Map
from ..trees import ForestSum, PlanarTree, TensorProductSum, Tree, _is_scalar


def _gl_combine(a: Any, b: Any) -> Any:
    """GL product that falls back to scalar multiplication for scalar arguments."""
    if _is_scalar(a) or _is_scalar(b):
        return a * b
    return product(a, b)


# ---------------------------------------------------------------------------
# Internal helpers: grafting product
# ---------------------------------------------------------------------------


def _graft_helper(
    s_repr: tuple, vertex_branches: dict[int, list[tuple]], current_idx: int
) -> tuple[tuple, int]:
    """Recursively graft branches at specified vertices of s.

    Vertices are numbered in pre-order (root = ``current_idx``).

    :param s_repr: Labelled tuple representation of tree *s*.
    :type s_repr: tuple
    :param vertex_branches: Maps vertex index to list of branch ``list_repr`` values to graft.
    :type vertex_branches: dict
    :param current_idx: Pre-order index of the current node.
    :type current_idx: int
    :returns: Pair ``(new_repr, next_idx)``.
    :rtype: tuple[tuple, int]
    """
    root_color = s_repr[-1]
    children = s_repr[:-1]

    new_branches = vertex_branches.get(current_idx, [])

    next_idx = current_idx + 1
    processed = []
    for child_repr in children:
        new_child, next_idx = _graft_helper(child_repr, vertex_branches, next_idx)
        processed.append(new_child)

    all_children = tuple(processed) + tuple(new_branches)
    return all_children + (root_color,), next_idx


def _gl_product_trees(s: Tree, t: Tree) -> list[Tree]:
    """Compute GL grafting product s · t for two Trees.

    Returns a list of Trees (with repetitions corresponding to
    different vertex assignments).  The list has |V(s)|^k entries,
    where k is the number of children of t's root.
    """
    branch_reprs = t.list_repr[:-1]  # child representations of t
    k = len(branch_reprs)
    n = s.nodes()

    results = []
    for assignment in iter_product(range(n), repeat=k):
        vb: dict[int, list[tuple]] = defaultdict(list)
        for i, v in enumerate(assignment):
            vb[v].append(branch_reprs[i])
        result_repr, _ = _graft_helper(s.list_repr, vb, 0)
        results.append(Tree(result_repr))

    return results


def _gl_product_linear(s_forestsum: ForestSum, t: Tree) -> ForestSum:
    """Extend the GL product linearly: ForestSum ·_GL Tree -> ForestSum."""
    return gl_product_linear(s_forestsum, t, _gl_product_trees)


# ---------------------------------------------------------------------------
# Counit, coproduct, antipode
# ---------------------------------------------------------------------------

counit_impl = gl_counit_impl


@cache
def coproduct_impl(t: Tree) -> TensorProductSum:
    return gl_coproduct_impl(t, Tree, "GL", PlanarTree, "pgl")


@cache
def antipode_impl(t: Tree) -> ForestSum:
    return gl_antipode_step(t, Tree, coproduct_impl, antipode_impl, _gl_product_linear)


# ---------------------------------------------------------------------------
# Public wrappers
# ---------------------------------------------------------------------------

counit = Map(counit_impl)
counit.__doc__ = """
The counit :math:`\\varepsilon_{GL}` of the Grossman-Larson Hopf algebra.

:type: Map

**Example usage:**

.. kauri-exec::

    print(gl.counit(Tree([])))  # Returns 1
    print(gl.counit(Tree([[]])))  # Returns 0
"""


def _safe_antipode(t: Any) -> ForestSum:
    if not isinstance(t, Tree):
        hint = " For planar trees, use pgl.antipode instead." if isinstance(t, PlanarTree) else ""
        raise TypeError(f"Argument to gl.antipode must be a Tree, not {type(t)}.{hint}")
    return antipode_impl(t)


antipode = Map(_safe_antipode)
antipode.__doc__ = """
The antipode :math:`S_{GL}` of the Grossman-Larson Hopf algebra.

:type: Map

**Example usage:**

.. kauri-exec::

    t = Tree([[],[]])
    kr.display(gl.antipode(t))
"""


def coproduct(t: Tree) -> TensorProductSum:
    """
    The coproduct :math:`\\Delta_{GL}` of the Grossman-Larson Hopf algebra.

    For a tree :math:`t = B_+(t_1, \\ldots, t_k)`:

    .. math::

        \\Delta_{GL}(t) = \\sum_{S \\subseteq \\{1,\\ldots,k\\}}
            B_+(t_i : i \\in S) \\otimes B_+(t_j : j \\notin S)

    :param t: tree
    :type t: Tree
    :rtype: TensorProductSum

    **Example usage:**

    .. kauri-exec::

        t = Tree([[[]],[]])
        kr.display(gl.coproduct(t))
    """
    if not isinstance(t, Tree):
        hint = " For planar trees, use pgl.coproduct instead." if isinstance(t, PlanarTree) else ""
        raise TypeError(f"Argument to gl.coproduct must be a Tree, not {type(t)}.{hint}")
    if t.list_repr is None:
        raise TypeError("GL coproduct is not defined for the empty tree")
    return coproduct_impl(t)


def product(s: Tree | ForestSum, t: Tree | ForestSum) -> ForestSum:
    """
    The Grossman-Larson grafting product.

    For trees :math:`s` and :math:`t = B_+(b_1, \\ldots, b_k)`, sums over all
    ways of attaching each :math:`b_i` to a vertex of :math:`s`:

    .. math::

        s \\cdot_{GL} t = \\sum_{f: \\{1,\\ldots,k\\} \\to V(s)}
            \\mathrm{graft}(s, b_1, \\ldots, b_k, f)

    Extends bilinearly to ForestSum arguments.

    :param s: left operand
    :type s: Tree or ForestSum
    :param t: right operand
    :type t: Tree or ForestSum
    :rtype: ForestSum

    **Example usage:**

    .. kauri-exec::

        kr.display(gl.product(Tree([[]]), Tree([[]])))
    """
    return gl_product_dispatch(s, t, Tree, PlanarTree, _gl_product_linear, "GL", "pgl")


def map_product(f: Map, g: Map) -> Map:
    """
    Returns the convolution product of scalar-valued maps in the GL Hopf algebra,
    defined by

    .. math::

        (f \\cdot g)(t) := \\mu \\circ (f \\otimes g) \\circ \\Delta_{GL} (t)

    :param f: f
    :type f: Map
    :param g: g
    :type g: Map
    :rtype: Map

    **Example usage:**

    .. kauri-exec::

        f = Map(lambda x: 1 if len(x.list_repr) == 1 else 0)
        g = gl.map_product(f, f)
        print(g(Tree([[]])))
    """
    return gl_map_product(f, g, "gl", coproduct_impl, _gl_combine)


def map_power(f: Map, exponent: int) -> Map:
    """
    Returns the convolution power of a map in the GL Hopf algebra.

    For negative exponents, the convolution inverse is computed via the
    recursive formula specific to the GL coproduct, then raised to the
    corresponding positive power. Negative exponents require scalar-valued maps.

    :param f: f
    :type f: Map
    :param exponent: exponent
    :type exponent: int
    :rtype: Map

    **Example usage:**

    .. kauri-exec::

        f = Map(lambda x: 1 if len(x.list_repr) == 1 else 0)
        f_sq = gl.map_power(f, 2)
        print(f_sq(Tree([[]])))
    """
    return gl_map_power(
        f,
        exponent,
        "gl",
        Tree([]),
        coproduct_impl,
        counit_impl,
        antipode_impl,
        _gl_combine,
        "bck",
    )
