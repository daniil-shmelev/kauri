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
The planar Grossman-Larson Hopf algebra module
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from functools import cache
from itertools import combinations, combinations_with_replacement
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


def _pgl_combine(a: Any, b: Any) -> Any:
    """PGL product that falls back to scalar multiplication for scalar arguments."""
    if _is_scalar(a) or _is_scalar(b):
        return a * b
    return product(a, b)


# ---------------------------------------------------------------------------
# Internal helpers: grafting product
# ---------------------------------------------------------------------------


def _interleave(existing: tuple, new: list) -> Iterator[tuple]:
    """Generate all interleavings of two sequences, preserving internal order of each."""
    m, p = len(existing), len(new)
    if p == 0:
        yield tuple(existing)
        return
    if m == 0:
        yield tuple(new)
        return
    total = m + p
    for positions in combinations(range(total), p):
        pos_set = set(positions)
        result = []
        ei, ni = 0, 0
        for i in range(total):
            if i in pos_set:
                result.append(new[ni])
                ni += 1
            else:
                result.append(existing[ei])
                ei += 1
        yield tuple(result)


def _planar_graft_helper(
    s_repr: tuple, vertex_branches: dict[int, list[tuple]], current_idx: int
) -> list[tuple[tuple, int]]:
    """Recursively graft branches at specified vertices of s,
    generating all planar interleavings.

    Returns a list of ``(new_repr, next_idx)`` pairs.
    """
    root_color = s_repr[-1]
    children = s_repr[:-1]
    new_branches = vertex_branches.get(current_idx, [])

    next_idx = current_idx + 1

    # Process each child recursively — each may produce multiple results
    child_option_lists = []
    for child_repr in children:
        options = _planar_graft_helper(child_repr, vertex_branches, next_idx)
        next_idx = options[0][1]
        child_option_lists.append([opt[0] for opt in options])

    # Cartesian product of all child options (lazy iteration)
    child_combos = iter_product(*child_option_lists) if child_option_lists else [()]

    # For each combo, interleave with new branches at all positions
    results = []
    for combo in child_combos:
        for interleaved in _interleave(combo, new_branches):
            results.append((interleaved + (root_color,), next_idx))

    return results


def _pgl_product_trees(s: PlanarTree, t: PlanarTree) -> list[PlanarTree]:
    """Compute planar GL grafting product s . t for two PlanarTrees.

    Returns a list of PlanarTrees (with repetitions).  For each monotone
    assignment of t's branches to vertices of s (preserving left-to-right
    order), all planar interleavings of new branches among existing children
    are generated.
    """
    branch_reprs = t.list_repr[:-1]
    k = len(branch_reprs)
    n = s.nodes()

    results = []
    for assignment in combinations_with_replacement(range(n), k):
        vb: dict[int, list[tuple]] = defaultdict(list)
        for i, v in enumerate(assignment):
            vb[v].append(branch_reprs[i])
        for result_repr, _ in _planar_graft_helper(s.list_repr, vb, 0):
            results.append(PlanarTree(result_repr))

    return results


def _pgl_product_linear(s_forestsum: ForestSum, t: PlanarTree) -> ForestSum:
    """Extend the planar GL product linearly: ForestSum ._PGL PlanarTree -> ForestSum."""
    return gl_product_linear(s_forestsum, t, _pgl_product_trees)


# ---------------------------------------------------------------------------
# Counit, coproduct, antipode
# ---------------------------------------------------------------------------

counit_impl = gl_counit_impl


@cache
def coproduct_impl(t: PlanarTree) -> TensorProductSum:
    return gl_coproduct_impl(t, PlanarTree, "PGL", Tree, "gl")


@cache
def antipode_impl(t: PlanarTree) -> ForestSum:
    return gl_antipode_step(t, PlanarTree, coproduct_impl, antipode_impl, _pgl_product_linear)


# ---------------------------------------------------------------------------
# Public wrappers
# ---------------------------------------------------------------------------

counit = Map(counit_impl)
counit.__doc__ = """
The counit :math:`\\varepsilon_{PGL}` of the planar Grossman-Larson Hopf algebra.

:type: Map

**Example usage:**

.. kauri-exec::

    print(pgl.counit(PlanarTree([])))  # Returns 1
    print(pgl.counit(PlanarTree([[]])))  # Returns 0
"""


def _safe_antipode(t: Any) -> ForestSum:
    if not isinstance(t, PlanarTree):
        hint = " For non-planar trees, use gl.antipode instead." if isinstance(t, Tree) else ""
        raise TypeError(f"Argument to pgl.antipode must be a PlanarTree, not {type(t)}.{hint}")
    return antipode_impl(t)


antipode = Map(_safe_antipode, anti=True)
antipode.__doc__ = """
The antipode :math:`S_{PGL}` of the planar Grossman-Larson Hopf algebra.

Since the planar GL algebra is noncommutative, the antipode is an
anti-homomorphism: :math:`S(t_1 t_2) = S(t_2) S(t_1)`. This map uses
``anti=True`` to ensure forests are processed in reversed order.

:type: Map

**Example usage:**

.. kauri-exec::

    t = PlanarTree([[[]],[]])
    kr.display(pgl.antipode(t))
"""


def coproduct(t: PlanarTree) -> TensorProductSum:
    """
    The coproduct :math:`\\Delta_{PGL}` of the planar Grossman-Larson Hopf algebra.

    For a tree :math:`t = B_+(t_1, \\ldots, t_k)`:

    .. math::

        \\Delta_{PGL}(t) = \\sum_{S \\subseteq \\{1,\\ldots,k\\}}
            B_+(t_i : i \\in S) \\otimes B_+(t_j : j \\notin S)

    where sibling order is preserved on both sides.

    :param t: planar tree
    :type t: PlanarTree
    :rtype: TensorProductSum

    **Example usage:**

    .. kauri-exec::

        t = PlanarTree([[[]],[]])
        kr.display(pgl.coproduct(t))
    """
    if not isinstance(t, PlanarTree):
        hint = " For non-planar trees, use gl.coproduct instead." if isinstance(t, Tree) else ""
        raise TypeError(f"Argument to pgl.coproduct must be a PlanarTree, not {type(t)}.{hint}")
    if t.list_repr is None:
        raise TypeError("PGL coproduct is not defined for the empty tree")
    return coproduct_impl(t)


def product(s: PlanarTree | ForestSum, t: PlanarTree | ForestSum) -> ForestSum:
    """
    The planar Grossman-Larson grafting product.

    For trees :math:`s` and :math:`t = B_+(b_1, \\ldots, b_k)`, sums over all
    monotone assignments of :math:`b_1, \\ldots, b_k` to vertices of :math:`s`
    (preserving left-to-right order), interleaving assigned branches at all
    positions among existing children.

    Extends bilinearly to ForestSum arguments.

    :param s: left operand
    :type s: PlanarTree or ForestSum
    :param t: right operand
    :type t: PlanarTree or ForestSum
    :rtype: ForestSum

    **Example usage:**

    .. kauri-exec::

        kr.display(pgl.product(PlanarTree([[]]), PlanarTree([[]])))
    """
    return gl_product_dispatch(s, t, PlanarTree, Tree, _pgl_product_linear, "PGL", "gl")


def map_product(f: Map, g: Map) -> Map:
    """
    Returns the convolution product of scalar-valued maps in the planar GL
    Hopf algebra, defined by

    .. math::

        (f \\cdot g)(t) := \\mu \\circ (f \\otimes g) \\circ \\Delta_{PGL}(t)

    :param f: f
    :type f: Map
    :param g: g
    :type g: Map
    :rtype: Map
    """
    return gl_map_product(f, g, "pgl", coproduct_impl, _pgl_combine)


def map_power(f: Map, exponent: int) -> Map:
    """
    Returns the convolution power of a map in the planar GL Hopf algebra.

    Negative exponents require scalar-valued maps.

    :param f: f
    :type f: Map
    :param exponent: exponent
    :type exponent: int
    :rtype: Map
    """
    return gl_map_power(
        f,
        exponent,
        "pgl",
        PlanarTree([]),
        coproduct_impl,
        counit_impl,
        antipode_impl,
        _pgl_combine,
        "nck",
    )
