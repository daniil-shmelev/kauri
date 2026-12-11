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

"""Shared implementation helpers for the Grossman-Larson (GL) and planar GL (PGL) Hopf algebras."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from itertools import product as iter_product
from typing import Any

from .generic_algebra import func_power, func_product
from .maps import Map
from .trees import ZERO_FOREST_SUM, ForestSum, TensorProductSum, _is_scalar


def gl_counit_impl(t: Any) -> int:
    """Return 1 if ``t`` is the single-vertex tree, otherwise 0."""
    if t.list_repr is None:
        return 0
    return 1 if len(t.list_repr) == 1 else 0


def gl_coproduct_impl(
    t: Any,
    tree_cls: type,
    algebra_name: str,
    alt_tree_cls: type,
    alt_module: str,
) -> TensorProductSum:
    """Compute the GL/PGL coproduct on a tree by splitting root children into subsets."""
    if not isinstance(t, tree_cls):
        hint = (
            f" For {'planar' if alt_module == 'pgl' else 'non-planar'} trees, "
            f"use {alt_module}.coproduct instead."
            if isinstance(t, alt_tree_cls)
            else ""
        )
        raise TypeError(
            f"Argument to {algebra_name.lower()}.coproduct must be a {tree_cls.__name__}, "
            f"not {type(t).__name__}.{hint}"
        )
    if t.list_repr is None:
        raise TypeError(f"{algebra_name} coproduct is not defined for the empty tree")

    root_color = t.list_repr[-1]
    children = t.list_repr[:-1]
    k = len(children)

    terms = []
    for mask in iter_product([0, 1], repeat=k):
        left_children = tuple(children[i] for i in range(k) if mask[i] == 1)
        right_children = tuple(children[i] for i in range(k) if mask[i] == 0)
        left_tree = tree_cls(left_children + (root_color,))
        right_tree = tree_cls(right_children + (root_color,))
        terms.append((1, left_tree.as_forest(), right_tree.as_forest()))

    return TensorProductSum(tuple(terms)).simplify()


def gl_product_linear(
    s_forestsum: ForestSum,
    t: Any,
    product_trees_fn: Callable[[Any, Any], list[Any]],
) -> ForestSum:
    """Extend a GL/PGL tree grafting product linearly: ``ForestSum . Tree -> ForestSum``."""
    terms = []
    for c, f in s_forestsum.term_list:
        s = f.tree_list[0]
        if s.list_repr is None:
            continue
        for tree in product_trees_fn(s, t):
            terms.append((c, tree.as_forest()))
    if not terms:
        return ZERO_FOREST_SUM
    return ForestSum(tuple(terms)).simplify()


def gl_antipode_step(
    t: Any,
    tree_cls: type,
    coproduct_fn: Callable[[Any], TensorProductSum],
    antipode_fn: Callable[[Any], ForestSum],
    product_linear_fn: Callable[[ForestSum, Any], ForestSum],
) -> ForestSum:
    """Compute one step of the recursive GL/PGL antipode."""
    if t.list_repr is None:
        return tree_cls([]).as_forest_sum()
    if len(t.list_repr) == 1:
        return t.as_forest_sum()

    cp = coproduct_fn(t)
    out = -t.as_forest_sum()
    for c, left_forest, right_forest in cp:
        left = left_forest[0]
        right = right_forest[0]
        if left.equals(t) or right.equals(t):
            continue
        s_left = antipode_fn(left)
        out = out - c * product_linear_fn(s_left, right)

    return out.simplify()


def gl_conv_inverse(
    func: Callable[[Any], Any],
    bullet: Any,
    coproduct_fn: Callable[[Any], TensorProductSum],
) -> Callable[[Any], Any]:
    """Return a cached callable evaluating the GL/PGL convolution inverse of a scalar map."""

    @cache
    def inv(t: Any) -> Any:
        if t.list_repr is None:
            return func(t)
        if len(t.list_repr) == 1:
            return 1 / func(t)

        cp = coproduct_fn(t)
        inv_bullet = inv(bullet)
        result: Any = 0
        for c, lf, rf in cp:
            right = rf[0]
            if right.equals(t):
                continue
            left = lf[0]
            result += c * func(left) * inv(right)
        return -inv_bullet * result

    return inv


def gl_product_dispatch(
    s: Any,
    t: Any,
    tree_cls: type,
    alt_tree_cls: type,
    product_linear_fn: Callable[[ForestSum, Any], ForestSum],
    algebra_name: str,
    alt_module: str,
) -> ForestSum:
    """Bilinearly dispatch the GL/PGL grafting product on tree or ForestSum operands."""
    if isinstance(s, tree_cls):
        if s.list_repr is None:
            raise TypeError(f"{algebra_name} product is not defined for the empty tree")
        s = s.as_forest_sum()
    if isinstance(t, tree_cls):
        if t.list_repr is None:
            raise TypeError(f"{algebra_name} product is not defined for the empty tree")
        t = t.as_forest_sum()
    if isinstance(s, ForestSum) and isinstance(t, ForestSum):
        result = ZERO_FOREST_SUM
        for c, f in t.term_list:
            tree = f.tree_list[0]
            if tree.list_repr is None:
                continue
            result = result + c * product_linear_fn(s, tree)
        return result.simplify()

    hint = (
        f" For {'planar' if alt_module == 'pgl' else 'non-planar'} trees, "
        f"use {alt_module}.product instead."
        if isinstance(s, alt_tree_cls) or isinstance(t, alt_tree_cls)
        else ""
    )
    raise TypeError(
        f"{algebra_name} product expects {tree_cls.__name__} or ForestSum arguments, "
        f"got ({type(s)}, {type(t)}).{hint}"
    )


def gl_map_product(
    f: Map,
    g: Map,
    module_name: str,
    coproduct_fn: Callable[[Any], TensorProductSum],
    combine_fn: Callable[[Any, Any], Any],
) -> Map:
    """Validate and construct the GL/PGL convolution product of two Maps."""
    if not (isinstance(f, Map) and isinstance(g, Map)):
        raise TypeError(
            f"Arguments in {module_name}.map_product must be of type Map, "
            f"not {type(f)} and {type(g)}"
        )
    return Map(
        lambda t: func_product(
            t, f.func, g.func, coproduct_fn, singleton_reduce=True, product=combine_fn
        )
    )


def gl_map_power(
    f: Map,
    exponent: int,
    module_name: str,
    bullet: Any,
    coproduct_fn: Callable[[Any], TensorProductSum],
    counit_fn: Callable[[Any], int],
    antipode_fn: Callable[[Any], ForestSum],
    combine_fn: Callable[[Any, Any], Any],
    alt_power_module: str,
) -> Map:
    """Validate and construct the GL/PGL convolution power of a Map."""
    if not isinstance(f, Map):
        raise TypeError(f"f must be a Map, not {type(f)}")
    if not isinstance(exponent, int):
        raise TypeError(f"exponent must be an int, not {type(exponent)}")
    if exponent >= 0:
        return Map(
            lambda t: func_power(
                t,
                f.func,
                exponent,
                coproduct_fn,
                counit_fn,
                antipode_fn,
                singleton_reduce=True,
                product=combine_fn,
            )
        )
    test_val = f.func(bullet)
    if not _is_scalar(test_val):
        raise TypeError(
            f"{module_name}.map_power with negative exponent requires a scalar-valued map. "
            f"Got {type(test_val)} for the single-vertex tree. "
            f"For tree-valued maps, use {alt_power_module}.map_power instead."
        )
    f_inv = gl_conv_inverse(f.func, bullet, coproduct_fn)
    return Map(
        lambda t: func_power(
            t,
            f_inv,
            -exponent,
            coproduct_fn,
            counit_fn,
            antipode_fn,
            singleton_reduce=True,
            product=combine_fn,
        )
    )
