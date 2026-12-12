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

"""Enumeration and pySigLib-compatible indexing of rooted trees and forests."""

from __future__ import annotations

from collections.abc import Generator
from functools import cache
from itertools import combinations_with_replacement, product

from .core.basis import (
    EMPTY_FOREST,
    EMPTY_ORDERED_FOREST,
    Forest,
    OrderedForest,
    PlanarTree,
    Tree,
)
from .core.ordering import level_sequence_to_tree, next_layout


def validate_order(order: int, *, allow_zero: bool = True) -> None:
    """Validate that *order* is a non-negative (or positive) integer."""
    if type(order) is not int:
        raise TypeError(f"order must be an int, not {type(order).__name__}.")
    if allow_zero:
        if order < 0:
            raise ValueError(f"order must be non-negative, got {order}.")
    else:
        if order < 1:
            raise ValueError(f"order must be positive, got {order}.")


def _validate_num_colors(d: int) -> None:
    if type(d) is not int:
        raise TypeError(f"number of colors d must be an int, not {type(d).__name__}.")
    if d < 0:
        raise ValueError(f"number of colors d must be non-negative, got {d}.")


# ---------------------------------------------------------------------------
# Unlabelled non-planar rooted trees (Beyer-Hedetniemi order)
# ---------------------------------------------------------------------------


@cache
def _trees_of_order_cached(order: int) -> tuple[Tree | Forest, ...]:
    if order == 0:
        return (EMPTY_FOREST,)
    layout = list(range(order))
    out: list[Tree] = []
    while len(layout) == order:
        out.append(level_sequence_to_tree(layout, Tree))
        layout = next_layout(layout)
    return tuple(out)


def trees_of_order(order: int) -> Generator[Tree | Forest, None, None]:
    """Yield unlabelled non-planar rooted trees of *order* in Beyer-Hedetniemi order.

    Order 0 yields ``EMPTY_FOREST``.
    """
    validate_order(order)
    yield from _trees_of_order_cached(order)


def trees_up_to_order(order: int) -> Generator[Tree | Forest, None, None]:
    """Yield unlabelled non-planar rooted trees of orders ``0`` through *order*."""
    validate_order(order)
    for n in range(order + 1):
        yield from _trees_of_order_cached(n)


# ---------------------------------------------------------------------------
# Unlabelled planar rooted trees (canonical tuple order)
# ---------------------------------------------------------------------------


def _ordered_compositions(total: int) -> Generator[tuple[int, ...], None, None]:
    if total == 0:
        yield ()
        return
    for first in range(1, total + 1):
        for rest in _ordered_compositions(total - first):
            yield (first, *rest)


@cache
def _planar_strata_and_ranks(
    max_order: int,
) -> tuple[tuple[tuple[PlanarTree, ...], ...], dict[PlanarTree, int]]:
    """Build planar trees up to *max_order* sorted in canonical tuple order.

    Uses an exact order-preserving integer rank over all trees of order < n
    so sorting each stratum requires only C-speed tuple-of-int comparisons.
    """
    if max_order == 0:
        return ((),), {}
    if max_order == 1:
        leaf = PlanarTree._make_canonical((), 0)
        return ((), (leaf,)), {leaf: 0}

    prev_strata, prev_rank = _planar_strata_and_ranks(max_order - 1)
    # Build stratum for max_order
    raw: list[tuple[tuple[int, ...], PlanarTree]] = []
    for child_orders in _ordered_compositions(max_order - 1):
        per_child = tuple(prev_strata[co] for co in child_orders)
        for ch_tuple in product(*per_child):
            key = tuple(prev_rank[c] for c in ch_tuple)
            raw.append((key, PlanarTree._make_canonical(ch_tuple, 0)))

    raw.sort(key=lambda item: item[0])
    stratum = tuple(t for _, t in raw)

    # Merge-update global rank across all orders 1..max_order in canonical tuple order
    # Every tree's key tuple(prev_rank[c] for c in t._children) preserves global tuple order
    # across different orders as well!
    all_keyed: list[tuple[tuple[int, ...], PlanarTree]] = [((), PlanarTree._make_canonical((), 0))]
    for n in range(2, max_order):
        for t in prev_strata[n]:
            all_keyed.append((tuple(prev_rank[c] for c in t._children), t))
    all_keyed.extend(raw)
    all_keyed.sort(key=lambda item: item[0])
    new_rank = {t: i for i, (_, t) in enumerate(all_keyed)}
    return prev_strata + (stratum,), new_rank


def planar_trees_of_order(order: int) -> Generator[PlanarTree | OrderedForest, None, None]:
    """Yield unlabelled planar rooted trees of *order* in canonical order.

    Order 0 yields ``EMPTY_ORDERED_FOREST``.
    """
    validate_order(order)
    if order == 0:
        yield EMPTY_ORDERED_FOREST
        return
    strata, _ = _planar_strata_and_ranks(order)
    yield from strata[order]


def planar_trees_up_to_order(order: int) -> Generator[PlanarTree | OrderedForest, None, None]:
    """Yield unlabelled planar rooted trees of orders ``0`` through *order*."""
    validate_order(order)
    yield EMPTY_ORDERED_FOREST
    if order >= 1:
        strata, _ = _planar_strata_and_ranks(order)
        for n in range(1, order + 1):
            yield from strata[n]


# ---------------------------------------------------------------------------
# Colored non-planar and planar trees
# ---------------------------------------------------------------------------


@cache
def _color_shape_nonplanar(shape: Tree, d: int) -> tuple[Tree, ...]:
    """Return all distinct colorings of *shape* with *d* colors in canonical pre-order."""
    children = shape._children
    if not children:
        return tuple(Tree._make_canonical((), c) for c in range(d))

    # Group consecutive identical unlabelled child shapes (already adjacent in canonical Tree)
    groups: list[tuple[tuple[Tree, ...], int]] = []
    i = 0
    k = len(children)
    while i < k:
        ch = children[i]
        j = i + 1
        while j < k and children[j] == ch:
            j += 1
        variants = _color_shape_nonplanar(ch, d)  # type: ignore[arg-type]
        groups.append((variants, j - i))
        i = j

    per_group = [
        tuple((v,) for v in variants)
        if count == 1
        else tuple(combinations_with_replacement(variants, count))
        for variants, count in groups
    ]

    out: list[Tree] = []
    if len(per_group) == 1:
        combos = per_group[0]
        for root_c in range(d):
            for ch_tuple in combos:
                out.append(Tree._make(ch_tuple, root_c))
    else:
        combos_list = [tuple(c for grp in parts for c in grp) for parts in product(*per_group)]
        for root_c in range(d):
            for ch_tuple in combos_list:
                out.append(Tree._make(ch_tuple, root_c))
    return tuple(out)


@cache
def _color_shape_planar(shape: PlanarTree, d: int) -> tuple[PlanarTree, ...]:
    """Return all colorings of *shape* with *d* colors in canonical pre-order."""
    children = shape._children
    if not children:
        return tuple(PlanarTree._make_canonical((), c) for c in range(d))

    per_child = tuple(_color_shape_planar(ch, d) for ch in children)  # type: ignore[arg-type]
    child_combos = tuple(product(*per_child))
    out: list[PlanarTree] = []
    for root_c in range(d):
        for ch_tuple in child_combos:
            out.append(PlanarTree._make_canonical(ch_tuple, root_c))
    return tuple(out)


def colored_trees_of_order(order: int, d: int) -> Generator[Tree | Forest, None, None]:
    """Yield all distinct colored non-planar rooted trees of *order* with *d* colors."""
    validate_order(order)
    _validate_num_colors(d)
    if order == 0:
        yield EMPTY_FOREST
        return
    if d == 0:
        return
    for shape in _trees_of_order_cached(order):
        yield from _color_shape_nonplanar(shape, d)  # type: ignore[arg-type]


def colored_trees_up_to_order(order: int, d: int) -> Generator[Tree | Forest, None, None]:
    """Yield all distinct colored non-planar rooted trees up to *order* with *d* colors."""
    validate_order(order)
    _validate_num_colors(d)
    for n in range(order + 1):
        yield from colored_trees_of_order(n, d)


def colored_planar_trees_of_order(
    order: int, d: int
) -> Generator[PlanarTree | OrderedForest, None, None]:
    """Yield all colored planar rooted trees of *order* with *d* colors."""
    validate_order(order)
    _validate_num_colors(d)
    if order == 0:
        yield EMPTY_ORDERED_FOREST
        return
    if d == 0:
        return
    strata, _ = _planar_strata_and_ranks(order)
    for shape in strata[order]:
        yield from _color_shape_planar(shape, d)


def colored_planar_trees_up_to_order(
    order: int, d: int
) -> Generator[PlanarTree | OrderedForest, None, None]:
    """Yield all colored planar rooted trees up to *order* with *d* colors."""
    validate_order(order)
    _validate_num_colors(d)
    for n in range(order + 1):
        yield from colored_planar_trees_of_order(n, d)


# ---------------------------------------------------------------------------
# Ordered forests (unlabelled and colored)
# ---------------------------------------------------------------------------


@cache
def _ordered_forest_strata_cached(max_order: int) -> tuple[tuple[OrderedForest, ...], ...]:
    strata_trees, _ = _planar_strata_and_ranks(max_order)
    tree_pairs = [(tree, n) for n in range(1, max_order + 1) for tree in strata_trees[n]]
    strata: list[tuple[OrderedForest, ...]] = [(EMPTY_ORDERED_FOREST,)]
    for order in range(1, max_order + 1):
        out: list[OrderedForest] = []
        for tree, nodes in tree_pairs:
            if nodes > order:
                break
            rem = order - nodes
            if rem == 0:
                out.append(OrderedForest._make_canonical((tree,)))
            else:
                for suffix in strata[rem]:
                    out.append(OrderedForest._make_canonical((tree,) + suffix._trees))
        strata.append(tuple(out))
    return tuple(strata)


@cache
def _ordered_forest_list_cached(max_order: int) -> tuple[OrderedForest, ...]:
    return tuple(f for stratum in _ordered_forest_strata_cached(max_order) for f in stratum)


def ordered_forests_of_order(order: int) -> Generator[OrderedForest, None, None]:
    """Yield ordered forests of unlabelled planar trees with total node count *order*."""
    validate_order(order)
    yield from _ordered_forest_strata_cached(order)[order]


def ordered_forests_up_to_order(order: int) -> Generator[OrderedForest, None, None]:
    """Yield ordered forests of unlabelled planar trees up to total node count *order*."""
    validate_order(order)
    yield from _ordered_forest_list_cached(order)


@cache
def _colored_planar_tree_list_cached(
    max_order: int, d: int
) -> tuple[PlanarTree | OrderedForest, ...]:
    return tuple(colored_planar_trees_up_to_order(max_order, d))


@cache
def _colored_ordered_forest_strata_cached(
    max_order: int, d: int
) -> tuple[tuple[OrderedForest, ...], ...]:
    tree_pairs = [
        (tree, tree._nodes)
        for tree in _colored_planar_tree_list_cached(max_order, d)
        if type(tree) is PlanarTree
    ]
    strata: list[tuple[OrderedForest, ...]] = [(EMPTY_ORDERED_FOREST,)]
    for order in range(1, max_order + 1):
        out: list[OrderedForest] = []
        for tree, nodes in tree_pairs:
            if nodes > order:
                break
            rem = order - nodes
            if rem == 0:
                out.append(OrderedForest._make_canonical((tree,)))
            else:
                for suffix in strata[rem]:
                    out.append(OrderedForest._make_canonical((tree,) + suffix._trees))
        strata.append(tuple(out))
    return tuple(strata)


@cache
def _colored_ordered_forest_list_cached(max_order: int, d: int) -> tuple[OrderedForest, ...]:
    return tuple(
        f for stratum in _colored_ordered_forest_strata_cached(max_order, d) for f in stratum
    )


def colored_ordered_forests_of_order(order: int, d: int) -> Generator[OrderedForest, None, None]:
    """Yield colored ordered forests with fixed total node count *order* and *d* colors."""
    validate_order(order)
    _validate_num_colors(d)
    yield from _colored_ordered_forest_strata_cached(order, d)[order]


def colored_ordered_forests_up_to_order(order: int, d: int) -> Generator[OrderedForest, None, None]:
    """Yield colored ordered forests up to total node count *order* and *d* colors."""
    validate_order(order)
    _validate_num_colors(d)
    yield from _colored_ordered_forest_list_cached(order, d)


# ---------------------------------------------------------------------------
# Colored tree & ordered forest indexing (pySigLib-compatible)
# ---------------------------------------------------------------------------


@cache
def _colored_tree_list_cached(max_order: int, d: int) -> tuple[Tree | Forest, ...]:
    return tuple(colored_trees_up_to_order(max_order, d))


@cache
def _colored_tree_lookup_cached(max_order: int, d: int) -> dict[Tree | Forest, int]:
    return {t: i for i, t in enumerate(_colored_tree_list_cached(max_order, d))}


@cache
def _colored_planar_tree_lookup_cached(
    max_order: int, d: int
) -> dict[PlanarTree | OrderedForest, int]:
    return {t: i for i, t in enumerate(_colored_planar_tree_list_cached(max_order, d))}


@cache
def _colored_ordered_forest_lookup_cached(max_order: int, d: int) -> dict[OrderedForest, int]:
    return {f: i for i, f in enumerate(_colored_ordered_forest_list_cached(max_order, d))}


def colored_trees(d: int, max_order: int) -> list[Tree | Forest]:
    """Return all colored trees up to *max_order* with *d* colors (index 0 is ``EMPTY_FOREST``)."""
    validate_order(max_order)
    _validate_num_colors(d)
    return list(_colored_tree_list_cached(max_order, d))


def colored_tree_to_idx(tree: Tree | Forest, d: int, max_order: int) -> int:
    """Return the canonical index of a colored tree (index 0 = ``EMPTY_FOREST``)."""
    validate_order(max_order)
    _validate_num_colors(d)
    lookup = _colored_tree_lookup_cached(max_order, d)
    if tree not in lookup:
        raise ValueError(f"Tree {tree} not found in enumeration for d={d}, max_order={max_order}.")
    return lookup[tree]


def idx_to_colored_tree(idx: int, d: int, max_order: int) -> Tree | Forest:
    """Return the colored tree at canonical index *idx* (index 0 = ``EMPTY_FOREST``)."""
    validate_order(max_order)
    _validate_num_colors(d)
    trees = _colored_tree_list_cached(max_order, d)
    if idx < 0 or idx >= len(trees):
        raise ValueError(
            f"idx {idx} out of range [0, {len(trees)}) for d={d}, max_order={max_order}."
        )
    return trees[idx]


def colored_planar_tree_to_idx(tree: PlanarTree | OrderedForest, d: int, max_order: int) -> int:
    """Return the canonical index of a colored planar tree (index 0 = ``EMPTY_ORDERED_FOREST``)."""
    validate_order(max_order)
    _validate_num_colors(d)
    lookup = _colored_planar_tree_lookup_cached(max_order, d)
    if tree not in lookup:
        raise ValueError(
            f"Planar tree {tree} not found in enumeration for d={d}, max_order={max_order}."
        )
    return lookup[tree]


def idx_to_colored_planar_tree(idx: int, d: int, max_order: int) -> PlanarTree | OrderedForest:
    """Return the colored planar tree at canonical index *idx* (0 = ``EMPTY_ORDERED_FOREST``)."""
    validate_order(max_order)
    _validate_num_colors(d)
    trees = _colored_planar_tree_list_cached(max_order, d)
    if idx < 0 or idx >= len(trees):
        raise ValueError(
            f"idx {idx} out of range [0, {len(trees)}) for d={d}, max_order={max_order}."
        )
    return trees[idx]


def colored_ordered_forests(d: int, max_order: int) -> list[OrderedForest]:
    """Return all colored ordered forests up to *max_order* with *d* colors."""
    validate_order(max_order)
    _validate_num_colors(d)
    return list(_colored_ordered_forest_list_cached(max_order, d))


def colored_ordered_forest_to_idx(
    forest: OrderedForest | PlanarTree, d: int, max_order: int
) -> int:
    """Return the canonical index of a colored ordered forest."""
    validate_order(max_order)
    _validate_num_colors(d)
    lookup = _colored_ordered_forest_lookup_cached(max_order, d)
    if forest not in lookup:
        raise ValueError(
            f"Ordered forest {forest} not found in enumeration for d={d}, max_order={max_order}."
        )
    return lookup[forest]


def idx_to_colored_ordered_forest(idx: int, d: int, max_order: int) -> OrderedForest:
    """Return the colored ordered forest at canonical index *idx*."""
    validate_order(max_order)
    _validate_num_colors(d)
    forests = _colored_ordered_forest_list_cached(max_order, d)
    if idx < 0 or idx >= len(forests):
        raise ValueError(
            f"idx {idx} out of range [0, {len(forests)}) for d={d}, max_order={max_order}."
        )
    return forests[idx]


# ---------------------------------------------------------------------------
# Recursive ordering & canonical <-> recursive permutations (pySigLib)
# ---------------------------------------------------------------------------


def _enumerate_child_indices(
    target_nodes: int,
    min_idx: int,
    tree_nodes: list[int],
    total_count: int,
    *,
    ordered: bool,
):
    if target_nodes == 0:
        yield ()
        return
    start = 0 if ordered else min_idx
    for idx in range(start, total_count):
        n = tree_nodes[idx]
        if n > target_nodes:
            break
        for rest in _enumerate_child_indices(
            target_nodes - n, idx, tree_nodes, total_count, ordered=ordered
        ):
            yield (idx,) + rest


@cache
def _enumerate_trees_recursive(d: int, max_order: int, planar: bool = False) -> tuple:
    trees = []
    tree_nodes: list[int] = []
    for order in range(1, max_order + 1):
        if order == 1:
            for label in range(d):
                trees.append((1, label, ()))
                tree_nodes.append(1)
        else:
            current_count = len(trees)
            for children in _enumerate_child_indices(
                order - 1, 0, tree_nodes, current_count, ordered=planar
            ):
                if not children:
                    continue
                for label in range(d):
                    trees.append((order, label, children))
                    tree_nodes.append(order)
    return tuple(trees)


def _all_recursive_kauri_trees(d: int, max_order: int, planar: bool) -> list:
    rec = _enumerate_trees_recursive(d, max_order, planar)
    out: list = [None] * len(rec)
    tcls = PlanarTree if planar else Tree
    for i, (_n, label, child_ids) in enumerate(rec):
        if not child_ids:
            out[i] = tcls._make_canonical((), label)
        else:
            out[i] = tcls._make(tuple(out[c] for c in child_ids), label)
    return out


def _canonical_to_recursive_permutation_impl(d: int, max_order: int, planar: bool):
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "Permutation functions require numpy. Install with: pip install kauri[full]"
        ) from exc
    validate_order(max_order)
    _validate_num_colors(d)
    rec_kauri = _all_recursive_kauri_trees(d, max_order, planar)
    rec_lookup = {t: i for i, t in enumerate(rec_kauri)}
    canonical = (_colored_planar_tree_list_cached if planar else _colored_tree_list_cached)(
        max_order, d
    )
    return np.array([rec_lookup[kt] for kt in canonical[1:]], dtype=np.int64)


def _recursive_to_canonical_permutation_impl(d: int, max_order: int, planar: bool):
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "Permutation functions require numpy. Install with: pip install kauri[full]"
        ) from exc
    perm = (
        planar_canonical_to_recursive_permutation if planar else canonical_to_recursive_permutation
    )(d, max_order)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    return inv


@cache
def canonical_to_recursive_permutation(d: int, max_order: int):
    """Map canonical colored tree indices to pySigLib recursive indices (excluding unit)."""
    return _canonical_to_recursive_permutation_impl(d, max_order, planar=False)


@cache
def recursive_to_canonical_permutation(d: int, max_order: int):
    """Inverse of :func:`canonical_to_recursive_permutation`."""
    return _recursive_to_canonical_permutation_impl(d, max_order, planar=False)


@cache
def planar_canonical_to_recursive_permutation(d: int, max_order: int):
    """Map canonical colored planar tree indices to pySigLib recursive indices (excluding unit)."""
    return _canonical_to_recursive_permutation_impl(d, max_order, planar=True)


@cache
def planar_recursive_to_canonical_permutation(d: int, max_order: int):
    """Inverse of :func:`planar_canonical_to_recursive_permutation`."""
    return _recursive_to_canonical_permutation_impl(d, max_order, planar=True)
