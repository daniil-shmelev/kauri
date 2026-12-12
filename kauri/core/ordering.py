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

"""Canonical Beyer-Hedetniemi tree ordering, level sequences, and bracket parsing."""

from __future__ import annotations

from collections.abc import Hashable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .basis import _TreeBase


def cmp_shape(a: _TreeBase, b: _TreeBase) -> int:
    """Compare unlabelled tree shapes in Beyer-Hedetniemi heaviest-left order.

    Returns ``-1`` if *a* precedes *b* (i.e. *a* is heavier/deeper), ``0`` if
    their unlabelled shapes match, and ``+1`` otherwise.
    """
    ac = a._children
    bc = b._children
    la = len(ac)
    lb = len(bc)
    limit = la if la < lb else lb
    for i in range(limit):
        r = cmp_shape(ac[i], bc[i])
        if r != 0:
            return r
    if la > lb:
        return -1
    if la < lb:
        return 1
    return 0


def _cmp_label(x: Hashable, y: Hashable) -> int:
    if x == y:
        return 0
    if type(x) is int and type(y) is int:
        return -1 if x < y else 1
    try:
        return -1 if x < y else 1  # type: ignore[operator]
    except TypeError:
        kx = (type(x).__qualname__, repr(x))
        ky = (type(y).__qualname__, repr(y))
        return -1 if kx < ky else 1


def cmp_color(a: _TreeBase, b: _TreeBase) -> int:
    """Tie-break two trees of identical unlabelled shape by node colorings.

    Compares children left-to-right, then root color, matching the v2
    ``LabelledReprComparison`` lexicographic secondary ordering.
    """
    ac = a._children
    bc = b._children
    for i in range(len(ac)):
        r = cmp_color(ac[i], bc[i])
        if r != 0:
            return r
    return _cmp_label(a._color, b._color)


def cmp_tree_canonical(a: _TreeBase, b: _TreeBase) -> int:
    """Compare two trees in canonical heaviest-left + coloring order."""
    if a is b:
        return 0
    r = cmp_shape(a, b)
    if r != 0:
        return r
    return cmp_color(a, b)


def sort_children_canonical(children: tuple[_TreeBase, ...]) -> tuple[_TreeBase, ...]:
    """Return *children* sorted in canonical heaviest-left order.

    Optimised for the typical small degrees of rooted trees (0, 1, 2, ...).
    """
    k = len(children)
    if k <= 1:
        return children
    if k == 2:
        c0, c1 = children
        if cmp_tree_canonical(c1, c0) < 0:
            return (c1, c0)
        return children

    # Fast check if already sorted (common case)
    already = True
    for i in range(k - 1):
        if cmp_tree_canonical(children[i + 1], children[i]) < 0:
            already = False
            break
    if already:
        return children

    # Insertion sort avoids cmp_to_key wrapper allocations on small k
    arr = list(children)
    for i in range(1, k):
        key_item = arr[i]
        j = i - 1
        while j >= 0 and cmp_tree_canonical(key_item, arr[j]) < 0:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key_item
    return tuple(arr)


def sort_trees_order(trees: tuple[_TreeBase, ...]) -> tuple[_TreeBase, ...]:
    """Return *trees* sorted by total tree order ``(nodes, canonical)``."""
    k = len(trees)
    if k <= 1:
        return trees
    if k == 2:
        t0, t1 = trees
        if t1 < t0:
            return (t1, t0)
        return trees

    already = True
    for i in range(k - 1):
        if trees[i + 1] < trees[i]:
            already = False
            break
    if already:
        return trees

    arr = list(trees)
    for i in range(1, k):
        key_item = arr[i]
        j = i - 1
        while j >= 0 and key_item < arr[j]:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key_item
    return tuple(arr)


def parse_bracket_tree(
    spec: Any,
    tree_cls: type,
    root_color_override: Any = None,
    *,
    has_override: bool = False,
):
    """Parse nested list/tuple bracket notation into a *tree_cls* instance.

    Examples:
        ``[]`` -> leaf of color 0
        ``[2]`` -> leaf of color 2
        ``[[], [[]]]`` -> 4-node tree with default color 0
        ``[[1], [2], 0]`` -> cherry with leaves colored 1, 2 and root color 0
    """
    if not isinstance(spec, (list, tuple)):
        raise TypeError(
            f"{tree_cls.__name__} expects a list or tuple bracket representation, "
            f"not {type(spec).__name__}."
        )

    n = len(spec)
    if n == 0:
        color = root_color_override if has_override else 0
        return tree_cls._make((), color)

    last = spec[-1]
    if isinstance(last, (list, tuple)):
        child_specs = spec
        color = root_color_override if has_override else 0
    elif type(last) is int:
        if last < 0:
            raise ValueError(
                f"Tree color in bracket notation must be a non-negative int, got {last}."
            )
        if has_override:
            raise ValueError(
                "Root color was specified both in bracket notation and via the color= keyword."
            )
        child_specs = spec[:-1]
        color = last
    else:
        raise ValueError(f"{spec!r} is not a valid bracket representation for {tree_cls.__name__}.")

    children_list = []
    for el in child_specs:
        if not isinstance(el, (list, tuple)):
            raise ValueError(
                f"{spec!r} is not a valid bracket representation for {tree_cls.__name__}."
            )
        children_list.append(parse_bracket_tree(el, tree_cls))
    return tree_cls._make(tuple(children_list), color)


def branch_level_sequences(level_seq: list[int]) -> list[list[int]]:
    """Split a non-empty tree's level sequence into child level sequences."""
    branches: list[list[int]] = []
    for lv in level_seq[1:]:
        if lv == 1:
            branches.append([0])
        else:
            branches[-1].append(lv - 1)
    return branches


def level_sequence_to_tree(level_seq: list[int], tree_cls: type):
    """Construct a *tree_cls* directly from a non-empty level sequence."""
    if not level_seq:
        raise ValueError("Cannot construct a Tree from an empty level sequence; use EMPTY_FOREST.")
    if len(level_seq) == 1:
        return tree_cls._make((), 0)
    branches = branch_level_sequences(level_seq)
    children = tuple(level_sequence_to_tree(b, tree_cls) for b in branches)
    return tree_cls._make(children, 0)


def next_layout(layout: list[int]) -> list[int]:
    """Return the next Beyer-Hedetniemi level sequence in lexicographic order."""
    p = len(layout) - 1
    while layout[p] == 1:
        p -= 1

    if p == 0:
        return list(range(len(layout) + 1))

    q = p - 1
    while layout[q] != layout[p] - 1:
        q -= 1
    result = list(layout)
    for i in range(p, len(result)):
        result[i] = result[i - p + q]
    return result


def next_planar_layout(layout: list[int]) -> list[int]:
    """Return the next planar level sequence in lexicographic order."""
    n = len(layout)
    for p in range(n - 1, 0, -1):
        if layout[p] < layout[p - 1] + 1:
            result = list(layout)
            result[p] += 1
            for i in range(p + 1, n):
                result[i] = 1
            return result
    return [0] + [1] * n
