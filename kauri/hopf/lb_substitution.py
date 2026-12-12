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

"""Ordered-forest substitution coaction ``Delta_W`` for Lie-Butcher series."""

from __future__ import annotations

from collections import Counter
from functools import cache
from itertools import permutations, product
from typing import Any

from ..core.basis import (
    EMPTY_ORDERED_FOREST,
    OrderedForest,
    PlanarTree,
    Tensor,
    _BasisElement,
    _canonical_basis,
)
from ..core.linear import LinearCombination
from .algebra import Coaction
from .maps import Map
from .mkw import _basis_from_trees, mkw


def _flatten_trees(trees: tuple[PlanarTree, ...]):
    """Return pre-order vertex records ``(parent, children_list)`` and root indices."""
    parents: list[int | None] = []
    children_of: list[list[int]] = []
    root_ids: list[int] = []

    def visit(tree: PlanarTree, parent: int | None) -> None:
        node_id = len(parents)
        parents.append(parent)
        children_of.append([])
        if parent is None:
            root_ids.append(node_id)
        else:
            children_of[parent].append(node_id)
        for ch in tree._children:
            visit(ch, node_id)  # type: ignore[arg-type]

    for tr in trees:
        visit(tr, None)
    return tuple(parents), tuple(tuple(c) for c in children_of), tuple(root_ids)


def _set_partitions(items: tuple[int, ...]):
    if not items:
        yield ()
        return
    first, rest = items[0], items[1:]
    for partition in _set_partitions(rest):
        yield (frozenset((first,)),) + partition
        for i, block in enumerate(partition):
            yield partition[:i] + (frozenset((*block, first)),) + partition[i + 1 :]


def _block_roots(block: frozenset[int], parents: tuple[int | None, ...]) -> tuple[int, ...]:
    return tuple(v for v in block if parents[v] not in block)


def _is_consecutive(values: list[int]) -> bool:
    return bool(values) and max(values) - min(values) + 1 == len(values)


def _is_admissible_block(
    block: frozenset[int],
    parents: tuple[int | None, ...],
    children_of: tuple[tuple[int, ...], ...],
    root_ids: tuple[int, ...],
) -> bool:
    roots = _block_roots(block, parents)
    first_parent = parents[roots[0]]
    for r in roots[1:]:
        if parents[r] != first_parent:
            return False

    siblings = root_ids if first_parent is None else children_of[first_parent]
    root_positions = [siblings.index(r) for r in roots]
    if not _is_consecutive(root_positions):
        return False

    for v in block:
        ch_list = children_of[v]
        seen_in = False
        for ch in ch_list:
            if ch in block:
                seen_in = True
            elif seen_in:
                return False
    return True


def _induced_basis(
    block: frozenset[int],
    parents: tuple[int | None, ...],
    children_of: tuple[tuple[int, ...], ...],
) -> _BasisElement:
    roots = sorted(_block_roots(block, parents))

    def build_tree(vertex: int) -> PlanarTree:
        ch = tuple(build_tree(c) for c in children_of[vertex] if c in block)
        return PlanarTree._make_canonical(ch, 0)

    return _basis_from_trees(tuple(build_tree(r) for r in roots))


def _linear_extensions(items: tuple[int, ...], constraints: set[tuple[int, int]]):
    if not constraints:
        yield from permutations(items)
        return
    for candidate in permutations(items):
        positions = {item: i for i, item in enumerate(candidate)}
        if all(positions[left] < positions[right] for left, right in constraints):
            yield candidate


def _quotient_forests(
    partition: tuple[frozenset[int], ...],
    parents: tuple[int | None, ...],
    children_of: tuple[tuple[int, ...], ...],
    root_ids: tuple[int, ...],
) -> Counter[_BasisElement]:
    block_of = {v: idx for idx, block in enumerate(partition) for v in block}
    parent_of: dict[int, int | None] = {}
    attachment_site: dict[int, int | None] = {}
    roots_by_block: dict[int, tuple[int, ...]] = {}

    for b_idx, block in enumerate(partition):
        roots = _block_roots(block, parents)
        roots_by_block[b_idx] = roots
        p = parents[roots[0]]
        attachment_site[b_idx] = p
        parent_of[b_idx] = None if p is None else block_of[p]

    children_by_parent: dict[int | None, list[int]] = {None: []}
    for b_idx, p_idx in parent_of.items():
        children_by_parent.setdefault(p_idx, [])
        children_by_parent.setdefault(b_idx, [])
        children_by_parent[p_idx].append(b_idx)

    choices = []
    for p_idx, ch_list in children_by_parent.items():
        child_tuple = tuple(ch_list)
        constraints: set[tuple[int, int]] = set()
        for left in child_tuple:
            site = attachment_site[left]
            siblings = root_ids if site is None else children_of[site]
            left_pos = min(siblings.index(r) for r in roots_by_block[left])
            for right in child_tuple:
                if left == right or attachment_site[right] != site:
                    continue
                right_pos = min(siblings.index(r) for r in roots_by_block[right])
                if left_pos < right_pos:
                    constraints.add((left, right))
        choices.append((p_idx, tuple(_linear_extensions(child_tuple, constraints))))

    out: Counter[_BasisElement] = Counter()

    def _build_tree(b_idx: int, order_map: dict[int | None, tuple[int, ...]]) -> PlanarTree:
        ch = tuple(_build_tree(c_idx, order_map) for c_idx in order_map[b_idx])
        return PlanarTree._make_canonical(ch, 0)

    for selected_orders in product(*(orders for _, orders in choices)):
        order_by_parent = {parent: order for (parent, _), order in zip(choices, selected_orders)}
        roots = tuple(_build_tree(b_idx, order_by_parent) for b_idx in order_by_parent[None])
        out[_basis_from_trees(roots)] += 1
    return out


@cache
def _delta_w_trees(
    trees: tuple[PlanarTree, ...],
) -> tuple[tuple[int, tuple[_BasisElement, ...], _BasisElement], ...]:
    if not trees:
        return ((1, (), EMPTY_ORDERED_FOREST),)

    parents, children_of, root_ids = _flatten_trees(trees)
    terms: list[tuple[int, tuple[_BasisElement, ...], _BasisElement]] = []
    vertices = tuple(range(len(parents)))
    for partition in _set_partitions(vertices):
        ordered_partition = tuple(sorted(partition, key=lambda block: min(block)))
        if not all(
            _is_admissible_block(block, parents, children_of, root_ids)
            for block in ordered_partition
        ):
            continue
        left_factors = tuple(
            _induced_basis(block, parents, children_of) for block in ordered_partition
        )
        for right_basis, coeff in _quotient_forests(
            ordered_partition, parents, children_of, root_ids
        ).items():
            terms.append((coeff, left_factors, right_basis))
    return tuple(terms)


def delta_w_terms(
    forest: PlanarTree | OrderedForest,
) -> tuple[tuple[int, tuple[_BasisElement, ...], _BasisElement], ...]:
    """Return terms ``(coeff, left_factors, right_basis)`` of ``Delta_W(forest)``."""
    if not isinstance(forest, (PlanarTree, OrderedForest)):
        raise TypeError(
            f"delta_w_terms expects a PlanarTree or OrderedForest, got {type(forest).__name__}."
        )
    return _delta_w_trees(forest.trees)  # type: ignore[arg-type]


class LBSubstitutionCoaction(Coaction):
    """The Lundervold-Munthe-Kaas ordered-forest substitution coaction ``Delta_W``."""

    name = "LBSubstitution"
    domain = "ordered_forest"

    def clear_cache(self) -> None:
        _delta_w_trees.cache_clear()

    def delta_w_terms(
        self, forest: PlanarTree | OrderedForest
    ) -> tuple[tuple[int, tuple[_BasisElement, ...], _BasisElement], ...]:
        """Return ``(coeff, left_factors, right_basis)`` terms of ``Delta_W(forest)``."""
        return delta_w_terms(forest)

    def _coact_basis(self, b: _BasisElement) -> LinearCombination:
        """Represent ``Delta_W(b)`` as a ``LinearCombination`` over ``Tensor``s.

        The left factor of each tensor is the product of admissible subforests
        (or ``EMPTY_ORDERED_FOREST`` when empty); for symmetric products over
        individual subforests use :meth:`delta_w_terms` or :meth:`substitute`.
        """
        acc: dict[_BasisElement, Any] = {}
        for coeff, left_factors, right_basis in _delta_w_trees(b.trees):  # type: ignore[attr-defined]
            factors = (left_factors or (EMPTY_ORDERED_FOREST,)) + (right_basis,)
            key = Tensor._make(factors)
            acc[key] = acc.get(key, 0) + coeff
        return LinearCombination._from_dict(acc, "tensor", clean=True)

    def substitute(self, logarithmic: Map, character: Map) -> Map:
        """Return the substituted character ``logarithmic *_W character`` bound to MKW."""
        log_map = mkw.bind(logarithmic)
        outer = mkw.bind(character)

        def _subst_basis(b: _BasisElement) -> Any:
            if b._domain != "ordered_forest":
                raise TypeError(
                    f"LBSubstitution expects PlanarTree or OrderedForest, got {type(b).__name__}."
                )
            b_canon = _canonical_basis(b)
            total: Any = 0
            for coeff, left_factors, right_basis in _delta_w_trees(b_canon.trees):  # type: ignore[attr-defined]
                left_val: Any = 1
                for factor in left_factors:
                    left_val = left_val * log_map._eval_basis(factor)
                total = total + coeff * left_val * outer._eval_basis(right_basis)
            return total

        return Map(_subst_basis, algebra=mkw, extension="basis")

    @staticmethod
    def frozen_exponential_character(weight: Any) -> Map:
        """Return the pullback character of one frozen exponential ``exp(weight * F)``."""
        return mkw.character(
            lambda x, w=weight: 1 if x is EMPTY_ORDERED_FOREST else (w if x.nodes() == 1 else 0)
        )


lb_substitution = LBSubstitutionCoaction()
substitute = lb_substitution.substitute
frozen_exponential_character = lb_substitution.frozen_exponential_character

__all__ = [
    "LBSubstitutionCoaction",
    "delta_w_terms",
    "frozen_exponential_character",
    "lb_substitution",
    "substitute",
]
