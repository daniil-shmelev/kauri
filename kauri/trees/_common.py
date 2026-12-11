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

"""Shared internal helpers, scalar predicates, and compatibility checks for tree types."""

from __future__ import annotations

import numbers
import warnings
from collections import Counter
from collections.abc import Callable
from typing import Any

from .._protocols import ForestLike, ForestSumLike, TreeLike
from ..utils import (
    LabelledReprComparison,
    _check_valid,
    _get_max_color,
    _to_labelled_tuple,
    _to_list,
    _to_unlabelled_tuple,
)

try:
    import sympy as _sympy

    _SCALAR_TYPES: tuple[type, ...] = (numbers.Real, _sympy.Expr)
except ImportError:
    _SCALAR_TYPES = (numbers.Real,)

_CROSS_TYPE_HINT = (
    "Cannot combine planar and non-planar tree types. "
    "Use PlanarTree/OrderedForest with planar algebras (pgl, nck), "
    "or Tree/Forest with non-planar algebras (gl, bck, cem)."
)

# Populated by _nonplanar.py and _planar.py when loaded:
#   False -> EMPTY_FOREST, True -> EMPTY_ORDERED_FOREST
_EMPTY_FORESTS: dict[bool, Any] = {}


def _is_scalar(obj: Any) -> bool:
    return isinstance(obj, _SCALAR_TYPES)


def _is_tree_or_forest(obj: Any) -> bool:
    return isinstance(obj, (TreeLike, ForestLike))


def _coerce_to_forest(obj: Any) -> ForestLike:
    """Coerce a tree-like object to its corresponding forest type."""
    if isinstance(obj, ForestLike):
        return obj
    if isinstance(obj, TreeLike):
        return obj.as_forest()
    raise TypeError(f"Cannot coerce {type(obj)} to forest")


def _frozen_copy(self: Any) -> Any:
    return self


def _frozen_deepcopy(self: Any, memodict: dict | None = None) -> Any:
    if memodict is None:
        memodict = {}
    memodict[id(self)] = self
    return self


def _lazy_count(self: Any, items_attr: str) -> None:
    if self.count is None:
        object.__setattr__(self, "count", Counter(getattr(self.simplify(), items_attr)))


def _lazy_hash(self: Any, items_attr: str) -> int:
    _lazy_count(self, items_attr)
    if self.hash_ is None:
        object.__setattr__(self, "hash_", hash(frozenset(self.count.items())))
    return self.hash_


def _init_tree_attrs(tree: Any, invalid_label: str) -> None:
    """Validate and normalize ``list_repr``, ``unlabelled_repr``, and ``_max_color``."""
    if tree.list_repr is not None:
        if not isinstance(tree.list_repr, (tuple, list)):
            raise TypeError(f"list_repr must be a tuple, list, or None, not {type(tree.list_repr)}")
        if not _check_valid(tree.list_repr):
            raise ValueError(f"{tree.list_repr!r} is not a valid {invalid_label}.")
        tuple_repr = _to_labelled_tuple(tree.list_repr)
        object.__setattr__(tree, "list_repr", tuple_repr)
        object.__setattr__(tree, "unlabelled_repr", _to_unlabelled_tuple(tuple_repr))
        object.__setattr__(tree, "_max_color", _get_max_color(tuple_repr))


def _tree_repr(tree: Any) -> str:
    if tree.list_repr is None:
        return "\u2205"
    if tree._max_color == 0:
        return repr(_to_list(tree.unlabelled_repr))
    return repr(_to_list(tree.list_repr))


def _tree_lt(a: Any, b: Any, repr_fn: Callable[[Any], tuple | None]) -> bool:
    if a.list_repr is None:
        return b.list_repr is not None
    if b.list_repr is None:
        return False
    if a.nodes() != b.nodes():
        return a.nodes() < b.nodes()
    return LabelledReprComparison(repr_fn(a)) < LabelledReprComparison(repr_fn(b))


def _validate_pow_exponent(n: Any, owner: str) -> None:
    if not isinstance(n, int):
        raise TypeError(f"Exponent in {owner}.__pow__ must be an int, not {type(n)}")
    if n < 0:
        raise ValueError(f"Cannot raise {owner} to a negative power")


def _singleton_reduced_forest(forest: Any, forest_cls: type, singleton: Any) -> Any:
    if forest.colors() > 1:
        warnings.warn(
            "Singleton reduced representation will not respect colorings",
            stacklevel=3,
        )
    out = forest.simplify()
    if len(out.tree_list) > 1:
        new_tree_list = tuple(t for t in out.tree_list if len(t.list_repr) != 1)
        if not new_tree_list:
            new_tree_list = (singleton,)
        out = forest_cls(new_tree_list)
    return out


def _is_planar_obj(obj: Any) -> bool | None:
    """Return True if obj is planar, False if non-planar, None if unknown."""
    planar_flag = getattr(obj, "_is_planar", None)
    if planar_flag is not None:
        return planar_flag
    if isinstance(obj, ForestSumLike):
        for _, f in obj.term_list:
            flag = getattr(f, "_is_planar", None)
            if flag is not None:
                return flag
        return None
    term_list = getattr(obj, "term_list", None)
    if term_list:
        for term in term_list:
            if len(term) == 3:
                for factor in term[1:]:
                    flag = getattr(factor, "_is_planar", None)
                    if flag is not None:
                        return flag
    return None


def _empty_forest_for(obj: Any) -> Any:
    """Return the empty forest matching ``obj``'s planar/non-planar family."""
    return _EMPTY_FORESTS[_is_planar_obj(obj) is True]


def _check_compatible(a: Any, b: Any) -> None:
    """Raise TypeError if a and b mix planar and non-planar types."""
    pa, pb = _is_planar_obj(a), _is_planar_obj(b)
    if pa is not None and pb is not None and pa != pb:
        raise TypeError(_CROSS_TYPE_HINT)


def validate_order(order: int, *, allow_zero: bool = True) -> None:
    """Validate that *order* is a non-negative (or positive) integer."""
    if not isinstance(order, int):
        raise TypeError(f"order must be an int, not {type(order)}")
    if allow_zero:
        if order < 0:
            raise ValueError("order must be non-negative")
        return
    if order <= 0:
        raise ValueError("order must be positive")
