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

"""Canonical, slotted, immutable basis elements for rooted tree algebras.

All basis types inherit from concrete base classes (never ``@runtime_checkable``
``Protocol``s) so runtime dispatch hits CPython's C-level ``isinstance`` fast
path. Cross-class equality and hashing obey Python's invariant
``a == b => hash(a) == hash(b)`` across ``Tree``, ``Forest``, ``PlanarTree``,
``OrderedForest``, ``Tensor``, ``LinearCombination``, and scalars.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Hashable, Iterable, Iterator
from typing import Any, ClassVar

from .ordering import (
    cmp_tree_canonical,
    level_sequence_to_tree,
    next_layout,
    next_planar_layout,
    parse_bracket_tree,
    sort_children_canonical,
    sort_trees_order,
)
from .scalars import _register_algebra_element_base, is_one, is_scalar, is_zero

_UNSET = object()


class _AlgebraElement:
    """Concrete root base class for all basis elements and linear combinations."""

    __slots__ = ()
    _domain: ClassVar[str | None] = None

    def __copy__(self):
        return self

    def __deepcopy__(self, memo: dict[int, Any] | None = None):
        return self

    def _repr_svg_(self) -> str:
        from ..display import to_svg

        return to_svg(self)


_register_algebra_element_base(_AlgebraElement)


class _BasisElement(_AlgebraElement):
    """Concrete base class for canonical basis elements."""

    __slots__ = ("_hash",)
    _hash: int

    def __hash__(self) -> int:
        return self._hash

    def __neg__(self):
        from .linear import LinearCombination

        return LinearCombination._from_dict({_canonical_basis(self): -1}, self._domain)

    def __pos__(self):
        return self

    def __add__(self, other: Any):
        from .linear import ZERO, LinearCombination

        if isinstance(other, LinearCombination):
            return other._add_basis(self, 1)
        if isinstance(other, _BasisElement):
            if self._domain != other._domain:
                raise TypeError(
                    f"Cannot add {type(self).__name__} and {type(other).__name__} "
                    f"(incompatible domains {self._domain!r} vs {other._domain!r})."
                )
            k1 = _canonical_basis(self)
            k2 = _canonical_basis(other)
            if k1 == k2:
                return LinearCombination._from_dict({k1: 2}, self._domain)
            return LinearCombination._from_dict({k1: 1, k2: 1}, self._domain)
        if is_scalar(other):
            if is_zero(other):
                return self
            unit = _unit_for_domain(self._domain)
            if unit is None:
                raise TypeError(f"Cannot add non-zero scalar to {type(self).__name__}.")
            k1 = _canonical_basis(self)
            if k1 == unit:
                c = 1 + other
                if is_zero(c):
                    return ZERO
                return LinearCombination._from_dict({unit: c}, self._domain)
            return LinearCombination._from_dict({k1: 1, unit: other}, self._domain)
        return NotImplemented

    def __radd__(self, other: Any):
        return self.__add__(other)

    def __sub__(self, other: Any):
        from .linear import ZERO, LinearCombination

        if isinstance(other, LinearCombination):
            return other._rsub_basis(self)
        if isinstance(other, _BasisElement):
            if self._domain != other._domain:
                raise TypeError(
                    f"Cannot subtract {type(other).__name__} from {type(self).__name__} "
                    f"(incompatible domains {self._domain!r} vs {other._domain!r})."
                )
            k1 = _canonical_basis(self)
            k2 = _canonical_basis(other)
            if k1 == k2:
                return ZERO
            return LinearCombination._from_dict({k1: 1, k2: -1}, self._domain)
        if is_scalar(other):
            if is_zero(other):
                return self
            unit = _unit_for_domain(self._domain)
            if unit is None:
                raise TypeError(f"Cannot subtract non-zero scalar from {type(self).__name__}.")
            k1 = _canonical_basis(self)
            if k1 == unit:
                c = 1 - other
                if is_zero(c):
                    return ZERO
                return LinearCombination._from_dict({unit: c}, self._domain)
            return LinearCombination._from_dict({k1: 1, unit: -other}, self._domain)
        return NotImplemented

    def __rsub__(self, other: Any):
        from .linear import ZERO, LinearCombination

        if is_scalar(other):
            if is_zero(other):
                return -self
            unit = _unit_for_domain(self._domain)
            if unit is None:
                raise TypeError(f"Cannot subtract {type(self).__name__} from non-zero scalar.")
            k1 = _canonical_basis(self)
            if k1 == unit:
                c = other - 1
                if is_zero(c):
                    return ZERO
                return LinearCombination._from_dict({unit: c}, self._domain)
            return LinearCombination._from_dict({unit: other, k1: -1}, self._domain)
        return NotImplemented

    def __truediv__(self, other: Any):
        from .linear import LinearCombination

        if is_scalar(other):
            if is_zero(other):
                raise ZeroDivisionError("Cannot divide algebraic element by zero.")
            return LinearCombination._from_dict({_canonical_basis(self): 1 / other}, self._domain)
        return NotImplemented

    def __rmul__(self, other: Any):
        from .linear import ZERO, LinearCombination

        if is_scalar(other):
            if is_zero(other):
                return ZERO
            return LinearCombination._from_dict({_canonical_basis(self): other}, self._domain)
        return NotImplemented

    def __matmul__(self, other: Any):
        from .linear import ZERO, LinearCombination

        if isinstance(other, _BasisElement):
            f1 = self._factors if isinstance(self, Tensor) else (_canonical_basis(self),)
            f2 = other._factors if isinstance(other, Tensor) else (_canonical_basis(other),)
            return Tensor._make(f1 + f2)
        if isinstance(other, LinearCombination):
            if not other._terms:
                return ZERO
            f1 = self._factors if isinstance(self, Tensor) else (_canonical_basis(self),)
            acc: dict[_BasisElement, Any] = {}
            for b, c in other._terms.items():
                f2 = b._factors if isinstance(b, Tensor) else (b,)
                t = Tensor._make(f1 + f2)
                acc[t] = acc.get(t, 0) + c
            return LinearCombination._from_dict(acc, "tensor")
        return NotImplemented


def _canonical_basis(x: _BasisElement) -> _BasisElement:
    """Return the reduced canonical key for *x* (unwrapping 1-tree forests)."""
    tx = type(x)
    if (tx is Forest or tx is OrderedForest) and len(x._trees) == 1:  # type: ignore[attr-defined]
        return x._trees[0]  # type: ignore[attr-defined]
    return x


def _unit_for_domain(domain: str | None) -> _BasisElement | None:
    if domain == "forest":
        return EMPTY_FOREST
    if domain == "ordered_forest":
        return EMPTY_ORDERED_FOREST
    return None


def _combine_max_color(children: tuple[_TreeBase, ...], color: Hashable) -> int | None:
    if type(color) is not int:
        return None
    mc = color
    for ch in children:
        cmc = ch._max_color
        if cmc is None:
            return None
        if cmc > mc:
            mc = cmc
    return mc


class _TreeBase(_BasisElement):
    """Abstract concrete base class for non-empty rooted trees (``Tree`` and ``PlanarTree``)."""

    __slots__ = ("_children", "_color", "_nodes", "_max_color")
    _children: tuple[_TreeBase, ...]
    _color: Hashable
    _nodes: int
    _max_color: int | None
    _forest_cls: ClassVar[type[_ForestBase]]
    _leaf_cache: ClassVar[dict[Hashable, _TreeBase]]

    def __new__(cls, spec: Any = (), *, color: Any = _UNSET):
        if cls is _TreeBase:
            raise TypeError("_TreeBase cannot be instantiated directly; use Tree or PlanarTree.")
        has_override = color is not _UNSET
        if has_override:
            if type(color) is int and color < 0:
                raise ValueError(f"Integer tree color must be non-negative, got {color}.")
            if not isinstance(color, Hashable):
                raise TypeError(f"Tree color must be hashable, got {type(color).__name__}.")
        return parse_bracket_tree(spec, cls, color, has_override=has_override)

    @classmethod
    def _make_canonical(cls, children: tuple[_TreeBase, ...], color: Hashable):
        """Fast trusted constructor assuming *children* are already canonical."""
        if not children and type(color) is int and 0 <= color < 64:
            cached = cls._leaf_cache.get(color)
            if cached is not None:
                return cached
        obj = object.__new__(cls)
        obj._children = children
        obj._color = color
        if not children:
            obj._nodes = 1
            obj._max_color = color if type(color) is int else None
        else:
            nodes = 1
            for ch in children:
                nodes += ch._nodes
            obj._nodes = nodes
            obj._max_color = _combine_max_color(children, color)
        obj._hash = hash((cls, children, color))
        if not children and type(color) is int and 0 <= color < 64:
            cls._leaf_cache[color] = obj
        return obj

    @classmethod
    def _make(cls, children: tuple[_TreeBase, ...], color: Hashable):
        """Fast trusted constructor that canonicalizes *children* if required."""
        return cls._make_canonical(children, color)

    @classmethod
    def from_children(cls, children: Iterable[_TreeBase] = (), color: Hashable = 0):
        """Construct a tree with root *color* and child subtrees *children* (``B_+``)."""
        if type(color) is int and color < 0:
            raise ValueError(f"Integer tree color must be non-negative, got {color}.")
        if not isinstance(color, Hashable):
            raise TypeError(f"Tree color must be hashable, got {type(color).__name__}.")
        child_tuple = tuple(children)
        for ch in child_tuple:
            if type(ch) is not cls:
                raise TypeError(
                    f"All children of {cls.__name__} must be {cls.__name__} instances, "
                    f"got {type(ch).__name__}."
                )
        return cls._make(child_tuple, color)

    def __reduce__(self):
        return (self.__class__._make_canonical, (self._children, self._color))

    @property
    def children(self) -> tuple[_TreeBase, ...]:
        """Tuple of child subtrees attached to the root."""
        return self._children

    @property
    def color(self) -> Hashable:
        """Color/decoration label of the root node (defaults to ``0``)."""
        return self._color

    @property
    def trees(self) -> tuple[_TreeBase, ...]:
        """Single-element tuple ``(self,)`` for uniform iteration with forests."""
        return (self,)

    @property
    def is_leaf(self) -> bool:
        """Return True iff this tree is a single node with no children."""
        return not self._children

    @property
    def is_empty(self) -> bool:
        """Always False for non-empty trees."""
        return False

    def nodes(self) -> int:
        """Return the number of nodes ``|t|`` in O(1)."""
        return self._nodes

    def colors(self) -> int:
        """Return the number of colors in the tree.

        For non-negative integer labels (0-indexed), returns ``max_color + 1``.
        For arbitrary hashable decorations, returns the count of distinct labels.
        """
        if self._max_color is not None:
            return self._max_color + 1
        return len(set(self.color_sequence()))

    def height(self) -> int:
        """Return the height (number of nodes on the longest root-to-leaf path)."""
        if not self._children:
            return 1
        return 1 + max(ch.height() for ch in self._children)

    def factorial(self) -> int:
        """Return the tree factorial ``t!``."""
        if not self._children:
            return 1
        prod = self._nodes
        for ch in self._children:
            prod *= ch.factorial()
        return prod

    def sigma(self) -> int:
        """Return the symmetry factor ``sigma(t)`` (automorphism group order)."""
        raise NotImplementedError

    def beta(self) -> int:
        """Return ``beta(t) = |t|! / sigma(t)``."""
        return math.factorial(self._nodes) // self.sigma()

    def alpha(self) -> int:
        """Return ``alpha(t) = |t|! / (t! * sigma(t))``."""
        return self.beta() // self.factorial()

    def density(self) -> float:
        """Return the tree density ``t! / |t|!``."""
        return self.factorial() / math.factorial(self._nodes)

    def unjoin(self) -> _ForestBase:
        """Apply ``B_-``, returning the forest of root children."""
        return self._forest_cls._make(self._children)

    def join(self, color: Hashable = 0) -> _TreeBase:
        """Apply ``B_+``, attaching this tree under a new root of *color*."""
        return self.__class__._make_canonical((self,), color)

    def unlabelled(self) -> _TreeBase:
        """Return a copy of this tree with all node colors reset to ``0``."""
        if self._max_color == 0:
            return self
        return self.__class__._make(tuple(ch.unlabelled() for ch in self._children), 0)

    def level_sequence(self) -> list[int]:
        """Return the pre-order level sequence ``[0, ...]``."""
        out = [0]
        stack: list[tuple[_TreeBase, int]] = [(ch, 1) for ch in reversed(self._children)]
        while stack:
            node, depth = stack.pop()
            out.append(depth)
            if node._children:
                next_depth = depth + 1
                for ch in reversed(node._children):
                    stack.append((ch, next_depth))
        return out

    def color_sequence(self) -> list[Hashable]:
        """Return the pre-order sequence of node colors/labels."""
        out: list[Hashable] = []
        stack: list[_TreeBase] = [self]
        while stack:
            node = stack.pop()
            out.append(node._color)
            if node._children:
                for ch in reversed(node._children):
                    stack.append(ch)
        return out

    def to_bracket(self, *, include_zero_colors: bool = False) -> list[Any]:
        """Return the nested bracket-list representation of this tree."""
        show_colors = include_zero_colors or (self._max_color != 0)
        return self._to_bracket_rec(show_colors)

    def _to_bracket_rec(self, show_colors: bool) -> list[Any]:
        res = [ch._to_bracket_rec(show_colors) for ch in self._children]
        if show_colors:
            res.append(self._color)
        return res

    def sign(self):
        """Return ``(-1)^|t| * t`` as a ``LinearCombination``."""
        from .linear import LinearCombination

        coeff = 1 if (self._nodes & 1) == 0 else -1
        return LinearCombination._from_dict({self: coeff}, self._domain)

    def __repr__(self) -> str:
        return repr(self.to_bracket())

    def __mul__(self, other: Any):
        from .linear import ZERO, LinearCombination

        cls = self.__class__
        fcls = self._forest_cls
        if is_scalar(other):
            if is_zero(other):
                return ZERO
            return LinearCombination._from_dict({self: other}, self._domain)
        if type(other) is cls:
            return fcls._make((self, other))
        if type(other) is fcls:
            if not other._trees:
                return self
            return fcls._make((self,) + other._trees)
        if isinstance(other, LinearCombination):
            return other._rmul_basis(self)
        return NotImplemented

    def __pow__(self, exponent: int):
        if type(exponent) is not int:
            raise TypeError(f"Tree power exponent must be an int, not {type(exponent).__name__}.")
        if exponent < 0:
            raise ValueError(f"Tree power exponent must be non-negative, got {exponent}.")
        if exponent == 0:
            return _unit_for_domain(self._domain)
        if exponent == 1:
            return self
        return self._forest_cls._make((self,) * exponent)


class Tree(_TreeBase):
    """A non-planar rooted tree with at least one node.

    Children are canonically sorted at construction in Beyer-Hedetniemi
    heaviest-left order, so structurally equal trees always share identical
    representation and O(1) cached hashes.
    """

    __slots__ = ()
    _domain: ClassVar[str] = "forest"
    _leaf_cache: ClassVar[dict[Hashable, Tree]] = {}

    @classmethod
    def _make(cls, children: tuple[Tree, ...], color: Hashable) -> Tree:
        if len(children) > 1:
            children = sort_children_canonical(children)  # type: ignore[assignment]
        return cls._make_canonical(children, color)

    def sigma(self) -> int:
        """Return the symmetry factor ``sigma(t)``, respecting node colors."""
        children = self._children
        k = len(children)
        if k == 0:
            return 1
        if k == 1:
            return children[0].sigma()
        # Because _children is canonically sorted, identical children are adjacent!
        out = 1
        i = 0
        while i < k:
            ch = children[i]
            j = i + 1
            while j < k and children[j] == ch:
                j += 1
            m = j - i
            out *= math.factorial(m) * (ch.sigma() ** m)
            i = j
        return out

    __hash__ = _BasisElement.__hash__

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        to = type(other)
        if to is Tree:
            return (
                self._hash == other._hash
                and self._color == other._color
                and self._children == other._children
            )
        if to is Forest:
            return len(other._trees) == 1 and self == other._trees[0]
        from .linear import LinearCombination

        if to is LinearCombination:
            return other._eq_basis(self)
        return False

    def __lt__(self, other: Any) -> bool:
        to = type(other)
        if to is Tree:
            if self._nodes != other._nodes:
                return self._nodes < other._nodes
            return cmp_tree_canonical(self, other) < 0
        if to is Forest and not other._trees:
            return False  # EMPTY_FOREST (order 0) < every Tree (order >= 1)
        return NotImplemented

    def __le__(self, other: Any) -> bool:
        if self == other:
            return True
        lt = self.__lt__(other)
        return NotImplemented if lt is NotImplemented else lt

    def __gt__(self, other: Any) -> bool:
        to = type(other)
        if to is Tree:
            return other.__lt__(self)
        if to is Forest and not other._trees:
            return True
        return NotImplemented

    def __ge__(self, other: Any) -> bool:
        if self == other:
            return True
        gt = self.__gt__(other)
        return NotImplemented if gt is NotImplemented else gt

    def __next__(self) -> Tree:
        """Return the next unlabelled non-planar tree in Beyer-Hedetniemi order."""
        if self._max_color != 0:
            warnings.warn(
                "Calling next() on a labelled tree ignores the labelling.",
                UserWarning,
                stacklevel=2,
            )
        return level_sequence_to_tree(next_layout(self.level_sequence()), Tree)


class PlanarTree(_TreeBase):
    """A planar (ordered) rooted tree with at least one node.

    Sibling order is preserved verbatim at every node.
    """

    __slots__ = ()
    _domain: ClassVar[str] = "ordered_forest"
    _leaf_cache: ClassVar[dict[Hashable, PlanarTree]] = {}

    def sigma(self) -> int:
        """Planar trees have trivial automorphism group, so ``sigma(t) == 1``."""
        return 1

    def to_nonplanar_tree(self) -> Tree:
        """Forget planar sibling ordering and return the corresponding non-planar :class:`Tree`."""
        return Tree._make(
            tuple(ch.to_nonplanar_tree() for ch in self._children),  # type: ignore[union-attr]
            self._color,
        )

    __hash__ = _BasisElement.__hash__

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        to = type(other)
        if to is PlanarTree:
            return (
                self._hash == other._hash
                and self._color == other._color
                and self._children == other._children
            )
        if to is OrderedForest:
            return len(other._trees) == 1 and self == other._trees[0]
        from .linear import LinearCombination

        if to is LinearCombination:
            return other._eq_basis(self)
        return False

    def __lt__(self, other: Any) -> bool:
        to = type(other)
        if to is PlanarTree:
            if self._nodes != other._nodes:
                return self._nodes < other._nodes
            return cmp_tree_canonical(self, other) < 0
        if to is OrderedForest and not other._trees:
            return False
        return NotImplemented

    def __le__(self, other: Any) -> bool:
        if self == other:
            return True
        lt = self.__lt__(other)
        return NotImplemented if lt is NotImplemented else lt

    def __gt__(self, other: Any) -> bool:
        to = type(other)
        if to is PlanarTree:
            return other.__lt__(self)
        if to is OrderedForest and not other._trees:
            return True
        return NotImplemented

    def __ge__(self, other: Any) -> bool:
        if self == other:
            return True
        gt = self.__gt__(other)
        return NotImplemented if gt is NotImplemented else gt

    def __next__(self) -> PlanarTree:
        """Return the next unlabelled planar tree in lexicographic level-sequence order."""
        if self._max_color != 0:
            warnings.warn(
                "Calling next() on a labelled tree ignores the labelling.",
                UserWarning,
                stacklevel=2,
            )
        return level_sequence_to_tree(next_planar_layout(self.level_sequence()), PlanarTree)


class _ForestBase(_BasisElement):
    """Concrete base class for forests (``Forest`` and ``OrderedForest``)."""

    __slots__ = ("_trees", "_nodes")
    _trees: tuple[_TreeBase, ...]
    _nodes: int
    _tree_cls: ClassVar[type[_TreeBase]]

    def __new__(cls, trees: Iterable[_TreeBase] = ()):
        if cls is _ForestBase:
            raise TypeError("_ForestBase cannot be instantiated directly.")
        tcls = cls._tree_cls
        tree_tuple = tuple(trees)
        for t in tree_tuple:
            if type(t) is not tcls:
                raise TypeError(
                    f"All elements of {cls.__name__} must be {tcls.__name__} instances, "
                    f"got {type(t).__name__}."
                )
        return cls._make(tree_tuple)

    @classmethod
    def _make_canonical(cls, trees: tuple[_TreeBase, ...]):
        obj = object.__new__(cls)
        obj._trees = trees
        k = len(trees)
        if k == 0:
            obj._nodes = 0
            obj._hash = hash(1)
        elif k == 1:
            t0 = trees[0]
            obj._nodes = t0._nodes
            obj._hash = t0._hash
        else:
            nodes = 0
            for t in trees:
                nodes += t._nodes
            obj._nodes = nodes
            obj._hash = hash((cls, trees))
        return obj

    @classmethod
    def _make(cls, trees: tuple[_TreeBase, ...]):
        return cls._make_canonical(trees)

    def __reduce__(self):
        return (self.__class__._make_canonical, (self._trees,))

    @property
    def trees(self) -> tuple[_TreeBase, ...]:
        """Tuple of trees contained in this forest (empty tuple for the unit forest)."""
        return self._trees

    @property
    def is_empty(self) -> bool:
        """Return True iff this forest has zero trees (the algebraic unit)."""
        return not self._trees

    def __len__(self) -> int:
        return len(self._trees)

    def __iter__(self) -> Iterator[_TreeBase]:
        return iter(self._trees)

    def __getitem__(self, index: int):
        return self._trees[index]

    def __bool__(self) -> bool:
        return True

    def nodes(self) -> int:
        """Return the total number of nodes across all trees in the forest."""
        return self._nodes

    def colors(self) -> int:
        """Return the number of colors used across all trees in the forest."""
        if not self._trees:
            return 0
        return max(t.colors() for t in self._trees)

    def height(self) -> int:
        """Return the maximum height among trees in the forest (0 if empty)."""
        if not self._trees:
            return 0
        return max(t.height() for t in self._trees)

    def factorial(self) -> int:
        """Return the product of tree factorials (1 for the empty forest)."""
        prod = 1
        for t in self._trees:
            prod *= t.factorial()
        return prod

    def sigma(self) -> int:
        """Return the product of tree symmetry factors (1 for the empty forest)."""
        prod = 1
        for t in self._trees:
            prod *= t.sigma()
        return prod

    def join(self, color: Hashable = 0) -> _TreeBase:
        """Apply ``B_+``, grafting all trees in the forest onto a new root of *color*."""
        return self._tree_cls._make(self._trees, color)

    def sign(self):
        """Return ``(-1)^|f| * f`` as a ``LinearCombination``."""
        from .linear import LinearCombination

        coeff = 1 if (self._nodes & 1) == 0 else -1
        return LinearCombination._from_dict({_canonical_basis(self): coeff}, self._domain)

    def __repr__(self) -> str:
        if not self._trees:
            return "\u2205"
        return " ".join(repr(t) for t in self._trees)

    def __mul__(self, other: Any):
        from .linear import ZERO, LinearCombination

        cls = self.__class__
        tcls = self._tree_cls
        if is_scalar(other):
            if is_zero(other):
                return ZERO
            return LinearCombination._from_dict({_canonical_basis(self): other}, self._domain)
        if type(other) is tcls:
            if not self._trees:
                return other
            return cls._make(self._trees + (other,))
        if type(other) is cls:
            if not self._trees:
                return other
            if not other._trees:
                return self
            return cls._make(self._trees + other._trees)
        if isinstance(other, LinearCombination):
            return other._rmul_basis(self)
        return NotImplemented

    def __pow__(self, exponent: int):
        if type(exponent) is not int:
            raise TypeError(f"Forest power exponent must be an int, not {type(exponent).__name__}.")
        if exponent < 0:
            raise ValueError(f"Forest power exponent must be non-negative, got {exponent}.")
        if exponent == 0 or not self._trees:
            return _unit_for_domain(self._domain)
        if exponent == 1:
            return self
        return self.__class__._make(self._trees * exponent)


class Forest(_ForestBase):
    """A commutative (unordered) product of non-planar ``Tree`` instances.

    The empty forest ``EMPTY_FOREST = Forest(())`` is the multiplicative unit.
    """

    __slots__ = ()
    _domain: ClassVar[str] = "forest"
    _tree_cls: ClassVar[type[Tree]] = Tree

    @classmethod
    def _make(cls, trees: tuple[Tree, ...]) -> Forest:
        if not trees:
            return EMPTY_FOREST
        if len(trees) > 1:
            trees = sort_trees_order(trees)  # type: ignore[assignment]
        return cls._make_canonical(trees)

    __hash__ = _BasisElement.__hash__

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        to = type(other)
        if to is Forest:
            return self._hash == other._hash and self._trees == other._trees
        if to is Tree:
            return len(self._trees) == 1 and self._trees[0] == other
        if not self._trees:
            if to is OrderedForest:
                return not other._trees
            if is_scalar(other):
                return is_one(other)
        from .linear import LinearCombination

        if to is LinearCombination:
            return other._eq_basis(self)
        return False

    def __lt__(self, other: Any) -> bool:
        if not self._trees:
            to = type(other)
            if to is Tree:
                return True
            if to is Forest:
                return bool(other._trees)
            return NotImplemented
        to = type(other)
        if to is Forest:
            if self._nodes != other._nodes:
                return self._nodes < other._nodes
            return self._trees < other._trees
        if to is Tree and len(self._trees) == 1:
            return self._trees[0] < other
        return NotImplemented

    def __le__(self, other: Any) -> bool:
        if self == other:
            return True
        lt = self.__lt__(other)
        return NotImplemented if lt is NotImplemented else lt

    def __gt__(self, other: Any) -> bool:
        to = type(other)
        if to is Forest:
            return other.__lt__(self)
        if to is Tree:
            return other.__lt__(self)
        return NotImplemented

    def __ge__(self, other: Any) -> bool:
        if self == other:
            return True
        gt = self.__gt__(other)
        return NotImplemented if gt is NotImplemented else gt


class OrderedForest(_ForestBase):
    """A non-commutative (ordered) product of ``PlanarTree`` instances.

    The empty ordered forest ``EMPTY_ORDERED_FOREST = OrderedForest(())`` is
    the multiplicative unit.
    """

    __slots__ = ()
    _domain: ClassVar[str] = "ordered_forest"
    _tree_cls: ClassVar[type[PlanarTree]] = PlanarTree

    @classmethod
    def _make(cls, trees: tuple[PlanarTree, ...]) -> OrderedForest:
        if not trees:
            return EMPTY_ORDERED_FOREST
        return cls._make_canonical(trees)

    __hash__ = _BasisElement.__hash__

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        to = type(other)
        if to is OrderedForest:
            return self._hash == other._hash and self._trees == other._trees
        if to is PlanarTree:
            return len(self._trees) == 1 and self._trees[0] == other
        if not self._trees:
            if to is Forest:
                return not other._trees
            if is_scalar(other):
                return is_one(other)
        from .linear import LinearCombination

        if to is LinearCombination:
            return other._eq_basis(self)
        return False

    def __lt__(self, other: Any) -> bool:
        if not self._trees:
            to = type(other)
            if to is PlanarTree:
                return True
            if to is OrderedForest:
                return bool(other._trees)
            return NotImplemented
        to = type(other)
        if to is OrderedForest:
            if self._nodes != other._nodes:
                return self._nodes < other._nodes
            return self._trees < other._trees
        if to is PlanarTree and len(self._trees) == 1:
            return self._trees[0] < other
        return NotImplemented

    def __le__(self, other: Any) -> bool:
        if self == other:
            return True
        lt = self.__lt__(other)
        return NotImplemented if lt is NotImplemented else lt

    def __gt__(self, other: Any) -> bool:
        to = type(other)
        if to is OrderedForest:
            return other.__lt__(self)
        if to is PlanarTree:
            return other.__lt__(self)
        return NotImplemented

    def __ge__(self, other: Any) -> bool:
        if self == other:
            return True
        gt = self.__gt__(other)
        return NotImplemented if gt is NotImplemented else gt


Tree._forest_cls = Forest
PlanarTree._forest_cls = OrderedForest

EMPTY_FOREST: Forest = Forest._make_canonical(())
EMPTY_ORDERED_FOREST: OrderedForest = OrderedForest._make_canonical(())


class Tensor(_BasisElement):
    """An n-fold pure tensor ``b_1 @ b_2 @ ... @ b_n`` (``n >= 2``)."""

    __slots__ = ("_factors",)
    _domain: ClassVar[str] = "tensor"
    _factors: tuple[_BasisElement, ...]

    def __new__(cls, factors: Iterable[_BasisElement]):
        flat: list[_BasisElement] = []
        for f in factors:
            if isinstance(f, Tensor):
                flat.extend(f._factors)
            elif isinstance(f, _BasisElement):
                flat.append(_canonical_basis(f))
            else:
                raise TypeError(f"Tensor factors must be basis elements, got {type(f).__name__}.")
        if len(flat) < 2:
            raise ValueError(f"Tensor requires at least 2 factors, got {len(flat)}.")
        return cls._make(tuple(flat))

    @classmethod
    def _make(cls, factors: tuple[_BasisElement, ...]) -> Tensor:
        obj = object.__new__(cls)
        obj._factors = factors
        obj._hash = hash((Tensor, factors))
        return obj

    def __reduce__(self):
        return (Tensor._make, (self._factors,))

    @property
    def factors(self) -> tuple[_BasisElement, ...]:
        """Tuple of tensor factors ``(b_1, ..., b_n)``."""
        return self._factors

    @property
    def rank(self) -> int:
        """Number of tensor factors ``n``."""
        return len(self._factors)

    def __len__(self) -> int:
        return len(self._factors)

    def __iter__(self) -> Iterator[_BasisElement]:
        return iter(self._factors)

    def __getitem__(self, index: int) -> _BasisElement:
        return self._factors[index]

    def __repr__(self) -> str:
        return " \u2297 ".join(repr(f) for f in self._factors)

    __hash__ = _BasisElement.__hash__

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        to = type(other)
        if to is Tensor:
            return self._hash == other._hash and self._factors == other._factors
        from .linear import LinearCombination

        if to is LinearCombination:
            return other._eq_basis(self)
        return False

    def __mul__(self, other: Any):
        from .linear import ZERO, LinearCombination

        if is_scalar(other):
            if is_zero(other):
                return ZERO
            return LinearCombination._from_dict({self: other}, "tensor")
        if type(other) is Tensor:
            if len(self._factors) != len(other._factors):
                raise ValueError(
                    f"Cannot multiply tensors of different ranks "
                    f"({len(self._factors)} vs {len(other._factors)})."
                )
            return Tensor._make(
                tuple(_canonical_basis(a * b) for a, b in zip(self._factors, other._factors))
            )
        if isinstance(other, LinearCombination):
            return other._rmul_basis(self)
        return NotImplemented
