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

"""Planar (ordered) rooted tree (``PlanarTree``) and ordered forest (``NoncommutativeForest``)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import total_ordering
from typing import Any, ClassVar

from ..utils import (
    _factorial,
    _height,
    _level_sequence_to_list_repr,
    _list_repr_to_color_sequence,
    _list_repr_to_level_sequence,
    _next_planar_layout,
    _nodes,
)
from ._common import (
    _EMPTY_FORESTS,
    _check_compatible,
    _coerce_to_forest,
    _frozen_copy,
    _frozen_deepcopy,
    _init_tree_attrs,
    _is_scalar,
    _singleton_reduced_forest,
    _tree_lt,
    _tree_repr,
    _validate_pow_exponent,
)
from ._nonplanar import Tree
from ._sums import ForestSum, TensorProductSum


@total_ordering
@dataclass(frozen=True)
class PlanarTree:
    """Ordered rooted tree; sibling order is part of identity.

    A single planar (ordered) rooted tree, initialised by its list representation.
    Unlike ``Tree``, the order of the children matters: ``PlanarTree([[],[[]]])``
    and ``PlanarTree([[[]],[]])`` represent **different** trees.

    :param list_repr: The nested list representation of the tree

    .. kauri-exec::

        t1 = kr.PlanarTree([[],[[]]]) # An unlabelled planar tree
        t2 = kr.PlanarTree([[1],[[3],2],0]) # A labelled planar tree
        t3 = kr.PlanarTree([[1],[[3],2]]) # Same as t2 (missing label defaults to 0)
        kr.display(t1, t2, t3)
    """

    _is_planar: ClassVar[bool] = True
    list_repr: tuple | list | None = None
    unlabelled_repr: tuple | None = field(default=None, init=False, repr=False, compare=False)
    _max_color: int = field(default=0, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _init_tree_attrs(self, "planar tree representation")

    __copy__ = _frozen_copy
    __deepcopy__ = _frozen_deepcopy

    def nodes(self) -> int:
        """Returns the number of nodes in the planar tree, :math:`|t|`.

        **Example usage:**

        .. kauri-exec::

            t1 = PlanarTree([[],[[]]])
            t2 = PlanarTree([[[]],[]])
            print(t1.nodes(), t2.nodes()) # Same node count, different planar trees
        """
        return _nodes(self.unlabelled_repr)

    def factorial(self) -> int:
        """Compute the tree factorial for a planar tree.

        Uses the same recursion as ``Tree.factorial()``.

        **Example usage:**

        .. kauri-exec::

            t1 = PlanarTree([[],[[]]])
            t2 = PlanarTree([[[]],[]])
            print(t1.factorial(), t2.factorial()) # Same factorial, different planar trees
        """
        return _factorial(self.unlabelled_repr)[0]

    def sigma(self) -> int:
        """Symmetry factor of an ordered tree — always 1 (sibling order is part of identity).

        **Example usage:**

        .. kauri-exec::

            t = PlanarTree([[],[]])
            print(t.sigma()) # Always 1 for planar (cf. Tree([[],[]]).sigma() == 2)
        """
        return 1

    def height(self) -> int:
        """Returns the height of the tree (longest root-to-leaf path length).

        **Example usage:**

        .. kauri-exec::

            t1 = PlanarTree([[],[[]]])
            t2 = PlanarTree([[[]],[]])
            print(t1.height(), t2.height()) # Same height, different planar trees
        """
        return _height(self.unlabelled_repr)

    def density(self) -> float:
        """Density of the tree, :math:`t! / |t|!`.

        **Example usage:**

        .. kauri-exec::

            t1 = PlanarTree([[],[[]]])
            t2 = PlanarTree([[[]],[]])
            print(t1.density(), t2.density()) # Same density, different planar trees
        """
        return self.factorial() / math.factorial(self.nodes())

    def alpha(self) -> int:
        """Number of monotone labellings (up to symmetry).

        Since sigma=1 for planar trees, equals ``beta() / factorial()``.

        **Example usage:**

        .. kauri-exec::

            t = PlanarTree([[],[]])
            print(t.alpha()) # cf. Tree([[],[]]).alpha() == 1
        """
        return self.beta() // self.factorial()

    def beta(self) -> int:
        """Number of distinct labellings (up to symmetry).

        Since sigma=1 for planar trees, equals ``nodes()!``.

        **Example usage:**

        .. kauri-exec::

            t = PlanarTree([[],[]])
            print(t.beta()) # cf. Tree([[],[]]).beta() == 3
        """
        return math.factorial(self.nodes())

    def unjoin(self) -> NoncommutativeForest:
        """For a tree t = [t_1, ..., t_k], returns the forest t_1 ... t_k (the B- map).

        **Example usage:**

        .. kauri-exec::

            t1 = PlanarTree([[[]],[]])
            t2 = PlanarTree([[],[[]]])
            kr.display(t1, '→', t1.unjoin()) # [[]],[] -- left child is taller
            kr.display(t2, '→', t2.unjoin()) # [],[[]] -- right child is taller
        """
        if self.list_repr is None:
            return EMPTY_ORDERED_FOREST
        return NoncommutativeForest(tuple(PlanarTree(rep) for rep in self.list_repr[:-1]))

    def unlabelled(self) -> PlanarTree:
        """Returns the unlabelled version of the tree.

        **Example usage:**

        .. kauri-exec::

            t = PlanarTree([[[3],1],[2],0])
            kr.display(t, '→', t.unlabelled())
        """
        return PlanarTree(self.unlabelled_repr)

    def as_ordered_forest(self) -> NoncommutativeForest:
        """Returns the tree as a single-tree ordered (noncommutative) forest."""
        return OrderedForest((self,))

    def as_forest(self) -> NoncommutativeForest:
        """Returns the tree as a single-tree ordered (noncommutative) forest.

        Alias for :meth:`as_ordered_forest`, provided for API parity with :meth:`Tree.as_forest`.
        """
        return self.as_ordered_forest()

    def to_nonplanar_tree(self) -> Tree:
        """Converts this planar tree to its non-planar equivalent (forgets sibling order)."""
        if self.list_repr is None:
            return Tree(None)
        return Tree(self.list_repr)

    def __hash__(self) -> int:
        return hash(self.list_repr)

    def __eq__(self, other: object) -> bool:
        """Compares the tree with another object and returns true if they represent
        the same planar tree. Unlike ``Tree.__eq__``, sibling order matters.

        :param other: PlanarTree, NoncommutativeForest or ForestSum
        :rtype: bool

        **Example usage:**

        .. kauri-exec::

            print(PlanarTree([[],[]]) == PlanarTree([[],[]]).as_ordered_forest())
            print(PlanarTree([[[]],[]]) == PlanarTree([[],[[]]])) # Order matters!
            print(PlanarTree([[],[]]) == PlanarTree([[],[]]))
        """
        if _is_scalar(other):
            return self.as_forest_sum() == other * EMPTY_PLANAR_TREE
        if isinstance(other, PlanarTree):
            return self.list_repr == other.list_repr
        if isinstance(other, (NoncommutativeForest, ForestSum)):
            return self.as_forest_sum() == other
        return NotImplemented

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, PlanarTree):
            return NotImplemented
        return _tree_lt(self, other, lambda t: t.list_repr)

    def __mul__(
        self, other: int | float | PlanarTree | NoncommutativeForest | ForestSum
    ) -> NoncommutativeForest | ForestSum:
        return self.as_ordered_forest().__mul__(other)

    def __rmul__(
        self, other: int | float | PlanarTree | NoncommutativeForest | ForestSum
    ) -> NoncommutativeForest | ForestSum:
        return self.as_ordered_forest().__rmul__(other)

    def __pow__(self, n: int) -> NoncommutativeForest:
        _validate_pow_exponent(n, "PlanarTree")
        if n == 0:
            return EMPTY_ORDERED_FOREST
        return NoncommutativeForest((self,) * n).simplify()

    def __add__(
        self, other: int | float | PlanarTree | NoncommutativeForest | ForestSum
    ) -> ForestSum:
        if _is_scalar(other):
            return ForestSum(
                ((1, self.as_ordered_forest()), (other, EMPTY_ORDERED_FOREST))
            ).simplify()
        if isinstance(other, (PlanarTree, NoncommutativeForest)):
            return ForestSum(((1, self), (1, other))).simplify()
        if isinstance(other, ForestSum):
            _check_compatible(self, other)
            return ForestSum(((1, self),) + other.term_list).simplify()
        _check_compatible(self, other)
        raise TypeError(f"Cannot add PlanarTree and {type(other)}")

    __radd__ = __add__

    def __sub__(self, other: Any) -> ForestSum:
        return self + (-other)

    def __rsub__(self, other: Any) -> ForestSum:
        return (-self) + other

    def __neg__(self) -> ForestSum:
        return ForestSum(((-1, self.as_ordered_forest()),))

    def sign(self) -> ForestSum:
        """Returns the tree signed by the number of nodes, :math:`(-1)^{|t|} t`."""
        return self.as_forest_sum() if self.nodes() % 2 == 0 else -self

    def colors(self) -> int:
        """Returns the number of colors/labels in a labelled planar tree.

        **Example usage:**

        .. kauri-exec::

            print(PlanarTree([]).colors())
            print(PlanarTree([0]).colors())
            print(PlanarTree([[9],1]).colors())
        """
        if self.list_repr is None:
            return 0
        return self._max_color + 1

    def __repr__(self) -> str:
        return _tree_repr(self)

    def _repr_svg_(self) -> str:
        from ..display import _to_svg

        return _to_svg(self)

    def level_sequence(self) -> list[int]:
        """Returns the level sequence of the planar tree (root at level 0).

        **Example usage:**

        .. kauri-exec::

            t1 = PlanarTree([[],[[]]])
            t2 = PlanarTree([[[]],[]])
            print(t1.level_sequence()) # Different sequences for
            print(t2.level_sequence()) # different planar trees
        """
        return _list_repr_to_level_sequence(self.unlabelled_repr)

    def color_sequence(self) -> list[int]:
        """Returns the color (label) sequence of the planar tree in pre-order."""
        return _list_repr_to_color_sequence(self.list_repr)

    def __matmul__(
        self, other: int | float | PlanarTree | NoncommutativeForest | ForestSum
    ) -> TensorProductSum:
        """Returns the tensor product of a PlanarTree and a scalar, PlanarTree,
        NoncommutativeForest or ForestSum.

        :param other: Other
        :return: Tensor product
        :rtype: TensorProductSum

        **Example usage:**

        .. kauri-exec::

            t = PlanarTree([]) @ (PlanarTree([[]]) + PlanarTree([]) * PlanarTree([[],[]]))
            kr.display(t)
        """
        if _is_scalar(other):
            return TensorProductSum(((other, self.as_ordered_forest(), EMPTY_ORDERED_FOREST),))
        if isinstance(other, (PlanarTree, NoncommutativeForest)):
            return TensorProductSum(((1, self.as_ordered_forest(), _coerce_to_forest(other)),))
        if isinstance(other, ForestSum):
            _check_compatible(self, other)
            return TensorProductSum(tuple((c, self, f) for c, f in other))
        _check_compatible(self, other)
        raise TypeError(f"Cannot take tensor product of PlanarTree and {type(other)}")

    def sorted_list_repr(self) -> tuple | None:
        """Returns the list representation. For planar trees this is the identity
        (sibling order is part of the tree's identity).

        **Example usage:**

        .. kauri-exec::

            t1 = PlanarTree([[],[[]]])
            t2 = PlanarTree([[[]],[]])
            print(t1.sorted_list_repr()) # Preserves original order (unlike Tree)
            print(t2.sorted_list_repr())
        """
        return self.list_repr

    def equals(self, other_tree: PlanarTree) -> bool:
        """Two planar trees are equal iff their list representations match exactly."""
        return self.list_repr == other_tree.list_repr

    def __next__(self) -> PlanarTree:
        """Generates the next planar tree in lexicographic order of level sequences.

        .. note::
            Enumeration runs from the star tree (widest) to the chain tree
            (tallest) within each order, which is the opposite direction
            from ``Tree.__next__()``.  To iterate all planar trees of order
            *n*, start from the star tree ``PlanarTree([[]]*( n-1))``.

        :return: Next planar tree
        :rtype: PlanarTree

        **Example usage:**

        .. kauri-exec::

            t = PlanarTree([[],[]])
            kr.display(t, '\u2192', next(t))
        """
        if self.list_repr is None:
            return PlanarTree([])
        if self._max_color > 0:
            warnings.warn(
                "Calling next() on a labelled tree will ignore the labelling.",
                stacklevel=2,
            )

        layout = self.level_sequence()
        next_ = _next_planar_layout(layout)
        return PlanarTree(_level_sequence_to_list_repr(next_))

    def as_forest_sum(self) -> ForestSum:
        """Returns the planar tree as a ForestSum with coefficient 1."""
        return ForestSum(((1, self.as_ordered_forest()),))


@dataclass(frozen=True)
class NoncommutativeForest:
    """Noncommutative forest (word) of planar trees.

    :param tree_list: A list of planar trees contained in the forest

    **Example usage:**

    .. kauri-exec::

        t1 = PlanarTree([])
        t2 = PlanarTree([[]])
        f1 = NoncommutativeForest([t1,t2])
        f2 = NoncommutativeForest([t2,t1])
        kr.display(f1, f2) # Order matters: these are different forests
    """

    _is_planar: ClassVar[bool] = True
    tree_list: tuple[PlanarTree, ...] | list[PlanarTree] = ()

    def __post_init__(self) -> None:
        values: tuple[PlanarTree, ...] = tuple(self.tree_list)
        if not values:
            values = (EMPTY_PLANAR_TREE,)
        object.__setattr__(self, "tree_list", values)

    __copy__ = _frozen_copy
    __deepcopy__ = _frozen_deepcopy

    def __iter__(self) -> Iterator[PlanarTree]:
        yield from self.tree_list

    def __getitem__(self, index: int) -> PlanarTree:
        return self.tree_list[index]

    def simplify(self) -> NoncommutativeForest:
        """Removes empty trees from the forest, preserving order.

        **Example usage:**

        .. kauri-exec::

            f1 = PlanarTree([[],[[]]]) * PlanarTree(None)
            f2 = f1.simplify() # PlanarTree([[],[[]]])
        """
        if len(self.tree_list) <= 1:
            return self
        filtered = tuple(tree for tree in self.tree_list if tree.list_repr is not None)
        if not filtered:
            return EMPTY_ORDERED_FOREST
        if len(filtered) == len(self.tree_list):
            return self
        return NoncommutativeForest(filtered)

    def nodes(self) -> int:
        """Returns the total number of nodes in the forest.

        **Example usage:**

        .. kauri-exec::

            f = PlanarTree([]) * PlanarTree([[]])
            print(f.nodes())
        """
        return sum(tree.nodes() for tree in self.tree_list)

    def num_trees(self) -> int:
        """Returns the number of trees in the forest.

        **Example usage:**

        .. kauri-exec::

            f = PlanarTree([]) * PlanarTree([[]])
            print(f.num_trees())
        """
        return len(self.tree_list)

    def singleton_reduced(self) -> NoncommutativeForest:
        """Remove single-node trees from the forest, preserving order.

        **Example usage:**

        .. kauri-exec::

            f1 = PlanarTree([]) * PlanarTree([[],[]])
            f2 = PlanarTree([]) * PlanarTree([]) * PlanarTree([])
            kr.display(f1, '\u2192', f1.singleton_reduced())
            kr.display(f2, '\u2192', f2.singleton_reduced())
        """
        return _singleton_reduced_forest(self, NoncommutativeForest, PlanarTree([]))

    def as_forest(self) -> NoncommutativeForest:
        """Return self (protocol compatibility)."""
        return self

    def factorial(self) -> int:
        """Product of tree factorials: ``prod(t.factorial() for t in self.tree_list)``.

        **Example usage:**

        .. kauri-exec::

            f = PlanarTree([[]]) * PlanarTree([[],[]])
            print(f.factorial())
        """
        return math.prod(t.factorial() for t in self.tree_list)

    def __repr__(self) -> str:
        if not self.tree_list:
            return "\u2205"
        return " ".join(repr(t) for t in self.tree_list)

    def _repr_svg_(self) -> str:
        from ..display import _to_svg

        return _to_svg(self)

    def colors(self) -> int:
        """Returns the maximum number of colors across all trees in the forest.

        **Example usage:**

        .. kauri-exec::

            print((PlanarTree([[9],0]) * PlanarTree([3])).colors())
        """
        return max((t.colors() for t in self.tree_list), default=0)

    def equals(self, other: object) -> bool:
        """Two noncommutative forests are equal iff their tree lists match exactly."""
        if not isinstance(other, NoncommutativeForest):
            return False
        return self.tree_list == other.tree_list

    def _forest_mul(self, other: Any, *, prepend: bool) -> NoncommutativeForest | ForestSum:
        if _is_scalar(other):
            return ForestSum(((other, self),)).simplify()
        if isinstance(other, PlanarTree):
            other_trees: tuple[PlanarTree, ...] = (other,)
        elif isinstance(other, NoncommutativeForest):
            other_trees = other.tree_list
        elif isinstance(other, ForestSum):
            _check_compatible(self, other)
            terms = tuple(
                (
                    coeff,
                    NoncommutativeForest(
                        (forest.tree_list + self.tree_list)
                        if prepend
                        else (self.tree_list + forest.tree_list)
                    ).simplify(),
                )
                for coeff, forest in other.term_list
            )
            return ForestSum(terms).simplify()
        else:
            _check_compatible(self, other)
            side = (
                f"{type(other)} and NoncommutativeForest"
                if prepend
                else f"NoncommutativeForest and {type(other)}"
            )
            raise TypeError(f"Cannot multiply {side}")
        trees = (other_trees + self.tree_list) if prepend else (self.tree_list + other_trees)
        return NoncommutativeForest(trees).simplify()

    def __mul__(
        self, other: int | float | PlanarTree | NoncommutativeForest | ForestSum
    ) -> NoncommutativeForest | ForestSum:
        """Multiply a noncommutative forest by a scalar, PlanarTree, NoncommutativeForest,
        or ForestSum.

        **Example usage:**

        .. kauri-exec::

            t1 = PlanarTree([])
            t2 = PlanarTree([[]])
            kr.display(t1 * t2, t2 * t1) # Noncommutative: order matters
        """
        return self._forest_mul(other, prepend=False)

    def __rmul__(
        self, other: int | float | PlanarTree | NoncommutativeForest | ForestSum
    ) -> NoncommutativeForest | ForestSum:
        return self._forest_mul(other, prepend=True)

    def __pow__(self, n: int) -> NoncommutativeForest:
        """Returns the n-th power of a noncommutative forest by repeating its tree list n times.

        **Example usage:**

        .. kauri-exec::

            t = ( PlanarTree([]) * PlanarTree([[]]) ) ** 3
            kr.display(t)
        """
        _validate_pow_exponent(n, "NoncommutativeForest")
        if n == 0:
            return EMPTY_ORDERED_FOREST
        return NoncommutativeForest(self.tree_list * n).simplify()

    def __add__(
        self, other: int | float | PlanarTree | NoncommutativeForest | ForestSum
    ) -> ForestSum:
        """Adds a noncommutative forest to a scalar, PlanarTree, NoncommutativeForest or ForestSum.

        **Example usage:**

        .. kauri-exec::

            f = NoncommutativeForest([PlanarTree([]), PlanarTree([[],[[]]])])
            t = 2 + PlanarTree([[]]) + f
            kr.display(t)
        """
        if _is_scalar(other):
            return ForestSum(((1, self), (other, EMPTY_ORDERED_FOREST))).simplify()
        if isinstance(other, (PlanarTree, NoncommutativeForest)):
            return ForestSum(((1, self), (1, other))).simplify()
        if isinstance(other, ForestSum):
            _check_compatible(self, other)
            return ForestSum(((1, self),) + other.term_list).simplify()
        _check_compatible(self, other)
        raise TypeError(f"Cannot add NoncommutativeForest and {type(other)}")

    __radd__ = __add__

    def __sub__(self, other: Any) -> ForestSum:
        return self + (-other)

    def __rsub__(self, other: Any) -> ForestSum:
        return (-self) + other

    def __neg__(self) -> ForestSum:
        return ForestSum(((-1, self),))

    def __eq__(self, other: object) -> bool:
        """Compares the forest with another object. Unlike CommutativeForest,
        order matters: ``t1 * t2 != t2 * t1`` when the trees differ.

        **Example usage:**

        .. kauri-exec::

            t1 = PlanarTree([])
            t2 = PlanarTree([[]])
            print(t1 * t2 == t1 * t2)
            print(t1 * t2 == t2 * t1)
        """
        if _is_scalar(other):
            return self.as_forest_sum() == other * EMPTY_PLANAR_TREE
        if isinstance(other, NoncommutativeForest):
            return self.tree_list == other.tree_list
        if isinstance(other, (PlanarTree, ForestSum)):
            return self.as_forest_sum() == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.tree_list)

    def sign(self) -> ForestSum:
        """Returns the forest signed by the number of nodes, :math:`(-1)^{|f|} f`.

        **Example usage:**

        .. kauri-exec::

            f1 = PlanarTree([[]]) * PlanarTree([[],[]])
            kr.display(f1.sign())
            f2 = PlanarTree([]) * PlanarTree([[],[]])
            kr.display(f2.sign())
        """
        return self.as_forest_sum() if self.nodes() % 2 == 0 else -self

    def __matmul__(
        self, other: int | float | PlanarTree | NoncommutativeForest | ForestSum
    ) -> TensorProductSum:
        """Returns the tensor product of a NoncommutativeForest and a scalar, PlanarTree,
        NoncommutativeForest or ForestSum.

        **Example usage:**

        .. kauri-exec::

            tp = PlanarTree([]) @ (PlanarTree([[]]) + PlanarTree([]) * PlanarTree([[],[]]))
            kr.display(tp)
        """
        if _is_scalar(other):
            return TensorProductSum(((other, self, EMPTY_ORDERED_FOREST),))
        if isinstance(other, (PlanarTree, NoncommutativeForest)):
            return TensorProductSum(((1, self, _coerce_to_forest(other)),))
        if isinstance(other, ForestSum):
            _check_compatible(self, other)
            return TensorProductSum(tuple((c, self, f) for c, f in other))
        _check_compatible(self, other)
        raise TypeError(f"Cannot take tensor product of NoncommutativeForest and {type(other)}")

    def as_forest_sum(self) -> ForestSum:
        """Returns the forest as a ForestSum with coefficient 1."""
        return ForestSum(((1, self),))

    def join(self, root_color: int = 0) -> PlanarTree:
        """Join the forest into a single planar tree by connecting all trees to a new root
        (the B+ map).

        **Example usage:**

        .. kauri-exec::

            f1 = PlanarTree([]) * PlanarTree([[]])
            f2 = PlanarTree([[]]) * PlanarTree([])
            kr.display(f1, '\u2192', f1.join()) # Join preserves left-to-right order
            kr.display(f2, '\u2192', f2.join())
        """
        if not isinstance(root_color, int):
            raise TypeError(f"root_color must be int, not {type(root_color)}")
        children = tuple(t.list_repr for t in self.tree_list if t.list_repr is not None)
        return PlanarTree(children + (root_color,))


OrderedForest = NoncommutativeForest

EMPTY_PLANAR_TREE = PlanarTree(None)
EMPTY_ORDERED_FOREST = NoncommutativeForest((EMPTY_PLANAR_TREE,))

_EMPTY_FORESTS[True] = EMPTY_ORDERED_FOREST
