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

"""Non-planar rooted tree (``Tree``) and commutative forest (``CommutativeForest``) classes."""

from __future__ import annotations

import math
import warnings
from collections import Counter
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
    _next_layout,
    _nodes,
    _sigma,
    _sorted_list_repr,
)
from ._common import (
    _EMPTY_FORESTS,
    _check_compatible,
    _frozen_copy,
    _frozen_deepcopy,
    _init_tree_attrs,
    _is_scalar,
    _lazy_count,
    _lazy_hash,
    _singleton_reduced_forest,
    _tree_lt,
    _tree_repr,
    _validate_pow_exponent,
)
from ._sums import ForestSum, TensorProductSum


@dataclass(frozen=True)
@total_ordering
class Tree:
    """
    A single non-planar (un)labelled rooted tree, initialised by its list representation.
    For example, the unlabelled cherry tree has the list representation [[],[]]. Noting
    that every list corresponds to a node, we can apply a labelling/coloring by setting the last
    element of the list to be a non-negative integer. For example, [[2], [1], 0] corresponds
    to the cherry tree, with the root node labelled by 0, the left leaf labelled by 2 and
    the right leaf labelled by 1. If a label is left out, it will default to 0.

    :param list_repr: The nested list representation of the tree

    .. kauri-exec::

        t1 = kr.Tree([[[]],[]]) # An unlabelled tree
        t2 = kr.Tree([[[3],1],[2],0]) # A labelled tree
        t3 = kr.Tree([[[3],1],[2]]) # This is the same as t2, since the missing label defaults to 0
        kr.display(t1, t2, t3)
    """

    _is_planar: ClassVar[bool] = False
    list_repr: tuple | list | None = None
    unlabelled_repr: tuple | None = field(default=None, init=False, repr=False, compare=False)
    _max_color: int = field(default=0, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _init_tree_attrs(self, "list representation for a tree")

    __copy__ = _frozen_copy
    __deepcopy__ = _frozen_deepcopy

    def __repr__(self) -> str:
        return _tree_repr(self)

    def _repr_svg_(self) -> str:
        from ..display import _to_svg

        return _to_svg(self)

    def __hash__(self) -> int:
        return hash(self.sorted_list_repr())

    def unjoin(self) -> CommutativeForest:
        """
        For a tree :math:`t = [t_1, t_2, ..., t_k]`, returns the forest :math:`t_1 t_2 \\cdots t_k`.
        In :cite:`connes1999hopf`, this map is denoted by :math:`B_-`.

        :return: :math:`t_1 t_2 \\cdots t_k`
        :rtype: CommutativeForest

        **Example usage:**

        .. kauri-exec::

            t = Tree([[[]],[]])
            kr.display(t, '\u2192', t.unjoin())
        """
        if self.list_repr is None:
            return EMPTY_FOREST
        return Forest(tuple(Tree(rep) for rep in self.list_repr[:-1]))

    def nodes(self) -> int:
        """
        Returns the number of nodes in a tree, :math:`|t|`

        :return: Number of nodes, :math:`|t|`
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            t = Tree([[[]],[]])
            print(t.nodes())
        """
        return _nodes(self.unlabelled_repr)

    def colors(self) -> int:
        """
        Returns the number of colors/labels in a labelled tree. Since the labels
        are indexed starting from 0, this is equivalent to one more than the maximum label.

        :return: Number of colors
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            print(Tree([]).colors())
            print(Tree([0]).colors())
            print(Tree([[9],1]).colors())
        """
        if self.list_repr is None:
            return 0
        return self._max_color + 1

    def height(self) -> int:
        """
        Returns the height of a tree, given by the number of nodes
        in the longest walk from the root to a leaf.

        :return: Height
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            t = Tree([[[]],[]])
            print(t.height())
        """
        return _height(self.unlabelled_repr)

    def factorial(self) -> int:
        """
        Compute the tree factorial, :math:`t!`

        :return: Tree factorial, :math:`t!`
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            t = Tree([[[]],[]])
            print(t.factorial())
        """
        return _factorial(self.unlabelled_repr)[0]

    def sigma(self) -> int:
        """
        Computes the symmetry factor :math:`\\sigma(t)`, the order of the symmetric
        group of the tree. For a tree :math:`t = [t_1^{m_1} t_2^{m_2} \\cdots t_k^{m_k}]`,
        the symmetry factor satisfies the recursion

        .. math::
            \\sigma(t) = \\prod_{i=1}^k m_i! \\sigma(t_i)^{m_i}.

        :return: Symmetry factor, :math:`\\sigma(t)`
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            t = Tree([[[]],[]])
            print(t.sigma())
        """
        return _sigma(self.unlabelled_repr)

    def alpha(self) -> int:
        """
        For a tree :math:`t` with :math:`n` nodes, computes the number of
        distinct ways of labelling the nodes of the tree with symbols
        :math:`\\{1, 2, \\ldots, n\\}`, such that:

        - Each vertex receives one and only one label,
        - Labellings that are equivalent under the symmetry group are counted only once,
        - If :math:`(i,j)` is a labelled edge, then :math:`i<j`.

        This number is typically denoted by :math:`\\alpha(t)` and given by

        .. math::
            \\alpha(t) = \\frac{n!}{t! \\sigma(t)}

        :return: :math:`\\alpha(t)`
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            t = Tree([[[]],[]])
            print(t.alpha())
        """
        return self.beta() // self.factorial()

    def beta(self) -> int:
        """
        For a tree :math:`t` with :math:`n` nodes, computes the number
        of distinct ways of labelling the nodes of the tree with symbols
        :math:`\\{1, 2, \\ldots, n\\}`, such that:

        - Each vertex receives one and only one label,
        - Labellings that are equivalent under the symmetry group are counted only once.

        This number is typically denoted by :math:`\\beta(t)` and given by

        .. math::
            \\beta(t) = \\frac{n!}{\\sigma(t)}

        :return: :math:`\\beta(t)`
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            t = Tree([[[]],[]])
            print(t.beta())
        """
        return math.factorial(self.nodes()) // self.sigma()

    def density(self) -> float:
        """
        Density of the tree, :math:`t! / |t|!`.

        :return: Density, :math:`t! / |t|!`
        :rtype: float

        **Example usage:**

        .. kauri-exec::

            t = Tree([[[]],[]])
            print(t.density())
        """
        return self.factorial() / math.factorial(self.nodes())

    def sign(self) -> ForestSum:
        """
        Returns the tree signed by the number of nodes, :math:`(-1)^{|t|} t`.

        :return: Signed tree, :math:`(-1)^{|t|} t`
        :rtype: ForestSum
        """
        return self.as_forest_sum() if self.nodes() % 2 == 0 else -self

    def __mul__(
        self, other: int | float | Tree | CommutativeForest | ForestSum
    ) -> CommutativeForest | ForestSum:
        """
        Multiplies a tree by a:

        - scalar, returning a ForestSum
        - Tree, returning a Forest,
        - Forest, returning a Forest,
        - ForestSum, returning a ForestSum.

        :param other: A scalar, Tree, Forest or ForestSum

        **Example usage:**

        .. kauri-exec::

            t = 2 * Tree([[]]) * CommutativeForest([Tree([]), Tree([[],[]])])
            kr.display(t)
        """
        if _is_scalar(other):
            out: CommutativeForest | ForestSum = ForestSum(((other, self),))
        elif isinstance(other, Tree):
            out = Forest((self, other))
        elif isinstance(other, CommutativeForest):
            out = Forest((self,) + other.tree_list)
        elif isinstance(other, ForestSum):
            _check_compatible(self, other)
            out = ForestSum(tuple((c, self * f) for c, f in other.term_list))
        else:
            _check_compatible(self, other)
            raise TypeError(f"Cannot multiply Tree by object of type {type(other)}")

        return out.simplify()

    __rmul__ = __mul__

    def __pow__(self, n: int) -> CommutativeForest:
        """
        Returns the :math:`n^{th}` power of a tree for a positive integer
        :math:`n`, given by a forest with :math:`n` copies of the tree.

        :param n: Exponent, a positive integer

        **Example usage:**

        .. kauri-exec::

            t = Tree([[]]) ** 3
            kr.display(t)
        """
        _validate_pow_exponent(n, "Tree")
        if n == 0:
            return EMPTY_FOREST
        return Forest((self,) * n).simplify()

    def __add__(self, other: int | float | Tree | CommutativeForest | ForestSum) -> ForestSum:
        """
        Adds a tree to a scalar, Tree, Forest or ForestSum.

        :param other: A scalar, Tree, Forest or ForestSum
        :rtype: ForestSum

        **Example usage:**

        .. kauri-exec::

            t = 2 + Tree([[]]) + CommutativeForest([Tree([]), Tree([[],[]])])
            kr.display(t)
        """
        if _is_scalar(other):
            out = ForestSum(((1, self), (other, EMPTY_FOREST)))
        elif isinstance(other, (Tree, CommutativeForest)):
            out = ForestSum(((1, self), (1, other)))
        elif isinstance(other, ForestSum):
            _check_compatible(self, other)
            out = ForestSum(((1, self),) + other.term_list)
        else:
            _check_compatible(self, other)
            raise TypeError(f"Cannot add Tree and {type(other)}")

        return out.simplify()

    def __sub__(self, other: Any) -> ForestSum:
        return self + (-other)

    def __rsub__(self, other: Any) -> ForestSum:
        return (-self) + other

    __radd__ = __add__

    def __neg__(self) -> ForestSum:
        return self * (-1)

    def __eq__(self, other: object) -> bool:
        """
        Compares the tree with another object and returns true if they represent
        the same tree, regardless of class type (Tree, Forest or ForestSum) or
        possible reorderings of the same tree.

        :param other: Tree, Forest or ForestSum
        :rtype: bool

        **Example usage:**

        .. kauri-exec::

            print(Tree([[],[]]) == Tree([[],[]]).as_forest())
            print(Tree([[],[]]) == Tree([[],[]]).as_forest_sum())
            print(Tree([[[]],[]]) == Tree([[],[[]]]))
        """
        if _is_scalar(other):
            return self.as_forest_sum() == other * EMPTY_TREE
        if isinstance(other, Tree):
            return self.equals(other)
        if isinstance(other, CommutativeForest):
            return self.as_forest() == other
        if isinstance(other, ForestSum):
            return self.as_forest_sum() == other
        return NotImplemented

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Tree):
            return NotImplemented
        return _tree_lt(self, other, lambda t: t.sorted_list_repr())

    def sorted_list_repr(self) -> tuple | None:
        """
        Returns the canonical sorted tuple representation of the tree,
        where the heaviest branches are rotated to the left.

        :return: Sorted tuple representation (or ``None`` for the empty tree)
        :rtype: tuple | None

        **Example usage:**

        .. kauri-exec::

            t = Tree([[],[[]]])
            print(t.sorted_list_repr())
        """
        return _sorted_list_repr(self.list_repr)

    def level_sequence(self) -> list[int]:
        """
        Returns the level sequence of the tree, defined as the list
        :math:`{\\ell_1, \\ell_2, \\cdots, \\ell_n}`, where :math:`\\ell_i`
        is the level of the :math:`i^{th}` node when the nodes are ordered lexicographically.

        :return: Level sequence
        :rtype: list

        **Example usage:**

        .. kauri-exec::

            t = Tree([[[]],[]])
            print(t.level_sequence())
        """
        return _list_repr_to_level_sequence(self.unlabelled_repr)

    def sorted(self) -> Tree:
        """
        Returns the sorted tree, where the heaviest branches are rotated to the left.

        :return: Sorted tree
        :rtype: Tree

        **Example usage:**

        .. kauri-exec::

            t = Tree([[],[[]]])
            kr.display(t, '\u2192', t.sorted())
        """
        return Tree(self.sorted_list_repr())

    def equals(self, other_tree: Tree) -> bool:
        """Two trees are equal iff their sorted (canonical) list representations match."""
        return self.sorted_list_repr() == other_tree.sorted_list_repr()

    def as_forest(self) -> CommutativeForest:
        """
        Returns the tree t as a forest. Equivalent to ``CommutativeForest([t])``.

        :return: Tree as a forest
        :rtype: CommutativeForest

        **Example usage:**

        .. code-block:: python

            >>> Tree([[],[[]]]).as_forest()
        """
        return Forest((self,))

    def as_forest_sum(self) -> ForestSum:
        """
        Returns the tree t as a forest sum. Equivalent to ``ForestSum([CommutativeForest([t])])``.

        :return: Tree as a forest sum
        :rtype: ForestSum

        **Example usage:**

        .. code-block:: python

            >>> Tree([[],[[]]]).as_forest_sum()
        """
        return ForestSum(((1, self),))

    def __next__(self) -> Tree:
        """
        Generates the next tree with respect to the lexicographic order.
        If the tree is labelled, the labelling will be ignored.

        :return: Next tree
        :rtype: Tree

        **Example usage:**

        .. kauri-exec::

            t = Tree([[],[]])
            kr.display(t, '\u2192', next(t))
        """
        if self._max_color > 0:
            warnings.warn(
                "Calling next() on a labelled tree will ignore the labelling.",
                stacklevel=2,
            )
        if self.list_repr is None:
            return Tree([])

        layout = self.level_sequence()
        next_ = _next_layout(layout)
        return Tree(_level_sequence_to_list_repr(next_))

    def __matmul__(
        self, other: int | float | Tree | CommutativeForest | ForestSum
    ) -> TensorProductSum:
        """
        Returns the tensor product of a Tree and a scalar, Tree, Forest or ForestSum.

        :param other: Other
        :type other: int | float | Tree | Forest | ForestSum
        :return: Tensor product
        :rtype: TensorProductSum

        **Example usage:**

        .. kauri-exec::

            t = Tree([]) @ (Tree([[]]) + Tree([]) * Tree([[],[]]))
            kr.display(t)
        """
        if _is_scalar(other):
            return TensorProductSum(((other, self.as_forest(), EMPTY_FOREST),))
        if isinstance(other, (Tree, CommutativeForest)):
            return TensorProductSum(((1, self.as_forest(), other.as_forest()),))
        if isinstance(other, ForestSum):
            _check_compatible(self, other)
            return TensorProductSum(tuple((c, self, f) for c, f in other))
        _check_compatible(self, other)
        raise TypeError(f"Cannot take tensor product of Tree and {type(other)}")

    def unlabelled(self) -> Tree:
        """
        Returns the unlabelled version of the tree.

        **Example usage:**

        .. kauri-exec::

            t = Tree([[[3],1],[2],0])
            kr.display(t, '\u2192', t.unlabelled())
        """
        return Tree(self.unlabelled_repr)

    def color_sequence(self) -> list[int]:
        """Returns the color (label) sequence of the tree in pre-order."""
        return _list_repr_to_color_sequence(self.list_repr)


@dataclass(frozen=True)
class CommutativeForest:
    """
    A commutative product of trees.

    :param tree_list: A list of trees contained in the forest

    **Example usage:**

    .. kauri-exec::

        t1 = Tree([])
        t2 = Tree([[]])
        t3 = Tree([[[]],[]])
        f = CommutativeForest([t1,t2,t3])
        kr.display(f)
    """

    _is_planar: ClassVar[bool] = False
    tree_list: tuple[Tree, ...] | list[Tree] = ()
    count: Counter | None = field(default=None, init=False, repr=False, compare=False)
    hash_: int | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        tuple_repr = tuple(self.tree_list)
        if not tuple_repr:
            tuple_repr = (EMPTY_TREE,)
        object.__setattr__(self, "tree_list", tuple_repr)

    __copy__ = _frozen_copy
    __deepcopy__ = _frozen_deepcopy

    def __hash__(self) -> int:
        return _lazy_hash(self, "tree_list")

    def simplify(self) -> CommutativeForest:
        """
        Simplify the forest by removing redundant empty trees.

        :return: self
        :rtype: CommutativeForest

        **Example usage:**

        .. kauri-exec::

            f1 = Tree([[],[[]]]) * Tree(None)
            f2 = f1.simplify() # Tree([[],[[]]])
        """
        if len(self.tree_list) <= 1:
            return self

        filtered = tuple(t for t in self.tree_list if t.list_repr is not None)

        if not filtered:
            return EMPTY_FOREST
        if len(filtered) == len(self.tree_list):
            return self
        return Forest(filtered)

    def __repr__(self) -> str:
        if not self.tree_list:
            return "\u2205"
        return " ".join(repr(t) for t in self.tree_list)

    def _repr_svg_(self) -> str:
        from ..display import _to_svg

        return _to_svg(self)

    def __iter__(self) -> Iterator[Tree]:
        yield from self.tree_list

    def join(self, root_color: int = 0) -> Tree:
        """
        For a forest :math:`t_1 t_2 \\cdots t_k`, returns the tree :math:`[t_1, t_2, \\cdots, t_k]`.
        In :cite:`connes1999hopf`, this map is denoted by :math:`B_+`.

        :param root_color: Color to assign to the root (default 0)
        :type root_color: int
        :return: :math:`[t_1, t_2, \\cdots, t_k]`
        :rtype: Tree

        **Example usage:**

        .. kauri-exec::

            f = Tree([]) * Tree([[]])
            kr.display(f, '\u2192', f.join())
        """
        if not isinstance(root_color, int):
            raise TypeError(f"root_color must be int, not {type(root_color)}")

        children = tuple(t.list_repr for t in self.tree_list if t.list_repr is not None)
        return Tree(children + (root_color,))

    def nodes(self) -> int:
        """
        For a forest :math:`t_1 t_2 \\cdots t_k`, returns the
        number of nodes in the forest, :math:`\\sum_{i=1}^k |t_i|`.

        :return: Number of nodes
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            f = Tree([]) * Tree([[]])
            print(f.nodes())
        """
        return sum(t.nodes() for t in self.tree_list)

    def colors(self) -> int:
        """
        Returns the number of colors/labels in the forest. Since the labels are
        indexed starting from 0, this is equivalent to one more than the maximum label.

        :return: Number of colors
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            print((Tree([[9],0]) * Tree([3])).colors())
        """
        return max((t.colors() for t in self.tree_list), default=0)

    def num_trees(self) -> int:
        """
        For a forest :math:`t_1 t_2 \\cdots t_k`, returns the
        number of trees in the forest, :math:`k`.

        :return: Number of trees
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            f = Tree([]) * Tree([[]])
            print(f.num_trees())
        """
        return len(self.tree_list)

    def factorial(self) -> int:
        """
        Apply the tree factorial to the forest as a multiplicative map.
        For a forest :math:`t_1 t_2 \\cdots t_k`, returns :math:`\\prod_{i=1}^k t_i!`.

        :return: :math:`\\prod_{i=1}^k t_i!`
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            f = Tree([[]]) * Tree([[],[]])
            print(f.factorial())
        """
        return math.prod(x.factorial() for x in self.tree_list)

    def sign(self) -> ForestSum:
        """
        Returns the forest signed by the number of nodes, :math:`(-1)^{|f|} f`.

        :return: Signed forest, :math:`(-1)^{|f|} f`
        :rtype: ForestSum

        **Example usage:**

        .. kauri-exec::

            f1 = Tree([[]]) * Tree([[],[]])
            kr.display(f1.sign())
            f2 = Tree([]) * Tree([[],[]])
            kr.display(f2.sign())
        """
        return self.as_forest_sum() if self.nodes() % 2 == 0 else -self

    def __mul__(
        self, other: int | float | Tree | CommutativeForest | ForestSum
    ) -> CommutativeForest | ForestSum:
        """
        Multiplies a forest by a:

        - scalar, returning a ForestSum
        - Tree, returning a Forest,
        - Forest, returning a Forest,
        - ForestSum, returning a ForestSum.

        :param other: A scalar, Tree, Forest or ForestSum

        **Example usage:**

        .. kauri-exec::

            t = 2 * Tree([[]]) * CommutativeForest([Tree([]), Tree([[],[]])])
            kr.display(t)
        """
        if _is_scalar(other):
            out: CommutativeForest | ForestSum = ForestSum(((other, self),))
        elif isinstance(other, Tree):
            out = Forest(self.tree_list + (other,))
        elif isinstance(other, CommutativeForest):
            out = Forest(self.tree_list + other.tree_list)
        elif isinstance(other, ForestSum):
            _check_compatible(self, other)
            out = ForestSum(tuple((c, self * f) for c, f in other.term_list))
        else:
            _check_compatible(self, other)
            raise TypeError(f"Cannot multiply Forest and {type(other)}")

        return out.simplify()

    __rmul__ = __mul__

    def __pow__(self, n: int) -> CommutativeForest:
        """
        Returns the :math:`n^{th}` power of a forest for a positive integer
        :math:`n`, given by a forest with :math:`n` copies of the original forest.

        :param n: Exponent, a positive integer

        **Example usage:**

        .. kauri-exec::

            t = ( Tree([]) * Tree([[]]) ) ** 3
            kr.display(t)
        """
        _validate_pow_exponent(n, "Forest")
        if n == 0:
            return EMPTY_FOREST
        return Forest(self.tree_list * n).simplify()

    def __add__(self, other: int | float | Tree | CommutativeForest | ForestSum) -> ForestSum:
        """
        Adds a forest to a scalar, Tree, Forest or ForestSum.

        :param other: A scalar, Tree, Forest or ForestSum
        :rtype: ForestSum

        **Example usage:**

        .. kauri-exec::

            t = 2 + Tree([[]]) + CommutativeForest([Tree([]), Tree([[],[]])])
            kr.display(t)
        """
        if _is_scalar(other):
            out = ForestSum(((1, self), (other, EMPTY_FOREST)))
        elif isinstance(other, (Tree, CommutativeForest)):
            out = ForestSum(((1, self), (1, other)))
        elif isinstance(other, ForestSum):
            _check_compatible(self, other)
            out = ForestSum(((1, self),) + other.term_list)
        else:
            _check_compatible(self, other)
            raise TypeError(f"Cannot add Forest and {type(other)}")

        return out.simplify()

    def __sub__(self, other: Any) -> ForestSum:
        return self + (-other)

    def __rsub__(self, other: Any) -> ForestSum:
        return (-self) + other

    __radd__ = __add__

    def __neg__(self) -> ForestSum:
        return self * (-1)

    def equals(self, other_forest: CommutativeForest) -> bool:
        """Two forests are equal iff they contain the same trees with the same multiplicities."""
        _lazy_count(self, "tree_list")
        _lazy_count(other_forest, "tree_list")
        return self.count == other_forest.count

    def __eq__(self, other: object) -> bool:
        """
        Compares the forest with another object and returns true if they
        represent the same forest, regardless of class type (Forest or ForestSum)
        or possible reorderings of trees.

        :param other: Forest or ForestSum
        :rtype: bool

        **Example usage:**

        .. kauri-exec::

            t1 = Tree([])
            t2 = Tree([[]])
            t3 = Tree([[[]],[]])
            t4 = Tree([[],[[]]])
            print(t1 * t2 == t2 * t1)
            print(t1 * t2 == (t1 * t2).as_forest_sum())
            print(t1 * t3 == t1 * t4)
        """
        if _is_scalar(other):
            return self.as_forest_sum() == other * EMPTY_TREE
        if isinstance(other, Tree):
            return self.equals(other.as_forest())
        if isinstance(other, CommutativeForest):
            return self.equals(other)
        if isinstance(other, ForestSum):
            return self.as_forest_sum() == other
        return NotImplemented

    def as_forest(self) -> CommutativeForest:
        return self

    def as_forest_sum(self) -> ForestSum:
        """
        Returns the forest f as a forest sum. Equivalent to ``ForestSum([f])``.

        :return: CommutativeForest as a forest sum
        :rtype: ForestSum

        **Example usage:**

        .. code-block:: python

            >>> (Tree([[],[[]]]) * Tree([[]])).as_forest_sum()
        """
        return ForestSum(((1, self),))

    def singleton_reduced(self) -> CommutativeForest:
        """
        Removes redundant occurrences of the single-node tree in the forest.
        If the forest contains a tree with more than one node, removes all
        occurrences of the single-node tree. Otherwise, returns the single-node tree.

        :return: Singleton-reduced forest

        **Example usage:**

        .. kauri-exec::

            f1 = Tree([]) * Tree([[],[]])
            f2 = Tree([]) * Tree([]) * Tree([])
            kr.display(f1, '\u2192', f1.singleton_reduced())
            kr.display(f2, '\u2192', f2.singleton_reduced())
        """
        return _singleton_reduced_forest(self, Forest, Tree([]))

    def __matmul__(
        self, other: int | float | Tree | CommutativeForest | ForestSum
    ) -> TensorProductSum:
        """
        Returns the tensor product of a Forest and a scalar, Tree, Forest or ForestSum.

        :param other: Other
        :type other: int | float | Tree | Forest | ForestSum
        :return: Tensor product
        :rtype: TensorProductSum

        **Example usage:**

        .. kauri-exec::

            tp = Tree([]) @ (Tree([[]]) + Tree([]) * Tree([[],[]]))
            kr.display(tp)
        """
        if _is_scalar(other):
            return TensorProductSum(((other, self, EMPTY_FOREST),))
        if isinstance(other, (Tree, CommutativeForest)):
            return TensorProductSum(((1, self, other.as_forest()),))
        if isinstance(other, ForestSum):
            _check_compatible(self, other)
            return TensorProductSum(tuple((c, self, f) for c, f in other))
        _check_compatible(self, other)
        raise TypeError(f"Cannot take tensor product of Forest and {type(other)}")

    def __getitem__(self, i: int) -> Tree:
        return self.tree_list[i]


Forest = CommutativeForest

EMPTY_TREE = Tree(None)
EMPTY_FOREST = Forest((EMPTY_TREE,))
EMPTY_FOREST_SUM = ForestSum(((1, EMPTY_FOREST),))

_EMPTY_FORESTS[False] = EMPTY_FOREST
