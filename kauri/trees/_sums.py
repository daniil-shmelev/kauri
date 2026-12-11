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

"""Linear combinations of forests (``ForestSum``) and tensor products (``TensorProductSum``)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from .._protocols import ForestLike, TreeLike
from ._common import (
    _check_compatible,
    _coerce_to_forest,
    _empty_forest_for,
    _frozen_copy,
    _frozen_deepcopy,
    _is_scalar,
    _is_tree_or_forest,
    _lazy_count,
    _lazy_hash,
    _validate_pow_exponent,
)


@dataclass(frozen=True)
class ForestSum:
    """
    A linear combination of forests. Works with both non-planar
    (:class:`CommutativeForest`) and planar (:class:`NoncommutativeForest`) forests,
    but all terms in a single ForestSum must use the same forest type.

    ``OrderedForestSum`` is an alias for ``ForestSum``.

    :param term_list: A list or tuple containing tuples of coefficients and
        forests representing terms of the sum. If a term contains a tree, it
        will be converted to a forest on initialisation.

    **Example usage:**

    .. kauri-exec::

        t1 = Tree([])
        t2 = Tree([[]])
        t3 = Tree([[[]],[]])
        s = ForestSum([(1, t1), (-2, t1*t2), (1, t2*t3)])
        kr.display(s)

    ForestSum also works with planar trees:

    .. kauri-exec::

        p1 = PlanarTree([])
        p2 = PlanarTree([[]])
        s = ForestSum([(1, p1), (-2, p1*p2)])
        kr.display(s)
    """

    term_list: tuple | list = ()
    count: Counter | None = field(default=None, init=False, repr=False, compare=False)
    hash_: int | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        new_term_list = []

        for term in self.term_list:
            if not _is_scalar(term[0]):
                raise TypeError(f"ForestSum coefficients must be scalars, got {type(term[0])}")
            if isinstance(term[1], ForestLike):
                new_term_list.append(term)
            elif isinstance(term[1], TreeLike):
                new_term_list.append((term[0], term[1].as_forest()))
            else:
                raise TypeError("Terms must be tuples of (coefficient, ForestLike | TreeLike)")

        normalized = tuple(new_term_list)
        # Reject mixed planar/non-planar forest types
        if len(normalized) > 1:
            first_type = type(normalized[0][1])
            for _, f in normalized[1:]:
                if type(f) is not first_type:
                    raise TypeError(
                        f"ForestSum cannot mix forest types: got {first_type.__name__} "
                        f"and {type(f).__name__}"
                    )
        object.__setattr__(self, "term_list", normalized)

    __copy__ = _frozen_copy
    __deepcopy__ = _frozen_deepcopy

    def __hash__(self) -> int:
        return _lazy_hash(self, "term_list")

    def __repr__(self) -> str:
        if not self.term_list:
            return "0"
        return " + ".join(f"{c} * {f!r}" for c, f in self.term_list)

    def _repr_svg_(self) -> str:
        from ..display import _to_svg

        return _to_svg(self)

    def __iter__(self) -> Iterator[tuple[Any, Any]]:
        yield from self.term_list

    def nodes(self) -> int:
        """
        For a forest sum :math:`\\sum_{i=1}^m c_i \\prod_{j=1}^{k_i} t_{ij}`,
        returns the total number of nodes in the forest sum,
        :math:`\\sum_{i=1}^m \\sum_{j=1}^{k_i} |t_{ij}|`.

        :return: Number of nodes
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            f = Tree([]) * Tree([[]]) + 2 * Tree([[],[]])
            print(f.nodes())
        """
        return sum(f.nodes() for _, f in self.term_list)

    def colors(self) -> int:
        """
        Returns the number of colors/labels in the forest sum. Since the labels are
        indexed starting from 0, this is equivalent to one more than the maximum label.

        :return: Number of colors
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            print((Tree([[9],0]) * Tree([3]) + Tree([2])).colors())
        """
        return max((f.colors() for _, f in self.term_list), default=0)

    def num_trees(self) -> int:
        """
        For a forest sum :math:`\\sum_{i=1}^m c_i \\prod_{j=1}^{k_i} t_{ij}`,
        returns the total number of trees in the forest sum, :math:`\\sum_{i=1}^m k_i`.

        :return: Number of trees
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            f = Tree([]) * Tree([[]]) + 2 * Tree([[],[]])
            print(f.num_trees())
        """
        return sum(f.num_trees() for _, f in self.term_list)

    def num_forests(self) -> int:
        """
        For a forest sum :math:`\\sum_{i=1}^m c_i \\prod_{j=1}^{k_i} t_{ij}`,
        returns the total number of forests in the forest sum, :math:`m`.

        :return: Number of forests
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            f = Tree([]) * Tree([[]]) + 2 * Tree([[],[]])
            print(f.num_forests())
        """
        return len(self.term_list)

    def simplify(self) -> ForestSum:
        """
        Simplify the forest sum by removing redundant empty trees
        and cancelling terms where applicable.

        :return: Reduced forest sum
        :rtype: ForestSum

        **Example usage:**

        .. kauri-exec::

            s1 = Tree([[],[[]]]) * Tree(None) + Tree([]) + Tree([[]]) - Tree([[]])
            s2 = s1.simplify() # Tree([[],[[]]]) + Tree([])
        """
        merged: dict[Any, Any] = {}
        for c, f in self.term_list:
            f_simplified = f.simplify()
            if f_simplified in merged:
                merged[f_simplified] = merged[f_simplified] + c
            else:
                merged[f_simplified] = c
        result = tuple((c, f) for f, c in merged.items() if c != 0)
        if not result:
            return ZERO_FOREST_SUM
        return ForestSum(result)

    def factorial(self) -> Any:
        """
        Apply the tree factorial to the forest sum as a multiplicative linear map.
        For a forest sum :math:`\\sum_{i=1}^m c_i \\prod_{j=1}^{k_i} t_{ij}`,
        returns :math:`\\sum_{i=1}^m c_i \\prod_{j=1}^{k_i} t_{ij}!`.

        :return: :math:`\\sum_{i=1}^m c_i \\prod_{j=1}^{k_i} t_{ij}!`
        :rtype: int | float

        **Example usage:**

        .. kauri-exec::

            s = Tree([[],[[]]]) * Tree([]) + Tree([[]])
            print(s.factorial())
        """
        return sum(c * f.factorial() for c, f in self.term_list)

    def sign(self) -> ForestSum:
        """
        Returns the forest sum where every forest is replaced by its
        signed value, :math:`(-1)^{|f|} f`.

        :return: Signed forest sum
        :rtype: ForestSum

        **Example usage:**

        .. kauri-exec::

            s = Tree([[[]],[]]) * Tree([[]]) + 2 * Tree([])
            kr.display(s.sign())
        """
        return ForestSum(tuple((-c if f.nodes() % 2 else c, f) for c, f in self.term_list))

    def __mul__(self, other: Any) -> ForestSum:
        """
        Multiplies a ForestSum by a scalar, Tree, Forest or ForestSum, returning a ForestSum.

        :param other: A scalar, Tree, Forest or ForestSum
        :rtype: ForestSum

        **Example usage:**

        .. kauri-exec::

            s = ForestSum([(1, Tree([])), (-2, Tree([[],[]]))])
            kr.display(2 * Tree([[]]) * s)
        """
        return self._mul_impl(other, reverse=False)

    def __rmul__(self, other: Any) -> ForestSum:
        return self._mul_impl(other, reverse=True)

    def _mul_impl(self, other: Any, *, reverse: bool) -> ForestSum:
        if _is_scalar(other):
            new_term_list = tuple((c * other, f) for c, f in self.term_list)
        elif isinstance(other, (TreeLike, ForestLike)):
            _check_compatible(self, other)
            if reverse:
                new_term_list = tuple((c, other * f) for c, f in self.term_list)
            else:
                new_term_list = tuple((c, f * other) for c, f in self.term_list)
        elif isinstance(other, ForestSum):
            _check_compatible(self, other)
            left, right = (
                (other.term_list, self.term_list) if reverse else (self.term_list, other.term_list)
            )
            new_term_list = tuple(
                (c1 * c2, f1 * f2) for c1, f1 in left for c2, f2 in right if c1 != 0 and c2 != 0
            )
        else:
            raise TypeError(f"Cannot multiply ForestSum and {type(other)}")

        out = ForestSum(new_term_list) if new_term_list else ZERO_FOREST_SUM
        return out.simplify()

    def __pow__(self, n: int) -> ForestSum:
        """
        Returns the :math:`n^{th}` power of a forest sum for a positive integer :math:`n`.

        :param n: Exponent, a positive integer
        :rtype: ForestSum

        **Example usage:**

        .. kauri-exec::

            t = ( Tree([]) * Tree([[]]) + Tree([[],[]]) ) ** 3
            kr.display(t)
        """
        _validate_pow_exponent(n, "ForestSum")
        if n == 0:
            return ForestSum(((1, _empty_forest_for(self)),))

        temp = self
        for _ in range(n - 1):
            temp = temp * self

        return temp.simplify()

    def __add__(self, other: Any) -> ForestSum:
        """
        Adds a ForestSum to a scalar, Tree, Forest or ForestSum.

        :param other: A scalar, Tree, Forest or ForestSum
        :rtype: ForestSum

        **Example usage:**

        .. kauri-exec::

            s = ForestSum([(1, Tree([])), (-2, Tree([[],[]]))])
            kr.display(2 + Tree([[]]) + s)
        """
        if _is_scalar(other):
            empty = _empty_forest_for(self)
            new_term_list = self.term_list + ((other, empty),)
        elif isinstance(other, (TreeLike, ForestLike)):
            _check_compatible(self, other)
            new_term_list = self.term_list + ((1, other),)
        elif isinstance(other, ForestSum):
            _check_compatible(self, other)
            new_term_list = self.term_list + other.term_list
        else:
            raise TypeError(f"Cannot add ForestSum and {type(other)}")

        return ForestSum(new_term_list).simplify()

    def __sub__(self, other: Any) -> ForestSum:
        return self + (-other)

    def __rsub__(self, other: Any) -> ForestSum:
        return (-self) + other

    __radd__ = __add__

    def __neg__(self) -> ForestSum:
        return ForestSum(tuple((-c, f) for c, f in self.term_list))

    def equals(self, other: ForestSum) -> bool:
        _lazy_count(self, "term_list")
        _lazy_count(other, "term_list")
        return self.count == other.count

    def __eq__(self, other: object) -> bool:
        """
        Compares the forest sum with another forest sum and returns true if
        they represent the same forest sum, regardless of possible reorderings
        of trees.

        :param other: ForestSum
        :rtype: bool

        **Example usage:**

        .. kauri-exec::

            t1 = Tree([])
            t2 = Tree([[]])
            t3 = Tree([[[]],[]])
            t4 = Tree([[],[[]]])
            print(t1 * t2 + t3 == t3 + t2 * t1)
            print(t1 * t2 + t3 == t1 * t2 + t4)
        """
        if _is_scalar(other):
            if other == 0:
                return not self.simplify().term_list
            return self.equals(ForestSum(((other, _empty_forest_for(self)),)))
        if isinstance(other, ForestSum):
            return self.equals(other)
        if isinstance(other, (TreeLike, ForestLike)):
            return self.equals(other.as_forest_sum())
        return NotImplemented

    def singleton_reduced(self) -> ForestSum:
        """
        Removes redundant occurrences of the single-node tree in each forest of the
        forest sum. If the forest contains a tree with more than one node, removes
        all occurrences of the single-node tree. Otherwise, replaces it with the
        single-node tree.

        :return: Singleton-reduced forest sum
        :rtype: ForestSum

        **Example usage:**

        .. kauri-exec::

            s1 = Tree([]) * Tree([[],[]]) + Tree([]) * Tree([]) * Tree([])
            kr.display(s1, '\u2192', s1.singleton_reduced())
        """
        return ForestSum(tuple((c, f.singleton_reduced()) for c, f in self.term_list))

    def as_forest_sum(self) -> ForestSum:
        return self

    def __matmul__(self, other: Any) -> TensorProductSum:
        """
        Returns the tensor product of a ForestSum and a scalar, Tree, Forest or ForestSum.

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
            empty = _empty_forest_for(self)
            return TensorProductSum(tuple((other * c, f, empty) for c, f in self))
        if isinstance(other, (TreeLike, ForestLike)):
            _check_compatible(self, other)
            other_forest = _coerce_to_forest(other)
            return TensorProductSum(tuple((c, f, other_forest) for c, f in self))
        if isinstance(other, ForestSum):
            _check_compatible(self, other)
            return TensorProductSum(tuple((c1 * c2, f1, f2) for c1, f1 in self for c2, f2 in other))
        raise TypeError(f"Cannot take tensor product of ForestSum and {type(other)}")

    def __getitem__(self, i: int) -> tuple[Any, Any]:
        return self.term_list[i]


OrderedForestSum = ForestSum
ZERO_FOREST_SUM = ForestSum(())


@dataclass(frozen=True)
class TensorProductSum:
    """
    A linear combination of tensor products of forests. Works with both non-planar
    (:class:`CommutativeForest`) and planar (:class:`NoncommutativeForest`) forests.

    :param term_list: A list of tuples representing terms in the sum.
        Tuples must be of the form `(c, f1, f2)`, where `c` is an `int`
        or `float` and `f1, f2` are Forests, representing the term
        :math:`c \\cdot (f1 \\otimes f2)`.

    **Example usage:**

    .. kauri-exec::

        tp = Tree([]) @ Tree([[]]) - 2 * Tree([[],[]]) @ Tree(None)
        kr.display(tp)
    """

    term_list: tuple | list | None  # (c, f1, f2)
    count: Counter | None = field(default=None, init=False, repr=False, compare=False)
    hash_: int | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        tuple_list = []
        for x in self.term_list:
            if not (_is_scalar(x[0]) and _is_tree_or_forest(x[1]) and _is_tree_or_forest(x[2])):
                raise TypeError(
                    "Terms must be tuples of type "
                    "(scalar, TreeLike | ForestLike, TreeLike | ForestLike)"
                )
            tuple_list.append((x[0], _coerce_to_forest(x[1]), _coerce_to_forest(x[2])))
        object.__setattr__(self, "term_list", tuple(tuple_list))

    __copy__ = _frozen_copy
    __deepcopy__ = _frozen_deepcopy

    def __repr__(self) -> str:
        if not self.term_list:
            return "0"
        return " + ".join(f"{c} * {f1!r} \u2297 {f2!r}" for c, f1, f2 in self.term_list)

    def _repr_svg_(self) -> str:
        from ..display import _to_svg

        return _to_svg(self)

    def simplify(self) -> TensorProductSum:
        """
        Simplify the tensor product sum by removing redundant empty trees
        and cancelling terms where applicable.

        :return: Reduced tensor product sum
        :rtype: TensorProductSum

        **Example usage:**

        .. kauri-exec::

            tp1 = (
                Tree([[],[[]]]) @ (Tree([]) * Tree(None))
                + Tree([]) @ Tree([[]])
                - Tree([]) @ Tree([[]])
            )
            tp2 = tp1.simplify() # Tree([[],[[]]]) @ Tree([])
        """
        merged: dict[tuple[Any, Any], Any] = {}
        for c, f1, f2 in self.term_list:
            key = (f1.simplify(), f2.simplify())
            if key in merged:
                merged[key] = merged[key] + c
            else:
                merged[key] = c

        result = tuple((c, f1, f2) for (f1, f2), c in merged.items() if c != 0)
        return TensorProductSum(result)

    def singleton_reduced(self) -> TensorProductSum:
        """
        Removes redundant occurrences of the single-node tree in each forest of the
        tensor product sum. If the forest contains a tree with more than one node, removes
        all occurrences of the single-node tree. Otherwise, replaces it with the
        single-node tree.

        :return: Singleton-reduced tensor product sum
        :rtype: TensorProductSum

        **Example usage:**

        .. kauri-exec::

            s1 = (Tree([]) * Tree([[],[]])) @ (Tree([]) * Tree([]) * Tree([]))
            kr.display(s1, '\u2192', s1.singleton_reduced())
        """
        return TensorProductSum(
            tuple((c, f1.singleton_reduced(), f2.singleton_reduced()) for c, f1, f2 in self)
        )

    def __eq__(self, other: object) -> bool:
        """
        Compares the tensor product sum with another tensor product sum and returns true if
        they represent the same sum, regardless of possible reorderings of trees within forests
        or reorderings of terms.

        :param other: TensorProductSum
        :rtype: bool

        **Example usage:**

        .. kauri-exec::

            t1 = Tree([])
            t2 = Tree([[]])
            t3 = Tree([[[]],[]])
            t4 = Tree([[],[[]]])
            print(t1 @ t2 + t2 @ t3 == t2 @ t3 + t1 @ t2)
            print(t1 @ (t2 * t3) == t1 @ (t3 * t2))
            print(t1 @ t3 == t1 @ t4)
        """
        if _is_scalar(other):
            if other == 0:
                return not self.simplify().term_list
            return NotImplemented
        if not isinstance(other, TensorProductSum):
            return NotImplemented
        _lazy_count(self, "term_list")
        _lazy_count(other, "term_list")
        return self.count == other.count

    def __hash__(self) -> int:
        return _lazy_hash(self, "term_list")

    def __add__(self, other: Any) -> TensorProductSum:
        """
        Adds two tensor product sums, or adds a scalar (treated as scalar * (empty ⊗ empty)).

        :param other: Other tensor product sum or scalar
        :type other: TensorProductSum | int | float
        """
        if isinstance(other, TensorProductSum):
            return TensorProductSum(self.term_list + other.term_list).simplify()
        if _is_scalar(other):
            if other == 0:
                return self
            empty = _empty_forest_for(self)
            return TensorProductSum(self.term_list + ((other, empty, empty),)).simplify()
        raise TypeError(f"Cannot add TensorProductSum and {type(other)}")

    def __neg__(self) -> TensorProductSum:
        return TensorProductSum(tuple((-c, f1, f2) for c, f1, f2 in self.term_list))

    def __sub__(self, other: Any) -> TensorProductSum:
        return self + (-other)

    def __mul__(self, other: Any) -> TensorProductSum:
        """
        Multiplies a tensor product sum by a scalar or tensor product sum.

        :param other: Other
        :type other: int | float | TensorProductSum
        """
        if isinstance(other, TensorProductSum):
            new_terms = tuple(
                (c1 * c2, f11 * f21, f12 * f22) for c1, f11, f12 in self for c2, f21, f22 in other
            )
            return TensorProductSum(new_terms).simplify()
        if _is_scalar(other):
            if other == 0:
                return TensorProductSum(())
            return TensorProductSum(tuple((other * c, f1, f2) for c, f1, f2 in self.term_list))
        raise TypeError(f"Cannot multiply TensorProductSum by {type(other)}")

    def __rsub__(self, other: Any) -> TensorProductSum:
        return (-self) + other

    __radd__ = __add__
    __rmul__ = __mul__

    def __iter__(self) -> Iterator[tuple[Any, Any, Any]]:
        yield from self.term_list

    def __len__(self) -> int:
        return len(self.term_list)

    def __getitem__(self, i: int) -> tuple[Any, Any, Any]:
        return self.term_list[i]

    def colors(self) -> int:
        """
        Returns the number of colors/labels in the tensor product sum. Since the labels are
        indexed starting from 0, this is equivalent to one more than the maximum label.

        :return: Number of colors
        :rtype: int

        **Example usage:**

        .. kauri-exec::

            print((Tree([[9],0]) @ Tree([3]) + Tree([2]) @ Tree([4])).colors())
        """
        return max((max(f1.colors(), f2.colors()) for _, f1, f2 in self.term_list), default=0)
