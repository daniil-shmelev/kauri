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

"""Algebra-bound linear maps, characters, and tensor maps on rooted trees."""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ..core.basis import (
    EMPTY_FOREST,
    EMPTY_ORDERED_FOREST,
    Tensor,
    _AlgebraElement,
    _BasisElement,
    _canonical_basis,
    _ForestBase,
    _TreeBase,
)
from ..core.linear import ZERO, LinearCombination, _add_scaled_into, tensor_apply
from ..core.scalars import is_scalar, is_zero

if TYPE_CHECKING:
    from .algebra import HopfAlgebra

_MISSING = object()
_VALID_EXTENSIONS = frozenset(("concat", "anti_concat", "shuffle", "basis"))


def _mul_values(a: Any, b: Any, algebra: HopfAlgebra | None) -> Any:
    """Multiply two map outputs using scalar ``*`` or *algebra.product*."""
    if is_scalar(a) or is_scalar(b):
        return a * b
    if algebra is not None:
        return algebra.product(a, b)
    return a * b


def _eval_forest_concat(
    forest: _ForestBase,
    func: Callable[[Any], Any],
    algebra: HopfAlgebra | None,
    *,
    anti: bool = False,
) -> Any:
    trees = forest._trees
    if not trees:
        return func(forest)
    it = reversed(trees) if anti else iter(trees)
    out = func(next(it))
    for t in it:
        out = _mul_values(out, func(t), algebra)
    return out


def _eval_forest_shuffle(forest: _ForestBase, func: Callable[[Any], Any]) -> Any:
    trees = forest._trees
    k = len(trees)
    if k == 0:
        return func(forest)
    if k == 1:
        return func(trees[0])
    prod = func(trees[0])
    for i in range(1, k):
        prod = prod * func(trees[i])
    return prod * Fraction(1, math.factorial(k))


class TensorMap:
    """Tensor product of k linear maps ``f_1 @ f_2 @ ... @ f_k`` acting on rank-k tensors."""

    __slots__ = ("factors",)
    factors: tuple[Callable[[Any], Any], ...]

    def __init__(self, factors: tuple[Callable[[Any], Any], ...]) -> None:
        flat: list[Callable[[Any], Any]] = []
        for f in factors:
            if isinstance(f, TensorMap):
                flat.extend(f.factors)
            elif callable(f):
                flat.append(f)
            else:
                raise TypeError(f"TensorMap factors must be callable, got {type(f).__name__}.")
        if len(flat) < 2:
            raise ValueError(f"TensorMap requires at least 2 factors, got {len(flat)}.")
        self.factors = tuple(flat)

    @property
    def rank(self) -> int:
        return len(self.factors)

    def __call__(self, expr: Tensor | LinearCombination) -> Any:
        return tensor_apply(self.factors, expr)

    def __matmul__(self, other: Any) -> TensorMap:
        if isinstance(other, TensorMap):
            return TensorMap(self.factors + other.factors)
        if callable(other):
            return TensorMap(self.factors + (other,))
        return NotImplemented

    def __rmatmul__(self, other: Any) -> TensorMap:
        if callable(other):
            return TensorMap((other,) + self.factors)
        return NotImplemented

    def __and__(self, other: Map) -> Map:
        if not isinstance(other, Map):
            return NotImplemented
        return Map(lambda x: self(other(x)), algebra=other.algebra, extension="basis")


class Map:
    """A callable linear map (or character) on rooted trees and forests.

    When bound to a :class:`~kauri.hopf.algebra.HopfAlgebra`, ``*`` and ``**``
    compute convolution products and integer convolution powers in that
    algebra. Pointwise ``+``, ``-``, scalar ``*``, composition ``&``, and
    tensor product ``@`` work on both bound and unbound maps.

    Extension conventions for multi-tree forests:

    - ``"concat"`` (default): ``f(t_1 ... t_k) = f(t_1) * ... * f(t_k)``.
    - ``"anti_concat"``: reversed order ``f(t_k) * ... * f(t_1)`` (antipodes of
      non-commutative Hopf algebras).
    - ``"shuffle"``: shuffle-symmetric character ``prod f(t_i) / k!`` (MKW).
    - ``"basis"``: ``func`` handles every basis element directly (trees and
      forests); ``Map`` only extends linearly over :class:`LinearCombination`.
    """

    __slots__ = ("func", "algebra", "extension", "_cache")
    func: Callable[[Any], Any]
    algebra: HopfAlgebra | None
    extension: str
    _cache: dict[Any, Any]

    def __init__(
        self,
        func: Callable[[Any], Any],
        *,
        algebra: HopfAlgebra | None = None,
        extension: str = "concat",
    ) -> None:
        if not callable(func):
            raise TypeError(f"Map func must be callable, got {type(func).__name__}.")
        if extension not in _VALID_EXTENSIONS:
            raise ValueError(
                f"Map extension must be one of {sorted(_VALID_EXTENSIONS)}, got {extension!r}."
            )
        self.func = func
        self.algebra = algebra
        self.extension = extension
        self._cache = {}

    def clear_cache(self) -> None:
        """Clear this map's memoization cache."""
        self._cache.clear()

    def in_algebra(self, algebra: HopfAlgebra) -> Map:
        """Return a view of this map bound to *algebra*."""
        return algebra.bind(self)

    def _eval_basis(self, b: _BasisElement) -> Any:
        # Empty forests from different domains compare equal (both == 1),
        # so key them by (type, b) to avoid cross-domain cache collisions.
        is_empty_forest = isinstance(b, _ForestBase) and not b._trees
        key: Any = (type(b), b) if is_empty_forest else _canonical_basis(b)
        cached = self._cache.get(key, _MISSING)
        if cached is not _MISSING:
            return cached

        ext = self.extension
        if ext == "basis" or isinstance(b, _TreeBase) or isinstance(b, Tensor):
            result = self.func(b)
        elif isinstance(b, _ForestBase):
            if ext == "concat":
                result = _eval_forest_concat(b, self.func, self.algebra, anti=False)
            elif ext == "anti_concat":
                result = _eval_forest_concat(b, self.func, self.algebra, anti=True)
            else:  # shuffle
                result = _eval_forest_shuffle(b, self.func)
        else:
            result = self.func(b)

        self._cache[key] = result
        return result

    def __call__(self, x: Any) -> Any:
        if isinstance(x, Tensor):
            raise TypeError(
                "Cannot apply a single Map directly to a Tensor. "
                "Use a tensor map (f @ g) to act on tensor factors."
            )
        if isinstance(x, _BasisElement):
            return self._eval_basis(x)
        if isinstance(x, LinearCombination):
            if not x._terms:
                return ZERO
            if x._domain == "tensor":
                raise TypeError(
                    "Cannot apply a single Map directly to a tensor LinearCombination. "
                    "Use a tensor map (f @ g) to act on tensor factors."
                )
            acc: dict[_BasisElement, Any] = {}
            domain: str | None = None
            scalar_total: Any = 0
            seen_basis = False
            seen_scalar = False
            for b, c in x._terms.items():
                val = self._eval_basis(b)
                if isinstance(val, _AlgebraElement):
                    seen_basis = True
                    if seen_scalar and not is_zero(scalar_total):
                        dom = val._domain
                        if dom is not None:
                            domain = _add_scaled_into(acc, scalar_total, 1, dom)
                            scalar_total = 0
                            seen_scalar = False
                    domain = _add_scaled_into(acc, val, c, domain)
                elif is_scalar(val):
                    if seen_basis:
                        domain = _add_scaled_into(acc, val, c, domain)
                    else:
                        scalar_total = scalar_total + c * val
                        seen_scalar = True
                else:
                    raise TypeError(f"Map function returned unsupported type {type(val).__name__}.")
            if seen_basis:
                return LinearCombination._from_dict(acc, domain, clean=True)
            return scalar_total
        raise TypeError(
            f"Map argument must be a Tree, PlanarTree, Forest, OrderedForest, or "
            f"LinearCombination, not {type(x).__name__}."
        )

    # ── Algebraic operators ─────────────────────────────────────────────

    def _resolve_algebra(self, other: Map) -> HopfAlgebra:
        a1 = self.algebra
        a2 = other.algebra
        if a1 is not None and a2 is not None:
            if a1 is not a2:
                raise TypeError(
                    f"Cannot combine a {a1.name} map with a {a2.name} map. "
                    "Call alg.convolve(f, g) explicitly or bind both maps to the same algebra."
                )
            return a1
        alg = a1 if a1 is not None else a2
        if alg is None:
            raise TypeError(
                "Cannot convolve two unbound Maps with '*'. Bind at least one to a "
                "HopfAlgebra (e.g. bck.character(fn)) or call alg.convolve(f, g)."
            )
        return alg

    def __mul__(self, other: Any) -> Map:
        if is_scalar(other):
            return Map(
                lambda x, f=self, s=other: s * f(x),
                algebra=self.algebra,
                extension="basis",
            )
        if isinstance(other, Map):
            alg = self._resolve_algebra(other)
            return alg.convolve(self, other)
        return NotImplemented

    def __rmul__(self, other: Any) -> Map:
        if is_scalar(other):
            return Map(
                lambda x, f=self, s=other: s * f(x),
                algebra=self.algebra,
                extension="basis",
            )
        return NotImplemented

    def __pow__(self, exponent: int) -> Map:
        if type(exponent) is not int:
            raise TypeError(f"Map power exponent must be an int, not {type(exponent).__name__}.")
        if self.algebra is None:
            raise TypeError(
                "Cannot take convolution power '**' of an unbound Map. "
                "Bind it to a HopfAlgebra or call alg.map_power(f, n)."
            )
        return self.algebra.map_power(self, exponent)

    def __neg__(self) -> Map:
        return Map(lambda x, f=self: -f(x), algebra=self.algebra, extension="basis")

    def __add__(self, other: Any) -> Map:
        if isinstance(other, Map):
            if (
                self.algebra is not None
                and other.algebra is not None
                and self.algebra is not other.algebra
            ):
                raise TypeError(
                    f"Cannot add a {self.algebra.name} map and a {other.algebra.name} map."
                )
            alg = self.algebra if self.algebra is not None else other.algebra
            return Map(lambda x, f=self, g=other: f(x) + g(x), algebra=alg, extension="basis")
        if is_scalar(other):
            return Map(lambda x, f=self, s=other: f(x) + s, algebra=self.algebra, extension="basis")
        return NotImplemented

    def __radd__(self, other: Any) -> Map:
        return self.__add__(other)

    def __sub__(self, other: Any) -> Map:
        if isinstance(other, Map):
            if (
                self.algebra is not None
                and other.algebra is not None
                and self.algebra is not other.algebra
            ):
                raise TypeError(
                    f"Cannot subtract a {other.algebra.name} map from a {self.algebra.name} map."
                )
            alg = self.algebra if self.algebra is not None else other.algebra
            return Map(lambda x, f=self, g=other: f(x) - g(x), algebra=alg, extension="basis")
        if is_scalar(other):
            return Map(lambda x, f=self, s=other: f(x) - s, algebra=self.algebra, extension="basis")
        return NotImplemented

    def __rsub__(self, other: Any) -> Map:
        if is_scalar(other):
            return Map(lambda x, f=self, s=other: s - f(x), algebra=self.algebra, extension="basis")
        return NotImplemented

    def __and__(self, other: Any) -> Map:
        """Function composition ``(f & g)(x) = f(g(x))``."""
        if not isinstance(other, Map):
            return NotImplemented
        alg = self.algebra if self.algebra is not None else other.algebra

        def _composed(x: Any, f: Map = self, g: Map = other) -> Any:
            inner = g(x)
            if is_scalar(inner):
                # Lift scalar to the appropriate empty forest unit for linear maps
                unit = (
                    EMPTY_ORDERED_FOREST
                    if getattr(x, "_domain", None) == "ordered_forest"
                    else EMPTY_FOREST
                )
                return inner * f(unit)
            return f(inner)

        return Map(_composed, algebra=alg, extension="basis")

    def __matmul__(self, other: Any) -> TensorMap:
        """Tensor product of maps ``(f @ g)(a @ b) = f(a) @ g(b)``."""
        if isinstance(other, TensorMap):
            return TensorMap((self,) + other.factors)
        if callable(other):
            return TensorMap((self, other))
        return NotImplemented


# ---------------------------------------------------------------------------
# Standard built-in maps
# ---------------------------------------------------------------------------

ident = Map(lambda x: x, extension="basis")
"""The identity map ``x -> x``."""

sign = Map(lambda x: x.sign(), extension="basis")
"""The canonical sign involution ``x -> (-1)^|x| * x``."""

exact_weights = Map(lambda x: 1.0 / x.factorial())
"""The elementary weights character of the exact ODE flow, ``t -> 1 / t!``."""


def sign_factor(x: _BasisElement) -> int:
    """Return the scalar sign ``(-1)^|x|``."""
    return 1 if (x.nodes() & 1) == 0 else -1


__all__ = [
    "Map",
    "TensorMap",
    "exact_weights",
    "ident",
    "sign",
    "sign_factor",
]
