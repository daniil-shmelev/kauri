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

"""Generic dict-backed formal linear combinations over arbitrary basis elements."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

from .basis import (
    EMPTY_FOREST,
    EMPTY_ORDERED_FOREST,
    Forest,
    OrderedForest,
    Tensor,
    _AlgebraElement,
    _BasisElement,
    _canonical_basis,
    _ForestBase,
    _unit_for_domain,
)
from .scalars import is_one, is_scalar, is_zero


def _add_scaled_into(
    acc: dict[_BasisElement, Any],
    value: Any,
    scale: Any,
    expected_domain: str | None,
) -> str | None:
    """Accumulate ``scale * value`` into mutable dict *acc*, tracking domain."""
    if is_zero(scale):
        return expected_domain
    if isinstance(value, LinearCombination):
        if not value._terms:
            return expected_domain
        dom = value._domain
        if expected_domain is None:
            expected_domain = dom
        elif dom != expected_domain:
            raise TypeError(
                f"Incompatible domains in linear combination ({expected_domain!r} vs {dom!r})."
            )
        for b, c in value._terms.items():
            nv = acc.get(b, 0) + scale * c
            if is_zero(nv):
                acc.pop(b, None)
            else:
                acc[b] = nv
        return expected_domain
    if isinstance(value, _BasisElement):
        dom = value._domain
        if expected_domain is None:
            expected_domain = dom
        elif dom != expected_domain:
            raise TypeError(
                f"Incompatible domains in linear combination ({expected_domain!r} vs {dom!r})."
            )
        key = _canonical_basis(value)
        nv = acc.get(key, 0) + scale
        if is_zero(nv):
            acc.pop(key, None)
        else:
            acc[key] = nv
        return expected_domain
    if is_scalar(value):
        if is_zero(value):
            return expected_domain
        unit = _unit_for_domain(expected_domain)
        if unit is None:
            raise TypeError(
                f"Cannot accumulate scalar {value!r} without a unital forest domain "
                f"(current domain: {expected_domain!r})."
            )
        nv = acc.get(unit, 0) + scale * value
        if is_zero(nv):
            acc.pop(unit, None)
        else:
            acc[unit] = nv
        return expected_domain
    raise TypeError(f"Unsupported value type in linear accumulation: {type(value).__name__}.")


class LinearCombination(_AlgebraElement):
    """Immutable, dict-backed formal linear combination ``sum_i c_i b_i``.

    Works uniformly over any ``_BasisElement`` family (``Tree``/``Forest``,
    ``PlanarTree``/``OrderedForest``, n-fold ``Tensor``, or custom user basis
    classes). Zero coefficients are stripped automatically on construction.
    """

    __slots__ = ("_terms", "_domain", "_hash")
    _terms: dict[_BasisElement, Any]
    _domain: str | None
    _hash: int | None

    def __new__(
        cls,
        terms: Mapping[_BasisElement, Any]
        | Iterable[tuple[_BasisElement, Any]]
        | _BasisElement
        | LinearCombination
        | None = None,
    ) -> LinearCombination:
        if terms is None:
            return ZERO
        if isinstance(terms, LinearCombination):
            return terms
        if isinstance(terms, _BasisElement):
            return cls._from_dict({_canonical_basis(terms): 1}, terms._domain)

        acc: dict[_BasisElement, Any] = {}
        domain: str | None = None
        pairs = terms.items() if isinstance(terms, Mapping) else terms
        for item in pairs:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError(
                    "LinearCombination expects a mapping {basis: coeff} or iterable of "
                    "(basis, coeff) pairs."
                )
            basis, coeff = item
            if not isinstance(basis, _BasisElement):
                raise TypeError(
                    f"LinearCombination keys must be basis elements, got {type(basis).__name__}."
                )
            if not is_scalar(coeff):
                raise TypeError(
                    f"LinearCombination coefficients must be scalars, got {type(coeff).__name__}."
                )
            if is_zero(coeff):
                continue
            if domain is None:
                domain = basis._domain
            elif basis._domain != domain:
                raise TypeError(
                    f"Cannot mix domains {domain!r} and {basis._domain!r} in a LinearCombination."
                )
            key = _canonical_basis(basis)
            nv = acc.get(key, 0) + coeff
            if is_zero(nv):
                acc.pop(key, None)
            else:
                acc[key] = nv
        return cls._from_dict(acc, domain)

    @classmethod
    def _from_dict(
        cls,
        terms: dict[_BasisElement, Any],
        domain: str | None,
        *,
        clean: bool = False,
    ) -> LinearCombination:
        """Fast internal constructor adopting *terms* directly.

        When ``clean=False`` (default), strips any zero-valued entries in-place.
        """
        if not clean and terms:
            zeros = [k for k, v in terms.items() if is_zero(v)]
            if zeros:
                for k in zeros:
                    del terms[k]
        if not terms:
            return ZERO
        obj = object.__new__(cls)
        obj._terms = terms
        obj._domain = domain
        obj._hash = None
        return obj

    def __reduce__(self):
        return (LinearCombination._from_dict, (dict(self._terms), self._domain), None)

    @property
    def domain(self) -> str | None:
        """Algebraic domain tag (``'forest'``, ``'ordered_forest'``, ``'tensor'``, or ``None``)."""
        return self._domain

    def __len__(self) -> int:
        return len(self._terms)

    def __bool__(self) -> bool:
        return bool(self._terms)

    def __contains__(self, basis: object) -> bool:
        if not isinstance(basis, _BasisElement):
            return False
        return _canonical_basis(basis) in self._terms

    def __getitem__(self, basis: _BasisElement) -> Any:
        if not isinstance(basis, _BasisElement):
            raise TypeError(
                f"LinearCombination index must be a basis element, got {type(basis).__name__}."
            )
        return self._terms.get(_canonical_basis(basis), 0)

    def coeff(self, basis: _BasisElement) -> Any:
        """Return the coefficient of *basis* (``0`` if absent)."""
        return self[basis]

    def items(self):
        """Return a view of ``(basis, coeff)`` pairs with non-zero coefficients."""
        return self._terms.items()

    def support(self) -> tuple[_BasisElement, ...]:
        """Return a tuple of basis elements with non-zero coefficients."""
        return tuple(self._terms.keys())

    def coeffs(self) -> tuple[Any, ...]:
        """Return a tuple of the non-zero coefficients."""
        return tuple(self._terms.values())

    def __iter__(self) -> Iterator[tuple[_BasisElement, Any]]:
        return iter(self._terms.items())

    def simplify(self, tol: float | None = None) -> LinearCombination:
        """Return a simplified copy, stripping terms with ``abs(c) <= tol``."""
        if not self._terms:
            return ZERO
        if tol is None:
            return self
        cleaned = {b: c for b, c in self._terms.items() if not is_zero(c, tol=tol)}
        return LinearCombination._from_dict(cleaned, self._domain, clean=True)

    def map_coeffs(self, fn: Callable[[Any], Any]) -> LinearCombination:
        """Apply scalar transform *fn* to every coefficient."""
        if not self._terms:
            return ZERO
        acc: dict[_BasisElement, Any] = {}
        for b, c in self._terms.items():
            nc = fn(c)
            if not is_zero(nc):
                acc[b] = nc
        return LinearCombination._from_dict(acc, self._domain, clean=True)

    def map_basis(self, fn: Callable[[_BasisElement], Any]) -> Any:
        """Extend *fn* linearly: ``sum c_i b_i -> sum c_i fn(b_i)``."""
        if not self._terms:
            return ZERO
        acc: dict[_BasisElement, Any] = {}
        domain: str | None = None
        scalar_total: Any = 0
        seen_scalar = False
        seen_basis = False
        for b, c in self._terms.items():
            val = fn(b)
            if isinstance(val, _AlgebraElement):
                seen_basis = True
                if seen_scalar and not is_zero(scalar_total):
                    # Merge previously accumulated scalar once domain is known
                    if isinstance(val, LinearCombination):
                        dom = val._domain
                    else:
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
                raise TypeError(
                    f"map_basis function must return a scalar or algebraic element, "
                    f"got {type(val).__name__}."
                )
        if seen_basis:
            return LinearCombination._from_dict(acc, domain, clean=True)
        return scalar_total

    def apply_product(self, mul_fn: Callable[[_BasisElement, _BasisElement], Any]) -> Any:
        """Contract a 2-fold tensor sum via ``sum c_i mul_fn(a_i, b_i)``."""
        if not self._terms:
            return ZERO
        if self._domain != "tensor":
            raise TypeError(
                f"apply_product requires a tensor LinearCombination, got domain {self._domain!r}."
            )
        acc: dict[_BasisElement, Any] = {}
        domain: str | None = None
        scalar_total: Any = 0
        seen_basis = False
        seen_scalar = False
        for t, c in self._terms.items():
            if not isinstance(t, Tensor) or len(t._factors) != 2:
                raise ValueError(
                    f"apply_product requires rank-2 tensors, got rank {len(t._factors)}."
                )
            prod = mul_fn(t._factors[0], t._factors[1])
            if isinstance(prod, _AlgebraElement):
                seen_basis = True
                if seen_scalar and not is_zero(scalar_total):
                    dom = prod._domain
                    if dom is not None:
                        domain = _add_scaled_into(acc, scalar_total, 1, dom)
                        scalar_total = 0
                        seen_scalar = False
                domain = _add_scaled_into(acc, prod, c, domain)
            elif is_scalar(prod):
                if seen_basis:
                    domain = _add_scaled_into(acc, prod, c, domain)
                else:
                    scalar_total = scalar_total + c * prod
                    seen_scalar = True
            else:
                raise TypeError(
                    f"Product function returned unsupported type {type(prod).__name__}."
                )
        if seen_basis:
            return LinearCombination._from_dict(acc, domain, clean=True)
        return scalar_total

    # ── Equality & Hashing ──────────────────────────────────────────────

    def __hash__(self) -> int:
        h = self._hash
        if h is not None:
            return h
        terms = self._terms
        n = len(terms)
        if n == 0:
            h = hash(0)
        elif n == 1:
            b, c = next(iter(terms.items()))
            if isinstance(b, _ForestBase) and not b._trees:
                h = hash(c)
            elif is_one(c):
                h = b._hash
            else:
                h = hash(frozenset(terms.items()))
        else:
            h = hash(frozenset(terms.items()))
        self._hash = h
        return h

    def _eq_basis(self, basis: _BasisElement) -> bool:
        terms = self._terms
        if len(terms) != 1:
            return False
        b, c = next(iter(terms.items()))
        if not is_one(c):
            return False
        if isinstance(b, _ForestBase) and not b._trees:
            return isinstance(basis, _ForestBase) and not basis._trees
        return self._domain == basis._domain and b == _canonical_basis(basis)

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        to = type(other)
        if to is LinearCombination:
            t1, t2 = self._terms, other._terms
            if len(t1) != len(t2):
                return False
            if not t1:
                return True
            if self._domain != other._domain:
                if len(t1) == 1:
                    (b1, c1), (b2, c2) = next(iter(t1.items())), next(iter(t2.items()))
                    if (
                        isinstance(b1, _ForestBase)
                        and not b1._trees
                        and isinstance(b2, _ForestBase)
                        and not b2._trees
                    ):
                        return bool(c1 == c2)
                return False
            return t1 == t2
        if isinstance(other, _BasisElement):
            return self._eq_basis(other)
        if is_scalar(other):
            terms = self._terms
            if not terms:
                return is_zero(other)
            if len(terms) == 1:
                b, c = next(iter(terms.items()))
                return isinstance(b, _ForestBase) and not b._trees and bool(c == other)
            return False
        return False

    # ── Arithmetic ──────────────────────────────────────────────────────

    def __pos__(self) -> LinearCombination:
        return self

    def __neg__(self) -> LinearCombination:
        if not self._terms:
            return ZERO
        return LinearCombination._from_dict(
            {b: -c for b, c in self._terms.items()}, self._domain, clean=True
        )

    def _add_basis(self, basis: _BasisElement, sign: int) -> LinearCombination:
        if not self._terms:
            return LinearCombination._from_dict(
                {_canonical_basis(basis): sign}, basis._domain, clean=True
            )
        if self._domain != basis._domain:
            raise TypeError(f"Cannot combine domain {self._domain!r} with {basis._domain!r}.")
        acc = dict(self._terms)
        key = _canonical_basis(basis)
        nv = acc.get(key, 0) + sign
        if is_zero(nv):
            acc.pop(key, None)
        else:
            acc[key] = nv
        return LinearCombination._from_dict(acc, self._domain, clean=True)

    def _rsub_basis(self, basis: _BasisElement) -> LinearCombination:
        if not self._terms:
            return LinearCombination._from_dict(
                {_canonical_basis(basis): 1}, basis._domain, clean=True
            )
        if self._domain != basis._domain:
            raise TypeError(f"Cannot subtract domain {self._domain!r} from {basis._domain!r}.")
        acc = {b: -c for b, c in self._terms.items()}
        key = _canonical_basis(basis)
        nv = acc.get(key, 0) + 1
        if is_zero(nv):
            acc.pop(key, None)
        else:
            acc[key] = nv
        return LinearCombination._from_dict(acc, self._domain, clean=True)

    def __add__(self, other: Any):
        if isinstance(other, LinearCombination):
            if not self._terms:
                return other
            if not other._terms:
                return self
            if self._domain != other._domain:
                raise TypeError(
                    f"Cannot add LinearCombinations of domains "
                    f"{self._domain!r} and {other._domain!r}."
                )
            acc = dict(self._terms)
            for b, c in other._terms.items():
                nv = acc.get(b, 0) + c
                if is_zero(nv):
                    acc.pop(b, None)
                else:
                    acc[b] = nv
            return LinearCombination._from_dict(acc, self._domain, clean=True)
        if isinstance(other, _BasisElement):
            return self._add_basis(other, 1)
        if is_scalar(other):
            if is_zero(other):
                return self
            if not self._terms:
                return other
            unit = _unit_for_domain(self._domain)
            if unit is None:
                raise TypeError(
                    f"Cannot add non-zero scalar to LinearCombination of domain {self._domain!r}."
                )
            acc = dict(self._terms)
            nv = acc.get(unit, 0) + other
            if is_zero(nv):
                acc.pop(unit, None)
            else:
                acc[unit] = nv
            return LinearCombination._from_dict(acc, self._domain, clean=True)
        return NotImplemented

    def __radd__(self, other: Any):
        return self.__add__(other)

    def __sub__(self, other: Any):
        if isinstance(other, LinearCombination):
            if not other._terms:
                return self
            if not self._terms:
                return -other
            if self._domain != other._domain:
                raise TypeError(
                    f"Cannot subtract LinearCombinations of domains "
                    f"{self._domain!r} and {other._domain!r}."
                )
            acc = dict(self._terms)
            for b, c in other._terms.items():
                nv = acc.get(b, 0) - c
                if is_zero(nv):
                    acc.pop(b, None)
                else:
                    acc[b] = nv
            return LinearCombination._from_dict(acc, self._domain, clean=True)
        if isinstance(other, _BasisElement):
            return self._add_basis(other, -1)
        if is_scalar(other):
            if is_zero(other):
                return self
            if not self._terms:
                return -other
            unit = _unit_for_domain(self._domain)
            if unit is None:
                raise TypeError(
                    f"Cannot subtract non-zero scalar from LinearCombination "
                    f"of domain {self._domain!r}."
                )
            acc = dict(self._terms)
            nv = acc.get(unit, 0) - other
            if is_zero(nv):
                acc.pop(unit, None)
            else:
                acc[unit] = nv
            return LinearCombination._from_dict(acc, self._domain, clean=True)
        return NotImplemented

    def __rsub__(self, other: Any):
        if isinstance(other, _BasisElement):
            return self._rsub_basis(other)
        if is_scalar(other):
            if is_zero(other):
                return -self
            if not self._terms:
                return other
            unit = _unit_for_domain(self._domain)
            if unit is None:
                raise TypeError(
                    f"Cannot subtract LinearCombination of domain {self._domain!r} "
                    f"from non-zero scalar."
                )
            acc = {b: -c for b, c in self._terms.items()}
            nv = acc.get(unit, 0) + other
            if is_zero(nv):
                acc.pop(unit, None)
            else:
                acc[unit] = nv
            return LinearCombination._from_dict(acc, self._domain, clean=True)
        return NotImplemented

    def _rmul_basis(self, basis: _BasisElement) -> LinearCombination:
        """Compute ``basis * self`` (preserving order for non-commutative domains)."""
        if not self._terms:
            return ZERO
        if self._domain != basis._domain:
            raise TypeError(
                f"Cannot multiply {type(basis).__name__} with LinearCombination of domain "
                f"{self._domain!r}."
            )
        acc: dict[_BasisElement, Any] = {}
        for b, c in self._terms.items():
            key = _canonical_basis(basis * b)
            nv = acc.get(key, 0) + c
            if is_zero(nv):
                acc.pop(key, None)
            else:
                acc[key] = nv
        return LinearCombination._from_dict(acc, self._domain, clean=True)

    def __mul__(self, other: Any) -> LinearCombination:
        if is_scalar(other):
            if is_zero(other) or not self._terms:
                return ZERO
            if is_one(other):
                return self
            acc: dict[_BasisElement, Any] = {}
            for b, c in self._terms.items():
                nc = c * other
                if not is_zero(nc):
                    acc[b] = nc
            return LinearCombination._from_dict(acc, self._domain, clean=True)
        if isinstance(other, _BasisElement):
            if not self._terms:
                return ZERO
            if self._domain != other._domain:
                raise TypeError(
                    f"Cannot multiply LinearCombination of domain {self._domain!r} "
                    f"with {type(other).__name__}."
                )
            acc = {}
            for b, c in self._terms.items():
                key = _canonical_basis(b * other)
                nv = acc.get(key, 0) + c
                if is_zero(nv):
                    acc.pop(key, None)
                else:
                    acc[key] = nv
            return LinearCombination._from_dict(acc, self._domain, clean=True)
        if isinstance(other, LinearCombination):
            if not self._terms or not other._terms:
                return ZERO
            if self._domain != other._domain:
                raise TypeError(
                    f"Cannot multiply LinearCombinations of domains "
                    f"{self._domain!r} and {other._domain!r}."
                )
            acc = {}
            other_items = other._terms.items()
            for b1, c1 in self._terms.items():
                for b2, c2 in other_items:
                    key = _canonical_basis(b1 * b2)
                    nv = acc.get(key, 0) + c1 * c2
                    if is_zero(nv):
                        acc.pop(key, None)
                    else:
                        acc[key] = nv
            return LinearCombination._from_dict(acc, self._domain, clean=True)
        return NotImplemented

    def __rmul__(self, other: Any) -> LinearCombination:
        if is_scalar(other):
            if is_zero(other) or not self._terms:
                return ZERO
            if is_one(other):
                return self
            acc: dict[_BasisElement, Any] = {}
            for b, c in self._terms.items():
                nc = other * c
                if not is_zero(nc):
                    acc[b] = nc
            return LinearCombination._from_dict(acc, self._domain, clean=True)
        if isinstance(other, _BasisElement):
            return self._rmul_basis(other)
        return NotImplemented

    def __truediv__(self, other: Any) -> LinearCombination:
        if is_scalar(other):
            if is_zero(other):
                raise ZeroDivisionError("Cannot divide LinearCombination by zero.")
            if not self._terms:
                return ZERO
            return LinearCombination._from_dict(
                {b: c / other for b, c in self._terms.items()}, self._domain, clean=True
            )
        return NotImplemented

    def __pow__(self, exponent: int):
        if type(exponent) is not int:
            raise TypeError(
                f"LinearCombination power exponent must be an int, not {type(exponent).__name__}."
            )
        if exponent < 0:
            raise ValueError(
                f"LinearCombination power exponent must be non-negative, got {exponent}."
            )
        if exponent == 0:
            unit = _unit_for_domain(self._domain)
            if unit is None:
                return 1
            return unit
        if exponent == 1 or not self._terms:
            return self
        # Binary exponentiation
        result: LinearCombination | None = None
        base: LinearCombination = self
        e = exponent
        while e > 0:
            if e & 1:
                result = base if result is None else result * base
            e >>= 1
            if e > 0:
                base = base * base
        return result  # type: ignore[return-value]

    def __matmul__(self, other: Any) -> LinearCombination:
        if isinstance(other, _BasisElement):
            if not self._terms:
                return ZERO
            f2 = other._factors if isinstance(other, Tensor) else (_canonical_basis(other),)
            acc: dict[_BasisElement, Any] = {}
            for b, c in self._terms.items():
                f1 = b._factors if isinstance(b, Tensor) else (b,)
                t = Tensor._make(f1 + f2)
                acc[t] = acc.get(t, 0) + c
            return LinearCombination._from_dict(acc, "tensor")
        if isinstance(other, LinearCombination):
            if not self._terms or not other._terms:
                return ZERO
            acc = {}
            other_items = other._terms.items()
            for b1, c1 in self._terms.items():
                f1 = b1._factors if isinstance(b1, Tensor) else (b1,)
                for b2, c2 in other_items:
                    f2 = b2._factors if isinstance(b2, Tensor) else (b2,)
                    t = Tensor._make(f1 + f2)
                    nv = acc.get(t, 0) + c1 * c2
                    if is_zero(nv):
                        acc.pop(t, None)
                    else:
                        acc[t] = nv
            return LinearCombination._from_dict(acc, "tensor", clean=True)
        return NotImplemented

    def __repr__(self) -> str:
        if not self._terms:
            return "0"
        parts: list[str] = []
        for idx, (b, c) in enumerate(self._terms.items()):
            is_unit = isinstance(b, _ForestBase) and not b._trees
            neg = False
            abs_c = c
            if isinstance(c, (int, float)) or hasattr(c, "numerator"):
                if c < 0:
                    neg = True
                    abs_c = -c
            if is_unit:
                term_str = repr(abs_c)
            elif is_one(abs_c):
                term_str = repr(b)
            else:
                term_str = f"{abs_c} * {b!r}"
            if idx == 0:
                parts.append(f"-{term_str}" if neg else term_str)
            else:
                parts.append(f" - {term_str}" if neg else f" + {term_str}")
        return "".join(parts)


ZERO: LinearCombination = object.__new__(LinearCombination)
ZERO._terms = {}
ZERO._domain = None
ZERO._hash = hash(0)


def _expand_factor_result(val: Any) -> list[tuple[tuple[_BasisElement, ...], Any]]:
    """Normalize a single tensor-factor map output into ``[(factors_tuple, coeff), ...]``."""
    if isinstance(val, LinearCombination):
        if not val._terms:
            return []
        out: list[tuple[tuple[_BasisElement, ...], Any]] = []
        for b, c in val._terms.items():
            factors = b._factors if isinstance(b, Tensor) else (b,)
            out.append((factors, c))
        return out
    if isinstance(val, Tensor):
        return [(val._factors, 1)]
    if isinstance(val, _BasisElement):
        return [((_canonical_basis(val),), 1)]
    if is_scalar(val):
        if is_zero(val):
            return []
        return [((), val)]
    raise TypeError(f"Map in tensor_apply returned unsupported type {type(val).__name__}.")


def tensor_apply(
    maps: tuple[Callable[[Any], Any], ...],
    expr: Tensor | LinearCombination,
) -> Any:
    """Apply ``(f_1 @ f_2 @ ... @ f_k)`` to a rank-*k* ``Tensor`` or ``LinearCombination``.

    Nested ``Tensor`` outputs are automatically flattened (enabling
    ``(coproduct @ ident)(coproduct(t))`` to yield a flat rank-3 tensor sum),
    and scalar factor outputs contract into coefficients.
    """
    k = len(maps)
    if isinstance(expr, Tensor):
        items: Iterable[tuple[_BasisElement, Any]] = ((expr, 1),)
    elif isinstance(expr, LinearCombination):
        if not expr._terms:
            return ZERO
        if expr._domain != "tensor":
            raise TypeError(
                f"tensor_apply requires a Tensor or tensor LinearCombination, "
                f"got domain {expr._domain!r}."
            )
        items = expr._terms.items()
    else:
        raise TypeError(
            f"tensor_apply requires a Tensor or tensor LinearCombination, "
            f"got {type(expr).__name__}."
        )

    acc: dict[_BasisElement, Any] = {}
    out_domain: str | None = None
    scalar_total: Any = 0
    all_scalar: bool | None = None

    for tensor, coeff in items:
        if not isinstance(tensor, Tensor) or len(tensor._factors) != k:
            raise ValueError(
                f"Expected rank-{k} Tensor for {k}-factor tensor map, "
                f"got rank {len(tensor._factors) if isinstance(tensor, Tensor) else 1}."
            )
        per_factor = []
        empty = False
        for fn, factor in zip(maps, tensor._factors):
            expanded = _expand_factor_result(fn(factor))
            if not expanded:
                empty = True
                break
            per_factor.append(expanded)
        if empty:
            continue

        for combo in itertools.product(*per_factor):
            c_prod = coeff
            flat_factors: list[_BasisElement] = []
            for f_tup, fc in combo:
                c_prod = c_prod * fc
                if f_tup:
                    flat_factors.extend(f_tup)
            if is_zero(c_prod):
                continue

            nf = len(flat_factors)
            if nf == 0:
                if all_scalar is False:
                    out_domain = _add_scaled_into(acc, c_prod, 1, out_domain)
                else:
                    all_scalar = True
                    scalar_total = scalar_total + c_prod
            elif nf == 1:
                b = flat_factors[0]
                if all_scalar is True and not is_zero(scalar_total):
                    out_domain = _add_scaled_into(acc, scalar_total, 1, b._domain)
                    scalar_total = 0
                all_scalar = False
                if out_domain is None:
                    out_domain = b._domain
                nv = acc.get(b, 0) + c_prod
                if is_zero(nv):
                    acc.pop(b, None)
                else:
                    acc[b] = nv
            else:
                all_scalar = False
                out_domain = "tensor"
                key = Tensor._make(tuple(flat_factors))
                nv = acc.get(key, 0) + c_prod
                if is_zero(nv):
                    acc.pop(key, None)
                else:
                    acc[key] = nv

    if all_scalar is True:
        return scalar_total
    return LinearCombination._from_dict(acc, out_domain, clean=True)


__all__ = [
    "EMPTY_FOREST",
    "EMPTY_ORDERED_FOREST",
    "Forest",
    "LinearCombination",
    "OrderedForest",
    "ZERO",
    "tensor_apply",
]
