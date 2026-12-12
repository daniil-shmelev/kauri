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

"""Extensible abstract base classes for algebras, coalgebras, Hopf algebras, and coactions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from fractions import Fraction
from typing import Any

from ..core.basis import (
    Tensor,
    _AlgebraElement,
    _BasisElement,
    _canonical_basis,
)
from ..core.linear import ZERO, LinearCombination, _add_scaled_into, tensor_apply
from ..core.scalars import is_scalar, is_zero
from .maps import Map, ident


class Algebra(ABC):
    """Associative unital algebra over a canonical ``_BasisElement`` family."""

    name: str = "Algebra"
    domain: str = "forest"
    is_commutative: bool = True
    unit: _BasisElement

    def _validate_element(self, x: Any, op_name: str) -> None:
        if isinstance(x, LinearCombination):
            if x._terms and x._domain != self.domain:
                raise TypeError(
                    f"{self.name}.{op_name} expects domain {self.domain!r}, "
                    f"got LinearCombination of domain {x._domain!r}."
                )
            return
        if isinstance(x, _BasisElement):
            if x._domain != self.domain:
                raise TypeError(
                    f"{self.name}.{op_name} expects domain {self.domain!r}, "
                    f"got {type(x).__name__} (domain {x._domain!r})."
                )
            return
        raise TypeError(
            f"{self.name}.{op_name} expects a basis element or LinearCombination, "
            f"got {type(x).__name__}."
        )

    @abstractmethod
    def _product_basis(
        self, a: _BasisElement, b: _BasisElement
    ) -> _BasisElement | LinearCombination:
        """Multiply two canonical basis elements in this algebra."""

    def product(self, a: Any, b: Any) -> Any:
        """Bilinear algebra multiplication ``mu(a, b)``."""
        if is_scalar(a) or is_scalar(b):
            return a * b
        self._validate_element(a, "product")
        self._validate_element(b, "product")

        if isinstance(a, _BasisElement) and isinstance(b, _BasisElement):
            return self._product_basis(_canonical_basis(a), _canonical_basis(b))

        items_a = (
            a._terms.items() if isinstance(a, LinearCombination) else ((_canonical_basis(a), 1),)
        )
        items_b = (
            b._terms.items() if isinstance(b, LinearCombination) else ((_canonical_basis(b), 1),)
        )

        acc: dict[_BasisElement, Any] = {}
        for ba, ca in items_a:
            for bb, cb in items_b:
                prod = self._product_basis(ba, bb)
                _add_scaled_into(acc, prod, ca * cb, self.domain)
        return LinearCombination._from_dict(acc, self.domain, clean=True)


class Coalgebra(ABC):
    """Coassociative counital coalgebra with automatic linear extension."""

    name: str = "Coalgebra"
    domain: str = "forest"
    unit: _BasisElement

    def __init__(self) -> None:
        self._counit_map: Map | None = None
        self._coproduct_map: Map | None = None

    @abstractmethod
    def _counit_basis(self, b: _BasisElement) -> int:
        """Evaluate the counit ``epsilon(b)`` on a basis element."""

    @abstractmethod
    def _coproduct_basis(self, b: _BasisElement) -> LinearCombination:
        """Evaluate the coproduct ``Delta(b)`` on a basis element."""

    def _validate_basis_for_coalgebra(self, b: _BasisElement, op_name: str) -> _BasisElement:
        if b._domain != self.domain:
            raise TypeError(
                f"{self.name}.{op_name} expects domain {self.domain!r}, "
                f"got {type(b).__name__} (domain {b._domain!r})."
            )
        return _canonical_basis(b)

    @property
    def counit(self) -> Map:
        """The counit ``epsilon`` as an algebra-bound :class:`Map`."""
        if self._counit_map is None:

            def _eps(b: _BasisElement) -> int:
                return self._counit_basis(self._validate_basis_for_coalgebra(b, "counit"))

            self._counit_map = Map(
                _eps, algebra=self if isinstance(self, HopfAlgebra) else None, extension="basis"
            )
        return self._counit_map

    @property
    def coproduct(self) -> Map:
        """The coproduct ``Delta`` as a :class:`Map` acting on trees, forests, and sums."""
        if self._coproduct_map is None:

            def _delta(b: _BasisElement) -> LinearCombination:
                return self._coproduct_basis(self._validate_basis_for_coalgebra(b, "coproduct"))

            self._coproduct_map = Map(
                _delta, algebra=self if isinstance(self, HopfAlgebra) else None, extension="basis"
            )
        return self._coproduct_map

    def reduced_coproduct(self, x: Any) -> LinearCombination:
        """Return ``Delta(x) - x @ unit - unit @ x``."""
        if isinstance(x, LinearCombination):
            if not x._terms:
                return ZERO
            acc: dict[_BasisElement, Any] = {}
            for b, c in x._terms.items():
                _add_scaled_into(acc, self.reduced_coproduct(b), c, "tensor")
            return LinearCombination._from_dict(acc, "tensor", clean=True)
        if not isinstance(x, _BasisElement):
            raise TypeError(
                f"{self.name}.reduced_coproduct got unsupported type {type(x).__name__}."
            )
        b = self._validate_basis_for_coalgebra(x, "reduced_coproduct")
        if b == self.unit:
            return ZERO
        cp = self._coproduct_basis(b)
        acc = dict(cp._terms)
        t_left = Tensor._make((b, self.unit))
        t_right = Tensor._make((self.unit, b))
        for key in (t_left, t_right):
            nv = acc.get(key, 0) - 1
            if is_zero(nv):
                acc.pop(key, None)
            else:
                acc[key] = nv
        return LinearCombination._from_dict(acc, "tensor", clean=True)

    def iterated_coproduct(self, x: Any, n: int) -> Any:
        """Compute the *n*-fold iterated coproduct ``Delta^{(n)}: H -> H^{\\otimes (n+1)}``.

        - ``n == 0``: returns *x*
        - ``n == 1``: returns ``Delta(x)``
        - ``n >= 2``: returns ``(Delta @ id @ ... @ id)(Delta^{(n-1)}(x))``
        """
        if type(n) is not int or n < 0:
            raise ValueError(f"iterated_coproduct order n must be a non-negative int, got {n!r}.")
        if n == 0:
            return x
        res = self.coproduct(x)
        for step in range(2, n + 1):
            maps = (self.coproduct,) + (ident,) * (step - 1)
            res = tensor_apply(maps, res)
        return res


class HopfAlgebra(Algebra, Coalgebra):
    """Connected graded Hopf algebra with automatic antipode, convolution, and exp/log.

    To define a new Hopf algebra, subclass :class:`HopfAlgebra` and implement
    ``_product_basis``, ``_counit_basis``, and ``_coproduct_basis``. A cached,
    dict-accumulated Takeuchi/recursive ``antipode``, convolution ``convolve``,
    binary-exponentiation ``map_power``, formal ``conv_exp`` / ``conv_log``,
    and algebra-bound ``character`` / ``map`` helpers are inherited automatically.
    """

    is_cocommutative: bool = False
    antipode_is_anti: bool = False
    default_extension: str = "concat"

    def __init__(self) -> None:
        super().__init__()
        self._antipode_map: Map | None = None
        self._antipode_cache: dict[_BasisElement, LinearCombination] = {}

    def clear_cache(self) -> None:
        """Clear all memoized coproduct, antipode, and map caches on this algebra."""
        self._antipode_cache.clear()
        if self._counit_map is not None:
            self._counit_map.clear_cache()
        if self._coproduct_map is not None:
            self._coproduct_map.clear_cache()
        if self._antipode_map is not None:
            self._antipode_map.clear_cache()

    def _antipode_basis(self, b: _BasisElement) -> LinearCombination:
        """Generic Takeuchi/recursive antipode using dict accumulation.

        ``S(b) = -b - sum' S(b_(1)) * b_(2)`` for ``b != unit``, ``S(unit) = unit``.
        """
        cached = self._antipode_cache.get(b)
        if cached is not None:
            return cached
        if b == self.unit:
            res = LinearCombination._from_dict({self.unit: 1}, self.domain, clean=True)
            self._antipode_cache[b] = res
            return res

        cp = self._coproduct_basis(b)
        acc: dict[_BasisElement, Any] = {b: -1}
        for tensor, c in cp._terms.items():
            left, right = tensor._factors  # type: ignore[attr-defined]
            if left == self.unit or right == self.unit:
                continue
            s_left = self._antipode_basis(left)
            prod = self.product(s_left, right)
            _add_scaled_into(acc, prod, -c, self.domain)
        res = LinearCombination._from_dict(acc, self.domain, clean=True)
        self._antipode_cache[b] = res
        return res

    @property
    def antipode(self) -> Map:
        """The antipode ``S`` as an algebra-bound :class:`Map`."""
        if self._antipode_map is None:

            def _s(b: _BasisElement) -> LinearCombination:
                return self._antipode_basis(self._validate_basis_for_coalgebra(b, "antipode"))

            self._antipode_map = Map(_s, algebra=self, extension="basis")
        return self._antipode_map

    # ── Map factories & binding ─────────────────────────────────────────

    def map(self, func: Callable[[Any], Any], *, extension: str | None = None) -> Map:
        """Create a :class:`Map` bound to this Hopf algebra."""
        ext = self.default_extension if extension is None else extension
        return Map(func, algebra=self, extension=ext)

    def character(self, tree_fn: Callable[[Any], Any]) -> Map:
        """Create a multiplicative character :class:`Map` bound to this Hopf algebra."""
        return Map(tree_fn, algebra=self, extension=self.default_extension)

    def bind(self, m: Map) -> Map:
        """Return *m* bound to this algebra (preserving its extension unless overriding)."""
        if not isinstance(m, Map):
            raise TypeError(f"{self.name}.bind expects a Map, got {type(m).__name__}.")
        if m.algebra is self:
            return m
        ext = m.extension
        if m.algebra is None and ext == "concat" and self.default_extension != "concat":
            ext = self.default_extension
        return Map(m.func, algebra=self, extension=ext)

    # ── Convolution product, powers, exp & log ──────────────────────────

    def _convolution_coproduct(self, b: _BasisElement) -> LinearCombination:
        """Coproduct used inside ``convolve``.

        Defaults to ``_coproduct_basis``. CEM overrides this to preserve colored
        singleton factors when ``f(bullet_c) != 1``.
        """
        return self._coproduct_basis(b)

    def _postprocess_convolve(self, value: Any) -> Any:
        """Hook for post-processing convolution results (e.g. CEM unit reduction)."""
        return value

    def _combine_convolve_values(self, v1: Any, v2: Any) -> Any:
        if is_scalar(v1) or is_scalar(v2):
            return v1 * v2
        return self.product(v1, v2)

    def convolve(self, f: Map, g: Map) -> Map:
        """Return the convolution product ``(f * g)(x) = mu((f @ g)(Delta(x)))``."""
        if not (isinstance(f, Map) and isinstance(g, Map)):
            raise TypeError(
                f"{self.name}.convolve expects two Maps, got "
                f"{type(f).__name__} and {type(g).__name__}."
            )
        fb = self.bind(f)
        gb = self.bind(g)

        def _conv_basis(b: _BasisElement) -> Any:
            b_canon = self._validate_basis_for_coalgebra(b, "convolve")
            cp = self._convolution_coproduct(b_canon)
            if not cp._terms:
                return 0
            acc: dict[_BasisElement, Any] = {}
            out_domain: str | None = None
            scalar_total: Any = 0
            seen_basis = False
            seen_scalar = False
            for tensor, c in cp._terms.items():
                left, right = tensor._factors  # type: ignore[attr-defined]
                v1 = fb._eval_basis(left)
                if is_zero(v1):
                    continue
                v2 = gb._eval_basis(right)
                if is_zero(v2):
                    continue
                prod = self._combine_convolve_values(v1, v2)
                if isinstance(prod, _AlgebraElement):
                    seen_basis = True
                    if seen_scalar and not is_zero(scalar_total):
                        dom = prod._domain
                        if dom is not None:
                            out_domain = _add_scaled_into(acc, scalar_total, 1, dom)
                            scalar_total = 0
                            seen_scalar = False
                    out_domain = _add_scaled_into(acc, prod, c, out_domain)
                elif is_scalar(prod):
                    if seen_basis:
                        out_domain = _add_scaled_into(acc, prod, c, out_domain)
                    else:
                        scalar_total = scalar_total + c * prod
                        seen_scalar = True
                else:
                    raise TypeError(
                        f"Convolution produced unsupported value of type {type(prod).__name__}."
                    )
            out: Any = (
                LinearCombination._from_dict(acc, out_domain, clean=True)
                if seen_basis
                else scalar_total
            )
            return self._postprocess_convolve(out)

        return Map(_conv_basis, algebra=self, extension="basis")

    def _conv_inverse(self, f: Map) -> Map:
        """Compute the convolution inverse ``f^{*(-1)}``.

        For ``ident``, returns ``self.antipode`` directly. For scalar-valued
        maps with non-zero counit-unit value, uses the universal recursive
        formula ``f^{-1}(b) = -diag(b)^{-1} sum_{r != b} c f(l) f^{-1}(r)``,
        which handles every connected graded Hopf algebra (including GL, PGL,
        NCK, MKW, and colored CEM with ``f(bullet_c) != 1``). For algebra-valued
        homomorphisms, composes ``f & self.antipode``.
        """
        if f is ident:
            return self.antipode
        fb = self.bind(f)
        unit_val = fb._eval_basis(self.unit)
        if is_scalar(unit_val):
            if is_zero(unit_val):
                raise ZeroDivisionError(f"Cannot invert map in {self.name}: f(unit) == 0.")

            def _invert_scalar(val: Any) -> Any:
                if is_zero(val):
                    raise ZeroDivisionError(
                        f"Cannot invert map in {self.name}: diagonal factor is 0."
                    )
                if type(val) is int and val in (1, -1):
                    return val
                if isinstance(val, Fraction):
                    return Fraction(1, val)
                return 1 / val

            inv_map: Map

            def _inv_scalar(b: _BasisElement) -> Any:
                b_canon = self._validate_basis_for_coalgebra(b, "map_power")
                if self._counit_basis(b_canon) == 1:
                    return _invert_scalar(fb._eval_basis(b_canon))
                cp = self._convolution_coproduct(b_canon)
                diag: Any = 0
                total: Any = 0
                for tensor, c in cp._terms.items():
                    left, right = tensor._factors  # type: ignore[attr-defined]
                    v1 = fb._eval_basis(left)
                    if is_zero(v1):
                        continue
                    if right == b_canon:
                        diag = diag + c * v1
                        continue
                    v2 = inv_map._eval_basis(right)
                    if is_zero(v2):
                        continue
                    total = total + c * v1 * v2
                return -_invert_scalar(diag) * total

            inv_map = Map(_inv_scalar, algebra=self, extension="basis")
            return inv_map

        # Algebra-valued map: f^{-1} = f o S
        return Map(
            lambda b: self._postprocess_convolve(fb(self.antipode(b))),
            algebra=self,
            extension="basis",
        )

    def map_power(self, f: Map, exponent: int) -> Map:
        """Return the integer convolution power ``f^{*exponent}`` via binary exponentiation."""
        if not isinstance(f, Map):
            raise TypeError(f"{self.name}.map_power expects a Map, got {type(f).__name__}.")
        if type(exponent) is not int:
            raise TypeError(
                f"{self.name}.map_power exponent must be an int, not {type(exponent).__name__}."
            )
        if exponent == 0:
            return self.counit
        if exponent == 1:
            return self.bind(f)
        if exponent < 0:
            base = self._conv_inverse(f)
            e = -exponent
        else:
            base = self.bind(f)
            e = exponent

        result: Map | None = None
        while e > 0:
            if e & 1:
                result = base if result is None else self.convolve(result, base)
            e >>= 1
            if e > 0:
                base = self.convolve(base, base)
        return result  # type: ignore[return-value]

    # ── Formal convolution exponential and logarithm ────────────────────

    def _degree(self, b: _BasisElement) -> int:
        """Grading degree of *b* (0 on the unit, positive elsewhere)."""
        if b == self.unit:
            return 0
        return b.nodes()

    def conv_exp(self, alpha: Map) -> Map:
        """Formal convolution exponential ``exp_*(alpha) = eps + sum_{k>=1} alpha^{*k} / k!``.

        Requires an infinitesimal character (``alpha(unit) == 0``). Terminates
        finitely on every graded basis element.
        """
        ab = self.bind(alpha)
        if not is_zero(ab._eval_basis(self.unit)):
            raise ValueError(
                f"{self.name}.conv_exp requires alpha(unit) == 0, "
                f"got {ab._eval_basis(self.unit)!r}."
            )
        powers: list[Map] = [self.counit, ab]

        def _exp_basis(b: _BasisElement) -> Any:
            b_canon = self._validate_basis_for_coalgebra(b, "conv_exp")
            deg = self._degree(b_canon)
            if deg == 0:
                return 1
            while len(powers) <= deg:
                powers.append(self.convolve(powers[-1], ab))
            total: Any = 0
            fact = 1
            for k in range(1, deg + 1):
                fact *= k
                val = powers[k]._eval_basis(b_canon)
                if not is_zero(val):
                    total = (
                        total + val * Fraction(1, fact)
                        if isinstance(val, (int, Fraction))
                        else total + val / fact
                    )
            return total

        return Map(_exp_basis, algebra=self, extension="basis")

    def conv_log(self, phi: Map) -> Map:
        """Formal convolution logarithm ``log_*(phi) = sum_{k>=1} ((-1)^{k-1}/k) (phi - eps)^{*k}``.

        Requires a normalized character (``phi(unit) == 1``). Terminates
        finitely on every graded basis element.
        """
        pb = self.bind(phi)
        uval = pb._eval_basis(self.unit)
        if uval != 1:
            raise ValueError(f"{self.name}.conv_log requires phi(unit) == 1, got {uval!r}.")
        shifted = pb - self.counit
        powers: list[Map] = [self.counit, shifted]

        def _log_basis(b: _BasisElement) -> Any:
            b_canon = self._validate_basis_for_coalgebra(b, "conv_log")
            deg = self._degree(b_canon)
            if deg == 0:
                return 0
            while len(powers) <= deg:
                powers.append(self.convolve(powers[-1], shifted))
            total: Any = 0
            for k in range(1, deg + 1):
                val = powers[k]._eval_basis(b_canon)
                if not is_zero(val):
                    sign_k = 1 if (k & 1) == 1 else -1
                    if isinstance(val, (int, Fraction)):
                        total = total + val * Fraction(sign_k, k)
                    else:
                        total = total + (sign_k * val) / k
            return total

        return Map(_log_basis, algebra=self, extension="basis")

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}: {self.name}>"


class Coaction(ABC):
    """Abstract base class for a coaction ``Delta_W: H -> A tensor H``."""

    name: str = "Coaction"
    domain: str = "ordered_forest"

    @abstractmethod
    def _coact_basis(self, b: _BasisElement) -> LinearCombination:
        """Compute the coaction on a single basis element."""

    def coact(self, x: Any) -> LinearCombination:
        """Apply the coaction linearly to a basis element or :class:`LinearCombination`."""
        if isinstance(x, _BasisElement):
            if x._domain != self.domain:
                raise TypeError(
                    f"{self.name}.coact expects domain {self.domain!r}, got {type(x).__name__}."
                )
            return self._coact_basis(_canonical_basis(x))
        if isinstance(x, LinearCombination):
            if not x._terms:
                return ZERO
            if x._domain != self.domain:
                raise TypeError(
                    f"{self.name}.coact expects domain {self.domain!r}, "
                    f"got LinearCombination of domain {x._domain!r}."
                )
            acc: dict[_BasisElement, Any] = {}
            for b, c in x._terms.items():
                _add_scaled_into(acc, self._coact_basis(b), c, "tensor")
            return LinearCombination._from_dict(acc, "tensor", clean=True)
        raise TypeError(f"{self.name}.coact got unsupported type {type(x).__name__}.")

    @abstractmethod
    def substitute(self, inner: Map, outer: Map) -> Map:
        """Compute the substituted character ``inner *_W outer``."""

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}: {self.name}>"


__all__ = [
    "Algebra",
    "Coaction",
    "Coalgebra",
    "HopfAlgebra",
]
