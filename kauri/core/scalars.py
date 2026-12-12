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

"""Fast concrete-type scalar predicates and ring helpers."""

from __future__ import annotations

import numbers
import sys
from fractions import Fraction
from typing import Any

# Concrete built-in scalar types checked via O(1) exact-type lookup (excludes bool).
_FAST_SCALAR_TYPES = frozenset((int, float, Fraction, complex))

# Forward-bound base class for algebraic elements (set by kauri.core.basis).
_ALGEBRA_ELEMENT_TYPE: type = type(None)


def _register_algebra_element_base(cls: type) -> None:
    global _ALGEBRA_ELEMENT_TYPE
    _ALGEBRA_ELEMENT_TYPE = cls


def is_scalar(x: Any) -> bool:
    """Return True if *x* is a numeric or symbolic scalar (excluding bool)."""
    t = type(x)
    if t in _FAST_SCALAR_TYPES:
        return True
    if t is bool or isinstance(x, _ALGEBRA_ELEMENT_TYPE):
        return False
    if isinstance(x, numbers.Number):
        return not isinstance(x, bool)
    np = sys.modules.get("numpy")
    if np is not None and isinstance(x, np.number):
        return True
    sp = sys.modules.get("sympy")
    if sp is not None and isinstance(x, sp.Expr):
        return True
    return False


def is_zero(c: Any, tol: float | None = None) -> bool:
    """Return True if scalar *c* equals zero (optionally within float *tol*)."""
    t = type(c)
    if t is int:
        return c == 0
    if t is float:
        return c == 0.0 if tol is None else abs(c) <= tol
    if t is Fraction:
        return c.numerator == 0 if tol is None else abs(c) <= tol
    if tol is not None:
        try:
            return bool(abs(c) <= tol)
        except TypeError:
            pass
    try:
        return bool(c == 0)
    except TypeError:
        return False


def is_one(c: Any) -> bool:
    """Return True if scalar *c* equals 1."""
    t = type(c)
    if t is int:
        return c == 1
    if t is float:
        return c == 1.0
    if t is Fraction:
        return c.numerator == 1 and c.denominator == 1
    try:
        return bool(c == 1)
    except TypeError:
        return False
