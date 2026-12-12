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

"""Hopf algebras, coactions, and algebra-bound maps on rooted trees."""

from ..core.basis import EMPTY_FOREST, Tree
from .algebra import Algebra, Coaction, Coalgebra, HopfAlgebra
from .bck import BCKHopfAlgebra, bck
from .cem import CEMHopfAlgebra, cem
from .gl import GLHopfAlgebra, gl
from .lb_substitution import (
    LBSubstitutionCoaction,
    delta_w_terms,
    frozen_exponential_character,
    lb_substitution,
    substitute,
)
from .maps import Map, TensorMap, exact_weights, ident, sign, sign_factor
from .mkw import MKWHopfAlgebra, mkw
from .nck import NCKHopfAlgebra, nck
from .pgl import PGLHopfAlgebra, pgl

_BULLET = Tree._make_canonical((), 0)
omega = cem.log(Map(lambda x: 1 if (x is EMPTY_FOREST or x == _BULLET) else 0))
"""Modified vector field coefficients of explicit Euler: ``log_CEM(delta_empty + delta_bullet)``."""

__all__ = [
    "Algebra",
    "BCKHopfAlgebra",
    "CEMHopfAlgebra",
    "Coaction",
    "Coalgebra",
    "GLHopfAlgebra",
    "HopfAlgebra",
    "LBSubstitutionCoaction",
    "MKWHopfAlgebra",
    "Map",
    "NCKHopfAlgebra",
    "PGLHopfAlgebra",
    "TensorMap",
    "bck",
    "cem",
    "delta_w_terms",
    "exact_weights",
    "frozen_exponential_character",
    "gl",
    "ident",
    "lb_substitution",
    "mkw",
    "nck",
    "omega",
    "pgl",
    "sign",
    "sign_factor",
    "substitute",
]
