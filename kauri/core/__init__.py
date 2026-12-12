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

"""Core canonical basis types, linear combinations, and tensor algebra."""

from .basis import (
    EMPTY_FOREST,
    EMPTY_ORDERED_FOREST,
    Forest,
    OrderedForest,
    PlanarTree,
    Tensor,
    Tree,
)
from .linear import ZERO, LinearCombination, tensor_apply
from .scalars import is_one, is_scalar, is_zero

__all__ = [
    "EMPTY_FOREST",
    "EMPTY_ORDERED_FOREST",
    "ZERO",
    "Forest",
    "LinearCombination",
    "OrderedForest",
    "PlanarTree",
    "Tensor",
    "Tree",
    "is_one",
    "is_scalar",
    "is_zero",
    "tensor_apply",
]
