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

"""
Tree, Forest, ForestSum and TensorProductSum classes.

The classes `Tree`, `Forest` and `ForestSum` are immutable and hashable.
The hash is generated in such a way that two elements of the same class which are equivalent
(e.g. two different orderings of the same tree) will have the same hash.
However, this is not the case across classes. For example, for a Tree t, `hash(t)`,
`hash(t.as_forest())` and `hash(t.as_forest_sum())` are different.

The class `Tree` is totally ordered by the lexicographic ordering. If the trees have
the same structure but are colored differently, they are ordered based on color, with
the color of the highest levels of the trees being the primary ordering.

"""

from ._common import (
    _SCALAR_TYPES,
    _check_compatible,
    _coerce_to_forest,
    _is_planar_obj,
    _is_scalar,
    _is_tree_or_forest,
    validate_order,
)
from ._nonplanar import (
    EMPTY_FOREST,
    EMPTY_FOREST_SUM,
    EMPTY_TREE,
    CommutativeForest,
    Forest,
    Tree,
)
from ._planar import (
    EMPTY_ORDERED_FOREST,
    EMPTY_PLANAR_TREE,
    NoncommutativeForest,
    OrderedForest,
    PlanarTree,
)
from ._sums import (
    ZERO_FOREST_SUM,
    ForestSum,
    OrderedForestSum,
    TensorProductSum,
)

__all__ = [
    "Tree",
    "CommutativeForest",
    "Forest",
    "PlanarTree",
    "NoncommutativeForest",
    "OrderedForest",
    "ForestSum",
    "OrderedForestSum",
    "TensorProductSum",
    "EMPTY_TREE",
    "EMPTY_FOREST",
    "EMPTY_FOREST_SUM",
    "EMPTY_PLANAR_TREE",
    "EMPTY_ORDERED_FOREST",
    "ZERO_FOREST_SUM",
    "validate_order",
    "_SCALAR_TYPES",
    "_check_compatible",
    "_coerce_to_forest",
    "_is_planar_obj",
    "_is_scalar",
    "_is_tree_or_forest",
]
