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

"""
Runtime-checkable protocols for tree, forest, and forest-sum types.

Both the non-planar (Tree/Forest/ForestSum) and planar
(PlanarTree/OrderedForest) types satisfy these
structurally, enabling generic algebra code to work with either family.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class TreeLike(Protocol):
    list_repr: Any
    unlabelled_repr: Any

    def nodes(self) -> int: ...

    def as_forest(self) -> ForestLike: ...

    def as_forest_sum(self) -> ForestSumLike: ...


@runtime_checkable
class ForestLike(Protocol):
    tree_list: tuple

    def simplify(self) -> ForestLike: ...

    def as_forest_sum(self) -> ForestSumLike: ...


@runtime_checkable
class ForestSumLike(Protocol):
    term_list: tuple

    def simplify(self) -> ForestSumLike: ...
