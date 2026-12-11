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
Algebraic manipulation of rooted trees for the analysis of B-series and Runge-Kutta schemes.
"""

__version__ = "2.3.0"

__all__ = [
    # Core types
    "Tree",
    "Forest",
    "CommutativeForest",
    "NoncommutativeForest",
    "PlanarTree",
    "OrderedForest",
    "EMPTY_PLANAR_TREE",
    "ForestSum",
    "TensorProductSum",
    "EMPTY_TREE",
    "EMPTY_FOREST",
    "EMPTY_ORDERED_FOREST",
    "EMPTY_FOREST_SUM",
    "ZERO_FOREST_SUM",
    # Maps
    "Map",
    "ident",
    "sign",
    "exact_weights",
    "omega",
    # Tree generation
    "trees_of_order",
    "trees_up_to_order",
    "colored_trees_of_order",
    "colored_trees_up_to_order",
    "colored_trees",
    "colored_tree_to_idx",
    "idx_to_colored_tree",
    "canonical_to_recursive_permutation",
    "recursive_to_canonical_permutation",
    "planar_trees_of_order",
    "planar_trees_up_to_order",
    "colored_planar_trees_of_order",
    "colored_planar_trees_up_to_order",
    "colored_planar_tree_to_idx",
    "idx_to_colored_planar_tree",
    "ordered_forests_of_order",
    "ordered_forests_up_to_order",
    "colored_ordered_forests_of_order",
    "colored_ordered_forests_up_to_order",
    "colored_ordered_forests",
    "colored_ordered_forest_to_idx",
    "idx_to_colored_ordered_forest",
    "planar_canonical_to_recursive_permutation",
    "planar_recursive_to_canonical_permutation",
    # Display
    "display",
    # Runge-Kutta
    "RK",
    "rk_symbolic_weight",
    "rk_order_cond",
    "euler",
    "heun_rk2",
    "midpoint",
    "kutta_rk3",
    "heun_rk3",
    "ralston_rk3",
    "rk4",
    "ralston_rk4",
    "nystrom_rk5",
    "backward_euler",
    "implicit_midpoint",
    "crank_nicolson",
    "gauss6",
    "radau_iia",
    "lobatto6",
    "EES25",
    "EES27",
    # B-series
    "BSeries",
    "elementary_differential",
    # Commutator-free methods
    "CFMethod",
    "ReusedStageCFMethod",
    "lie_euler",
    "lie_midpoint",
    "cfree_rk3",
    "cfree_rk4",
    # Odd-even decomposition
    "id_sqrt",
    "minus",
    "plus",
    # Submodules
    "bck",
    "cem",
    "gl",
    "mkw",
    "nck",
    "pgl",
    "lb_substitution",
    "oddeven",
    "planar_oddeven",
]

from . import bck, cem, gl, lb_substitution, mkw, nck, oddeven, pgl, planar_oddeven
from .bseries import BSeries, elementary_differential
from .cf import CFMethod, ReusedStageCFMethod
from .cf_methods import cfree_rk3, cfree_rk4, lie_euler, lie_midpoint
from .display import display
from .gentrees import (
    canonical_to_recursive_permutation,
    colored_ordered_forest_to_idx,
    colored_ordered_forests,
    colored_ordered_forests_of_order,
    colored_ordered_forests_up_to_order,
    colored_planar_tree_to_idx,
    colored_planar_trees_of_order,
    colored_planar_trees_up_to_order,
    colored_tree_to_idx,
    colored_trees,
    colored_trees_of_order,
    colored_trees_up_to_order,
    idx_to_colored_ordered_forest,
    idx_to_colored_planar_tree,
    idx_to_colored_tree,
    ordered_forests_of_order,
    ordered_forests_up_to_order,
    planar_canonical_to_recursive_permutation,
    planar_recursive_to_canonical_permutation,
    planar_trees_of_order,
    planar_trees_up_to_order,
    recursive_to_canonical_permutation,
    trees_of_order,
    trees_up_to_order,
)
from .maps import Map, exact_weights, ident, omega, sign
from .oddeven import id_sqrt, minus, plus
from .rk import RK, rk_order_cond, rk_symbolic_weight
from .rk_methods import (
    EES25,
    EES27,
    backward_euler,
    crank_nicolson,
    euler,
    gauss6,
    heun_rk2,
    heun_rk3,
    implicit_midpoint,
    kutta_rk3,
    lobatto6,
    midpoint,
    nystrom_rk5,
    radau_iia,
    ralston_rk3,
    ralston_rk4,
    rk4,
)
from .trees import (
    EMPTY_FOREST,
    EMPTY_FOREST_SUM,
    EMPTY_ORDERED_FOREST,
    EMPTY_PLANAR_TREE,
    EMPTY_TREE,
    ZERO_FOREST_SUM,
    CommutativeForest,
    Forest,
    ForestSum,
    NoncommutativeForest,
    OrderedForest,
    PlanarTree,
    TensorProductSum,
    Tree,
)
