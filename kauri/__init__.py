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

"""Algebraic manipulation of rooted trees for B-series, Hopf algebras, and Runge-Kutta schemes."""

__version__ = "3.0.0"

__all__ = [
    # Core basis & linear algebra (Layers 1-2)
    "Tree",
    "PlanarTree",
    "Forest",
    "OrderedForest",
    "Tensor",
    "LinearCombination",
    "EMPTY_FOREST",
    "EMPTY_ORDERED_FOREST",
    "ZERO",
    "tensor_apply",
    # Hopf framework & algebras (Layer 3)
    "Algebra",
    "Coalgebra",
    "HopfAlgebra",
    "Coaction",
    "Map",
    "TensorMap",
    "bck",
    "cem",
    "gl",
    "mkw",
    "nck",
    "pgl",
    "lb_substitution",
    "ident",
    "sign",
    "exact_weights",
    "omega",
    # Tree & forest enumeration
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
    "to_svg",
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
    # Odd-even decompositions
    "oddeven",
    "planar_oddeven",
    "id_sqrt",
    "minus",
    "plus",
]

import kauri.oddeven as oddeven
import kauri.planar_oddeven as planar_oddeven

from .bseries import BSeries, elementary_differential
from .cf import CFMethod, ReusedStageCFMethod
from .cf_methods import cfree_rk3, cfree_rk4, lie_euler, lie_midpoint
from .core import (
    EMPTY_FOREST,
    EMPTY_ORDERED_FOREST,
    ZERO,
    Forest,
    LinearCombination,
    OrderedForest,
    PlanarTree,
    Tensor,
    Tree,
    tensor_apply,
)
from .display import display, to_svg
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
from .hopf import (
    Algebra,
    Coaction,
    Coalgebra,
    HopfAlgebra,
    Map,
    TensorMap,
    bck,
    cem,
    exact_weights,
    gl,
    ident,
    lb_substitution,
    mkw,
    nck,
    omega,
    pgl,
    sign,
)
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
