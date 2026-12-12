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

"""Stress tests for associative composition of MKW characters."""

import random
import unittest
from fractions import Fraction as F

from kauri import (
    EMPTY_ORDERED_FOREST,
    cfree_rk3,
    cfree_rk4,
    lie_euler,
    lie_midpoint,
    mkw,
    planar_trees_up_to_order,
)


def _random_tree_char(seed: int, max_order: int = 5):
    rng = random.Random(seed)
    values = {EMPTY_ORDERED_FOREST: F(1)}
    for t in planar_trees_up_to_order(max_order):
        if t not in values:
            values[t] = F(rng.randint(-50, 50), 1)
    return mkw.character(values.__getitem__)


class RandomAssociativityTests(unittest.TestCase):
    def _check_associativity(self, f, g, h, max_order: int):
        fg_h = (f * g) * h
        f_gh = f * (g * h)
        for t in planar_trees_up_to_order(max_order):
            self.assertEqual(fg_h(t), f_gh(t), msg=f"Associativity failed at {t!r}")

    def test_associativity_random_seeds(self):
        for seed in (0, 42, 100):
            f = _random_tree_char(seed)
            g = _random_tree_char(seed + 1)
            h = _random_tree_char(seed + 2)
            self._check_associativity(f, g, h, max_order=5)


class CFMethodCompositionTests(unittest.TestCase):
    def test_three_fold_cf_composition_associates(self):
        a = lie_euler.lb_character()
        b = lie_midpoint.lb_character()
        c = cfree_rk3.lb_character()
        ab_c = (a * b) * c
        a_bc = a * (b * c)
        for t in planar_trees_up_to_order(5):
            self.assertAlmostEqual(ab_c(t), a_bc(t), places=10, msg=repr(t))

    def test_four_fold_cf_composition_associates(self):
        a = lie_euler.lb_character()
        b = lie_midpoint.lb_character()
        c = cfree_rk3.lb_character()
        d = cfree_rk4.lb_character()
        left = ((a * b) * c) * d
        mid = (a * b) * (c * d)
        right = a * (b * (c * d))
        for t in planar_trees_up_to_order(5):
            self.assertAlmostEqual(left(t), mid(t), places=10, msg=repr(t))
            self.assertAlmostEqual(mid(t), right(t), places=10, msg=repr(t))

    def test_counit_is_left_and_right_identity(self):
        alpha = cfree_rk3.lb_character()
        left = mkw.counit * alpha
        right = alpha * mkw.counit
        for t in planar_trees_up_to_order(5):
            self.assertAlmostEqual(left(t), alpha(t), places=10)
            self.assertAlmostEqual(right(t), alpha(t), places=10)

    def test_convolution_inverse(self):
        alpha = cfree_rk3.lb_character()
        composed = (alpha ** (-1)) * alpha
        for t in planar_trees_up_to_order(4):
            expected = 1 if t is EMPTY_ORDERED_FOREST else 0
            self.assertAlmostEqual(composed(t), expected, places=10, msg=repr(t))
