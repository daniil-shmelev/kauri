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

import unittest

from kauri import (
    EMPTY_FOREST,
    EMPTY_ORDERED_FOREST,
    ZERO,
    Forest,
    PlanarTree,
    nck,
    oddeven,
    planar_oddeven,
    planar_trees_of_order,
    trees_of_order,
)

id_sqrt = planar_oddeven.id_sqrt
minus = planar_oddeven.minus
plus = planar_oddeven.plus


class PlanarOddEvenTests(unittest.TestCase):
    def test_id_sqrt_squared(self):
        bullet = PlanarTree([])
        self.assertEqual(id_sqrt(bullet), 0.5 * bullet)

        idsq = id_sqrt * id_sqrt
        for order in range(1, 5):
            for t in planar_trees_of_order(order):
                self.assertEqual(idsq(t), t)

    def test_plus_times_minus(self):
        pm = plus * minus
        for order in range(1, 5):
            for t in planar_trees_of_order(order):
                self.assertEqual(pm(t), t)

    def test_explicit_values(self):
        bullet = PlanarTree([])
        chain2 = PlanarTree([[]])
        self.assertEqual(minus(bullet), bullet)
        self.assertEqual(plus(bullet), ZERO)
        self.assertEqual(minus(chain2), 0.5 * (bullet * bullet))
        self.assertEqual(plus(chain2), chain2 - 0.5 * (bullet * bullet))

    def test_planar_sensitivity(self):
        left_heavy = PlanarTree([[[]], []])
        right_heavy = PlanarTree([[], [[]]])
        self.assertNotEqual(left_heavy, right_heavy)
        self.assertNotEqual(minus(left_heavy), minus(right_heavy))

    def test_counit_of_plus(self):
        for order in range(1, 4):
            for t in planar_trees_of_order(order):
                self.assertEqual(nck.counit(plus(t)), 0)


def _forget_planar(lc):
    """Map a planar LinearCombination to its non-planar counterpart."""

    def _to_np(b):
        if b is EMPTY_ORDERED_FOREST:
            return EMPTY_FOREST
        if isinstance(b, PlanarTree):
            return b.to_nonplanar_tree()
        return Forest(tuple(t.to_nonplanar_tree() for t in b.trees))

    return lc.map_basis(_to_np).simplify(tol=1e-12)


class PlanarMatchesNonPlanarTests(unittest.TestCase):
    """Up to order 3, planar and non-planar trees are in bijection and odd-even agrees."""

    def test_matches_orders_1_to_3(self):
        for order in (1, 2, 3):
            np_trees = sorted(trees_of_order(order))
            p_trees = sorted(planar_trees_of_order(order))
            self.assertEqual(len(np_trees), len(p_trees))
            for np_t, p_t in zip(np_trees, p_trees):
                self.assertEqual(p_t.to_nonplanar_tree(), np_t)
                self.assertEqual(
                    _forget_planar(minus(p_t)), oddeven.minus(np_t).simplify(tol=1e-12)
                )
                self.assertEqual(_forget_planar(plus(p_t)), oddeven.plus(np_t).simplify(tol=1e-12))
