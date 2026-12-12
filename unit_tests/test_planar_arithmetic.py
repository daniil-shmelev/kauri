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

from kauri import EMPTY_ORDERED_FOREST, ZERO, LinearCombination, OrderedForest, PlanarTree


class PlanarTreeArithmeticTests(unittest.TestCase):
    def setUp(self):
        self.bullet = PlanarTree([])
        self.chain2 = PlanarTree([[]])
        self.cherry = PlanarTree([[], []])
        self.left_heavy = PlanarTree([[[]], []])
        self.right_heavy = PlanarTree([[], [[]]])

    def test_scalar_mul(self):
        result = 2 * self.bullet
        self.assertIsInstance(result, LinearCombination)

    def test_scalar_rmul(self):
        result = self.bullet * 3
        self.assertIsInstance(result, LinearCombination)
        self.assertEqual(result, 3 * self.bullet)

    def test_tree_mul_produces_ordered_forest(self):
        result = self.bullet * self.chain2
        self.assertIsInstance(result, OrderedForest)

    def test_tree_mul_noncommutative(self):
        left = self.bullet * self.chain2
        right = self.chain2 * self.bullet
        self.assertNotEqual(left, right)

    def test_tree_mul_ordered_forest(self):
        of = OrderedForest((self.chain2,))
        self.assertEqual(self.bullet * of, OrderedForest((self.bullet, self.chain2)))
        self.assertEqual(of * self.bullet, OrderedForest((self.chain2, self.bullet)))

    def test_tree_mul_linear_combination(self):
        lc = LinearCombination({self.chain2: 1})
        result = self.bullet * lc
        self.assertIsInstance(result, LinearCombination)
        self.assertEqual(result, OrderedForest((self.bullet, self.chain2)))

    def test_pow(self):
        self.assertEqual(self.bullet**0, EMPTY_ORDERED_FOREST)
        self.assertEqual(self.bullet**1, self.bullet)
        self.assertEqual(self.bullet**3, OrderedForest((self.bullet, self.bullet, self.bullet)))

    def test_add_sub_neg(self):
        self.assertIsInstance(self.bullet + self.chain2, LinearCombination)
        self.assertIsInstance(self.bullet + 5, LinearCombination)
        self.assertEqual(self.bullet - self.chain2, self.bullet + (-self.chain2))
        self.assertEqual(self.bullet + (-self.bullet), ZERO)

    def test_sign(self):
        self.assertEqual(self.bullet.sign(), -self.bullet)
        self.assertEqual(self.chain2.sign(), self.chain2)

    def test_equality(self):
        self.assertEqual(self.bullet, PlanarTree([]))
        self.assertNotEqual(self.bullet, self.chain2)
        self.assertEqual(self.bullet, OrderedForest((self.bullet,)))
        self.assertEqual(self.bullet, LinearCombination({self.bullet: 1}))


class OrderedForestArithmeticTests(unittest.TestCase):
    def setUp(self):
        self.bullet = PlanarTree([])
        self.chain2 = PlanarTree([[]])
        self.of = OrderedForest((self.bullet, self.chain2))

    def test_pow(self):
        self.assertEqual(self.of**0, EMPTY_ORDERED_FOREST)
        self.assertEqual(
            self.of**2, OrderedForest((self.bullet, self.chain2, self.bullet, self.chain2))
        )

    def test_add_sub_neg(self):
        self.assertIsInstance(self.of + self.bullet, LinearCombination)
        self.assertIsInstance(self.of + self.of, LinearCombination)
        self.assertEqual(self.of - self.of, ZERO)
        self.assertEqual(self.of + (-self.of), ZERO)

    def test_equality(self):
        self.assertEqual(self.of, OrderedForest((self.bullet, self.chain2)))
        self.assertNotEqual(self.of, OrderedForest((self.chain2, self.bullet)))
        self.assertEqual(OrderedForest((self.bullet,)), self.bullet)
        self.assertEqual(self.of, LinearCombination({self.of: 1}))

    def test_sign(self):
        self.assertEqual(self.of.sign(), -self.of)

    def test_join(self):
        self.assertEqual(self.of.join(), PlanarTree([[], [[]]]))
        t = PlanarTree([[], [[]]])
        self.assertEqual(t.unjoin().join(), t)


class LinearCombinationPlanarInteropTests(unittest.TestCase):
    def setUp(self):
        self.bullet = PlanarTree([])
        self.chain2 = PlanarTree([[]])
        self.lc = LinearCombination({self.bullet: 1})

    def test_mul_preserves_order(self):
        left = self.lc * self.chain2
        right = self.chain2 * self.lc
        self.assertIsInstance(left, LinearCombination)
        self.assertIsInstance(right, LinearCombination)
        self.assertNotEqual(left, right)

    def test_add_and_eq(self):
        self.assertIsInstance(self.lc + self.chain2, LinearCombination)
        self.assertEqual(self.lc, self.bullet)
        self.assertEqual(self.lc, OrderedForest((self.bullet,)))

    def test_order_sensitivity(self):
        left = PlanarTree([[], [[]]]) * PlanarTree([])
        right = PlanarTree([]) * PlanarTree([[], [[]]])
        self.assertNotEqual(left, right)
