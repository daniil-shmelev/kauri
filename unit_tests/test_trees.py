# Copyright 2025-2026 Daniil Shmelev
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

import math
import unittest
from fractions import Fraction

from kauri import (
    EMPTY_FOREST,
    ZERO,
    Forest,
    LinearCombination,
    Tree,
    trees_of_order,
    trees_up_to_order,
)
from kauri import Tree as T

trees = [
    EMPTY_FOREST,
    T([]),
    T([[]]),
    T([[], []]),
    T([[[]]]),
    T([[], [], []]),
    T([[], [[]]]),
    T([[[], []]]),
    T([[[[]]]]),
]


class TreeTests(unittest.TestCase):
    def test_repr(self):
        self.assertEqual(repr(T([[[]], []])), "[[[]], []]")
        self.assertEqual(repr(Forest([T([[[]], []])])), "[[[]], []]")
        self.assertEqual(repr(LinearCombination({T([[[]], []]): 1})), "[[[]], []]")
        self.assertEqual(repr(2 * T([[[]], []])), "2 * [[[]], []]")
        self.assertEqual(repr(EMPTY_FOREST), "∅")
        self.assertEqual(repr(Forest([])), "∅")
        self.assertEqual(repr(ZERO), "0")

    def test_empty_tree_disallowed(self):
        with self.assertRaises(TypeError):
            Tree(None)

    def test_add(self):
        t1 = T([]) + T([[], []])
        t2 = LinearCombination({T([]): 1, T([[], []]): 1})
        self.assertEqual(t2, t1)

        t1 = T([]) - 2 * T([[], []])
        t2 = LinearCombination({T([]): 1, T([[], []]): -2})
        self.assertEqual(t2, t1)

        t1 = 1 + T([[], []])
        t2 = LinearCombination({EMPTY_FOREST: 1, T([[], []]): 1})
        self.assertEqual(t2, t1)

        t1 = T([[], []]) + 2
        t2 = LinearCombination({T([[], []]): 1, EMPTY_FOREST: 2})
        self.assertEqual(t2, t1)

        t1 = T([[], []]) + Forest([T([]), T([[]])])
        t2 = LinearCombination({T([[], []]): 1, Forest([T([]), T([[]])]): 1})
        self.assertEqual(t2, t1)

    def test_mul(self):
        t1 = T([]) * T([[], []])
        t2 = Forest([T([]), T([[], []])])
        self.assertEqual(t2, t1)

        t1 = T([]) * EMPTY_FOREST * EMPTY_FOREST
        t2 = T([])
        self.assertEqual(t1, t2)

        t1 = T([[]]) * Forest([T([]), T([[], []])])
        t2 = Forest([T([[]]), T([]), T([[], []])])
        self.assertEqual(t1, t2)

        t1 = (T([]) - T([[]])) * T([])
        t2 = T([]) * T([]) - T([[]]) * T([])
        self.assertEqual(t1, t2)

    def test_pow_tree(self):
        t1 = T([]) ** 3
        t2 = T([]) * T([]) * T([])
        self.assertEqual(t1, t2)

        self.assertEqual(1, EMPTY_FOREST**3)
        self.assertEqual(1, T([]) ** 0)

        with self.assertRaises(ValueError):
            _ = T([]) ** -1
        with self.assertRaises(TypeError):
            _ = T([]) ** 1.5

    def test_pow_forest(self):
        t1 = Forest([T([])]) ** 3
        t2 = T([]) * T([]) * T([])
        self.assertEqual(t1, t2)

        self.assertEqual(1, EMPTY_FOREST**3)
        self.assertEqual(1, Forest([T([])]) ** 0)

        with self.assertRaises(ValueError):
            _ = Forest([T([])]) ** -1
        with self.assertRaises(TypeError):
            _ = Forest([T([])]) ** 1.5

    def test_pow_linear_combination(self):
        t1 = (T([]) - 2 * T([[]])) ** 2
        t2 = T([]) * T([]) - 4 * T([]) * T([[]]) + 4 * T([[]]) * T([[]])
        self.assertEqual(t1, t2)

        self.assertEqual(1, LinearCombination({T([]): 1}) ** 0)

        with self.assertRaises(ValueError):
            _ = LinearCombination({T([]): 1}) ** -1
        with self.assertRaises(TypeError):
            _ = LinearCombination({T([]): 1}) ** 1.5

    def test_equality(self):
        self.assertEqual(T([[], [[]]]), T([[[]], []]))
        self.assertEqual(Forest([T([[], [[]]])]), T([[[]], []]))
        self.assertEqual(T([[], [[], []]]), T([[[], []], []]))
        self.assertEqual(T([[[]], [], []]), T([[], [[]], []]))
        self.assertEqual(T([[[]], [], []]), T([[], [], [[]]]))
        self.assertEqual(
            Forest([T([[]]), T([]), T([[], []])]),
            Forest([T([]), T([[], []]), T([[]])]),
        )
        self.assertEqual(T([]) - T([[]]), -T([[]]) + T([]))
        self.assertEqual(
            LinearCombination([(T([[]]), 1), (T([]), 1), (T([]), -1)]),
            T([[]]),
        )

    def test_equality_2(self):
        self.assertEqual(2 * T([[]]) * T([]), 2 * T([]) * T([[]]))
        self.assertEqual(
            -T([]) * T([]) * T([]) + 2 * T([[]]) * T([]) - T([[], []]),
            -T([[], []]) + 2 * T([]) * T([[]]) - T([]) * T([]) * T([]),
        )

    def test_hash(self):
        self.assertEqual(hash(T([[], [[]]])), hash(T([[[]], []])))
        self.assertEqual(hash(T([[], [[], []]])), hash(T([[[], []], []])))
        self.assertEqual(hash(T([[[]], [], []])), hash(T([[], [[]], []])))
        self.assertEqual(hash(T([[[]], [], []])), hash(T([[], [], [[]]])))
        self.assertEqual(
            hash(Forest([T([[]]), T([]), T([[], []])])),
            hash(Forest([T([]), T([[], []]), T([[]])])),
        )
        self.assertEqual(hash(T([]) - T([[]])), hash(-T([[]]) + T([])))
        self.assertEqual(hash(T([[]]) + T([]) - T([])), hash(T([[]])))
        self.assertEqual(hash(T([[]])), hash(Forest([T([[]])])))

    def test_mixed_arithmetic(self):
        t1 = T([])
        t2 = T([[]])
        t3 = T([[], []])

        f1 = Forest([t1, t2])
        f2 = Forest([t3])

        self.assertEqual(f1, t1 * t2)

        s1 = LinearCombination({f1: 2, f2: -1})
        s2 = s1 + 5 * EMPTY_FOREST

        self.assertEqual(s1, 2 * f1 - t3)
        self.assertEqual(s2, 2 * f1 - t3 + 5)

    def test_nodes(self):
        nums = [0, 1, 2, 3, 3, 4, 4, 4, 4]
        for t, n in zip(trees, nums):
            self.assertEqual(n, t.nodes(), repr(t))

    def test_height(self):
        nums = [0, 1, 2, 2, 3, 2, 3, 3, 4]
        for t, n in zip(trees, nums):
            self.assertEqual(n, t.height(), repr(t))

    def test_sigma(self):
        vals = [1, 1, 1, 1, 2, 1, 2, 1, 6, 1, 2, 1, 1, 6, 2, 2, 2, 24]
        for i, t in enumerate(trees_up_to_order(5)):
            self.assertEqual(vals[i], t.sigma(), f"i = {i}")

    def test_alpha(self):
        vals = [1, 1, 2, 6, 24, 120, 720]
        for n in range(1, 8):
            self.assertEqual(vals[n - 1], sum(t.alpha() for t in trees_of_order(n)))

    def test_beta(self):
        vals = [1, 2, 9, 64, 625, 7776, 117649]
        for n in range(1, 8):
            self.assertEqual(vals[n - 1], sum(t.beta() for t in trees_of_order(n)))

    def test_factorial(self):
        factorials = [1, 1, 2, 3, 6, 4, 8, 12, 24]
        for t, f in zip(trees, factorials):
            self.assertEqual(f, t.factorial(), repr(t))

    def test_empty_forest(self):
        self.assertEqual(Forest([]), EMPTY_FOREST)
        self.assertEqual(len(EMPTY_FOREST), 0)
        self.assertTrue(EMPTY_FOREST.is_empty)
        self.assertEqual(EMPTY_FOREST.join(), T([]))

    def test_totally_ordered(self):
        last_tree = EMPTY_FOREST
        for current_tree in trees_up_to_order(5):
            if current_tree is EMPTY_FOREST:
                continue
            self.assertTrue(last_tree < current_tree, f"{last_tree!r} and {current_tree!r}")
            self.assertFalse(last_tree > current_tree, f"{last_tree!r} and {current_tree!r}")
            self.assertEqual(current_tree, current_tree)
            last_tree = current_tree


# Reference tests verified against published literature (Brouder, Hadjimichael, Faris)
bullet = T([])
chain2 = T([[]])
cherry = T([[], []])
chain3 = T([[[]]])
corolla3 = T([[], [], []])
t43 = T([[], [[]]])
b_cherry = T([[[], []]])
chain4 = T([[[[]]]])
corolla4 = T([[], [], [], []])
bullets_c2 = T([[], [], [[]]])
bullet_ch = T([[], [[], []]])
bullet_c3 = T([[], [[[]]]])
two_chain2s = T([[[]], [[]]])
b_corolla3 = T([[[], [], []]])
b_t43 = T([[[], [[]]]])
bb_cherry = T([[[[], []]]])
chain5 = T([[[[[]]]]])


class BrouderFactorialTests(unittest.TestCase):
    def test_chain2(self):
        self.assertEqual(chain2.factorial(), 2)

    def test_chain3(self):
        self.assertEqual(chain3.factorial(), 6)

    def test_chain4(self):
        self.assertEqual(chain4.factorial(), 24)

    def test_b_cherry(self):
        self.assertEqual(b_cherry.factorial(), 12)

    def test_corolla3(self):
        self.assertEqual(corolla3.factorial(), 4)


class BrouderAlphaTests(unittest.TestCase):
    def test_chain4(self):
        self.assertEqual(chain4.alpha(), 1)

    def test_b_cherry(self):
        self.assertEqual(b_cherry.alpha(), 1)

    def test_t43(self):
        self.assertEqual(t43.alpha(), 3)

    def test_corolla3(self):
        self.assertEqual(corolla3.alpha(), 1)


class BrouderSumIdentityTests(unittest.TestCase):
    def test_sum_alpha_equals_factorial(self):
        for n in range(1, 8):
            total = sum(t.alpha() for t in trees_of_order(n))
            self.assertEqual(total, math.factorial(n - 1), msg=f"n={n}")

    def test_sum_alpha_over_factorial(self):
        for n in range(1, 8):
            total = sum(Fraction(t.alpha(), t.factorial()) for t in trees_of_order(n))
            expected = Fraction(math.factorial(n - 1), 2 ** (n - 1))
            self.assertEqual(total, expected, msg=f"n={n}")

    def test_sum_alpha_times_factorial(self):
        for n in range(1, 8):
            total = sum(t.alpha() * t.factorial() for t in trees_of_order(n))
            self.assertEqual(total, n ** (n - 1), msg=f"n={n}")


class HadjimichaelDensityTests(unittest.TestCase):
    def test_all_orders_up_to_5(self):
        expected = [
            (bullet, 1),
            (chain2, 2),
            (cherry, 3),
            (chain3, 6),
            (corolla3, 4),
            (t43, 8),
            (b_cherry, 12),
            (chain4, 24),
            (corolla4, 5),
            (bullets_c2, 10),
            (bullet_ch, 15),
            (bullet_c3, 30),
            (two_chain2s, 20),
            (b_corolla3, 20),
            (b_t43, 40),
            (bb_cherry, 60),
            (chain5, 120),
        ]
        for t, val in expected:
            self.assertEqual(t.factorial(), val, msg=repr(t))


class FarisCombinatorialTests(unittest.TestCase):
    def test_sigma_order_4_and_5(self):
        expected = [
            (corolla3, 6),
            (t43, 1),
            (b_cherry, 2),
            (chain4, 1),
            (corolla4, 24),
            (bullets_c2, 2),
            (two_chain2s, 2),
            (bullet_ch, 2),
            (bullet_c3, 1),
            (b_corolla3, 6),
            (b_t43, 1),
            (bb_cherry, 2),
            (chain5, 1),
        ]
        for t, val in expected:
            self.assertEqual(t.sigma(), val, msg=repr(t))

    def test_alpha_and_beta_order_5(self):
        expected_alpha = [
            (corolla4, 1),
            (bullets_c2, 6),
            (two_chain2s, 3),
            (bullet_ch, 4),
            (bullet_c3, 4),
            (b_corolla3, 1),
            (b_t43, 3),
            (bb_cherry, 1),
            (chain5, 1),
        ]
        expected_beta = [
            (corolla4, 5),
            (bullets_c2, 60),
            (two_chain2s, 60),
            (bullet_ch, 60),
            (bullet_c3, 120),
            (b_corolla3, 20),
            (b_t43, 120),
            (bb_cherry, 60),
            (chain5, 120),
        ]
        for t, val in expected_alpha:
            self.assertEqual(t.alpha(), val, msg=repr(t))
        for t, val in expected_beta:
            self.assertEqual(t.beta(), val, msg=repr(t))
