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

import unittest

from kauri import EMPTY_FOREST, Map, bck, cem, exact_weights, ident, mkw
from kauri import Tree as T

E = EMPTY_FOREST
trees = [
    E,
    T([]),
    T([[]]),
    T([[], []]),
    T([[[]]]),
    T([[], [], []]),
    T([[], [[]]]),
    T([[[], []]]),
    T([[[[]]]]),
]


class MapTests(unittest.TestCase):
    def test_mul_and_unbound_guard(self):
        f = Map(lambda x: x)
        g = bck.antipode
        h = f * g
        for t in trees:
            self.assertEqual(bck.counit(t), h(t))

        # Two unbound maps refuse silent BCK assumption
        with self.assertRaises(TypeError):
            _ = Map(lambda x: x) * Map(lambda x: x)

        # Cross-algebra convolution is rejected
        with self.assertRaises(TypeError):
            _ = bck.antipode * cem.antipode
        with self.assertRaises(TypeError):
            _ = bck.antipode * mkw.antipode

    def test_add_and_pointwise_sum_on_forest(self):
        f = bck.antipode
        g = -f
        for t in trees:
            self.assertEqual(0, (g + f)(t))

        # Verify pointwise sum of two multiplicative maps is truly pointwise on forests!
        m1 = bck.character(lambda x: 1 if x is E else 2)
        m2 = bck.character(lambda x: 1 if x is E else 3)
        forest = T([]) * T([])
        self.assertEqual((m1 + m2)(forest), m1(forest) + m2(forest))
        self.assertEqual((m1 + m2)(forest), 4 + 9)

    def test_inverse(self):
        f = bck.character(lambda x: 1 if x is E else x.nodes())
        g = f * (f ** (-1))
        for t in trees:
            self.assertEqual(bck.counit(t), g(t))

    def test_exact_weights(self):
        ew = bck.bind(exact_weights)
        for t in trees:
            self.assertAlmostEqual(ew(t), (ew**2)(t) / 2 ** t.nodes())
            self.assertAlmostEqual(ew(t), (ew ** (-1))(t) * (-1) ** t.nodes())

    def test_composition(self):
        S = bck.antipode
        f = bck.map(lambda x: x**2)
        for t in trees:
            self.assertEqual((f & S)(t), f(S(t)))

    def test_compose_scalar(self):
        f = Map(lambda x: x.factorial())
        for t in trees:
            self.assertEqual(f(t), (bck.counit & f)(t))

    def test_scalar_ops(self):
        m1 = ident * 2
        m2 = 2 * ident
        m3 = ident + 2
        m4 = 2 + ident
        m5 = ident - 2
        m6 = 2 - ident
        for t in trees:
            self.assertEqual(m1(t), 2 * t)
            self.assertEqual(m2(t), 2 * t)
            self.assertEqual(m3(t), 2 + t)
            self.assertEqual(m4(t), 2 + t)
            self.assertEqual(m5(t), t - 2)
            self.assertEqual(m6(t), 2 - t)

    def test_inverse_identity(self):
        a = bck.character(lambda x: 1 if x is E or x == T([]) else 0) ** (-1)
        for t in trees:
            self.assertEqual((-1) ** t.nodes(), a(t), repr(t))
