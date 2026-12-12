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

from kauri import EMPTY_FOREST, Forest, LinearCombination, Map, bck, exact_weights, ident, sign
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


class BCKTests(unittest.TestCase):
    def test_coproduct(self):
        trees_ = [T([]), T([[]]), T([[], []]), T([[[]]])]
        true_coproducts_ = [
            T([]) @ E + E @ T([]),
            T([[]]) @ E + E @ T([[]]) + T([]) @ T([]),
            T([[], []]) @ E + E @ T([[], []]) + 2 * (T([]) @ T([[]])) + (T([]) * T([])) @ T([]),
            T([[[]]]) @ E + E @ T([[[]]]) + T([[]]) @ T([]) + T([]) @ T([[]]),
        ]
        for t, c in zip(trees_, true_coproducts_):
            self.assertEqual(c, bck.coproduct(t))

    def test_coproduct_forest_and_sum(self):
        f = T([]) * T([[]])
        self.assertEqual(bck.coproduct(f), bck.coproduct(T([])) * bck.coproduct(T([[]])))
        lc = 2 * T([]) - T([[]])
        self.assertEqual(bck.coproduct(lc), 2 * bck.coproduct(T([])) - bck.coproduct(T([[]])))

    def test_antipode(self):
        antipodes = [
            E,
            -T([]),
            T([]) * T([]) - T([[]]),
            -T([]) * T([]) * T([]) + 2 * T([[]]) * T([]) - T([[], []]),
            -T([]) * T([]) * T([]) + 2 * T([[]]) * T([]) - T([[[]]]),
            T([]) * T([]) * T([]) * T([])
            - 3 * T([[]]) * T([]) * T([])
            + 3 * T([[], []]) * T([])
            - T([[], [], []]),
            T([]) * T([]) * T([]) * T([])
            - 3 * T([[]]) * T([]) * T([])
            + T([[], []]) * T([])
            + T([[]]) * T([[]])
            + T([[[]]]) * T([])
            - T([[], [[]]]),
        ]

        for t, s in zip(trees[:7], antipodes):
            self.assertEqual(s, bck.antipode(t), repr(t))
            if isinstance(t, T):
                self.assertEqual(s, bck.antipode(Forest([t])), f"{t!r} Forest")
            self.assertEqual(s, bck.antipode(LinearCombination({t: 1})), f"{t!r} LC")

    def test_antipode_property(self):
        m1 = bck.antipode * ident
        m2 = ident * bck.antipode
        for t in trees:
            self.assertEqual(bck.counit(t), m1(t))
            self.assertEqual(bck.counit(t), m2(t))

    def test_antipode_squared(self):
        f = bck.antipode
        g = f & f
        for t in trees:
            self.assertEqual(t, g(t))

    def test_antipode_squared_2(self):
        f = bck.antipode
        g = f & f
        for t in trees[1:]:
            self.assertEqual(0, ((bck.bind(ident) - g) ** t.nodes())(t))

    def test_antipode_squared_3(self):
        f = bck.antipode
        g = f & f
        h = Map(lambda x: ((bck.bind(ident) - g) ** (x.nodes() - 1))(x), algebra=bck)
        m = (bck.bind(ident) + f) & h
        for t in trees[1:]:
            self.assertEqual(0, m(t))

    def test_exact_weights(self):
        ew = bck.bind(exact_weights)
        m1 = ew**2
        m2 = Map(lambda x: m1(x) / 2 ** x.nodes())
        m3 = ew ** (-1)
        m4 = Map(lambda x: m3(x) * (-1) ** x.nodes())
        for t in trees:
            self.assertAlmostEqual(ew(t), m2(t))
            self.assertAlmostEqual(ew(t), m4(t))

    def test_adjoint_flow(self):
        for t in trees:
            self.assertAlmostEqual(exact_weights(t), exact_weights(sign(bck.antipode(t))))

    def test_apply_power(self):
        S = bck.antipode
        m1 = (S * S) * S
        m2 = S**3
        for t in trees:
            self.assertEqual(m1(t), m2(t))

    def test_apply_negative_power(self):
        func_ = bck.map(lambda x: x**2)
        m = (func_**3) * (func_ ** (-3))
        for t in trees:
            self.assertEqual(bck.counit(t), m(t))

    def test_apply_negative_power_scalar(self):
        func_ = bck.character(lambda x: 1 if x is E else x.nodes())
        m = (func_**3) * (func_ ** (-3))
        for t in trees:
            self.assertEqual(bck.counit(t), m(t))

    def test_type_error(self):
        with self.assertRaises(TypeError):
            bck.coproduct("s")
        with self.assertRaises(TypeError):
            bck.antipode("s")
        with self.assertRaises(TypeError):
            bck.counit("s")

    def test_coproduct_order_4_trident(self):
        expected = (
            T([[], [], []]) @ E
            + E @ T([[], [], []])
            + 3 * (T([]) @ T([[], []]))
            + 3 * ((T([]) * T([])) @ T([[]]))
            + (T([]) * T([]) * T([])) @ T([])
        )
        self.assertEqual(expected, bck.coproduct(T([[], [], []])))

    def test_coproduct_order_4_asymmetric(self):
        expected = (
            T([[], [[]]]) @ E
            + E @ T([[], [[]]])
            + T([]) @ T([[[]]])
            + T([]) @ T([[], []])
            + T([[]]) @ T([[]])
            + (T([]) * T([[]])) @ T([])
            + (T([]) * T([])) @ T([[]])
        )
        self.assertEqual(expected, bck.coproduct(T([[], [[]]])))

    def test_coproduct_order_4_cherry(self):
        expected = (
            T([[[], []]]) @ E
            + E @ T([[[], []]])
            + T([[], []]) @ T([])
            + 2 * (T([]) @ T([[[]]]))
            + (T([]) * T([])) @ T([[]])
        )
        self.assertEqual(expected, bck.coproduct(T([[[], []]])))

    def test_coproduct_order_4_tall_ladder(self):
        expected = (
            T([[[[]]]]) @ E
            + T([[[]]]) @ T([])
            + T([[]]) @ T([[]])
            + T([]) @ T([[[]]])
            + E @ T([[[[]]]])
        )
        self.assertEqual(expected, bck.coproduct(T([[[[]]]])))

    def test_ladder_coproduct(self):
        ladders = [E, T([]), T([[]]), T([[[]]]), T([[[[]]]])]
        for n in range(1, len(ladders)):
            expected = sum((ladders[i] @ ladders[n - i] for i in range(n + 1)), 0)
            self.assertEqual(expected, bck.coproduct(ladders[n]), msg=f"Ladder l_{n}")

    def test_antipode_foissy_order_3_and_4(self):
        self.assertEqual(
            T([]) ** 4 - 3 * T([[]]) * T([]) * T([]) + 3 * T([[], []]) * T([]) - T([[], [], []]),
            bck.antipode(T([[], [], []])),
        )
        self.assertEqual(-T([[], []]) + 2 * T([[]]) * T([]) - T([]) ** 3, bck.antipode(T([[], []])))
        self.assertEqual(-T([[[]]]) + 2 * T([[]]) * T([]) - T([]) ** 3, bck.antipode(T([[[]]])))


# Reference tables from Brouder (2000) and Figueroa & Gracia-Bondia (2001)
bullet = T([])
chain2 = T([[]])
chain3 = T([[[]]])
cherry = T([[], []])
chain4 = T([[[[]]]])
b_cherry = T([[[], []]])
t43 = T([[], [[]]])
corolla3 = T([[], [], []])
two_chain2s = T([[[]], [[]]])


class BrouderCoproductTests(unittest.TestCase):
    def test_all_brouder_coproducts(self):
        cases = [
            (bullet, bullet @ E + E @ bullet),
            (chain2, chain2 @ E + E @ chain2 + bullet @ bullet),
            (chain3, chain3 @ E + E @ chain3 + chain2 @ bullet + bullet @ chain2),
            (
                cherry,
                cherry @ E + E @ cherry + (bullet * bullet) @ bullet + 2 * (bullet @ chain2),
            ),
            (
                chain4,
                chain4 @ E + E @ chain4 + bullet @ chain3 + chain3 @ bullet + chain2 @ chain2,
            ),
            (
                b_cherry,
                b_cherry @ E
                + E @ b_cherry
                + 2 * (bullet @ chain3)
                + cherry @ bullet
                + (bullet * bullet) @ chain2,
            ),
            (
                t43,
                t43 @ E
                + E @ t43
                + bullet @ chain3
                + bullet @ cherry
                + chain2 @ chain2
                + (bullet * bullet) @ chain2
                + (bullet * chain2) @ bullet,
            ),
            (
                corolla3,
                corolla3 @ E
                + E @ corolla3
                + 3 * (bullet @ cherry)
                + 3 * ((bullet * bullet) @ chain2)
                + (bullet**3) @ bullet,
            ),
        ]
        for tree, expected in cases:
            self.assertEqual(bck.coproduct(tree), expected, msg=repr(tree))


class BrouderAndFigueroaAntipodeTests(unittest.TestCase):
    def test_brouder_antipodes(self):
        cases = [
            (bullet, -bullet),
            (chain2, -chain2 + bullet**2),
            (chain3, -chain3 + 2 * bullet * chain2 - bullet**3),
            (cherry, -cherry + 2 * bullet * chain2 - bullet**3),
            (
                chain4,
                -chain4 + 2 * bullet * chain3 + chain2**2 - 3 * bullet**2 * chain2 + bullet**4,
            ),
            (
                b_cherry,
                -b_cherry
                + 2 * bullet * chain3
                + bullet * cherry
                - 3 * bullet**2 * chain2
                + bullet**4,
            ),
            (
                t43,
                -t43
                + bullet * chain3
                + bullet * cherry
                + chain2**2
                - 3 * bullet**2 * chain2
                + bullet**4,
            ),
            (corolla3, -corolla3 + 3 * bullet * cherry - 3 * bullet**2 * chain2 + bullet**4),
        ]
        for tree, expected in cases:
            self.assertEqual(bck.antipode(tree), expected, msg=repr(tree))

    def test_figueroa_two_chain2s_antipode(self):
        expected = (
            -two_chain2s
            + 2 * bullet * t43
            + 2 * chain2 * chain3
            - bullet**2 * cherry
            - 3 * bullet * chain2**2
            - 2 * bullet**2 * chain3
            + 4 * bullet**3 * chain2
            - bullet**5
        )
        res = bck.antipode(two_chain2s)
        self.assertEqual(res, expected)
        self.assertEqual(len(res), 8)
