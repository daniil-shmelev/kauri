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
from fractions import Fraction
from math import comb

from kauri import EMPTY_FOREST, Map, Tree, bck, cem, colored_trees_up_to_order, gl, ident, omega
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


class CEMTests(unittest.TestCase):
    def test_coproduct(self):
        trees_ = [T([]), T([[]]), T([[[]]]), T([[[[]]]]), T([[[[[]]]]]), T([[], [], []])]
        true_coproducts_ = [
            T([]) @ T([]),
            T([[]]) @ T([]) + T([]) @ T([[]]),
            T([[[]]]) @ T([]) + T([]) @ T([[[]]]) + 2 * (T([[]]) @ T([[]])),
            T([[[[]]]]) @ T([])
            + T([]) @ T([[[[]]]])
            + 2 * (T([[[]]]) @ T([[]]))
            + 3 * (T([[]]) @ T([[[]]]))
            + (T([[]]) * T([[]])) @ T([[]]),
            T([[[[[]]]]]) @ T([])
            + T([]) @ T([[[[[]]]]])
            + 2 * (T([[[[]]]]) @ T([[]]))
            + 3 * (T([[[]]]) @ T([[[]]]))
            + 4 * (T([[]]) @ T([[[[]]]]))
            + 3 * ((T([[]]) * T([[]])) @ T([[[]]]))
            + 2 * ((T([[[]]]) * T([[]])) @ T([[]])),
            T([[], [], []]) @ T([])
            + T([]) @ T([[], [], []])
            + 3 * (T([[], []]) @ T([[]]))
            + 3 * (T([[]]) @ T([[], []])),
        ]
        for t, c in zip(trees_, true_coproducts_):
            self.assertEqual(c, cem.coproduct(t), msg=repr(t))

    def test_antipode(self):
        trees_ = [T([]), T([[]]), T([[], []]), T([[[]]])]
        antipodes_ = [
            T([]),
            -T([[]]),
            -T([[], []]) + 2 * T([[]]) ** 2,
            -T([[[]]]) + 2 * T([[]]) ** 2,
        ]
        for t, a in zip(trees_, antipodes_):
            self.assertEqual(a, cem.antipode(t))

    def test_antipode_property(self):
        m1 = cem.antipode * ident
        m2 = ident * cem.antipode
        for t in trees[1:]:
            self.assertEqual(cem.counit(t) * T([]), m1(t), repr(t))
            self.assertEqual(cem.counit(t) * T([]), m2(t), repr(t))

    def test_antipode_squared(self):
        f = cem.antipode
        g = f & f
        for t in trees[1:]:
            self.assertEqual(t, g(t))

    def test_antipode_squared_higher(self):
        f = cem.antipode
        g = f & f
        id_cem = cem.bind(ident)
        for t in trees[1:]:
            self.assertEqual(0, ((id_cem - g) ** t.nodes())(t))
        h = Map(lambda x: ((id_cem - g) ** (x.nodes() - 1))(x), algebra=cem)
        m = (id_cem + f) & h
        for t in trees[2:]:
            self.assertEqual(0, m(t))

    def test_substitution_relations(self):
        b = cem.character(lambda x: x.nodes())
        b1 = cem.character(lambda x: x.nodes() ** 2)
        b2 = cem.character(lambda x: x.factorial() - 1 if x != Tree([]) else 1)

        a = bck.character(lambda x: x.nodes() + 1)
        a1 = bck.character(lambda x: x.nodes() ** 2 + 1)
        a2 = bck.character(lambda x: x.factorial())

        m1 = cem.convolve(cem.convolve(b1, b2), a)
        m2 = cem.convolve(b1, cem.convolve(b2, a))

        m3 = cem.convolve(b, a1 * a2)
        m4 = bck.convolve(cem.convolve(b, a1), cem.convolve(b, a2))

        m5 = bck.map_power(cem.convolve(b, a), -1)
        m6 = cem.convolve(b, a ** (-1))

        for t in trees[1:]:
            self.assertAlmostEqual(m1(t), m2(t), msg=repr(t))
            self.assertAlmostEqual(m3(t), m4(t), msg=repr(t))
            self.assertAlmostEqual(m5(t), m6(t), msg=repr(t))

    def test_omega(self):
        omegas_ = [1, -1 / 2, 1 / 6, 1 / 3, 0, -1 / 12, -1 / 6, -1 / 4]
        for i, t in enumerate(trees[1:]):
            self.assertAlmostEqual(omegas_[i], omega(t))

    def test_log_exp(self):
        m1 = cem.character(lambda x: x.factorial())
        m2 = cem.log(cem.exp(m1))
        m3 = cem.exp(cem.log(m1))
        for t in trees:
            self.assertAlmostEqual(m1(t), m2(t))
            self.assertAlmostEqual(m1(t), m3(t))

    def test_type_error(self):
        with self.assertRaises(TypeError):
            cem.coproduct("s")
        with self.assertRaises(TypeError):
            cem.antipode("s")
        with self.assertRaises(TypeError):
            cem.counit("s")

    def test_coproduct_chv_order_3_fork(self):
        expected = T([[], []]) @ T([]) + T([]) @ T([[], []]) + 2 * (T([[]]) @ T([[]]))
        self.assertEqual(expected, cem.coproduct(T([[], []])))

    def test_substitution_explicit(self):
        a = cem.character(lambda x: 0 if x is E else x.nodes())
        b = cem.character(lambda x: 0 if x is E else x.factorial())

        dot = T([])
        line = T([[]])
        fork = T([[], []])

        self.assertAlmostEqual((b * a)(dot), a(dot) * b(dot))
        self.assertAlmostEqual((b * a)(line), a(dot) * b(line) + a(line) * b(dot) ** 2)
        self.assertAlmostEqual(
            (b * a)(fork), a(dot) * b(fork) + 2 * a(line) * b(dot) * b(line) + a(fork) * b(dot) ** 3
        )


# Reference tests against Calaque-Ebrahimi-Fard-Manchon (2011), Manchon (2011), CHV (2010)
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


class CEMReferenceCoproductTests(unittest.TestCase):
    def test_corolla_formula(self):
        corollas = [bullet, chain2, cherry, corolla3, corolla4]
        for n in (2, 3, 4):
            expected = sum(
                (comb(n, p) * (corollas[p] @ corollas[n - p]) for p in range(n + 1)),
                0,
            )
            self.assertEqual(cem.coproduct(corollas[n]), expected, msg=f"C_{n}")

    def test_manchon_t43_coproduct(self):
        cp = cem.coproduct(t43)
        expected = (
            bullet @ t43
            + t43 @ bullet
            + 2 * (chain2 @ cherry)
            + chain2 @ chain3
            + chain3 @ chain2
            + cherry @ chain2
            + (chain2 * chain2) @ chain2
        )
        self.assertEqual(cp, expected)
        self.assertEqual(len(cp), 7)
        self.assertEqual(sum(cp.coeffs()), 8)


class CEMOmegaReferenceTests(unittest.TestCase):
    def test_omega_table_through_order_5(self):
        expected = [
            (bullet, Fraction(1)),
            (chain2, Fraction(-1, 2)),
            (cherry, Fraction(1, 6)),
            (chain3, Fraction(1, 3)),
            (corolla3, Fraction(0)),
            (t43, Fraction(-1, 12)),
            (b_cherry, Fraction(-1, 6)),
            (chain4, Fraction(-1, 4)),
            (corolla4, Fraction(-1, 30)),
            (bullets_c2, Fraction(-1, 60)),
            (bullet_ch, Fraction(1, 60)),
            (bullet_c3, Fraction(1, 20)),
            (two_chain2s, Fraction(1, 30)),
            (b_corolla3, Fraction(1, 30)),
            (b_t43, Fraction(1, 10)),
            (bb_cherry, Fraction(3, 20)),
            (chain5, Fraction(1, 5)),
        ]
        for tree, val in expected:
            self.assertEqual(Fraction(omega(tree)).limit_denominator(1000), val, msg=repr(tree))


class ColoredCEMTests(unittest.TestCase):
    colored_trees = [t for t in colored_trees_up_to_order(4, 2) if t.nodes() > 1]

    def test_coproduct(self):
        chain = T([[[3], 2], 1])
        self.assertEqual(
            T([]) @ chain + T([[3], 2]) @ T([[2], 1]) + T([[2], 1]) @ T([[3], 1]) + chain @ T([]),
            cem.coproduct(chain),
        )
        cherry_c = T([[1], [2], 0])
        self.assertEqual(
            T([]) @ cherry_c
            + T([[1], 0]) @ T([[2], 0])
            + T([[2], 0]) @ T([[1], 0])
            + cherry_c @ T([]),
            cem.coproduct(cherry_c),
        )

    def test_unit(self):
        u = T([1])
        self.assertEqual(T([]) @ T([]), cem.coproduct(u))
        self.assertEqual(T([]), cem.antipode(u))
        # Convolution preserves colored bullets before unit identification
        f = cem.character(lambda t: -1 if t == u else int(t.nodes() <= 1))
        self.assertEqual(-1, (f ** (-1))(u))
        # GL preserves the root color on single-node trees
        self.assertEqual(u, gl.antipode(u))

    def test_coassociativity_3fold(self):
        lhs = cem.coproduct @ ident
        rhs = ident @ cem.coproduct
        for t in self.colored_trees:
            cp = cem.coproduct(t)
            self.assertEqual(lhs(cp), rhs(cp), msg=repr(t))

    def test_antipode_property(self):
        m_left = cem.antipode * ident
        m_right = ident * cem.antipode
        for t in self.colored_trees:
            self.assertEqual(0, m_left(t), msg=repr(t))
            self.assertEqual(0, m_right(t), msg=repr(t))
