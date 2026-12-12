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

"""Tests for the NCK (non-commutative Connes-Kreimer) Hopf algebra."""

import unittest

from kauri import EMPTY_ORDERED_FOREST, PlanarTree, ident, nck

PT = PlanarTree
E = EMPTY_ORDERED_FOREST

trees = [
    E,
    PT([]),
    PT([[]]),
    PT([[], []]),
    PT([[[]]]),
    PT([[], [], []]),
    PT([[], [[]]]),
    PT([[[]], []]),
]
nonunit_trees = trees[1:]


class TestNCK(unittest.TestCase):
    def test_counit(self):
        self.assertEqual(1, nck.counit(E))
        for t in nonunit_trees:
            self.assertEqual(0, nck.counit(t))

    def test_coproduct(self):
        self.assertEqual(nck.coproduct(E), E @ E)
        self.assertEqual(nck.coproduct(PT([])), E @ PT([]) + PT([]) @ E)
        self.assertEqual(
            nck.coproduct(PT([[]])),
            PT([[]]) @ E + E @ PT([[]]) + PT([]) @ PT([]),
        )
        self.assertEqual(
            nck.coproduct(PT([[], []])),
            PT([[], []]) @ E
            + E @ PT([[], []])
            + 2 * (PT([]) @ PT([[]]))
            + (PT([]) * PT([])) @ PT([]),
        )
        self.assertNotEqual(nck.coproduct(PT([[[]], []])), nck.coproduct(PT([[], [[]]])))

        # Multiplicative forest coproduct
        f = PT([]) * PT([[]])
        self.assertEqual(nck.coproduct(f), nck.coproduct(PT([])) * nck.coproduct(PT([[]])))

    def test_antipode(self):
        self.assertEqual(nck.antipode(E), E)
        self.assertEqual(nck.antipode(PT([])), -PT([]))
        self.assertEqual(nck.antipode(PT([[]])), -PT([[]]) + PT([]) * PT([]))
        self.assertEqual(
            nck.antipode(PT([[], []])),
            -PT([[], []]) + 2 * (PT([]) * PT([[]])) - PT([]) * PT([]) * PT([]),
        )
        self.assertNotEqual(nck.antipode(PT([[[]], []])), nck.antipode(PT([[], [[]]])))

    def test_antipode_axioms(self):
        m_left = nck.antipode * ident
        m_right = ident * nck.antipode
        for t in nonunit_trees:
            self.assertEqual(0, m_left(t), msg=repr(t))
            self.assertEqual(0, m_right(t), msg=repr(t))
        for t in trees:
            self.assertEqual(nck.counit(nck.antipode(t)), nck.counit(t))

        # S is an anti-homomorphism: S(t1 * t2) = S(t2) * S(t1)
        t1, t2 = PT([]), PT([[]])
        self.assertEqual(nck.antipode(t1 * t2), nck.antipode(t2) * nck.antipode(t1))

    def test_antipode_involution_behavior(self):
        for t in [PT([]), PT([[]]), PT([[[]]])]:
            self.assertEqual(nck.antipode(nck.antipode(t)), t)
        for t in [PT([[], []]), PT([[[]], []]), PT([[], [[]]])]:
            self.assertNotEqual(nck.antipode(nck.antipode(t)), t)

    def test_convolution_and_power(self):
        f = nck.character(lambda t: 1 if t is E else t.nodes())
        g = nck.character(lambda t: 1 if t is E else (-1) ** t.nodes())
        h = nck.character(lambda t: 1 if t is E else t.nodes() ** 2)

        for t in trees:
            self.assertEqual((f * nck.counit)(t), f(t))
            self.assertEqual((nck.counit * f)(t), f(t))
            self.assertEqual(((f * g) * h)(t), (f * (g * h))(t))
            self.assertEqual((nck.counit * nck.counit)(t), nck.counit(t))
            self.assertEqual((f**0)(t), nck.counit(t))
            self.assertEqual(((f**2) * (f ** (-2)))(t), nck.counit(t))

        for n in (1, 2, 3):
            for t in trees:
                self.assertEqual((nck.counit**n)(t), nck.counit(t))

    def test_type_errors(self):
        with self.assertRaises(TypeError):
            nck.coproduct("s")
        with self.assertRaises(TypeError):
            nck.coproduct(42)
        with self.assertRaises(TypeError):
            nck.antipode("s")
        with self.assertRaises(TypeError):
            nck.convolve("a", nck.counit)
        with self.assertRaises(TypeError):
            nck.map_power("a", 2)
        with self.assertRaises(TypeError):
            nck.map_power(nck.counit, 2.5)


class NCKFoissyReferenceTests(unittest.TestCase):
    """NCK coproduct reference tests from Foissy (2008), arXiv:0707.1204."""

    def test_lheavy_and_rheavy(self):
        bullet, chain2, cherry, chain3 = PT([]), PT([[]]), PT([[], []]), PT([[[]]])
        lheavy, rheavy = PT([[[]], []]), PT([[], [[]]])

        cp_l = nck.coproduct(lheavy)
        self.assertEqual(
            cp_l,
            lheavy @ E
            + E @ lheavy
            + (chain2 * bullet) @ bullet
            + chain2 @ chain2
            + bullet @ chain3
            + (bullet * bullet) @ chain2
            + bullet @ cherry,
        )

        cp_r = nck.coproduct(rheavy)
        self.assertEqual(
            cp_r,
            rheavy @ E
            + E @ rheavy
            + (bullet * chain2) @ bullet
            + chain2 @ chain2
            + bullet @ chain3
            + (bullet * bullet) @ chain2
            + bullet @ cherry,
        )
        self.assertNotEqual(cp_l, cp_r)
        self.assertIn((chain2 * bullet) @ bullet, cp_l)
        self.assertNotIn((chain2 * bullet) @ bullet, cp_r)
        self.assertIn((bullet * chain2) @ bullet, cp_r)
        self.assertNotIn((bullet * chain2) @ bullet, cp_l)

    def test_corollas(self):
        bullet, chain2, cherry = PT([]), PT([[]]), PT([[], []])
        corolla3, corolla4 = PT([[], [], []]), PT([[], [], [], []])

        self.assertEqual(
            nck.coproduct(corolla3),
            corolla3 @ E
            + E @ corolla3
            + 3 * (bullet @ cherry)
            + 3 * ((bullet**2) @ chain2)
            + (bullet**3) @ bullet,
        )
        self.assertEqual(
            nck.coproduct(corolla4),
            corolla4 @ E
            + E @ corolla4
            + 4 * (bullet @ corolla3)
            + 6 * ((bullet**2) @ cherry)
            + 4 * ((bullet**3) @ chain2)
            + (bullet**4) @ bullet,
        )
        for i, t in enumerate([chain2, cherry, corolla3, corolla4], start=1):
            self.assertEqual(len(nck.coproduct(t)), i + 2)
