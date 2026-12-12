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

"""Tests for the planar Grossman-Larson Hopf algebra (kauri.pgl)."""

import unittest

from kauri import EMPTY_ORDERED_FOREST, PlanarTree, ident, pgl

PT = PlanarTree

trees = [
    PT([]),
    PT([[]]),
    PT([[], []]),
    PT([[[]]]),
    PT([[], [], []]),
    PT([[], [[]]]),
    PT([[[]], []]),
]

nonunit_trees = trees[1:]


class TestPGL(unittest.TestCase):
    def test_counit(self):
        self.assertEqual(1, pgl.counit(PT([])))
        for t in nonunit_trees:
            self.assertEqual(0, pgl.counit(t))

    def test_coproduct(self):
        self.assertEqual(pgl.coproduct(PT([])), PT([]) @ PT([]))
        self.assertEqual(pgl.coproduct(PT([[]])), PT([]) @ PT([[]]) + PT([[]]) @ PT([]))
        self.assertEqual(
            pgl.coproduct(PT([[], []])),
            PT([]) @ PT([[], []]) + 2 * (PT([[]]) @ PT([[]])) + PT([[], []]) @ PT([]),
        )
        for ch in [PT([[]]), PT([[[]]]), PT([[[[]]]])]:
            self.assertEqual(pgl.coproduct(ch), PT([]) @ ch + ch @ PT([]))

        cp1 = pgl.coproduct(PT([[], [[]]]))
        cp2 = pgl.coproduct(PT([[[]], []]))
        self.assertNotEqual(cp1, cp2)
        self.assertEqual(
            cp1,
            PT([]) @ PT([[], [[]]])
            + PT([[]]) @ PT([[[]]])
            + PT([[[]]]) @ PT([[]])
            + PT([[], [[]]]) @ PT([]),
        )

    def test_product(self):
        bullet = PT([])
        for t in trees:
            self.assertEqual(pgl.product(bullet, t), t)
            self.assertEqual(pgl.product(t, bullet), t)

        self.assertEqual(pgl.product(PT([[]]), PT([[]])), 2 * PT([[], []]) + PT([[[]]]))
        res = pgl.product(PT([[], []]), PT([[]]))
        self.assertEqual(res[PT([[], [], []])], 3)
        self.assertEqual(res[PT([[], [[]]])], 1)
        self.assertEqual(res[PT([[[]], []])], 1)

        self.assertNotEqual(
            pgl.product(PT([[], [[]]]), PT([[]])),
            pgl.product(PT([[[]], []]), PT([[]])),
        )

    def test_antipode(self):
        self.assertEqual(pgl.antipode(PT([])), PT([]))
        self.assertEqual(pgl.antipode(PT([[]])), -PT([[]]))
        self.assertEqual(pgl.antipode(PT([[[]]])), -PT([[[]]]))

        m_left = pgl.antipode * ident
        for t in trees:
            expected = PT([]) if pgl.counit(t) == 1 else 0
            self.assertEqual(m_left(t), expected, msg=repr(t))

        self.assertNotEqual(pgl.antipode(PT([[], [[]]])), pgl.antipode(PT([[[]], []])))

    def test_antipode_involution_and_counit(self):
        for t in [PT([]), PT([[]]), PT([[[]]])]:
            self.assertEqual(pgl.antipode(pgl.antipode(t)), t)
        for t in [PT([[], []]), PT([[], [], []]), PT([[], [[]]]), PT([[[]], []])]:
            self.assertNotEqual(pgl.antipode(pgl.antipode(t)), t)
        for t in trees:
            self.assertEqual(pgl.counit(pgl.antipode(t)), pgl.counit(t))

    def test_convolution_and_power(self):
        f = pgl.character(lambda t: t.nodes())
        g = pgl.character(lambda t: (-1) ** t.nodes())
        h = pgl.character(lambda t: t.nodes() ** 2)

        for t in trees:
            self.assertEqual((f * pgl.counit)(t), f(t))
            self.assertEqual((pgl.counit * f)(t), f(t))
            self.assertEqual(((f * g) * h)(t), (f * (g * h))(t))
            self.assertEqual((pgl.counit * pgl.counit)(t), pgl.counit(t))
            self.assertEqual((f**0)(t), pgl.counit(t))
            self.assertEqual(((f**2) * (f ** (-2)))(t), pgl.counit(t))

        for n in (1, 2, 3):
            for t in trees:
                self.assertEqual((pgl.counit**n)(t), pgl.counit(t))

    def test_type_errors(self):
        with self.assertRaises(TypeError):
            pgl.coproduct("s")
        with self.assertRaises(TypeError):
            pgl.coproduct(EMPTY_ORDERED_FOREST)
        with self.assertRaises(TypeError):
            pgl.product("s", PT([]))
        with self.assertRaises(TypeError):
            pgl.product(PT([]), "s")
        with self.assertRaises(TypeError):
            pgl.product(EMPTY_ORDERED_FOREST, PT([]))
        with self.assertRaises(TypeError):
            pgl.antipode("s")
        with self.assertRaises(TypeError):
            pgl.convolve("a", pgl.counit)
        with self.assertRaises(TypeError):
            pgl.map_power("a", 2)
        with self.assertRaises(TypeError):
            pgl.map_power(pgl.counit, 2.5)


class PGLProductReferenceTests(unittest.TestCase):
    """PGL product examples from Hoffman (2007), arXiv:0710.3739."""

    def test_hoffman_planar_examples(self):
        bullet, chain2, cherry = PT([]), PT([[]]), PT([[], []])
        corolla3 = PT([[], [], []])
        lheavy, rheavy, b_cherry = PT([[[]], []]), PT([[], [[]]]), PT([[[], []]])

        r1 = pgl.product(chain2, cherry)
        self.assertEqual(r1, 3 * corolla3 + rheavy + lheavy + b_cherry)

        r2 = pgl.product(cherry, chain2)
        self.assertEqual(r2, 3 * corolla3 + rheavy + lheavy)

        self.assertNotEqual(r1, r2)
        self.assertIn(b_cherry, r1)
        self.assertNotIn(b_cherry, r2)

        for t in (bullet, chain2, cherry):
            self.assertEqual(pgl.product(t, bullet), t)
