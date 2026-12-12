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

"""Tests for the MKW (Munthe-Kaas-Wright) Hopf algebra (Tables 2, 5, 6 of MKW 2008)."""

import unittest

from kauri import (
    EMPTY_ORDERED_FOREST,
    OrderedForest,
    PlanarTree,
    cfree_rk3,
    ident,
    lie_euler,
    lie_midpoint,
    mkw,
    nck,
    planar_trees_of_order,
)

PT = PlanarTree
OF = OrderedForest
E = EMPTY_ORDERED_FOREST

bullet = PT([])
chain2 = PT([[]])
cherry = PT([[], []])
chain3 = PT([[[]]])
chain4 = PT([[[[]]]])
b_cherry = PT([[[], []]])
b_bc2 = PT([[], [[]]])
b_c2b = PT([[[]], []])
b_bbb = PT([[], [], []])


def _of(*trees_arg):
    if not trees_arg:
        return E
    if len(trees_arg) == 1:
        return trees_arg[0]
    return OF(trees_arg)


class ShuffleProductTests(unittest.TestCase):
    def test_shuffle_properties(self):
        f = OF((bullet, chain2))
        self.assertEqual(mkw.shuffle_product(E, f), f)
        self.assertEqual(mkw.shuffle_product(f, E), f)

        sh = mkw.shuffle_product(bullet, chain2)
        self.assertEqual(sh, bullet * chain2 + chain2 * bullet)
        self.assertEqual(mkw.shuffle_product(bullet, bullet), 2 * (bullet * bullet))

        # Commutativity & associativity
        self.assertEqual(mkw.product(f, cherry), mkw.product(cherry, f))
        left = mkw.product(mkw.product(bullet, chain2), cherry)
        right = mkw.product(bullet, mkw.product(chain2, cherry))
        self.assertEqual(left, right)
        self.assertEqual(len(mkw.product(f, cherry)), 3)

    def test_table2_shuffle_reference(self):
        cases = [
            (bullet, bullet, 2 * (bullet * bullet)),
            (bullet, bullet * bullet, 3 * (bullet**3)),
            (bullet, chain2, chain2 * bullet + bullet * chain2),
            (bullet, bullet**3, 4 * (bullet**4)),
            (bullet, bullet * chain2, 2 * (bullet * bullet * chain2) + bullet * chain2 * bullet),
            (bullet, chain2 * bullet, 2 * (chain2 * bullet * bullet) + bullet * chain2 * bullet),
            (bullet, chain3, bullet * chain3 + chain3 * bullet),
            (bullet, cherry, bullet * cherry + cherry * bullet),
            (bullet**2, bullet**2, 6 * (bullet**4)),
            (
                bullet**2,
                chain2,
                bullet * bullet * chain2 + bullet * chain2 * bullet + chain2 * bullet * bullet,
            ),
            (chain2, chain2, 2 * (chain2 * chain2)),
        ]
        for a, b, expected in cases:
            self.assertEqual(mkw.product(a, b), expected)


class CoproductAndAxiomTests(unittest.TestCase):
    def test_coproduct_basic_and_nck_comparison(self):
        self.assertEqual(mkw.coproduct(E), E @ E)
        self.assertEqual(mkw.coproduct(bullet), bullet @ E + E @ bullet)

        for t in [bullet, chain2, chain3]:
            self.assertEqual(mkw.coproduct(t), nck.coproduct(t))

        mkw_ch = mkw.coproduct(cherry)
        nck_ch = nck.coproduct(cherry)
        self.assertEqual(mkw_ch[bullet @ chain2], 1)
        self.assertEqual(nck_ch[bullet @ chain2], 2)
        self.assertEqual(mkw_ch[(bullet * bullet) @ bullet], 1)
        self.assertNotEqual(mkw.coproduct(b_bc2), nck.coproduct(b_bc2))

    def test_coassociativity_direct_and_convolution(self):
        lhs = mkw.coproduct @ ident
        rhs = ident @ mkw.coproduct
        f = lie_euler.lb_character()
        g = lie_midpoint.lb_character()
        h = cfree_rk3.lb_character()
        fg_h = (f * g) * h
        f_gh = f * (g * h)
        for n in range(1, 5):
            for t in planar_trees_of_order(n):
                cp = mkw.coproduct(t)
                self.assertEqual(lhs(cp), rhs(cp), msg=repr(t))
                self.assertAlmostEqual(fg_h(t), f_gh(t), places=10, msg=repr(t))

    def test_antipode_axiom_and_counit(self):
        self.assertEqual(mkw.counit(E), 1)
        for t in (bullet, chain2, cherry):
            self.assertEqual(mkw.counit(t), 0)

        m_left = mkw.antipode * ident
        m_right = ident * mkw.antipode
        for n in range(0, 5):
            for t in planar_trees_of_order(n):
                expected = E if n == 0 else 0
                self.assertEqual(m_left(t), expected, msg=repr(t))
                self.assertEqual(m_right(t), expected, msg=repr(t))

    def test_convolution_and_inverse(self):
        f = mkw.character(lambda t: 1 if t is E else t.nodes())
        g = mkw.character(lambda t: 1)
        for n in range(1, 4):
            for t in planar_trees_of_order(n):
                self.assertEqual((mkw.counit * f)(t), f(t))
                self.assertAlmostEqual(((f ** (-1)) * f)(t), mkw.counit(t), places=10)

        # Agree on ladders, differ on cherry
        f_nck = nck.character(lambda t: 1 if t is E else t.nodes())
        g_nck = nck.character(lambda t: 1)
        for t in [PT([]), PT([[]]), PT([[[]]]), PT([[[[]]]]), PT([[[[[]]]]])]:
            self.assertAlmostEqual((f * g)(t), (f_nck * g_nck)(t), places=10)
        self.assertNotAlmostEqual((f * g)(cherry), (f_nck * g_nck)(cherry), places=6)


class MKWTable5And6ReferenceTests(unittest.TestCase):
    """Exact verification against Table 5 (coproduct) & Table 6 (antipode) of MKW (2008)."""

    def test_table5_trees(self):
        cases = [
            (bullet, bullet @ E + E @ bullet),
            (chain2, chain2 @ E + bullet @ bullet + E @ chain2),
            (chain3, chain3 @ E + bullet @ chain2 + chain2 @ bullet + E @ chain3),
            (cherry, cherry @ E + (bullet**2) @ bullet + bullet @ chain2 + E @ cherry),
            (
                chain4,
                chain4 @ E + chain3 @ bullet + chain2 @ chain2 + bullet @ chain3 + E @ chain4,
            ),
            (
                b_cherry,
                b_cherry @ E
                + cherry @ bullet
                + (bullet**2) @ chain2
                + bullet @ chain3
                + E @ b_cherry,
            ),
            (
                b_bc2,
                b_bc2 @ E
                + (bullet * chain2) @ bullet
                + 2 * ((bullet**2) @ chain2)
                + bullet @ chain3
                + bullet @ cherry
                + E @ b_bc2,
            ),
            (
                b_c2b,
                b_c2b @ E
                + (chain2 * bullet) @ bullet
                + chain2 @ chain2
                + bullet @ cherry
                + E @ b_c2b,
            ),
            (
                b_bbb,
                b_bbb @ E
                + (bullet**3) @ bullet
                + (bullet**2) @ chain2
                + bullet @ cherry
                + E @ b_bbb,
            ),
        ]
        for t, expected in cases:
            self.assertEqual(mkw.coproduct(t), expected, msg=repr(t))

    def test_table6_antipode_trees(self):
        cases = [
            (bullet, -bullet),
            (chain2, -chain2 + 2 * (bullet**2)),
            (chain3, -chain3 + 2 * (bullet * chain2) + 2 * (chain2 * bullet) - 6 * (bullet**3)),
            (cherry, -cherry + bullet * chain2 + chain2 * bullet - 3 * (bullet**3)),
            (
                chain4,
                -chain4
                + 2 * (bullet * chain3)
                + 2 * (chain3 * bullet)
                + 2 * (chain2 * chain2)
                - 6 * (bullet * bullet * chain2)
                - 6 * (bullet * chain2 * bullet)
                - 6 * (chain2 * bullet * bullet)
                + 24 * (bullet**4),
            ),
            (
                b_cherry,
                -b_cherry
                + bullet * chain3
                + chain3 * bullet
                + bullet * cherry
                + cherry * bullet
                - 3 * (bullet * bullet * chain2)
                - 3 * (bullet * chain2 * bullet)
                - 3 * (chain2 * bullet * bullet)
                + 12 * (bullet**4),
            ),
            (
                b_bc2,
                -b_bc2
                + bullet * chain3
                + chain3 * bullet
                + bullet * cherry
                + cherry * bullet
                - 2 * (bullet * bullet * chain2)
                - 3 * (bullet * chain2 * bullet)
                - 4 * (chain2 * bullet * bullet)
                + 12 * (bullet**4),
            ),
            (
                b_c2b,
                -b_c2b
                + bullet * cherry
                + cherry * bullet
                + 2 * (chain2 * chain2)
                - 4 * (bullet * bullet * chain2)
                - 3 * (bullet * chain2 * bullet)
                - 2 * (chain2 * bullet * bullet)
                + 12 * (bullet**4),
            ),
            (
                b_bbb,
                -b_bbb
                + bullet * cherry
                + cherry * bullet
                - bullet * bullet * chain2
                - bullet * chain2 * bullet
                - chain2 * bullet * bullet
                + 4 * (bullet**4),
            ),
        ]
        for t, expected in cases:
            self.assertEqual(mkw.antipode(t), expected, msg=repr(t))

    def test_table6_antipode_forests(self):
        cases = [
            (_of(bullet, bullet), bullet**2),
            (_of(bullet, chain2), chain2 * bullet - 3 * (bullet**3)),
            (_of(chain2, bullet), bullet * chain2 - 3 * (bullet**3)),
            (_of(bullet, bullet, bullet), -(bullet**3)),
            (
                _of(bullet, chain3),
                chain3 * bullet
                - bullet * bullet * chain2
                - 2 * (bullet * chain2 * bullet)
                - 3 * (chain2 * bullet * bullet)
                + 12 * (bullet**4),
            ),
            (
                _of(chain3, bullet),
                bullet * chain3
                - 3 * (bullet * bullet * chain2)
                - 2 * (bullet * chain2 * bullet)
                - chain2 * bullet * bullet
                + 12 * (bullet**4),
            ),
            (
                _of(bullet, cherry),
                cherry * bullet
                - bullet * chain2 * bullet
                - 2 * (chain2 * bullet * bullet)
                + 6 * (bullet**4),
            ),
            (
                _of(cherry, bullet),
                bullet * cherry
                - 2 * (bullet * bullet * chain2)
                - bullet * chain2 * bullet
                + 6 * (bullet**4),
            ),
            (
                _of(chain2, chain2),
                chain2 * chain2
                - 2 * (bullet * bullet * chain2)
                - 2 * (bullet * chain2 * bullet)
                - 2 * (chain2 * bullet * bullet)
                + 12 * (bullet**4),
            ),
            (_of(bullet, bullet, chain2), -(chain2 * bullet * bullet) + 4 * (bullet**4)),
            (_of(bullet, chain2, bullet), -(bullet * chain2 * bullet) + 4 * (bullet**4)),
            (_of(chain2, bullet, bullet), -(bullet * bullet * chain2) + 4 * (bullet**4)),
            (_of(bullet, bullet, bullet, bullet), bullet**4),
        ]
        for f, expected in cases:
            self.assertEqual(mkw.antipode(f), expected, msg=repr(f))
