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

"""Tests for named commutator-free methods and symbolic/numerical LB characters."""

import unittest

import sympy
from kauri import (
    EMPTY_ORDERED_FOREST,
    CFMethod,
    PlanarTree,
    cfree_rk3,
    cfree_rk4,
    lie_euler,
    lie_midpoint,
    mkw,
    nck,
    planar_trees_up_to_order,
)

PT = PlanarTree
E = EMPTY_ORDERED_FOREST

bullet = PT([])
chain2 = PT([[]])
chain3 = PT([[[]]])
cherry = PT([[], []])
chain4 = PT([[[[]]]])
b_cherry = PT([[[], []]])
b_bc2 = PT([[], [[]]])
b_c2b = PT([[[]], []])
b_bbb = PT([[], [], []])


class TestPublishedOrders(unittest.TestCase):
    def test_orders(self):
        self.assertEqual(lie_euler.planar_order(), 1)
        self.assertEqual(lie_midpoint.planar_order(), 2)
        self.assertEqual(cfree_rk3.planar_order(), 3)
        self.assertEqual(cfree_rk4.planar_order(), 4)


class TestCharacterAgainstExactSolution(unittest.TestCase):
    _methods_and_orders = (
        (lie_euler, 1),
        (lie_midpoint, 2),
        (cfree_rk3, 3),
        (cfree_rk4, 4),
    )

    def test_numerical_and_symbolic_character(self):
        for method, order in self._methods_and_orders:
            num_alpha = method.lb_character()
            sym_alpha = method.symbolic_lb_character()
            for t in planar_trees_up_to_order(order):
                self.assertAlmostEqual(num_alpha(t), 1.0 / t.factorial(), places=12)
                self.assertEqual(sympy.simplify(sym_alpha(t) - sympy.Rational(1, t.factorial())), 0)

    def test_symbolic_character_returns_expr(self):
        alpha = cfree_rk3.symbolic_lb_character()
        for t in planar_trees_up_to_order(3):
            self.assertIsInstance(alpha(t), sympy.Expr)

    def test_symbolic_matches_numerical_on_mkw_forests(self):
        method = CFMethod(
            a=[[sympy.Rational(0)]],
            betas=[[sympy.Rational(1, 2)], [sympy.Rational(1, 2)]],
        )
        forest = bullet * bullet
        num_alpha = method.lb_character()
        sym_alpha = method.symbolic_lb_character()
        self.assertEqual(sympy.simplify(sym_alpha(forest) - num_alpha(forest)), 0)
        self.assertEqual(sym_alpha(forest), sympy.Rational(1, 2))


ALPHA_EXACT_MKW = {
    E: sympy.Rational(1),
    bullet: sympy.Rational(1),
    chain2: sympy.Rational(1, 2),
    chain3: sympy.Rational(1, 6),
    cherry: sympy.Rational(1, 6),
    chain4: sympy.Rational(1, 24),
    b_cherry: sympy.Rational(1, 24),
    b_bc2: sympy.Rational(13, 168),
    b_c2b: sympy.Rational(1, 21),
    b_bbb: sympy.Rational(1, 24),
}


class TestLBCompositionSemantics(unittest.TestCase):
    def test_two_halfsteps_equal_full_step(self):
        def alpha_h(h):
            return mkw.character(lambda t, h=h: h ** t.nodes() * ALPHA_EXACT_MKW[t])

        alpha_half = alpha_h(sympy.Rational(1, 2))
        alpha_full = alpha_h(sympy.Rational(1))
        composed = alpha_half * alpha_half
        for t in ALPHA_EXACT_MKW:
            self.assertEqual(sympy.simplify(composed(t) - alpha_full(t)), 0, msg=repr(t))


class TestMKWConvolutionVsNCK(unittest.TestCase):
    def test_agree_on_ladders_differ_on_cherry(self):
        fn = lambda t: 1.0 if t is E else 0.3 + 0.11 * t.nodes()  # noqa: E731
        a_sh = mkw.character(fn)
        a_cc = nck.character(fn)
        via_mkw = a_sh * a_sh
        via_nck = a_cc * a_cc
        for tau in (bullet, chain2, chain3, chain4):
            self.assertAlmostEqual(via_mkw(tau), via_nck(tau), places=12)
        self.assertNotAlmostEqual(via_mkw(cherry), via_nck(cherry), places=6)


class TestCFCharacterComposition(unittest.TestCase):
    def test_identity_bullet_and_self_composition(self):
        a = lie_midpoint.lb_character()
        b = cfree_rk3.lb_character()
        ab = a * b
        self.assertAlmostEqual(ab(E), 1.0, places=12)
        self.assertAlmostEqual(ab(bullet), 2.0, places=12)

        ae = lie_euler.lb_character()
        ae2 = ae * ae
        self.assertAlmostEqual(ae2(E), 1.0, places=12)
        self.assertAlmostEqual(ae2(bullet), 2.0, places=12)
        self.assertNotAlmostEqual(ae2(chain2), 0.5, places=6)

    def test_symbolic_and_numerical_agree(self):
        num_ab = cfree_rk3.lb_character() * cfree_rk3.lb_character()
        sym_ab = cfree_rk3.symbolic_lb_character() * cfree_rk3.symbolic_lb_character()
        for t in planar_trees_up_to_order(4):
            self.assertAlmostEqual(num_ab(t), float(sym_ab(t)), places=10)

    def test_multi_exponential_symmetry_defect(self):
        method = CFMethod(
            a=[[sympy.Rational(0)]],
            betas=[[sympy.Rational(1, 2)], [sympy.Rational(1, 2)]],
        )
        defect = method.symmetry_defect_map()
        self.assertEqual(sympy.simplify(defect(b_bc2)), 0)
        self.assertEqual(sympy.simplify(defect(b_c2b) + sympy.Rational(1, 16)), 0)
