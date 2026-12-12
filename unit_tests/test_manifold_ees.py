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

"""Tests for PlanarTree combinatorics, planar RK, CFMethod, and manifold EES order conditions."""

import unittest

import sympy
from kauri import (
    EES25,
    EES27,
    EMPTY_ORDERED_FOREST,
    CFMethod,
    Map,
    OrderedForest,
    PlanarTree,
    euler,
    exact_weights,
    lb_substitution,
    mkw,
    planar_trees_of_order,
    rk4,
    rk_order_cond,
    rk_symbolic_weight,
)
from kauri.manifold_ees import (
    generate_conditions,
    groebner_basis,
    mathematica_export,
    symbolic_cf_params,
    symbolic_lb_character,
    verify_conditions,
    verify_ees_character,
)


class TestPlanarCombinatorics(unittest.TestCase):
    def test_factorial_sigma_density(self):
        self.assertEqual(EMPTY_ORDERED_FOREST.factorial(), 1)
        self.assertEqual(PlanarTree([]).factorial(), 1)
        self.assertEqual(PlanarTree([[]]).factorial(), 2)
        self.assertEqual(PlanarTree([[], []]).factorial(), 3)
        self.assertEqual(PlanarTree([[[]]]).factorial(), 6)

        for n in range(5):
            for t in planar_trees_of_order(n):
                self.assertEqual(t.sigma(), 1)

        self.assertAlmostEqual(PlanarTree([[]]).density(), 1.0)
        self.assertAlmostEqual(PlanarTree([[], []]).density(), 0.5)
        self.assertEqual(OrderedForest((PlanarTree([]), PlanarTree([[]]))).factorial(), 2)
        self.assertAlmostEqual(exact_weights(PlanarTree([[]])), 0.5)
        self.assertAlmostEqual(exact_weights(PlanarTree([[], []])), 1.0 / 3)
        self.assertAlmostEqual(exact_weights(PlanarTree([[[]]])), 1.0 / 6)


class TestPlanarRK(unittest.TestCase):
    def test_symbolic_and_orders(self):
        t = PlanarTree([[], []])
        self.assertEqual(str(rk_symbolic_weight(t, 2, True)), "a10**2*b1")
        self.assertEqual(str(rk_order_cond(t, 2, True)), "a10**2*b1 - 1/3")
        self.assertEqual(rk4.planar_order(), 4)
        self.assertEqual(euler.planar_order(), 1)

        rk25 = EES25(0.1)
        self.assertEqual(rk25.planar_order(), 2)
        self.assertEqual(rk25.planar_antisymmetric_order(), 5)

        rk27 = EES27(0.1)
        self.assertEqual(rk27.planar_order(), 2)
        self.assertEqual(rk27.planar_antisymmetric_order(), 7)


class TestCFMethodAndManifoldEES(unittest.TestCase):
    def _ees25_params(self):
        return [[0, 0, 0], [0.5, 0, 0], [0, 1, 0]], [0.25, 0.5, 0.25]

    def test_single_and_multi_exponential_cf(self):
        a, b = self._ees25_params()
        cf = CFMethod(a, [b])
        self.assertEqual(cf.planar_order(), 2)
        self.assertEqual(cf.planar_antisymmetric_order(), 3)

        betas = [[0.25, 0, 0], [0, 0.5, 0], [0, 0, 0.25]]
        cf3 = CFMethod(a, betas)
        self.assertEqual(cf3.projected_rk().order(), 2)
        alpha = cf3.lb_character()
        self.assertAlmostEqual(alpha(EMPTY_ORDERED_FOREST), 1.0)
        self.assertAlmostEqual(alpha(PlanarTree([])), 1.0)

    def test_symbolic_conditions_and_groebner(self):
        a, betas = symbolic_cf_params(3, 1, explicit=True)
        t = PlanarTree([[]])
        val = symbolic_lb_character(t, a, betas, 3, 1)
        expected = rk_symbolic_weight(t, 3, explicit=True)
        mapping = {
            sympy.Symbol("beta00"): sympy.Symbol("b0"),
            sympy.Symbol("beta01"): sympy.Symbol("b1"),
            sympy.Symbol("beta02"): sympy.Symbol("b2"),
        }
        self.assertEqual(sympy.expand(val.subs(mapping) - expected), 0)

        result = generate_conditions(2, 3, s=3, J=1, explicit=True)
        self.assertEqual(len(result["forward"]), 2)
        subs = {
            sympy.Symbol("a10"): sympy.Rational(1, 2),
            sympy.Symbol("a20"): 0,
            sympy.Symbol("a21"): 1,
            sympy.Symbol("beta00"): sympy.Rational(1, 4),
            sympy.Symbol("beta01"): sympy.Rational(1, 2),
            sympy.Symbol("beta02"): sympy.Rational(1, 4),
        }
        ok, idx, resid = verify_conditions(result["all"], subs)
        self.assertTrue(ok, msg=f"Condition {idx} failed: {resid}")

        res1 = generate_conditions(1, 1, s=2, J=1, explicit=True)
        self.assertIn("== 0", mathematica_export(res1["forward"]))
        self.assertIsNotNone(groebner_basis(res1["forward"]))

    def test_verify_ees_character_and_lb_substitution(self):
        counit = mkw.counit
        self.assertTrue(verify_ees_character(counit, 5))
        self.assertFalse(verify_ees_character(Map(lambda tree: 1), 3))

        # Smoke-test lb_substitution coaction & frozen exponential substitution
        f = PlanarTree([]) * PlanarTree([[]])
        terms = lb_substitution.delta_w_terms(f)
        self.assertTrue(len(terms) > 0)
        frozen = lb_substitution.frozen_exponential_character(sympy.Rational(1, 2))
        subst = lb_substitution.substitute(
            mkw.character(
                lambda x: 0 if x is EMPTY_ORDERED_FOREST else (1 if x.nodes() == 1 else 0)
            ),
            frozen,
        )
        self.assertEqual(subst(PlanarTree([])), sympy.Rational(1, 2))
