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

"""Tests for the extensible HopfAlgebra framework: conv_exp/log, reduced/iterated coproduct,
and custom user-defined HopfAlgebra subclasses."""

import unittest
from fractions import Fraction

from kauri import (
    EMPTY_FOREST,
    Forest,
    HopfAlgebra,
    LinearCombination,
    Tensor,
    Tree,
    bck,
    cem,
    gl,
    ident,
    mkw,
    nck,
    planar_trees_up_to_order,
    trees_up_to_order,
)
from kauri.core.basis import _BasisElement, _canonical_basis

T = Tree


class _ToyCocommutativeHopf(HopfAlgebra):
    """Minimal user-defined Hopf algebra (primitive trees, commutative forest product).

    Implements ONLY ``_product_basis``, ``_counit_basis``, and ``_coproduct_basis``
    to verify that antipode, convolution, map_power, conv_exp/log, and 3-fold
    coassociativity are inherited automatically with zero core edits.
    """

    name = "ToyPrimitive"
    domain = "forest"
    is_commutative = True
    is_cocommutative = True
    unit = EMPTY_FOREST

    def _product_basis(self, a: _BasisElement, b: _BasisElement) -> _BasisElement:
        if a is EMPTY_FOREST:
            return b
        if b is EMPTY_FOREST:
            return a
        return _canonical_basis(Forest(a.trees + b.trees))

    def _counit_basis(self, b: _BasisElement) -> int:
        return 1 if b is EMPTY_FOREST else 0

    def _coproduct_basis(self, b: _BasisElement) -> LinearCombination:
        if b is EMPTY_FOREST:
            return LinearCombination({EMPTY_FOREST @ EMPTY_FOREST: 1})
        if type(b) is Tree:
            return b @ EMPTY_FOREST + EMPTY_FOREST @ b
        res = self._coproduct_basis(b.trees[0])
        for tr in b.trees[1:]:
            res = res * self._coproduct_basis(tr)
        return res


class HopfFrameworkTests(unittest.TestCase):
    def test_custom_hopf_algebra_subclass(self):
        toy = _ToyCocommutativeHopf()
        t1, t2 = T([]), T([[]])
        f = t1 * t2

        # Generic inherited Takeuchi antipode: S(t) = -t on primitive trees, S(t1*t2) = t1*t2
        self.assertEqual(toy.antipode(EMPTY_FOREST), EMPTY_FOREST)
        self.assertEqual(toy.antipode(t1), -t1)
        self.assertEqual(toy.antipode(f), f)

        # Antipode axiom & 3-fold coassociativity inherited automatically
        for x in (EMPTY_FOREST, t1, t2, f, t1 * t1 * t2):
            expected = EMPTY_FOREST if toy.counit(x) == 1 else 0
            self.assertEqual((toy.antipode * ident)(x), expected)
            self.assertEqual((ident * toy.antipode)(x), expected)
            cp = toy.coproduct(x)
            self.assertEqual((toy.coproduct @ ident)(cp), (ident @ toy.coproduct)(cp))

        # Inherited conv_exp / conv_log round-trip
        alpha = toy.character(lambda x: 0 if x is EMPTY_FOREST else Fraction(1, x.nodes()))
        phi = toy.conv_exp(alpha)
        self.assertEqual(phi(EMPTY_FOREST), 1)
        self.assertEqual(toy.conv_log(phi)(t1), alpha(t1))
        self.assertEqual(toy.conv_log(phi)(t2), alpha(t2))

    def test_conv_exp_log_round_trip_across_algebras(self):
        # BCK with exact Fraction character
        phi_bck = bck.character(lambda x: Fraction(1, x.factorial()))
        rt_bck = bck.conv_exp(bck.conv_log(phi_bck))
        for t in trees_up_to_order(4):
            self.assertEqual(rt_bck(t), phi_bck(t), msg=repr(t))

        # NCK with exact Fraction character
        phi_nck = nck.character(lambda x: Fraction(1, x.factorial()))
        rt_nck = nck.conv_exp(nck.conv_log(phi_nck))
        for t in planar_trees_up_to_order(4):
            self.assertEqual(rt_nck(t), phi_nck(t), msg=repr(t))

        # MKW with exact Fraction character
        phi_mkw = mkw.character(lambda x: Fraction(1, x.factorial()))
        rt_mkw = mkw.conv_exp(mkw.conv_log(phi_mkw))
        for t in planar_trees_up_to_order(4):
            self.assertEqual(rt_mkw(t), phi_mkw(t), msg=repr(t))

        # GL with exact Fraction character
        phi_gl = gl.character(lambda x: Fraction(1, x.factorial()))
        rt_gl = gl.conv_exp(gl.conv_log(phi_gl))
        for t in list(trees_up_to_order(4))[1:]:
            self.assertEqual(rt_gl(t), phi_gl(t), msg=repr(t))

        # CEM with exact Fraction character
        phi_cem = cem.character(lambda x: Fraction(1, x.factorial()))
        rt_cem = cem.conv_exp(cem.conv_log(phi_cem))
        for t in list(trees_up_to_order(4))[1:]:
            self.assertEqual(rt_cem(t), phi_cem(t), msg=repr(t))

    def test_reduced_and_iterated_coproduct(self):
        t = T([[], []])
        red = bck.reduced_coproduct(t)
        self.assertNotIn(t @ EMPTY_FOREST, red)
        self.assertNotIn(EMPTY_FOREST @ t, red)
        self.assertEqual(red, bck.coproduct(t) - t @ EMPTY_FOREST - EMPTY_FOREST @ t)

        # Iterated coproduct ranks: n=0 -> t, n=1 -> rank 2, n=2 -> rank 3, n=3 -> rank 4
        self.assertEqual(bck.iterated_coproduct(t, 0), t)
        self.assertEqual(bck.iterated_coproduct(t, 1), bck.coproduct(t))
        c2 = bck.iterated_coproduct(t, 2)
        self.assertTrue(all(isinstance(k, Tensor) and k.rank == 3 for k in c2.support()))
        c3 = bck.iterated_coproduct(t, 3)
        self.assertTrue(all(isinstance(k, Tensor) and k.rank == 4 for k in c3.support()))
