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

"""Universal Hopf algebra axioms across all six algebras: BCK, CEM, GL, NCK, PGL, MKW."""

import unittest

from kauri import (
    EMPTY_FOREST,
    EMPTY_ORDERED_FOREST,
    PlanarTree,
    Tree,
    bck,
    cem,
    gl,
    ident,
    mkw,
    nck,
    pgl,
)

T = Tree
PT = PlanarTree

bck_elems = [
    EMPTY_FOREST,
    T([]),
    T([[]]),
    T([[], []]),
    T([[[]]]),
    T([[], [], []]),
    T([[], [[]]]),
    T([]) * T([[]]),
]
cem_gl_elems = [T([]), T([[]]), T([[], []]), T([[[]]]), T([[], [], []]), T([[], [[]]])]
planar_elems = [
    EMPTY_ORDERED_FOREST,
    PT([]),
    PT([[]]),
    PT([[], []]),
    PT([[[]]]),
    PT([[], [], []]),
    PT([[], [[]]]),
    PT([[[]], []]),
    PT([]) * PT([[]]),
]
pgl_elems = [
    PT([]),
    PT([[]]),
    PT([[], []]),
    PT([[[]]]),
    PT([[], [], []]),
    PT([[], [[]]]),
    PT([[[]], []]),
]

ALL_CASES = [
    (bck, bck_elems),
    (cem, cem_gl_elems),
    (gl, cem_gl_elems),
    (nck, planar_elems),
    (pgl, pgl_elems),
    (mkw, planar_elems),
]


class TestHopfAxioms(unittest.TestCase):
    def test_counit_of_antipode(self):
        """eps o S = eps across all 6 algebras."""
        for alg, elems in ALL_CASES:
            for x in elems:
                self.assertEqual(
                    alg.counit(x),
                    alg.counit(alg.antipode(x)),
                    msg=f"eps(S({x})) != eps({x}) in {alg.name}",
                )

    def test_antipode_involution(self):
        """S^2 = id for commutative or cocommutative bialgebras (BCK, CEM, GL, MKW)."""
        for alg, elems in [
            (bck, bck_elems),
            (cem, cem_gl_elems),
            (gl, cem_gl_elems),
            (mkw, planar_elems),
        ]:
            for x in elems:
                self.assertEqual(
                    x,
                    alg.antipode(alg.antipode(x)),
                    msg=f"S^2({x}) != {x} in {alg.name}",
                )

    def test_left_and_right_antipode_property(self):
        """m(S @ id) Delta = eta o eps = m(id @ S) Delta across all 6 algebras."""
        for alg, elems in ALL_CASES:
            m_left = alg.antipode * ident
            m_right = ident * alg.antipode
            for x in elems:
                expected = alg.unit if alg.counit(x) == 1 else 0
                self.assertEqual(expected, m_left(x), msg=f"left antipode({x}) in {alg.name}")
                self.assertEqual(expected, m_right(x), msg=f"right antipode({x}) in {alg.name}")

    def test_counit_axioms(self):
        """(eps @ id) o Delta = id = (id @ eps) o Delta across all 6 algebras."""
        for alg, elems in ALL_CASES:
            left_cu = alg.counit @ ident
            right_cu = ident @ alg.counit
            for x in elems:
                cp = alg.coproduct(x)
                self.assertEqual(left_cu(cp), x, msg=f"left counit({x}) in {alg.name}")
                self.assertEqual(right_cu(cp), x, msg=f"right counit({x}) in {alg.name}")

    def test_direct_3fold_coassociativity(self):
        """(Delta @ id) o Delta = (id @ Delta) o Delta directly via rank-3 Tensors."""
        for alg, elems in ALL_CASES:
            lhs = alg.coproduct @ ident
            rhs = ident @ alg.coproduct
            for x in elems:
                cp = alg.coproduct(x)
                self.assertEqual(lhs(cp), rhs(cp), msg=f"coassociativity({x}) in {alg.name}")
                self.assertEqual(alg.iterated_coproduct(x, 2), lhs(cp))

    def test_counit_convolution_identity_and_associativity(self):
        for alg, elems in ALL_CASES:
            f = alg.character(lambda x, a=alg: 1 if x == a.unit else x.nodes() + 1)
            g = alg.character(lambda x, a=alg: 1 if x == a.unit else (-1) ** x.nodes())
            h = alg.character(lambda x, a=alg: 1 if x == a.unit else x.nodes() ** 2 + 1)
            f_eps = f * alg.counit
            eps_f = alg.counit * f
            fg_h = (f * g) * h
            f_gh = f * (g * h)
            for x in elems:
                self.assertEqual(f(x), f_eps(x), msg=f"f*eps({x}) in {alg.name}")
                self.assertEqual(f(x), eps_f(x), msg=f"eps*f({x}) in {alg.name}")
                self.assertEqual(fg_h(x), f_gh(x), msg=f"assoc({x}) in {alg.name}")
