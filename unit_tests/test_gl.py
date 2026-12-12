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

from kauri import EMPTY_FOREST, LinearCombination, Tree, gl, ident

T = Tree

trees = [
    T([]),
    T([[]]),
    T([[], []]),
    T([[[]]]),
    T([[], [], []]),
    T([[], [[]]]),
]

trees_ext = trees + [
    T([[[], []]]),
    T([[[[]]]]),
]


class GLTests(unittest.TestCase):
    def test_coproduct(self):
        self.assertEqual(T([]) @ T([]), gl.coproduct(T([])))
        self.assertEqual(T([]) @ T([[]]) + T([[]]) @ T([]), gl.coproduct(T([[]])))
        self.assertEqual(
            T([]) @ T([[], []]) + 2 * (T([[]]) @ T([[]])) + T([[], []]) @ T([]),
            gl.coproduct(T([[], []])),
        )
        self.assertEqual(T([]) @ T([[[]]]) + T([[[]]]) @ T([]), gl.coproduct(T([[[]]])))

    def test_coproduct_primitive(self):
        for t in [T([[]]), T([[[]]]), T([[[[]]]])]:
            self.assertEqual(T([]) @ t + t @ T([]), gl.coproduct(t))

    def test_coproduct_trident(self):
        expected = (
            T([]) @ T([[], [], []])
            + 3 * (T([[]]) @ T([[], []]))
            + 3 * (T([[], []]) @ T([[]]))
            + T([[], [], []]) @ T([])
        )
        self.assertEqual(expected, gl.coproduct(T([[], [], []])))

    def test_coproduct_asymmetric(self):
        expected = (
            T([]) @ T([[], [[]]])
            + T([[]]) @ T([[[]]])
            + T([[[]]]) @ T([[]])
            + T([[], [[]]]) @ T([])
        )
        self.assertEqual(expected, gl.coproduct(T([[], [[]]])))

    def test_counit(self):
        self.assertEqual(1, gl.counit(T([])))
        for t in trees[1:]:
            self.assertEqual(0, gl.counit(t))

    def test_product_unit(self):
        bullet = T([])
        for t in trees:
            self.assertEqual(t, gl.product(bullet, t))
            self.assertEqual(t, gl.product(t, bullet))

    def test_product_chain_chain_and_cherry(self):
        self.assertEqual(T([[], []]) + T([[[]]]), gl.product(T([[]]), T([[]])))
        self.assertEqual(
            T([[], [], []]) + 2 * T([[], [[]]]) + T([[[], []]]),
            gl.product(T([[]]), T([[], []])),
        )

    def test_product_total_multiplicity(self):
        for s in trees[:4]:
            for t in trees[:4]:
                res = gl.product(s, t)
                self.assertIsInstance(res, LinearCombination)
                self.assertEqual(sum(res.coeffs()), s.nodes() ** len(t.children))

    def test_antipode(self):
        self.assertEqual(T([]), gl.antipode(T([])))
        self.assertEqual(-T([[]]), gl.antipode(T([[]])))
        self.assertEqual(T([[], []]) + 2 * T([[[]]]), gl.antipode(T([[], []])))
        self.assertEqual(-T([[[]]]), gl.antipode(T([[[]]])))

    def test_antipode_property(self):
        m_left = gl.antipode * ident
        m_right = ident * gl.antipode
        for t in trees:
            expected = T([]) if gl.counit(t) == 1 else 0
            self.assertEqual(expected, m_left(t), msg=repr(t))
            self.assertEqual(expected, m_right(t), msg=repr(t))

    def test_antipode_squared(self):
        for t in trees_ext:
            self.assertEqual(t, gl.antipode(gl.antipode(t)), msg=repr(t))

    def test_map_convolution_and_power(self):
        m = gl.counit * gl.counit
        for t in trees:
            self.assertEqual(gl.counit(t), m(t))
        for n in (1, 2, 3):
            mn = gl.counit**n
            for t in trees:
                self.assertEqual(gl.counit(t), mn(t))

        f = gl.character(lambda x: x.nodes())
        prod = (f**2) * (f ** (-2))
        for t in trees:
            self.assertEqual(gl.counit(t), prod(t))

    def test_type_errors(self):
        with self.assertRaises(TypeError):
            gl.coproduct("s")
        with self.assertRaises(TypeError):
            gl.coproduct(EMPTY_FOREST)
        with self.assertRaises(TypeError):
            gl.product("s", T([]))
        with self.assertRaises(TypeError):
            gl.product(T([]), "s")
        with self.assertRaises(TypeError):
            gl.product(EMPTY_FOREST, T([]))
        with self.assertRaises(TypeError):
            gl.antipode("s")
        with self.assertRaises(TypeError):
            gl.counit("s")


class GLProductReferenceTests(unittest.TestCase):
    """GL product examples from Hoffman (2007), arXiv:0710.3739."""

    def test_hoffman_examples(self):
        bullet, chain2, cherry = T([]), T([[]]), T([[], []])
        corolla3, t43, b_cherry = T([[], [], []]), T([[], [[]]]), T([[[], []]])

        r1 = gl.product(chain2, cherry)
        self.assertEqual(r1, corolla3 + 2 * t43 + b_cherry)

        r2 = gl.product(cherry, chain2)
        self.assertEqual(r2, corolla3 + 2 * t43)

        self.assertNotEqual(r1, r2)
        self.assertIn(b_cherry, r1)
        self.assertNotIn(b_cherry, r2)

        for t in (bullet, chain2, cherry):
            self.assertEqual(gl.product(t, bullet), t)
