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

from kauri import EMPTY_FOREST, Forest, LinearCombination, Map, bck, exact_weights, ident
from kauri import Tree as T

E = EMPTY_FOREST
labelled_trees = [
    E,
    T([1]),
    T([[1], 2]),
    T([[2], [3], 1]),
    T([[[3], 2], 1]),
]


class LabelledBCKTests(unittest.TestCase):
    def test_coproduct(self):
        true_coproducts_ = [
            E @ E,
            T([1]) @ E + E @ T([1]),
            T([[1], 2]) @ E + E @ T([[1], 2]) + T([1]) @ T([2]),
            T([[2], [3], 1]) @ E
            + E @ T([[2], [3], 1])
            + T([3]) @ T([[2], 1])
            + T([2]) @ T([[3], 1])
            + (T([2]) * T([3])) @ T([1]),
            T([[[3], 2], 1]) @ E
            + E @ T([[[3], 2], 1])
            + T([[3], 2]) @ T([1])
            + T([3]) @ T([[2], 1]),
        ]
        for t, c in zip(labelled_trees, true_coproducts_):
            self.assertEqual(c, bck.coproduct(t))

    def test_antipode(self):
        antipodes = [
            E,
            -T([1]),
            T([1]) * T([2]) - T([[1], 2]),
            -T([1]) * T([2]) * T([3])
            + T([[2], 1]) * T([3])
            + T([[3], 1]) * T([2])
            - T([[2], [3], 1]),
            -T([1]) * T([2]) * T([3])
            + T([[2], 1]) * T([3])
            + T([[3], 2]) * T([1])
            - T([[[3], 2], 1]),
        ]

        for t, s in zip(labelled_trees, antipodes):
            self.assertEqual(s, bck.antipode(t), repr(t))
            if isinstance(t, T):
                self.assertEqual(s, bck.antipode(Forest([t])))
            self.assertEqual(s, bck.antipode(LinearCombination({t: 1})))

    def test_antipode_property(self):
        m1 = bck.antipode * ident
        m2 = ident * bck.antipode
        for t in labelled_trees:
            self.assertEqual(bck.counit(t), m1(t))
            self.assertEqual(bck.counit(t), m2(t))

    def test_antipode_squared(self):
        f = bck.antipode
        g = f & f
        for t in labelled_trees:
            self.assertEqual(t, g(t))

    def test_antipode_squared_higher(self):
        f = bck.antipode
        g = f & f
        id_bck = bck.bind(ident)
        for t in labelled_trees[1:]:
            self.assertEqual(0, ((id_bck - g) ** t.nodes())(t))
        h = Map(lambda x: ((id_bck - g) ** (x.nodes() - 1))(x), algebra=bck)
        m = (id_bck + f) & h
        for t in labelled_trees[1:]:
            self.assertEqual(0, m(t))

    def test_exact_weights(self):
        ew = bck.bind(exact_weights)
        m1 = ew**2
        m2 = Map(lambda x: m1(x) / 2 ** x.nodes())
        m3 = ew ** (-1)
        m4 = Map(lambda x: m3(x) * (-1) ** x.nodes())
        for t in labelled_trees:
            self.assertAlmostEqual(ew(t), m2(t))
            self.assertAlmostEqual(ew(t), m4(t))

    def test_apply_power(self):
        S = bck.antipode
        for t in labelled_trees:
            self.assertEqual(((S * S) * S)(t), (S**3)(t))

    def test_apply_negative_power(self):
        func_ = bck.map(lambda x: x**2)
        m = (func_**3) * (func_ ** (-3))
        for t in labelled_trees:
            self.assertEqual(bck.counit(t), m(t))

    def test_apply_negative_power_scalar(self):
        func_ = bck.character(lambda x: 1 if x is E else x.nodes())
        m = (func_**3) * (func_ ** (-3))
        for t in labelled_trees:
            self.assertEqual(bck.counit(t), m(t))
