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

"""Exhaustive verification of Python's ``a == b => hash(a) == hash(b)`` contract in kauri v3."""

import copy
import pickle
import unittest
from fractions import Fraction

from kauri import (
    EMPTY_FOREST,
    EMPTY_ORDERED_FOREST,
    ZERO,
    Forest,
    LinearCombination,
    OrderedForest,
    PlanarTree,
    Tensor,
    Tree,
)


class HashEqualityInvariantTests(unittest.TestCase):
    def _assert_equiv_class(self, elements):
        for a in elements:
            for b in elements:
                self.assertEqual(a, b, msg=f"{a!r} != {b!r}")
                self.assertEqual(hash(a), hash(b), msg=f"hash({a!r}) != hash({b!r})")

    def test_unit_equivalence_class(self):
        self._assert_equiv_class(
            [
                1,
                1.0,
                Fraction(1, 1),
                EMPTY_FOREST,
                EMPTY_ORDERED_FOREST,
                Forest(()),
                OrderedForest(()),
                LinearCombination({EMPTY_FOREST: 1}),
                LinearCombination({EMPTY_FOREST: 1.0}),
                LinearCombination({EMPTY_ORDERED_FOREST: Fraction(1, 1)}),
            ]
        )

    def test_zero_equivalence_class(self):
        t = Tree([])
        pt = PlanarTree([])
        self._assert_equiv_class(
            [
                0,
                0.0,
                Fraction(0, 1),
                ZERO,
                LinearCombination(),
                t - t,
                pt - pt,
                0 * t,
                0.0 * (t @ t),
            ]
        )

    def test_scalar_multiple_of_unit_class(self):
        self._assert_equiv_class(
            [
                5,
                5.0,
                Fraction(5, 1),
                5 * EMPTY_FOREST,
                5 * EMPTY_ORDERED_FOREST,
                LinearCombination({EMPTY_FOREST: 5}),
                LinearCombination({EMPTY_ORDERED_FOREST: Fraction(5, 1)}),
            ]
        )

    def test_single_tree_cross_class(self):
        t1 = Tree([[], [[]]])
        t2 = Tree([[[]], []])
        self._assert_equiv_class(
            [
                t1,
                t2,
                Forest([t1]),
                Forest([t2]),
                LinearCombination({t1: 1}),
                LinearCombination({Forest([t2]): 1.0}),
                1 * t1,
                t1 * EMPTY_FOREST,
            ]
        )

    def test_planar_tree_cross_class(self):
        pt = PlanarTree([[], [[]]])
        self._assert_equiv_class(
            [
                pt,
                OrderedForest([pt]),
                LinearCombination({pt: 1}),
                1 * pt,
                pt * EMPTY_ORDERED_FOREST,
            ]
        )

    def test_tensor_cross_class(self):
        t1 = Tree([])
        t2 = Tree([[]])
        ten1 = t1 @ t2
        ten2 = Forest([t1]) @ Forest([t2])
        self._assert_equiv_class(
            [
                ten1,
                ten2,
                Tensor((t1, t2)),
                Tensor((Forest([t1]), Forest([t2]))),
                LinearCombination({ten1: 1}),
                1 * ten1,
            ]
        )

    def test_dict_and_set_interoperability(self):
        t = Tree([[], [[]]])
        d = {t: "found"}
        self.assertEqual(d[Forest([t])], "found")
        self.assertEqual(d[LinearCombination({t: 1})], "found")
        self.assertEqual(len({t, Forest([t]), LinearCombination({t: 1})}), 1)

    def test_domain_isolation(self):
        t = Tree([])
        pt = PlanarTree([])
        self.assertNotEqual(t, pt)
        with self.assertRaises(TypeError):
            _ = t + pt
        with self.assertRaises(TypeError):
            _ = t * pt
        with self.assertRaises(TypeError):
            _ = (2 * t) + (2 * pt)
        with self.assertRaises(TypeError):
            _ = (t @ t) + 1

    def test_copy_and_pickle(self):
        objs = [
            Tree([[], [[]]]),
            PlanarTree([[], [[]]]),
            Tree([]) * Tree([[]]),
            PlanarTree([]) * PlanarTree([[]]),
            EMPTY_FOREST,
            EMPTY_ORDERED_FOREST,
            ZERO,
            Tree([]) @ Tree([[]]) @ Tree([[], []]),
            2 * Tree([]) - 3 * (Tree([]) * Tree([[]])),
        ]
        for obj in objs:
            self.assertIs(copy.copy(obj), obj)
            self.assertIs(copy.deepcopy(obj), obj)
            restored = pickle.loads(pickle.dumps(obj))
            self.assertEqual(restored, obj)
            self.assertEqual(hash(restored), hash(obj))
