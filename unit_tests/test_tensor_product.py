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

from kauri import (
    EMPTY_FOREST,
    EMPTY_ORDERED_FOREST,
    LinearCombination,
    OrderedForest,
    PlanarTree,
    Tensor,
)
from kauri import Tree as T


class TensorProductTests(unittest.TestCase):
    def test_tensor_sum(self):
        t1 = T([]) @ T([[]]) + (T([]) * T([])) @ T([[], []])
        t2 = LinearCombination(
            {
                Tensor((T([]), T([[]]))): 1,
                Tensor((T([]) * T([]), T([[], []]))): 1,
            }
        )
        self.assertEqual(t1, t2)

    def test_nfold_tensor_associativity(self):
        a, b, c = T([]), T([[]]), T([[], []])
        t_left = (a @ b) @ c
        t_right = a @ (b @ c)
        self.assertIsInstance(t_left, Tensor)
        self.assertEqual(t_left.rank, 3)
        self.assertEqual(t_left, t_right)
        self.assertEqual(hash(t_left), hash(t_right))

    def test_planar_tensor(self):
        PT = PlanarTree
        tp = EMPTY_ORDERED_FOREST @ PT([]) + PT([]) @ EMPTY_ORDERED_FOREST
        self.assertIsInstance(tp, LinearCombination)
        self.assertEqual(len(tp), 2)
        self.assertEqual(tp[EMPTY_ORDERED_FOREST @ PT([])], 1)
        self.assertEqual(tp[PT([]) @ EMPTY_ORDERED_FOREST], 1)

    def test_planar_tensor_merge(self):
        PT = PlanarTree
        tp = PT([]) @ PT([[]]) + 2 * (PT([]) @ PT([[]]))
        self.assertEqual(len(tp), 1)
        self.assertEqual(tp[PT([]) @ PT([[]])], 3)

    def test_planar_tensor_order_sensitive(self):
        PT = PlanarTree
        f1 = OrderedForest((PT([]), PT([[]])))
        f2 = OrderedForest((PT([[]]), PT([])))
        tp1 = f1 @ EMPTY_ORDERED_FOREST
        tp2 = f2 @ EMPTY_ORDERED_FOREST
        self.assertNotEqual(tp1, tp2)

    def test_tensor_componentwise_mul(self):
        t1 = T([]) @ EMPTY_FOREST
        t2 = EMPTY_FOREST @ T([[]])
        self.assertEqual(t1 * t2, T([]) @ T([[]]))
