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

from kauri import EMPTY_FOREST, Forest, LinearCombination, Tree
from kauri import Tree as T


class LabelledTests(unittest.TestCase):
    def test_init(self):
        t = Tree([[], []])
        self.assertEqual(t.color, 0)
        self.assertEqual(t.children, (Tree([]), Tree([])))
        self.assertEqual(t.to_bracket(include_zero_colors=True), [[0], [0], 0])

        t = Tree([[1], 0])
        self.assertEqual(t.color, 0)
        self.assertEqual(t.children, (Tree([1]),))
        self.assertEqual(t.to_bracket(), [[1], 0])

        t_kw = Tree([[]], color=3)
        self.assertEqual(t_kw.color, 3)

        with self.assertRaises(TypeError):
            Tree(0)
        with self.assertRaises(TypeError):
            Tree(None)
        with self.assertRaises(ValueError):
            Tree([[], [], "s"])
        with self.assertRaises(ValueError):
            Tree([0, [], [1]])
        with self.assertRaises(ValueError):
            Tree([0, 0])
        with self.assertRaises(ValueError):
            Tree([-1])

    def test_repr(self):
        t = T([[[1], 2], [1], 2])
        self.assertEqual(repr(t), "[[[1], 2], [1], 2]")
        self.assertEqual(repr(Forest([t])), "[[[1], 2], [1], 2]")
        self.assertEqual(repr(LinearCombination({t: 1})), "[[[1], 2], [1], 2]")
        self.assertEqual(repr(2 * t), "2 * [[[1], 2], [1], 2]")

    def test_equality(self):
        t1 = Tree([[[3], [2], 1], [2]])
        t2 = Tree([[2], [[2], [3], 1]])
        self.assertEqual(t1, t2)
        self.assertEqual(hash(t1), hash(t2))

    def test_colors(self):
        self.assertEqual(0, EMPTY_FOREST.colors())
        self.assertEqual(1, T([]).colors())
        self.assertEqual(1, T([0]).colors())
        self.assertEqual(10, T([9]).colors())
        self.assertEqual(6, T([[[5], 2], 1]).colors())

    def test_colored_sigma(self):
        """Colored symmetry factor respects node colors (v3 correctness fix)."""
        self.assertEqual(T([[], []]).sigma(), 2)
        self.assertEqual(T([[1], [2], 0]).sigma(), 1)
        self.assertEqual(T([[1], [1], 0]).sigma(), 2)
        self.assertEqual(T([[0], [1], [1], 0]).sigma(), 2)
        self.assertEqual(T([[1], [1], [1], 0]).sigma(), 6)

    def test_hashable_non_int_colors(self):
        t = Tree.from_children([Tree([], color="a"), Tree([], color="b")], color="root")
        self.assertEqual(t.color, "root")
        self.assertEqual(t.sigma(), 1)
        self.assertEqual(t.colors(), 3)
        t_sym = Tree.from_children([Tree([], color="a"), Tree([], color="a")], color="root")
        self.assertEqual(t_sym.sigma(), 2)

    def test_totally_ordered(self):
        self.assertTrue(T([0]) < T([1]))
        self.assertTrue(T([[[3], 1], [1]]) < T([[[6], 0], [0]]))
        self.assertTrue(T([[[1], 0], [0], 0]) > T([[[0], 1], [1], 1]))
        self.assertTrue(T([[[1], 0], [0], 0]) < T([[[1], 1], [1], 1]))
