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

import unittest

from kauri import (
    EMPTY_FOREST,
    EMPTY_ORDERED_FOREST,
    OrderedForest,
    PlanarTree,
    Tree,
    bck,
    canonical_to_recursive_permutation,
    colored_ordered_forest_to_idx,
    colored_ordered_forests,
    colored_ordered_forests_of_order,
    colored_ordered_forests_up_to_order,
    colored_planar_tree_to_idx,
    colored_planar_trees_of_order,
    colored_planar_trees_up_to_order,
    colored_tree_to_idx,
    colored_trees,
    colored_trees_of_order,
    colored_trees_up_to_order,
    ident,
    idx_to_colored_ordered_forest,
    idx_to_colored_planar_tree,
    idx_to_colored_tree,
    ordered_forests_of_order,
    planar_canonical_to_recursive_permutation,
    planar_recursive_to_canonical_permutation,
    planar_trees_of_order,
    recursive_to_canonical_permutation,
    trees_of_order,
)


def _apply_colors(shape, color_iter, cls):
    c = next(color_iter)
    ch = tuple(_apply_colors(sub, color_iter, cls) for sub in shape.children)
    return cls.from_children(ch, color=c)


class ColoredTreeGenerationTests(unittest.TestCase):
    def test_d1_matches_unlabelled_counts(self):
        for n in range(1, 6):
            self.assertEqual(
                sum(1 for _ in trees_of_order(n)),
                sum(1 for _ in colored_trees_of_order(n, 1)),
            )

    def test_d2_known_counts(self):
        for n, count in {0: 1, 1: 2, 2: 4, 3: 14}.items():
            self.assertEqual(count, sum(1 for _ in colored_trees_of_order(n, 2)))

    def test_correctness_nodes_and_colors(self):
        for n in range(1, 5):
            for t in colored_trees_of_order(n, 3):
                self.assertEqual(t.nodes(), n)
                self.assertLessEqual(t.colors(), 3)

    def test_no_duplicates(self):
        for n in range(1, 5):
            for d in range(1, 4):
                trees = list(colored_trees_of_order(n, d))
                self.assertEqual(len(trees), len(set(trees)))

    def test_bck_antipode_property(self):
        m = bck.antipode * ident
        for t in colored_trees_up_to_order(4, 2):
            self.assertEqual(bck.counit(t), m(t), msg=repr(t))

    def test_round_trip_color_sequence(self):
        for t in colored_trees_of_order(3, 3):
            colors = t.color_sequence()
            reconstructed = _apply_colors(t.unlabelled(), iter(colors), Tree)
            self.assertEqual(t, reconstructed)

    def test_indexing_and_permutations(self):
        trees = colored_trees(2, 4)
        self.assertIs(trees[0], EMPTY_FOREST)
        for idx, t in enumerate(trees):
            self.assertEqual(colored_tree_to_idx(t, 2, 4), idx)
            self.assertEqual(idx_to_colored_tree(idx, 2, 4), t)

        perm = canonical_to_recursive_permutation(2, 4)
        inv = recursive_to_canonical_permutation(2, 4)
        self.assertEqual(len(perm), len(trees) - 1)
        self.assertEqual(inv[perm].tolist(), list(range(len(perm))))


class ColoredPlanarTreeGenerationTests(unittest.TestCase):
    def test_counts_and_types(self):
        for n in range(1, 6):
            catalan_count = sum(1 for _ in planar_trees_of_order(n))
            for d in range(1, 4):
                trees = list(colored_planar_trees_of_order(n, d))
                self.assertEqual(len(trees), catalan_count * d**n)
                self.assertEqual(len(trees), len(set(trees)))
                for t in trees:
                    self.assertIsInstance(t, PlanarTree)
                    self.assertEqual(t.nodes(), n)

    def test_order_zero_and_round_trip(self):
        trees = list(colored_planar_trees_up_to_order(0, 2))
        self.assertEqual(trees, [EMPTY_ORDERED_FOREST])
        for t in colored_planar_trees_of_order(3, 3):
            reconstructed = _apply_colors(t.unlabelled(), iter(t.color_sequence()), PlanarTree)
            self.assertEqual(t, reconstructed)

    def test_planar_indexing_and_permutations(self):
        trees = list(colored_planar_trees_up_to_order(3, 2))
        for idx, t in enumerate(trees):
            self.assertEqual(colored_planar_tree_to_idx(t, 2, 3), idx)
            self.assertEqual(idx_to_colored_planar_tree(idx, 2, 3), t)
        perm = planar_canonical_to_recursive_permutation(2, 3)
        inv = planar_recursive_to_canonical_permutation(2, 3)
        self.assertEqual(inv[perm].tolist(), list(range(len(perm))))


class ColoredOrderedForestGenerationTests(unittest.TestCase):
    def test_counts_and_ordering(self):
        for n, count in {0: 1, 1: 1, 2: 2, 3: 5, 4: 14}.items():
            self.assertEqual(sum(1 for _ in ordered_forests_of_order(n)), count)
        for n in range(0, 5):
            uncolored = sum(1 for _ in ordered_forests_of_order(n))
            for d in range(1, 4):
                colored = list(colored_ordered_forests_of_order(n, d))
                self.assertEqual(len(colored), uncolored * d**n)
                for f in colored:
                    self.assertIsInstance(f, OrderedForest)

        forests2 = list(colored_ordered_forests_of_order(2, 2))
        self.assertEqual([len(f) for f in forests2], [2, 2, 2, 2, 1, 1, 1, 1])

        forests0 = list(colored_ordered_forests_up_to_order(0, 2))
        self.assertEqual(forests0, [EMPTY_ORDERED_FOREST])

    def test_index_round_trip(self):
        forests = colored_ordered_forests(2, 3)
        for idx, forest in enumerate(forests):
            self.assertEqual(colored_ordered_forest_to_idx(forest, 2, 3), idx)
            self.assertEqual(idx_to_colored_ordered_forest(idx, 2, 3), forest)
