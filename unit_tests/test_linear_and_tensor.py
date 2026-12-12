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

"""Tests for LinearCombination, n-fold Tensor, tensor_apply, and SVG/formatter display."""

import unittest
from fractions import Fraction

import sympy as sp
from kauri import (
    EMPTY_FOREST,
    ZERO,
    Forest,
    LinearCombination,
    Tensor,
    Tree,
    bck,
    ident,
    tensor_apply,
    to_svg,
)
from kauri.display import format_expr, register_formatter

T = Tree


class LinearCombinationAndTensorTests(unittest.TestCase):
    def test_o1_indexing_and_membership(self):
        t1, t2, t3 = T([]), T([[]]), T([[], []])
        expr = 2 * t1 - Fraction(1, 3) * (t1 * t2) + 5
        self.assertEqual(expr[t1], 2)
        self.assertEqual(expr[Forest([t1])], 2)
        self.assertEqual(expr[t1 * t2], Fraction(-1, 3))
        self.assertEqual(expr[EMPTY_FOREST], 5)
        self.assertEqual(expr[t3], 0)
        self.assertIn(t1, expr)
        self.assertIn(Forest([t1]), expr)
        self.assertNotIn(t3, expr)

    def test_map_coeffs_and_simplify_tol(self):
        t1, t2 = T([]), T([[]])
        expr = 1e-13 * t1 + 2.0 * t2
        self.assertEqual(expr.simplify(tol=1e-10), 2.0 * t2)

        exact = LinearCombination({t1: Fraction(1, 2), t2: Fraction(3, 4)})
        doubled = exact.map_coeffs(lambda c: 2 * c)
        self.assertEqual(doubled[t1], Fraction(1))
        self.assertEqual(doubled[t2], Fraction(3, 2))
        floats = exact.map_coeffs(float)
        self.assertIsInstance(floats[t1], float)

    def test_map_basis_linear_extension(self):
        t1, t2 = T([]), T([[]])
        expr = 3 * t1 - 2 * t2
        self.assertEqual(expr.map_basis(lambda b: b.nodes()), 3 * 1 - 2 * 2)
        self.assertEqual(expr.map_basis(lambda b: b.join()), 3 * T([[]]) - 2 * T([[[]]]))

    def test_apply_product(self):
        t = T([[], []])
        cp = bck.coproduct(t)
        # mu(S @ id)(Delta(t)) == 0
        s_cp = (bck.antipode @ ident)(cp)
        self.assertEqual(s_cp.apply_product(bck.product), 0)

    def test_rank_3_and_4_tensors(self):
        a, b, c, d = T([]), T([[]]), T([[], []]), T([[[]]])
        t3 = a @ b @ c
        t4 = (a @ b) @ (c @ d)
        self.assertIsInstance(t3, Tensor)
        self.assertEqual(t3.rank, 3)
        self.assertEqual(tuple(t3), (a, b, c))
        self.assertEqual(t4.rank, 4)
        self.assertEqual(t4[2], c)

        # Bilinear expansion across LinearCombinations
        lc = (a + 2 * b) @ (c - d)
        self.assertEqual(lc[a @ c], 1)
        self.assertEqual(lc[a @ d], -1)
        self.assertEqual(lc[b @ c], 2)
        self.assertEqual(lc[b @ d], -2)
        self.assertEqual(ZERO @ a, ZERO)
        self.assertEqual(a @ ZERO, ZERO)

    def test_tensor_apply_and_tensor_map_associativity(self):
        t = T([[], []])
        cp = bck.coproduct(t)
        m1 = (bck.coproduct @ ident) @ ident
        m2 = bck.coproduct @ (ident @ ident)
        self.assertEqual(m1.rank, 3)
        self.assertEqual(m2.rank, 3)
        # 4-fold iterated coproduct via rank-3 TensorMap on rank-3 Tensor
        t3 = (bck.coproduct @ ident)(cp)
        self.assertEqual(m1(t3), m2(t3))

        # Scalar contraction through tensor_apply
        val = tensor_apply((lambda x: x.nodes(), lambda x: x.nodes()), T([]) @ T([[]]))
        self.assertEqual(val, 2)

    def test_sympy_and_fraction_rings(self):
        x, y = sp.symbols("x y")
        t1, t2 = T([]), T([[]])
        expr = (x * t1 + y * t2) * (t1 - t2)
        self.assertEqual(expr[t1 * t1], x)
        self.assertEqual(expr[t2 * t2], -y)
        self.assertEqual(expr[t1 * t2], y - x)

    def test_svg_rendering_and_formatter_registry(self):
        t = T([[], [[]]])
        svg_tree = to_svg(t)
        self.assertIn("<svg", svg_tree)
        self.assertIn("</svg>", svg_tree)

        # 3-fold tensor SVG
        svg_t3 = to_svg(t @ T([]) @ EMPTY_FOREST)
        self.assertEqual(svg_t3.count("\u2297"), 2)

        # Custom formatter registration
        register_formatter("nodes_summary", lambda obj: f"nodes={obj.nodes()}")
        self.assertEqual(format_expr(t, fmt="nodes_summary"), "nodes=4")
        self.assertEqual(format_expr(t, fmt="svg"), svg_tree)
