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
    EES25,
    EES27,
    EMPTY_FOREST,
    Tree,
    backward_euler,
    bck,
    crank_nicolson,
    euler,
    exact_weights,
    gauss6,
    heun_rk2,
    heun_rk3,
    implicit_midpoint,
    kutta_rk3,
    lobatto6,
    midpoint,
    nystrom_rk5,
    radau_iia,
    ralston_rk3,
    ralston_rk4,
    rk4,
    rk_order_cond,
    rk_symbolic_weight,
    trees_up_to_order,
)
from kauri import Tree as T

trees = [
    EMPTY_FOREST,
    T([]),
    T([[]]),
    T([[], []]),
    T([[[]]]),
    T([[], [], []]),
    T([[], [[]]]),
    T([[[], []]]),
    T([[[[]]]]),
]


class RKTests(unittest.TestCase):
    def test_elementary_weights(self):
        rk_weights = rk4.elementary_weights_map()
        for t in trees:
            self.assertAlmostEqual(exact_weights(t), rk_weights(t))

    def test_order(self):
        methods = [
            euler,
            heun_rk2,
            midpoint,
            kutta_rk3,
            heun_rk3,
            ralston_rk3,
            rk4,
            ralston_rk4,
            nystrom_rk5,
            backward_euler,
            implicit_midpoint,
            crank_nicolson,
            gauss6,
            radau_iia,
            lobatto6,
        ]
        orders = [1, 2, 2, 3, 3, 3, 4, 4, 5, 1, 2, 2, 6, 5, 6]
        for m, order in zip(methods, orders):
            self.assertEqual(order, m.order(), msg=m.name)

    def test_symbolic_weight_and_order_cond(self):
        t = Tree([[], []])
        self.assertEqual("a10**2*b1 + b2*(a20 + a21)**2", str(rk_symbolic_weight(t, 3, True)))
        self.assertEqual("a10**2*b1 + b2*(a20 + a21)**2 - 1/3", str(rk_order_cond(t, 3, True)))

    def test_inverse(self):
        comp = rk4 * (rk4 ** (-1))
        m = comp.elementary_weights_map()
        for t in trees_up_to_order(5):
            self.assertAlmostEqual(bck.counit(t), m(t))

    def test_ees25_and_ees27_order(self):
        rk25 = EES25(0.1)
        self.assertEqual(2, rk25.order())
        self.assertEqual(5, rk25.antisymmetric_order())

        rk27 = EES27(0.1)
        self.assertEqual(2, rk27.order())
        self.assertEqual(7, rk27.antisymmetric_order())
