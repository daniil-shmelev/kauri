# Copyright 2025 Daniil Shmelev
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

"""
Performance benchmarks for kauri, run with pytest-codspeed.

Each benchmark clears kauri's memoisation caches before every round (see
``conftest.py``), so it measures the full computation, not a cache lookup.
"""

import kauri as kr
import kauri.bck as bck
import kauri.cem as cem
import kauri.gl as gl
import kauri.mkw as mkw
import kauri.nck as nck
import kauri.pgl as pgl
import pytest
import sympy as sp

# ---------------------------------------------------------------------------
# Tree generation
# ---------------------------------------------------------------------------


def test_trees_of_order(run_cold):
    trees = run_cold(lambda: list(kr.trees_of_order(9)))
    assert len(trees) == 286


def test_planar_trees_of_order(run_cold):
    trees = run_cold(lambda: list(kr.planar_trees_of_order(8)))
    assert len(trees) == 429


def test_ordered_forests_up_to_order(run_cold):
    forests = run_cold(lambda: list(kr.ordered_forests_up_to_order(6)))
    assert len(forests) > 0


def test_colored_trees_of_order(run_cold):
    trees = run_cold(lambda: list(kr.colored_trees_of_order(5, 2)))
    assert len(trees) > 0


# ---------------------------------------------------------------------------
# Hopf algebras: coproduct and antipode over all trees of a given order
# ---------------------------------------------------------------------------

NONPLANAR_ORDER = 6
PLANAR_ORDER = 5


def _apply_all(fn, trees):
    return [fn(t) for t in trees]


@pytest.mark.parametrize("algebra", [bck, cem, gl], ids=["bck", "cem", "gl"])
def test_nonplanar_coproduct(run_cold, algebra):
    trees = list(kr.trees_of_order(NONPLANAR_ORDER))
    run_cold(_apply_all, algebra.coproduct, trees)


@pytest.mark.parametrize("algebra", [bck, cem, gl], ids=["bck", "cem", "gl"])
def test_nonplanar_antipode(run_cold, algebra):
    trees = list(kr.trees_of_order(NONPLANAR_ORDER))
    run_cold(_apply_all, algebra.antipode, trees)


@pytest.mark.parametrize("algebra", [nck, pgl, mkw], ids=["nck", "pgl", "mkw"])
def test_planar_coproduct(run_cold, algebra):
    trees = list(kr.planar_trees_of_order(PLANAR_ORDER))
    run_cold(_apply_all, algebra.coproduct, trees)


@pytest.mark.parametrize("algebra", [nck, pgl, mkw], ids=["nck", "pgl", "mkw"])
def test_planar_antipode(run_cold, algebra):
    trees = list(kr.planar_trees_of_order(PLANAR_ORDER))
    run_cold(_apply_all, algebra.antipode, trees)


# ---------------------------------------------------------------------------
# Products
# ---------------------------------------------------------------------------


def _all_products(product, trees):
    return [product(s, t) for s in trees for t in trees]


def test_gl_product(run_cold):
    trees = list(kr.trees_up_to_order(4))[1:]  # GL product excludes the empty tree
    run_cold(_all_products, gl.product, trees)


def test_pgl_product(run_cold):
    trees = list(kr.planar_trees_up_to_order(4))[1:]  # PGL product excludes the empty tree
    run_cold(_all_products, pgl.product, trees)


def test_mkw_shuffle_product(run_cold):
    forests = list(kr.ordered_forests_up_to_order(4))
    run_cold(_all_products, mkw.shuffle_product, forests)


# ---------------------------------------------------------------------------
# Character maps
# ---------------------------------------------------------------------------


def _evaluate_map(make_map, trees):
    m = make_map()
    return [m(t) for t in trees]


@pytest.mark.parametrize(
    "make_map",
    [
        lambda: kr.exact_weights**-1,
        lambda: kr.exact_weights.log(),
        lambda: kr.exact_weights.modified_equation(),
        lambda: bck.map_product(kr.exact_weights, kr.sign),
        lambda: cem.map_product(kr.exact_weights, kr.exact_weights),
    ],
    ids=["bck_inverse", "log", "modified_equation", "bck_map_product", "cem_map_product"],
)
def test_map(run_cold, make_map):
    trees = list(kr.trees_up_to_order(NONPLANAR_ORDER))
    run_cold(_evaluate_map, make_map, trees)


# ---------------------------------------------------------------------------
# Runge-Kutta methods and B-series
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method",
    [kr.rk4, kr.nystrom_rk5, kr.gauss6],
    ids=["rk4", "nystrom_rk5", "gauss6"],
)
def test_rk_order(run_cold, method):
    # A fresh RK instance so that its elementary weight cache starts empty.
    order = run_cold(lambda: kr.RK(method.a, method.b).order())
    assert order == method.order()


def test_rk_antisymmetric_order(run_cold):
    run_cold(lambda: kr.RK(kr.rk4.a, kr.rk4.b).antisymmetric_order())


def test_rk_order_cond(run_cold):
    trees = list(kr.trees_of_order(5))
    run_cold(lambda: [kr.rk_order_cond(t, s=4, explicit=True) for t in trees])


def test_bseries_rk4(run_cold):
    y1 = sp.symbols("y1")
    y = sp.Matrix([y1])
    f = sp.Matrix([y1**2])

    def build():
        weights = kr.RK(kr.rk4.a, kr.rk4.b).elementary_weights_map()
        return kr.BSeries(y, f, weights=weights, order=5).series()

    run_cold(build)
