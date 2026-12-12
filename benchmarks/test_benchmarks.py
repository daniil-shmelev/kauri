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

"""CodSpeed / pytest-benchmark suite for core kauri v3 operations."""

from __future__ import annotations

import gc
import sys

import kauri as kr
from kauri import (
    EES27,
    bck,
    cem,
    cfree_rk4,
    gl,
    lb_substitution,
    mkw,
    nck,
    oddeven,
    pgl,
    planar_oddeven,
)


def _clear_all_caches() -> None:
    """Clear all functools caches, HopfAlgebra caches, and Map caches across kauri."""
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not (mod_name == "kauri" or mod_name.startswith("kauri.")):
            continue
        for obj in vars(mod).values():
            cache_clear = getattr(obj, "cache_clear", None)
            if callable(cache_clear):
                cache_clear()

    for alg in (bck, cem, gl, mkw, nck, pgl, lb_substitution):
        alg.clear_cache()

    cfree_rk4._lb_character = None
    cfree_rk4._symmetry_defect = None

    for obj in gc.get_objects():
        if isinstance(obj, kr.Map):
            obj._cache.clear()


# Pre-built inputs (excluded from algebraic operation timings)
_TREES_UP_TO_6 = tuple(kr.trees_up_to_order(6))
_TREES_1_TO_6 = tuple(t for t in _TREES_UP_TO_6 if t.nodes() >= 1)
_TREES_1_TO_5 = tuple(t for t in _TREES_1_TO_6 if t.nodes() <= 5)
_COLORED_TREES_D2_1_TO_5 = tuple(t for t in kr.colored_trees_up_to_order(5, 2) if t.nodes() >= 1)
_PLANAR_UP_TO_5 = tuple(kr.planar_trees_up_to_order(5))
_PLANAR_1_TO_5 = tuple(t for t in _PLANAR_UP_TO_5 if t.nodes() >= 1)
_PLANAR_1_TO_4 = tuple(t for t in _PLANAR_1_TO_5 if t.nodes() <= 4)
_ORDERED_FORESTS_UP_TO_5 = tuple(kr.ordered_forests_up_to_order(5))


def _bench_cold(benchmark, target, *args):
    """Run ``target(*args)`` with all kauri caches cleared in setup."""

    def setup():
        _clear_all_caches()
        return args, {}

    return benchmark.pedantic(target, setup=setup, rounds=1, iterations=1)


# ---------------------------------------------------------------------------
# Enumeration & pySigLib indexing
# ---------------------------------------------------------------------------


def test_bench_trees_up_to_order_8(benchmark):
    _bench_cold(benchmark, lambda: list(kr.trees_up_to_order(8)))


def test_bench_planar_trees_up_to_order_7(benchmark):
    _bench_cold(benchmark, lambda: list(kr.planar_trees_up_to_order(7)))


def test_bench_colored_trees_d2_order6(benchmark):
    _bench_cold(benchmark, lambda: kr.colored_trees(2, 6))


def test_bench_ordered_forests_up_to_order_6(benchmark):
    _bench_cold(benchmark, lambda: list(kr.ordered_forests_up_to_order(6)))


def test_bench_canonical_to_recursive_perm_d2_order6(benchmark):
    _bench_cold(benchmark, lambda: kr.canonical_to_recursive_permutation(2, 6))


# ---------------------------------------------------------------------------
# Hopf algebra coproducts & antipodes
# ---------------------------------------------------------------------------


def test_bench_bck_antipode_order6(benchmark):
    _bench_cold(benchmark, lambda trees: [bck.antipode(t) for t in trees], _TREES_UP_TO_6)


def test_bench_cem_coproduct_order6(benchmark):
    _bench_cold(benchmark, lambda trees: [cem.coproduct(t) for t in trees], _TREES_1_TO_6)


def test_bench_cem_antipode_order5(benchmark):
    _bench_cold(benchmark, lambda trees: [cem.antipode(t) for t in trees], _TREES_1_TO_5)


def test_bench_cem_coproduct_colored_d2_order5(benchmark):
    _bench_cold(
        benchmark,
        lambda trees: [cem.coproduct(t) for t in trees],
        _COLORED_TREES_D2_1_TO_5,
    )


def test_bench_nck_antipode_order5(benchmark):
    _bench_cold(benchmark, lambda trees: [nck.antipode(t) for t in trees], _PLANAR_UP_TO_5)


def test_bench_gl_antipode_order5(benchmark):
    _bench_cold(benchmark, lambda trees: [gl.antipode(t) for t in trees], _TREES_1_TO_5)


def test_bench_pgl_antipode_order4(benchmark):
    _bench_cold(benchmark, lambda trees: [pgl.antipode(t) for t in trees], _PLANAR_1_TO_4)


def test_bench_mkw_antipode_order5(benchmark):
    _bench_cold(benchmark, lambda trees: [mkw.antipode(t) for t in trees], _PLANAR_UP_TO_5)


def test_bench_mkw_forest_coproduct_order5(benchmark):
    _bench_cold(
        benchmark,
        lambda forests: [mkw.coproduct(f) for f in forests],
        _ORDERED_FORESTS_UP_TO_5,
    )


# ---------------------------------------------------------------------------
# Odd-even decompositions
# ---------------------------------------------------------------------------


def test_bench_oddeven_plus_order6(benchmark):
    _bench_cold(benchmark, lambda trees: [oddeven.plus(t) for t in trees], _TREES_UP_TO_6)


def test_bench_planar_oddeven_plus_order5(benchmark):
    _bench_cold(
        benchmark,
        lambda trees: [planar_oddeven.plus(t) for t in trees],
        _PLANAR_UP_TO_5,
    )


# ---------------------------------------------------------------------------
# Integrators & substitution
# ---------------------------------------------------------------------------


def test_bench_ees27_antisymmetric_order(benchmark):
    _bench_cold(benchmark, lambda: EES27(0.1).antisymmetric_order())


def test_bench_cfree_rk4_planar_order(benchmark):
    _bench_cold(benchmark, cfree_rk4.planar_order)


def test_bench_lb_substitution_delta_w_order5(benchmark):
    _bench_cold(
        benchmark,
        lambda forests: [lb_substitution.delta_w_terms(f) for f in forests],
        _ORDERED_FORESTS_UP_TO_5,
    )
