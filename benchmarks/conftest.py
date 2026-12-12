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

import sys

import pytest
from kauri import Map


def clear_kauri_caches(*_args, **_kwargs):
    """Reset every memoisation cache in kauri.

    Most algebraic operations are memoised with ``functools.cache`` or a
    per-``Map`` result cache. Without a reset, every round after the first
    would only measure dictionary lookups.
    """
    for name, module in list(sys.modules.items()):
        if module is None or not (name == "kauri" or name.startswith("kauri.")):
            continue
        for obj in vars(module).values():
            if isinstance(obj, Map):
                obj._cache.clear()
            elif callable(getattr(obj, "cache_clear", None)):
                obj.cache_clear()


@pytest.fixture
def run_cold(benchmark):
    """Benchmark ``fn(*args)`` with all kauri caches cleared before each round."""

    def _run(fn, *args):
        return benchmark.pedantic(fn, args=args, setup=clear_kauri_caches, rounds=3)

    return _run
