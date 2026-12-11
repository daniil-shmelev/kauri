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

"""Lightweight local benchmark runner (no pytest-codspeed required).

Usage:
    python3 benchmarks/run_local.py
    python3 benchmarks/run_local.py --repeats 3 --save baseline.json
    python3 benchmarks/run_local.py --repeats 3 --compare baseline.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

# Allow running directly as `python3 benchmarks/run_local.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import benchmarks.test_benchmarks as bench_mod  # noqa: E402


class _LocalBenchmark:
    """Minimal stand-in for the pytest-codspeed / pytest-benchmark fixture."""

    def __init__(self, repeats: int) -> None:
        self.repeats = repeats
        self.median_ms: float = 0.0

    def pedantic(self, target, setup=None, rounds=1, iterations=1):
        samples_ms = []
        for _ in range(self.repeats):
            args, kwargs = setup() if setup is not None else ((), {})
            t0 = time.perf_counter()
            for _ in range(iterations):
                res = target(*args, **kwargs)
            t1 = time.perf_counter()
            samples_ms.append((t1 - t0) * 1000.0)
        self.median_ms = statistics.median(samples_ms)
        return res


def run_all(repeats: int) -> dict[str, float]:
    results: dict[str, float] = {}
    for name in sorted(dir(bench_mod)):
        if not name.startswith("test_bench_"):
            continue
        fn = getattr(bench_mod, name)
        runner = _LocalBenchmark(repeats=repeats)
        fn(runner)
        results[name] = runner.median_ms
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run kauri benchmarks locally.")
    parser.add_argument("--repeats", type=int, default=3, help="Number of cold runs per benchmark")
    parser.add_argument("--save", type=Path, default=None, help="Save results JSON to path")
    parser.add_argument(
        "--compare", type=Path, default=None, help="Compare against baseline JSON path"
    )
    args = parser.parse_args()

    results = run_all(args.repeats)

    baseline = None
    if args.compare is not None:
        baseline = json.loads(args.compare.read_text())

    if baseline is None:
        print(f"{'Benchmark':<52} {'Median (ms)':>12}")
        print("-" * 66)
        for name, ms in results.items():
            print(f"{name:<52} {ms:>12.2f}")
    else:
        print(f"{'Benchmark':<46} {'Base (ms)':>10} {'Curr (ms)':>10} {'Speedup':>10}")
        print("-" * 80)
        regressions = []
        for name, ms in results.items():
            base_ms = baseline.get(name)
            if base_ms is None:
                print(f"{name:<46} {'N/A':>10} {ms:>10.2f} {'N/A':>10}")
                continue
            speedup = base_ms / ms if ms > 0 else float("inf")
            flag = "  <-- SLOWER" if speedup < 0.98 else ""
            if speedup < 0.98:
                regressions.append((name, base_ms, ms, speedup))
            print(f"{name:<46} {base_ms:>10.2f} {ms:>10.2f} {speedup:>9.2f}x{flag}")
        if regressions:
            print(f"\nWARNING: {len(regressions)} benchmark(s) slower than baseline.")

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved baseline to {args.save}")


if __name__ == "__main__":
    main()
