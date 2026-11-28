#!/usr/bin/env python3
"""Run TusoVEP on one benchmark and compare with the recorded value.

    python examples/run_benchmark.py caqtl_smc_variant_coefficient_human
    python examples/run_benchmark.py --list
"""
import os
import sys
import json
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import pandas as pd                      # noqa: E402
import paths as PATHS                    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("benchmark", nargs="?", help="benchmark name (see --list)")
ap.add_argument("--list", action="store_true", help="list the 19 benchmarks and exit")
a = ap.parse_args()

exp = pd.read_csv(PATHS.EXPECTED_RESULTS)

if a.list or not a.benchmark:
    w = exp.benchmark.str.len().max()
    print(f"{'benchmark'.ljust(w)}  {'route':8s} {'n':>7s}  {'AGSS':>8s}  label")
    for _, r in exp.iterrows():
        print(f"{r.benchmark.ljust(w)}  {r.route:8s} {r.n_labeled:7d}  "
              f"{r.agss:8.5f}  {r.label}")
    print(f"\n{len(exp)} benchmarks. The six on the 'pearson' route are the slow "
          f"ones: a nested\nsearch over thousands of configurations inside every fold.")
    sys.exit(0)

if a.benchmark not in set(exp.benchmark):
    sys.exit(f"unknown benchmark {a.benchmark!r} -- run with --list")

row = exp[exp.benchmark == a.benchmark].iloc[0]
print(f"benchmark : {a.benchmark}")
print(f"            {row.label}, {row.route} route, "
      f"{row.n_labeled} labelled variants, metric {row.metric_family}")
print(f"recorded  : AlphaGenome {row.alphagenome_metric:.5f} -> "
      f"TusoVEP {row.tusovep_metric:.5f}  (AGSS {row.agss:+.5f})")
print("running ...", flush=True)

os.environ["BENCHES"] = a.benchmark
import tusovep                            # noqa: E402
tusovep.main()

out = os.path.join(tusovep.OUT_ROOT, f"{a.benchmark}.json")
if os.path.exists(out):
    got = json.load(open(out))
    print()
    print(f"this run  : AlphaGenome {got['ag_ref']:.5f} -> TusoVEP {got['metric']:.5f}")
    d = abs(got["metric"] - row.tusovep_metric)
    print("            " + ("matches the recorded value" if d < 1e-6
                            else f"differs by {d:.2e}"))
