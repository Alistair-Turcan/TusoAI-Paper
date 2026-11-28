#!/usr/bin/env python3
"""Run TusoVEP on a bundled dataset."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluator import BENCHMARKS


def main():
    names = [benchmark.name for benchmark in BENCHMARKS]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", nargs="?", choices=names)
    parser.add_argument("--list", action="store_true", help="list dataset names")
    args = parser.parse_args()
    if args.list or args.benchmark is None:
        print("\n".join(names))
        return

    os.environ["BENCHES"] = args.benchmark
    from tusovep import main as run

    run()


if __name__ == "__main__":
    main()
