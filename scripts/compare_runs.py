#!/usr/bin/env python
"""Paired participant-level bootstrap between two run directories (B against A).

Uses the per-video nested (found, total) seconds saved by train_cv.py / train_stack.py, so both runs
are scored with post-processing tuned out-of-fold.  Every cross-validation video is included (a video
that only one run predicts on still contributes that run's false-positive seconds).  Prints the verdict
under the adoption rules: normal change: delta >= +0.005 and P(improve) >= 0.85; complex addition:
delta >= +0.01 and >= 0.90.

Usage:  python scripts/compare_runs.py RUN_A RUN_B [--complex]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slacking.dataset import load_data  # noqa: E402
from slacking.validation import paired_bootstrap  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--complex", action="store_true", help="apply the stricter threshold for complex additions")
    ap.add_argument("--features", default="fe1")
    ap.add_argument("--cv-seed", type=int, default=0)
    args = ap.parse_args()
    sa = np.load(ROOT / "runs" / args.a / "nested_stats.npy")
    sb = np.load(ROOT / "runs" / args.b / "nested_stats.npy")
    data = load_data(args.features)
    used = (data.video_fold(args.cv_seed) != -1) & data.cached
    people = data.person_index()
    _, person = np.unique(people[used], return_inverse=True)
    res = paired_bootstrap(sa[used, 0], sa[used, 1], sb[used, 0], sb[used, 1], person, n_boot=4000)
    need_delta, need_p = (0.01, 0.90) if args.complex else (0.005, 0.85)
    verdict = "ADOPT" if res["delta"] >= need_delta and res["p_improve"] >= need_p else "REJECT / keep parent"
    print(f"A={args.a}\nB={args.b}")
    print(f"F1 A {res['f1_a']:.4f}  F1 B {res['f1_b']:.4f}  delta {res['delta']:+.4f}  "
          f"95% CI [{res['delta_ci95'][0]:+.4f}, {res['delta_ci95'][1]:+.4f}]  P(B better) {res['p_improve']:.3f}")
    print(f"rule: delta >= {need_delta} and P >= {need_p}  ->  {verdict}")


if __name__ == "__main__":
    main()
