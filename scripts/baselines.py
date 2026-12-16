#!/usr/bin/env python
"""Baselines B0 (predict nothing), B1 (flag every second) and B2 (stillness heuristic).

B2 marks a step unfocused when it lies inside a stillness run at least T seconds long, for one of the
stillness definitions in the feature matrix.  The definition and T are chosen on the other folds and
scored on the held-out fold (nested), exactly like the learned models.  B3 (small LightGBM) is run with
`train_cv.py --only-prefix stat_,chg_,run_`.

Usage:  python scripts/baselines.py [--cv-seed 0]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slacking.dataset import load_data  # noqa: E402
from slacking.labels import mask_to_segments  # noqa: E402
from slacking.metric import overlap  # noqa: E402
from slacking.validation import bootstrap_f1  # noqa: E402


def stats_for(videos: list[dict], preds: list[list]) -> np.ndarray:
    out = np.zeros((len(videos), 2))
    for i, (v, p) in enumerate(zip(videos, preds)):
        act = sum(e - s for s, e in v["segments"])
        out[i] = (overlap(v["segments"], p) if p else 0.0, act + sum(e - s for s, e in p))
    return out


def pooled(st: np.ndarray) -> float:
    return float(2 * st[:, 0].sum() / st[:, 1].sum()) if st[:, 1].sum() else 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-seed", type=int, default=0)
    ap.add_argument("--features", default="fe1")
    args = ap.parse_args()
    data = load_data(args.features)
    vfold = data.video_fold(args.cv_seed)
    idx = [i for i in range(data.n_videos) if data.cached[i] and vfold[i] != -1]
    videos = [data.records[i] for i in idx]
    fold = vfold[idx]
    person = data.person_index()[idx]
    print(f"{len(idx)} cross-validation videos", flush=True)

    results = {}
    b0 = stats_for(videos, [[] for _ in videos])
    b1 = stats_for(videos, [[(0.0, v["duration"])] for v in videos])
    results["B0_empty"] = {"f1": pooled(b0)}
    results["B1_flag_all"] = {"f1": pooled(b1)}

    cols = {n: data.names.index(n) for n in ("run_still_a_len", "run_still_b_len", "run_still_c_len")}
    thresholds = (1, 2, 3, 5, 8, 12, 20, 30, 60)
    grid = [(n, t) for n in cols for t in thresholds]
    table = {}
    t0 = time.time()
    for n, t in grid:
        preds = []
        for i in idx:
            x = data.X[data.offsets[i]:data.offsets[i + 1], cols[n]]
            preds.append(mask_to_segments(np.asarray(x) >= t, data.records[i]["duration"]))
        table[(n, t)] = stats_for(videos, preds)
    print(f"scored {len(grid)} stillness configurations in {time.time() - t0:.0f}s", flush=True)

    best_overall = max(grid, key=lambda g: pooled(table[g]))
    nested = np.zeros((len(idx), 2))
    chosen = {}
    for k in sorted(set(fold.tolist())):
        tr, te = fold != k, fold == k
        g = max(grid, key=lambda g: pooled(table[g][tr]))
        nested[te] = table[g][te]
        chosen[int(k)] = list(g)
    boots = bootstrap_f1(nested[:, 0], nested[:, 1], person)
    results["B2_stillness"] = {
        "nested_f1": pooled(nested), "bootstrap95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "best_in_sample": {"definition": best_overall[0], "min_seconds": best_overall[1], "f1": pooled(table[best_overall])},
        "per_fold_f1": {int(k): pooled(nested[fold == k]) for k in sorted(set(fold.tolist()))},
        "chosen_per_fold": chosen,
        "grid": {f"{n}>={t}": pooled(s) for (n, t), s in table.items()},
    }
    out = ROOT / "runs" / "baselines.json"
    out.write_text(json.dumps(results, indent=1))
    print(json.dumps({k: (v if k != "B2_stillness" else {kk: v[kk] for kk in ("nested_f1", "bootstrap95", "best_in_sample", "per_fold_f1")})
                      for k, v in results.items()}, indent=1))


if __name__ == "__main__":
    main()
