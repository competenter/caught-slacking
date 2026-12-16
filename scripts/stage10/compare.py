"""Compare Stage 10 runs with the champion (three CV seeds of s1b_noapp).

  python scripts/stage10/compare.py bootstrap "title" e2_vst_seed   paired participant bootstrap per seed
  python scripts/stage10/compare.py categories e2_vst_seed          FN / FP seconds by video category
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from harness import CH, ROOT, compare, data, report, sel  # noqa: E402


def runs_for(prefix: str) -> dict:
    out = {}
    for line in open(f"{ROOT}/runs/ledger.jsonl"):
        j = json.loads(line)
        for s in (0, 1, 2):
            if j["exp"] == f"{prefix}{s}":
                out[s] = j["run"]
    return out


def bootstrap(name: str, prefix: str) -> None:
    res = {}
    for s, run in runs_for(prefix).items():
        idx, _ = sel(s)
        res[s] = compare(s, np.load(f"{ROOT}/runs/{run}/nested_stats.npy")[idx])
        m = json.load(open(f"{ROOT}/runs/{run}/metrics.json"))
        print(" seed", s, "per-fold", [round(v, 3) for v in m["per_fold_f1_nested"].values()])
    report(name, res)


def categories(prefix: str) -> None:
    d, tot = data(), {}
    for s, run in runs_for(prefix).items():
        idx, _ = sel(s)
        act = np.array([sum(e - b for b, e in d.records[i]["segments"]) for i in idx])
        dur = np.array([d.records[i]["duration"] for i in idx])
        fr = act / dur
        cat = np.select([act == 0, fr > 0.9, fr > 0.3, fr > 0.1], ["negative(FP only)", "whole >90%", "long 30-90%", "medium 10-30%"], "small <10%")
        for tag, path in (("champ", f"{ROOT}/runs/{CH[s]}/nested_stats.npy"), ("new", f"{ROOT}/runs/{run}/nested_stats.npy")):
            st = np.load(path)[idx]
            found, pred = st[:, 0], st[:, 1] - act
            for c in np.unique(cat):
                m = cat == c
                tot.setdefault((c, tag), np.zeros(3))[:] += [act[m].sum() - found[m].sum(), pred[m].sum() - found[m].sum(), found[m].sum()]
    rows = []
    for c in sorted({k[0] for k in tot}):
        a, b = tot[(c, "champ")], tot[(c, "new")]
        rows.append((c, a[0], b[0], b[0] - a[0], a[1], b[1], b[1] - a[1]))
    print(pd.DataFrame(rows, columns=["category", "FN champ", "FN new", "dFN", "FP champ", "FP new", "dFP"]).round(0).to_string(index=False))
    print("(seconds summed over the 3 CV seeds)")


if __name__ == "__main__":
    if sys.argv[1] == "bootstrap":
        bootstrap(sys.argv[2], sys.argv[3])
    else:
        categories(sys.argv[2])
