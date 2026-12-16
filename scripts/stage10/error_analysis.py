"""Stage 10B error analysis of the champion (CV seed 0, nested post-processing configs).

Prints: per-category FP/FN seconds, counterfactual F1 gains (category alone predicted perfectly), Shapley
shares (additive, sum to 1 - F1) for the exclusive categories, errors by stillness-run length, and the most
damaging videos.  Per-video table is saved to data/stage10/err_seed0.pkl.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from slacking.dataset import load_data  # noqa: E402
from slacking.labels import segments_to_coverage  # noqa: E402
from slacking.metric import overlap  # noqa: E402
from slacking.postprocess import PostCfg, probs_to_segments  # noqa: E402

RUN = "20261216_154528_s1b_noapp"
OUT = ROOT / "data" / "stage10"
OUT.mkdir(parents=True, exist_ok=True)

d = load_data("fe1")
probs = d.split(np.nan_to_num(np.load(ROOT / "runs" / RUN / "oof.npy"), nan=0.0))
m = json.load(open(ROOT / "runs" / RUN / "metrics.json"))
vf = d.video_fold(0)
col = {n: i for i, n in enumerate(d.names)}
rows, steps = [], []
for i, r in enumerate(d.records):
    if vf[i] == -1:
        continue
    segs = probs_to_segments(probs[i], r["duration"], PostCfg(**m["fold_chosen_cfgs"][str(vf[i])]))
    act, pred = sum(e - s for s, e in r["segments"]), sum(e - s for s, e in segs)
    f = overlap(r["segments"], segs) if segs else 0.0
    X = d.X[d.offsets[i]:d.offsets[i + 1]]
    rows.append(dict(i=i, id=r["id"], person=r["person"], dur=r["duration"], act=act, pred=pred, found=f, fp=pred - f, fn=act - f,
                     host="lookout" if "lookout" in r["video_url"] else "legacy", still_a=float(X[0, col["vid_still_a_frac"]]),
                     meanp=float(probs[i].mean()), npred=len(segs)))
    T = len(probs[i])
    tr = segments_to_coverage(r["segments"], r["duration"])[:T]
    pr = segments_to_coverage(segs, r["duration"])[:T] if segs else np.zeros(T)
    steps.append(pd.DataFrame(dict(tr=tr, pr=pr, run=np.asarray(X[:, col["run_still_a_len"]]))))
df = pd.DataFrame(rows)
df["err"], df["frac"] = df.fp + df.fn, df.act / df.dur
df.to_pickle(OUT / "err_seed0.pkl")
F1 = 2 * df.found.sum() / (df.act + df.pred).sum()
print(f"pooled F1 {F1:.4f}  FP {df.fp.sum():.0f}s  FN {df.fn.sum():.0f}s  gap {1 - F1:.4f}")


def f1_fixed(mask):
    f, p = df.found.where(~mask, df.act), df.pred.where(~mask, df.act)
    return 2 * f.sum() / (df.act + p).sum()


asg = pd.Series("other", index=df.index)
asg[(df.act == 0) & (df.pred > 0)] = "neg_fp"
asg[(df.frac > 0) & (df.frac <= 0.1)] = "small"
asg[(df.frac > 0.1) & (df.frac <= 0.3)] = "medium"
asg[(df.frac > 0.3) & (df.frac <= 0.9)] = "long"
asg[(df.act > 0) & (df.npred == 0) & (df.frac <= 0.9)] = "pos_no_pred"
asg[df.frac > 0.9] = "whole"
cats = ["whole", "pos_no_pred", "long", "medium", "small", "neg_fp"]
shap = dict.fromkeys(cats, 0.0)
perms = list(itertools.permutations(cats))
for perm in perms:
    cur = []
    for c in perm:
        a = f1_fixed(asg.isin(cur))
        cur.append(c)
        shap[c] += (f1_fixed(asg.isin(cur)) - a) / len(perms)
print("\nexclusive category: videos, FP s, FN s, share of FP+FN, counterfactual gain, Shapley (additive)")
for c in cats:
    k = asg == c
    print(f"{c:12s}{k.sum():6d}{df.fp[k].sum():8.0f}{df.fn[k].sum():8.0f}{df.err[k].sum() / df.err.sum():8.3f}{f1_fixed(k) - F1:+9.4f}{shap[c]:9.4f}")
print("sum of counterfactual gains", round(sum(f1_fixed(asg == c) - F1 for c in cats), 4), "| sum of Shapley", round(sum(shap.values()), 4))

s = pd.concat(steps)
s["fp"], s["fn"], s["tp"], s["act"] = (np.clip(s.pr - s.tr, 0, 1) * .5, np.clip(s.tr - s.pr, 0, 1) * .5, np.minimum(s.tr, s.pr) * .5, s.tr * .5)
s["bin"] = pd.cut(s.run, [-1, 0.5, 2, 4, 8, 16, 60, 1e9], labels=["active", "<=2s", "2-4s", "4-8s", "8-16s", "16-60s", ">60s"])
t = s.groupby("bin", observed=True)[["act", "tp", "fp", "fn"]].sum().round(0)
t["time_s"] = s.groupby("bin", observed=True).size() * .5
t["recall"], t["precision"] = (t.tp / t.act).round(2), (t.tp / (t.tp + t.fp)).round(2)
print("\nby stillness-run length\n", t.to_string())
print("\nmost damaging videos\n", df.sort_values("err", ascending=False).head(30)[["id", "person", "dur", "act", "pred", "found", "fp", "fn", "host", "still_a", "meanp"]].round(2).to_string(index=False))
