"""Stage 10 experiments E1 (post-processing), E4 (training weights), E5 (ensembles), E6 (video classifier).

  python scripts/stage10/experiments.py e1
  python scripts/stage10/experiments.py e4 posvid2|posrow3|sqrtdur
  python scripts/stage10/experiments.py e5
  python scripts/stage10/experiments.py e6

E2 and E3 are ordinary `train_cv.py` runs on feature sets fe2 / fe3 (see scripts/build_vst.py).
All results are nested, participant-grouped and compared with the champion by paired participant bootstrap.
"""
import itertools
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from harness import (CH, ROOT, PostCfg, SmoothCache, champion_oof, compare, data, nested_stats, report,  # noqa: E402
                     score, search, sel)
from slacking.dataset import load_data  # noqa: E402

OUT = Path(ROOT) / "data" / "stage10"
OUT.mkdir(parents=True, exist_ok=True)


def e1() -> None:
    def search_ext(probs, videos, **kw):
        cfg, f, top = search(probs, videos)
        cache, best = SmoothCache(probs), (f, cfg)
        for wt, ss, es in itertools.product((2.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4), (-1.0, -0.5, 0.0, 0.5, 1.0), (-1.0, -0.5, 0.0, 0.5, 1.0)):
            c = PostCfg(**{**asdict(cfg), "whole_thr": wt, "start_shift": ss, "end_shift": es})
            s = score(probs, videos, c, cache)["f1"]
            if s > best[0] + 1e-9:
                best = (s, c)
        return best[1], best[0], top
    res = {s: compare(s, nested_stats(s, champion_oof(s), search_ext)[0]) for s in (0, 1, 2)}
    report("E1 extended post-processing (whole_thr, boundary shifts)", res)


def e4(mode: str) -> None:
    from slacking.model_gbdt import cv_oof
    d = data()
    X = np.ascontiguousarray(d.X[:, d.columns((), ("app_",))])
    vor = d.video_of_row
    vpos = np.array([len(r["segments"]) > 0 for r in d.records])[vor]
    if mode == "posvid2":
        w = d.w * np.where(vpos, 2.0, 1.0)
    elif mode == "posrow3":
        w = d.w * np.where(d.y > 0, 3.0, 1.0)
    else:
        dur = np.array([r["duration"] for r in d.records])[vor]
        w = d.w / np.sqrt(np.maximum(dur, 1.0)) * np.sqrt(60.0)
    res = {}
    for seed in (0, 1, 2):
        oof, *_ = cv_oof(X, d.y, w, d.row_fold(seed), {}, 200, None, log=lambda *a: None)
        np.save(OUT / f"oof_e4_{mode}_s{seed}.npy", oof)
        res[seed] = compare(seed, nested_stats(seed, oof)[0])
    report(f"E4 weights: {mode}", res)


def e5() -> None:
    def oof_of(exp):
        for line in open(f"{ROOT}/runs/ledger.jsonl"):
            j = json.loads(line)
            if j["exp"] == exp:
                return np.load(f"{ROOT}/runs/{j['run']}/oof.npy")
    members = {"all": lambda s: {0: "s1_all", 1: "seed1_all", 2: "seed2_all"}[s],
               "vst": lambda s: f"e2_vst_seed{s}", "idl": lambda s: f"e3_idle_seed{s}"}
    for combo in (("all",), ("vst",), ("idl",), ("vst", "idl"), ("all", "vst", "idl")):
        res = {}
        for s in (0, 1, 2):
            oof = np.mean([champion_oof(s)] + [oof_of(members[c](s)) for c in combo], axis=0)
            res[s] = compare(s, nested_stats(s, oof)[0])
        report(f"E5 ensemble champion + {'+'.join(combo)} (probability mean)", res)


def e6() -> None:
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    d = load_data("fe2")
    vf = d.video_fold(0)
    cols = [i for i, n in enumerate(d.names) if n.startswith(("vid_", "vst_vid_", "meta_duration", "meta_width", "meta_height"))]
    ok = d.cached
    vids = np.flatnonzero(ok)
    Xv = np.asarray(d.X[d.offsets[:-1][ok]][:, cols])
    frac = np.array([sum(e - s for s, e in d.records[i]["segments"]) / d.records[i]["duration"] for i in vids]).clip(0, 1)
    f = vf[vids]
    oofp = np.load(f"{ROOT}/runs/{CH[0]}/oof.npy")
    meanp = np.array([np.nan_to_num(oofp[d.offsets[i]:d.offsets[i + 1]]).mean() for i in vids])
    cv, pred = f != -1, np.zeros(len(vids))
    for k in range(5):
        tr, te = cv & (f != k), f == k
        m = lgb.train({"objective": "cross_entropy", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 30,
                       "verbose": -1, "feature_fraction": 0.7}, lgb.Dataset(Xv[tr], frac[tr]), 150)
        pred[te] = m.predict(Xv[te])
    c = lambda a, b: np.corrcoef(a[cv], b[cv])[0, 1]  # noqa: E731
    print("corr with true unfocused fraction: mean stage-1 p", round(c(meanp, frac), 3), "| video classifier", round(c(pred, frac), 3),
          "| average", round(c((pred + meanp) / 2, frac), 3))
    hi = cv & (frac > 0.9)
    print("AUC for >90% unfocused: classifier", round(roc_auc_score(hi[cv], pred[cv]), 3), "stage-1 mean p", round(roc_auc_score(hi[cv], meanp[cv]), 3))


if __name__ == "__main__":
    {"e1": e1, "e5": e5, "e6": e6}.get(sys.argv[1], lambda: e4(sys.argv[2]))()
