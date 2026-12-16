"""Stage 10A audit: recompute nested F1 from saved OOF, check bundle, folds and inference parity.

  python scripts/stage10/audit.py          artifacts, folds, bundle, parity on 6 videos
  python scripts/stage10/audit.py profile  per-stage inference time on 20 videos
"""
import glob
import hashlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from harness import CH, ROOT, data, nested_stats, sel  # noqa: E402
from slacking.decode import decode_video  # noqa: E402
from slacking.features import build_features  # noqa: E402
from slacking.inference import load_bundle, probe_duration, step_probabilities  # noqa: E402

d, b = data(), load_bundle(f"{ROOT}/models")


def audit() -> None:
    led = {json.loads(l)["run"]: json.loads(l)["nested_f1"] for l in open(f"{ROOT}/runs/ledger.jsonl")}
    pers = np.array([r["person"] for r in d.records])
    for seed, run in CH.items():
        st, per, idx = nested_stats(seed, np.load(f"{ROOT}/runs/{run}/oof.npy"))
        f1 = 2 * st[:, 0].sum() / st[:, 1].sum()
        vf = d.video_fold(seed)
        for k in range(5):
            assert not (set(pers[vf == k]) & set(pers[vf != k])), "participant leak"
        assert not (set(pers[vf == -1]) & set(pers[vf != -1])), "lockbox leak"
        print(f"seed {seed}: recomputed nested F1 {f1:.6f} ledger {led[run]:.6f} diff {f1 - led[run]:+.1e}; participant separation OK")
    cfg = json.load(open(f"{ROOT}/runs/{CH[0]}/config.json"))
    met = json.load(open(f"{ROOT}/runs/{CH[0]}/metrics.json"))
    print("bundle features == run config:", b.meta["stage1_features"] == cfg["feature_names"], len(b.meta["stage1_features"]),
          "| post_cfg equal:", b.meta["post_cfg"] == met["post_cfg"])
    for i in range(5):
        bo = lgb.Booster(model_file=f"{ROOT}/models/stage1_fold{i}.txt")
        print(" booster", i, bo.num_feature(), "features", bo.num_trees(), "trees", hashlib.md5(open(f"{ROOT}/models/stage1_fold{i}.txt", "rb").read()).hexdigest()[:8])
    head = subprocess.check_output(["git", "show", "HEAD:data/folds.json"], cwd=ROOT)
    print("folds.json equals HEAD:", head == open(f"{ROOT}/data/folds.json", "rb").read())
    cols = [d.names.index(n) for n in b.meta["stage1_features"]]
    for i in np.random.default_rng(10).choice(np.flatnonzero(d.cached), 6, replace=False):
        r = d.records[i]
        ref = np.mean([m.predict(np.asarray(d.X[d.offsets[i]:d.offsets[i + 1]][:, cols])) for m in b.stage1], axis=0)
        got, _ = step_probabilities(glob.glob(f"{ROOT}/data/videos/{r['id']}.*")[0], b, r["duration"])
        print(f" parity {r['id']}: {len(got)} steps, max |dp| {float(np.abs(ref - got).max()):.1e}")


def profile() -> None:
    tm, vid_s = np.zeros(4), 0.0
    for i in np.random.default_rng(3).choice(np.flatnonzero(d.cached), 20, replace=False):
        p = glob.glob(f"{ROOT}/data/videos/{d.records[i]['id']}.*")[0]
        t = time.time(); dur = probe_duration(p); t1 = time.time(); arr, meta = decode_video(p, dur); t2 = time.time()
        X, names = build_features(arr, meta, {"duration": dur, "host": "", "ext": ".mp4"}); t3 = time.time()
        col = {n: k for k, n in enumerate(names)}
        np.mean([m.predict(X[:, [col[n] for n in b.meta["stage1_features"]]]) for m in b.stage1], axis=0); t4 = time.time()
        tm += [t1 - t, t2 - t1, t3 - t2, t4 - t3]
        vid_s += dur
    print(f"20 videos, {vid_s:.0f}s of video: probe {tm[0]:.1f}s decode {tm[1]:.1f}s features {tm[2]:.1f}s predict {tm[3]:.1f}s;"
          f" single process x{vid_s / tm.sum():.1f} real time; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} MB")


if __name__ == "__main__":
    profile() if len(sys.argv) > 1 else audit()
