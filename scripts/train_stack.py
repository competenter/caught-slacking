#!/usr/bin/env python
"""Stage 2: video-level model and auto-context model on top of stage-1 OUT-OF-FOLD probabilities.

Leakage handling.  Stage-1 probabilities of every cross-validation video come from the fold model that
never saw that video's participant (oof.npy of the stage-1 run).  Stage 2 is trained with the same
folds, so for held-out fold k it learns from other folds' OOF probabilities and is scored on fold k's
OOF probabilities.  At inference the stage-1 input is the average of the fold models; the alignment
check (--lockbox) compares the distribution of OOF probabilities with the fold-ensemble probabilities
on the protected lockbox and scores stage 2 fed by single fold models versus by the ensemble.

Usage:  python scripts/train_stack.py --stage1 <runs/ dir name> --exp s2 [--lockbox]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slacking.dataset import load_data  # noqa: E402
from slacking.evaluate import nested_f1, pooled, video_stats  # noqa: E402
from slacking.model_gbdt import fit, importance_table  # noqa: E402
from slacking.postprocess import search  # noqa: E402
from slacking.stacking import stage2_matrix, video_table  # noqa: E402
from slacking.validation import paired_bootstrap  # noqa: E402

VIDEO_PARAMS = {"num_leaves": 15, "min_data_in_leaf": 30, "feature_fraction": 0.7, "learning_rate": 0.03}
STAGE2_PARAMS = {"num_leaves": 31, "min_data_in_leaf": 300, "feature_fraction": 0.7}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--description", default="")
    ap.add_argument("--features", default="fe1")
    ap.add_argument("--cv-seed", type=int, default=0)
    ap.add_argument("--topk", type=int, default=30, help="strongest stage-1 features passed to stage 2")
    ap.add_argument("--rounds-video", type=int, default=200)
    ap.add_argument("--rounds2", type=int, default=300)
    ap.add_argument("--no-video-model", action="store_true")
    ap.add_argument("--lockbox", action="store_true")
    args = ap.parse_args()

    s1 = ROOT / "runs" / args.stage1
    s1_cfg = json.loads((s1 / "config.json").read_text())
    assert s1_cfg["cv_seed"] == args.cv_seed, "stage 2 must use the same fold seed as its stage-1 run"
    data = load_data(args.features)
    vfold = data.video_fold(args.cv_seed)
    cached = data.cached
    oof = np.load(s1 / "oof.npy")
    p1 = data.split(np.nan_to_num(oof, nan=0.0))
    if args.lockbox:
        lock_rows = np.load(s1 / "oof_lock_rows.npy")
        lock_folds = np.load(s1 / "oof_lock_folds.npy")
        ens = np.zeros(len(data.y), np.float32)
        ens[lock_rows] = lock_folds.mean(axis=0)
        p1_lock = data.split(ens)
    cv_idx = [i for i in range(data.n_videos) if cached[i] and vfold[i] != -1]
    lock_idx = [i for i in range(data.n_videos) if cached[i] and vfold[i] == -1] if args.lockbox else []
    fold_cv = vfold[cv_idx]

    # ---- video-level model ----------------------------------------------------------------------
    vid_cols = data.columns(only_prefix=("vid_", "meta_"))
    vid_names = [data.names[c] for c in vid_cols]

    def vid_feats(i):
        return np.asarray(data.X[data.offsets[i]:data.offsets[i + 1]][:, vid_cols])[:1]  # constant per video

    durations = [r["duration"] for r in data.records]
    # segments can extend past the end of a video, so clip the fraction into [0, 1]
    pos_frac = np.clip(np.array([sum(e - s for s, e in r["segments"]) / r["duration"] for r in data.records]), 0, 1)

    def table_for(idx, probs):
        return video_table([probs[i] for i in idx], [vid_feats(i) for i in idx], vid_names, [durations[i] for i in idx])

    VT_cv, vt_names = table_for(cv_idx, p1)
    video_pred_cv = np.zeros(len(cv_idx))
    video_models = []
    if not args.no_video_model:
        for k in sorted(set(fold_cv.tolist())):
            tr, te = fold_cv != k, fold_cv == k
            y_v = pos_frac[cv_idx][tr]
            w_v = np.array(durations)[cv_idx][tr]
            booster, _ = fit(VT_cv[tr], y_v, w_v, VIDEO_PARAMS, args.rounds_video)
            video_pred_cv[te] = booster.predict(VT_cv[te])
            video_models.append(booster)
        yv = pos_frac[cv_idx]
        print(f"video-level model: OOF correlation with true unfocused fraction {np.corrcoef(video_pred_cv, yv)[0, 1]:.3f}"
              f" (stage-1 mean-prob baseline {np.corrcoef(VT_cv[:, vt_names.index('p1_mean')], yv)[0, 1]:.3f})", flush=True)

    # ---- stage 2 ----------------------------------------------------------------------------------
    imp = json.loads((s1 / "importance.json").read_text())
    orig_names = [n for n, _ in imp if n in data.names][: args.topk]
    orig_cols = [data.names.index(n) for n in orig_names]

    def build(idx, probs, vpreds):
        Xs, ys, ws, offs = [], [], [], [0]
        for j, i in enumerate(idx):
            a, b = data.offsets[i], data.offsets[i + 1]
            orig = np.asarray(data.X[a:b][:, orig_cols])
            M, names = stage2_matrix(probs[i], float(vpreds[j]), orig, orig_names, durations[i])
            Xs.append(M)
            ys.append(data.y[a:b])
            ws.append(data.w[a:b])
            offs.append(offs[-1] + len(M))
        return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws), np.array(offs), names

    X2, y2, w2, offs2, names2 = build(cv_idx, p1, video_pred_cv)
    row_fold = np.repeat(fold_cv, np.diff(offs2))
    oof2 = np.zeros(len(y2), np.float32)
    boosters2 = []
    t0 = time.time()
    for k in sorted(set(fold_cv.tolist())):
        tr, te = np.flatnonzero(row_fold != k), np.flatnonzero(row_fold == k)
        booster, curve = fit(X2[tr], y2[tr], w2[tr], STAGE2_PARAMS, args.rounds2, valid=(X2[te], y2[te], w2[te]))
        oof2[te] = booster.predict(X2[te])
        boosters2.append(booster)
        print(f"stage-2 fold {k}: valid xent {curve['valid_0']['cross_entropy'][-1]:.5f}", flush=True)
    print(f"stage 2 trained in {time.time() - t0:.0f}s", flush=True)

    videos = [data.records[i] for i in cv_idx]
    p2 = [oof2[offs2[j]:offs2[j + 1]] for j in range(len(cv_idx))]
    p1_cv = [p1[i] for i in cv_idx]
    cfg2, tuned2, _ = search(p2, videos)
    nest2 = nested_f1(p2, videos, fold_cv)
    nest1 = nested_f1(p1_cv, videos, fold_cv)
    person = data.person_index()[cv_idx]
    cmp = paired_bootstrap(nest1["stats"][:, 0], nest1["stats"][:, 1], nest2["stats"][:, 0], nest2["stats"][:, 1], person)
    metrics = {"stage1_nested_f1": nest1["nested_f1"], "stage2_nested_f1": nest2["nested_f1"], "stage2_tuned_in_sample": tuned2,
               "stage2_per_fold_f1": nest2["per_fold_f1"], "stage1_per_fold_f1": nest1["per_fold_f1"],
               "stage2_post_cfg": asdict(cfg2), "paired_bootstrap_stage2_vs_stage1": cmp,
               "video_model_used": not args.no_video_model, "topk": args.topk}

    if args.lockbox:
        lt, _ = table_for(lock_idx, p1_lock)
        lock_vpred = np.mean([b.predict(lt) for b in video_models], axis=0) if video_models else np.zeros(len(lock_idx))
        lvideos = [data.records[i] for i in lock_idx]

        def lock_score(p1_source):
            Xl, _, _, offl, _ = build(lock_idx, p1_source, lock_vpred)
            pl = np.mean([b.predict(Xl) for b in boosters2], axis=0)
            return pooled(video_stats([pl[offl[j]:offl[j + 1]] for j in range(len(lock_idx))], lvideos, cfg2))

        report = {"stage2_lockbox_f1_ensemble_input": lock_score(p1_lock)}
        for f in range(lock_folds.shape[0]):
            single = np.zeros(len(data.y), np.float32)
            single[lock_rows] = lock_folds[f]
            report[f"stage2_lockbox_f1_single_fold{f}_input"] = lock_score(data.split(single))
        w_cv = data.w[np.concatenate([np.arange(data.offsets[i], data.offsets[i + 1]) for i in cv_idx])]
        w_lock = data.w[lock_rows]
        qs = (0.5, 0.9, 0.99, 0.999)

        def wq(p, w):
            o = np.argsort(p)
            c = np.cumsum(w[o]) / w.sum()
            return [float(p[o][min(np.searchsorted(c, q), len(p) - 1)]) for q in qs]

        p_cv = np.concatenate([p1[i] for i in cv_idx])
        p_l = np.concatenate([p1_lock[i] for i in lock_idx])
        report["time_weighted_quantiles"] = {"quantiles": qs, "oof_cv": wq(p_cv, w_cv), "ensemble_lockbox": wq(p_l, w_lock)}
        report["time_weighted_mean_prob"] = {"oof_cv": float((p_cv * w_cv).sum() / w_cv.sum()),
                                             "ensemble_lockbox": float((p_l * w_lock).sum() / w_lock.sum())}
        metrics["alignment_check"] = report
        metrics["stage1_lockbox_f1_same_cfg"] = pooled(video_stats([p1_lock[i] for i in lock_idx], lvideos, cfg2))

    run = ROOT / "runs" / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.exp}"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"exp": args.exp, "description": args.description, "parent": args.stage1,
                                                 "args": vars(args), "stage2_features": names2, "stage2_orig_features": orig_names,
                                                 "video_features": vid_names, "decision": "PENDING"}, indent=1, default=str))
    (run / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    (run / "importance.json").write_text(json.dumps(importance_table(boosters2, names2)[:60], indent=1))
    ns = np.zeros((data.n_videos, 2))
    ns[cv_idx] = nest2["stats"]
    np.save(run / "nested_stats.npy", ns)
    for k, b in enumerate(boosters2):
        b.save_model(str(run / f"stage2_fold{k}.txt"))
    for k, b in enumerate(video_models):
        b.save_model(str(run / f"video_fold{k}.txt"))
    with open(ROOT / "runs" / "ledger.jsonl", "a") as fh:
        fh.write(json.dumps({"run": run.name, "exp": args.exp, "parent": args.stage1, "nested_f1": nest2["nested_f1"],
                             "tuned_f1": tuned2,
                             "lockbox_f1": metrics.get("alignment_check", {}).get("stage2_lockbox_f1_ensemble_input")}) + "\n")
    print(json.dumps(metrics, indent=1, default=float))
    print("run saved to", run)


if __name__ == "__main__":
    main()
