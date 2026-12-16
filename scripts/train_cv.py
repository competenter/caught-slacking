#!/usr/bin/env python
"""Stage 1 LightGBM with participant-grouped CV: OOF probabilities, nested post-processing, run record.

Example:
  python scripts/train_cv.py --exp s1_all --rounds 400 --description "all features" --parent b3_basic

A run directory runs/<timestamp>_<exp>/ is written with config, metrics, per-video stats, feature
importance, fold models, OOF probabilities (git-ignored) and a decision field to be filled in after
review.  The protected lockbox is only scored with --lockbox (designated decision gates).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slacking.dataset import load_data  # noqa: E402
from slacking.evaluate import diagnostics, nested_f1, pooled, video_stats  # noqa: E402
from slacking.model_gbdt import cv_oof, importance_table  # noqa: E402
from slacking.postprocess import search  # noqa: E402


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--description", default="")
    ap.add_argument("--parent", default="")
    ap.add_argument("--features", default="fe1")
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--cv-seed", type=int, default=0)
    ap.add_argument("--params", default="{}", help="JSON overrides for LightGBM params")
    ap.add_argument("--only-prefix", default="", help="comma-separated feature name prefixes to keep")
    ap.add_argument("--drop-prefix", default="", help="comma-separated feature name prefixes to drop")
    ap.add_argument("--lockbox", action="store_true", help="also score the protected lockbox (decision gates only)")
    args = ap.parse_args()

    data = load_data(args.features)
    cols = data.columns(tuple(filter(None, args.only_prefix.split(","))), tuple(filter(None, args.drop_prefix.split(","))))
    names = [data.names[i] for i in cols]
    vfold = data.video_fold(args.cv_seed)
    rfold = data.row_fold(args.cv_seed)
    cached = data.cached
    print(f"{cached.sum()}/{data.n_videos} videos cached; {len(cols)} features; rounds={args.rounds}", flush=True)
    rfold = np.where(cached[data.video_of_row], rfold, -1)  # uncached videos have no rows anyway

    X = np.ascontiguousarray(data.X[:, cols])
    lock_rows = np.flatnonzero(rfold == -1) if args.lockbox else None
    t0 = time.time()
    oof, boosters, curves, lock_folds = cv_oof(X, data.y, data.w, rfold, json.loads(args.params), args.rounds, lock_rows)
    print(f"CV trained in {time.time() - t0:.0f}s", flush=True)

    probs = data.split(np.nan_to_num(oof, nan=0.0))
    cv_videos = vfold != -1
    sel_idx = [i for i in range(data.n_videos) if cached[i] and cv_videos[i]]
    sel_probs = [probs[i] for i in sel_idx]
    sel_videos = [data.records[i] for i in sel_idx]

    cfg, tuned_f1, top = search(sel_probs, sel_videos)
    nested = nested_f1(sel_probs, sel_videos, vfold[sel_idx])
    sel_mask = np.zeros(data.n_videos, bool)
    sel_mask[sel_idx] = True
    diag = diagnostics(probs, data.records, cfg, data.y, data.w, data.offsets, sel_mask)

    stats = np.zeros((data.n_videos, 2))
    stats[sel_idx] = video_stats(sel_probs, sel_videos, cfg)
    nested_stats = np.zeros((data.n_videos, 2))
    nested_stats[sel_idx] = nested["stats"]
    metrics = {
        "nested_f1": nested["nested_f1"], "tuned_f1_in_sample": tuned_f1, "per_fold_f1_nested": nested["per_fold_f1"],
        "post_cfg": asdict(cfg), "fold_chosen_cfgs": nested["chosen"], "diagnostics": diag,
        "videos_used": len(sel_idx), "valid_xent_final_per_fold": [c[-1] for c in curves],
        "best_round_per_fold": [int(np.argmin(c)) + 1 for c in curves],
    }
    if args.lockbox:
        lock_vids = [i for i in range(data.n_videos) if cached[i] and vfold[i] == -1]
        lp = np.zeros(len(data.y), np.float32)
        lp[lock_rows] = lock_folds.mean(axis=0)
        lprobs = data.split(lp)
        metrics["lockbox_f1"] = pooled(video_stats([lprobs[i] for i in lock_vids], [data.records[i] for i in lock_vids], cfg))

    run = ROOT / "runs" / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.exp}"
    run.mkdir(parents=True)
    config = {"exp": args.exp, "description": args.description, "parent": args.parent, "git_sha": git_sha(),
              "features": args.features, "n_features": len(cols), "feature_names": names,
              "only_prefix": args.only_prefix, "drop_prefix": args.drop_prefix, "rounds": args.rounds,
              "cv_seed": args.cv_seed, "params": json.loads(args.params), "decision": "PENDING"}
    (run / "config.json").write_text(json.dumps(config, indent=1))
    (run / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    (run / "importance.json").write_text(json.dumps(importance_table(boosters, names)[:80], indent=1))
    np.save(run / "oof.npy", oof)
    np.save(run / "video_stats.npy", stats)
    np.save(run / "nested_stats.npy", nested_stats)
    for k, b in enumerate(boosters):
        b.save_model(str(run / f"fold{k}.txt"))
    if args.lockbox:
        np.save(run / "oof_lock_rows.npy", lock_rows)
        np.save(run / "oof_lock_folds.npy", lock_folds)
    with open(ROOT / "runs" / "ledger.jsonl", "a") as fh:
        fh.write(json.dumps({"run": run.name, "exp": args.exp, "parent": args.parent, "git_sha": config["git_sha"],
                             "nested_f1": nested["nested_f1"], "tuned_f1": tuned_f1,
                             "lockbox_f1": metrics.get("lockbox_f1")}) + "\n")
    print(json.dumps({k: metrics[k] for k in ("nested_f1", "tuned_f1_in_sample", "per_fold_f1_nested", "post_cfg")}, indent=1))
    d = diag
    print(f"precision {d['precision']:.3f} recall {d['recall']:.3f} PR-AUC {d['pr_auc_time_weighted']:.3f} "
          f"pred/true seconds {d['pred_to_true_seconds']:.2f}")
    print("top features:", [n for n, _ in importance_table(boosters, names)[:12]])
    print("run saved to", run)


if __name__ == "__main__":
    main()
