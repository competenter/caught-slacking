#!/usr/bin/env python
"""Train the final stage-1 models on ALL labelled videos (including the lockbox) and write models/.

Run only after the design decisions are final.  The post-processing configuration is the one tuned
out-of-fold in the named cross-validation run (it was never tuned on the lockbox).  The bundle averages
several seeds of the same model; probabilities of an ensemble trained on more data are slightly
sharper than the out-of-fold ones, which is the same shift the fold-ensemble alignment check measured.

Usage:  python scripts/train_final.py --from-run 20261216_154528_s1b_noapp --seeds 5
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
from slacking.model_gbdt import fit  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--from-run", required=True, help="stage-1 run directory under runs/ that fixes features, rounds and post-processing")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", type=Path, default=ROOT / "models")
    ap.add_argument("--replace-pinned-models", action="store_true",
                    help="allow --out to be a directory that has a MANIFEST.sha256 (the submitted champion)")
    args = ap.parse_args()

    # This script deletes every *.txt in --out before it trains anything, and --out defaults to the pinned champion.
    # A mistaken run, or one that dies half way, would destroy it, so refuse unless that was asked for explicitly.
    if (args.out / "MANIFEST.sha256").exists() and not args.replace_pinned_models:
        sys.exit(f"{args.out} holds a pinned model set (MANIFEST.sha256) and would be deleted and retrained. Use "
                 "--out for a new directory; to replace the champion on purpose pass --replace-pinned-models and "
                 "write a new MANIFEST.sha256 afterwards.")

    run = ROOT / "runs" / args.from_run
    cfg = json.loads((run / "config.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    data = load_data(cfg.get("features", "fe1"))
    cols = data.columns(tuple(filter(None, cfg["only_prefix"].split(","))), tuple(filter(None, cfg["drop_prefix"].split(","))))
    names = [data.names[c] for c in cols]
    params = json.loads(cfg["params"]) if isinstance(cfg.get("params"), str) else (cfg.get("params") or {})
    rounds = int(cfg["rounds"])
    rows = np.concatenate([np.arange(data.offsets[i], data.offsets[i + 1]) for i in range(data.n_videos) if data.cached[i]])
    X, y, w = np.asarray(data.X[rows][:, cols]), data.y[rows], data.w[rows]
    print(f"training on {len(rows)} steps, {len(cols)} features, {rounds} rounds, {args.seeds} seeds", flush=True)

    args.out.mkdir(exist_ok=True)
    for old in args.out.glob("*.txt"):
        old.unlink()
    for s in range(args.seeds):
        t0 = time.time()
        booster, _ = fit(X, y, w, {**params, "seed": s, "bagging_seed": s, "feature_fraction_seed": s}, rounds)
        booster.save_model(str(args.out / f"stage1_fold{s}.txt"))
        print(f"seed {s} done in {time.time() - t0:.0f}s", flush=True)
    (args.out / "bundle.json").write_text(json.dumps({
        "kind": "stage1_gbdt_seed_ensemble", "source_run": args.from_run, "feature_version": cfg.get("features", "fe1"),
        "stage1_features": names, "rounds": rounds, "seeds": args.seeds, "post_cfg": metrics["post_cfg"],
        "trained_on_videos": int(sum(data.cached)), "stage2": False,
    }, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
