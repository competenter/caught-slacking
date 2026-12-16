#!/usr/bin/env python
"""Assemble the training matrix from the decode cache.

Writes data/features/<FEATURE_VERSION>/ :
  X.npy        float32 [N, F]   features, one row per 0.5 s step of every cached video
  y.npy        float32 [N]      fraction of the step that is unfocused (label coverage)
  w.npy        float32 [N]      seconds represented by the step (loss/metric weight)
  step.npy     int32   [N]      step index within its video
  offsets.npy  int64   [V+1]    rows of record i are offsets[i]:offsets[i+1] (empty if not cached)
  names.json, meta.json

Records follow the order of train.json so row blocks can be joined to folds and metadata.
Usage:  python scripts/build_features.py [--workers 9]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slacking.decode import CACHE_VERSION, load_cache  # noqa: E402
from slacking.features import FEATURE_VERSION, build_features  # noqa: E402
from slacking.labels import segments_to_coverage, step_weights  # noqa: E402


def one(task: tuple[int, dict, str]):
    i, rec, cpath = task
    try:
        arrays, meta = load_cache(cpath)
        info = {"duration": rec["duration"], "host": rec["video_url"],
                "ext": Path(rec["video_url"].split("?")[0]).suffix.lower()}
        X, names = build_features(arrays, meta, info)
        y = segments_to_coverage(rec["segments"], rec["duration"])
        w = step_weights(rec["duration"])
        assert len(y) == len(X), (len(y), len(X))
        return i, X, y, w, names, None
    except Exception as exc:  # noqa: BLE001
        return i, None, None, None, None, f"{type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--train", type=Path, default=ROOT / "train.json")
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "cache" / CACHE_VERSION)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "features" / FEATURE_VERSION)
    args = ap.parse_args()

    records = json.loads(args.train.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = [(i, r, str(args.cache / f"{r['id']}.npz")) for i, r in enumerate(records)
             if (args.cache / f"{r['id']}.npz").exists()]
    print(f"{len(tasks)}/{len(records)} videos have a cache", flush=True)

    parts: dict[int, tuple] = {}
    names = None
    errors = []
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, X, y, w, nm, err in tqdm(pool.imap_unordered(one, tasks, chunksize=4), total=len(tasks), unit="vid"):
            if err:
                errors.append((records[i]["id"], err))
                continue
            names = names or nm
            assert nm == names, "feature names differ between videos"
            parts[i] = (X, y, w)

    offsets = np.zeros(len(records) + 1, np.int64)
    for i in range(len(records)):
        offsets[i + 1] = offsets[i] + (len(parts[i][1]) if i in parts else 0)
    N, F = int(offsets[-1]), len(names)
    X = np.empty((N, F), np.float32)
    y = np.empty(N, np.float32)
    w = np.empty(N, np.float32)
    step = np.empty(N, np.int32)
    for i, (xi, yi, wi) in parts.items():
        a, b = offsets[i], offsets[i + 1]
        X[a:b], y[a:b], w[a:b], step[a:b] = xi, yi, wi, np.arange(b - a)
    np.save(args.out / "X.npy", X)
    np.save(args.out / "y.npy", y)
    np.save(args.out / "w.npy", w)
    np.save(args.out / "step.npy", step)
    np.save(args.out / "offsets.npy", offsets)
    (args.out / "names.json").write_text(json.dumps(names))
    (args.out / "meta.json").write_text(json.dumps({
        "feature_version": FEATURE_VERSION, "cache_version": CACHE_VERSION, "rows": N, "features": F,
        "videos": len(parts), "errors": errors, "seconds": round(time.time() - t0)}, indent=1))
    print(f"wrote {N} rows x {F} features for {len(parts)} videos; {len(errors)} errors; "
          f"{time.time() - t0:.0f}s; X = {X.nbytes / 1e9:.2f} GB")
    for e in errors[:10]:
        print("ERROR", e)


if __name__ == "__main__":
    main()
