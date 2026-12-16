#!/usr/bin/env python
"""Build an extended feature set = fe1 + one extra group, without touching fe1.

Groups: `vst` (video-relative states, fe2) and `idle` (stillness structure, fe3).

Reads the existing fe1 matrix and the decode cache, computes `slacking.features_vst.build_vst` for every
video (the video order and row offsets are those of fe1) and writes data/features/fe2/ with the same
files as fe1 plus the extra columns.  Usage:  python scripts/build_vst.py --group vst --out fe2   |   --group idle --out fe3
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slacking.decode import CACHE_VERSION, load_cache  # noqa: E402
from slacking.features_idle import IDLE_VERSION, build_idle  # noqa: E402
from slacking.features_vst import VST_VERSION, build_vst  # noqa: E402

GROUPS = {"vst": (build_vst, VST_VERSION), "idle": (build_idle, IDLE_VERSION)}


def one(task: tuple[int, dict, str, str]):
    i, rec, cpath, group = task
    try:
        arrays, meta = load_cache(cpath)
        X, names = GROUPS[group][0](arrays, meta, {"duration": rec["duration"]})
        return i, X, names, None
    except Exception as exc:  # noqa: BLE001
        return i, None, None, f"{type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--group", choices=sorted(GROUPS), default="vst")
    ap.add_argument("--src", default="fe1")
    ap.add_argument("--out", default="fe2")
    args = ap.parse_args()
    src, out = ROOT / "data" / "features" / args.src, ROOT / "data" / "features" / args.out
    out.mkdir(parents=True, exist_ok=True)
    records = json.loads((ROOT / "train.json").read_text())
    offsets = np.load(src / "offsets.npy")
    names0 = json.loads((src / "names.json").read_text())
    X0 = np.load(src / "X.npy", mmap_mode="r")
    cache = ROOT / "data" / "cache" / CACHE_VERSION
    tasks = [(i, r, str(cache / f"{r['id']}.npz"), args.group) for i, r in enumerate(records) if offsets[i + 1] > offsets[i]]
    parts, names, errors = {}, None, []
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, X, nm, err in tqdm(pool.imap_unordered(one, tasks, chunksize=8), total=len(tasks), unit="vid"):
            if err:
                errors.append((records[i]["id"], err))
                continue
            names = names or nm
            assert nm == names
            parts[i] = X
    assert not errors, errors[:5]
    F0, F1 = X0.shape[1], len(names)
    X = np.lib.format.open_memmap(out / "X.npy", mode="w+", dtype=np.float32, shape=(X0.shape[0], F0 + F1))
    for i, xv in parts.items():
        a, b = offsets[i], offsets[i + 1]
        assert len(xv) == b - a, (records[i]["id"], len(xv), b - a)
        X[a:b, :F0] = X0[a:b]
        X[a:b, F0:] = xv
    X.flush()
    for f in ("y.npy", "w.npy", "step.npy", "offsets.npy"):
        shutil.copy(src / f, out / f)
    (out / "names.json").write_text(json.dumps(names0 + names))
    (out / "meta.json").write_text(json.dumps({"feature_version": args.out, "base": args.src, "extra": GROUPS[args.group][1],
                                               "features": F0 + F1, "videos": len(parts), "seconds": round(time.time() - t0)}, indent=1))
    print(f"wrote {out}: {X.shape[0]} rows x {F0 + F1} features ({F1} new) for {len(parts)} videos in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
