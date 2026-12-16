#!/usr/bin/env python
"""Resumable parallel extraction of the per-step feature cache (see slacking/decode.py).

Videos are processed longest-first for load balance; finished cache files are skipped, so the script
can be interrupted and restarted at any time, and can run while the downloader is still working
(only fully downloaded videos are taken).  Every outcome is appended to data/extract_log.jsonl.

Usage:  python scripts/extract.py --workers 9 [--limit N] [--check]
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

from slacking.decode import CACHE_VERSION, STAT_NAMES, decode_video, load_cache, save_cache  # noqa: E402
from slacking.labels import n_steps  # noqa: E402


def video_file(videos: Path, rec: dict) -> Path | None:
    for p in videos.glob(f"{rec['id']}.*"):
        if p.suffix.lower() in (".mp4", ".webm"):
            return p
    return None


def work(task: tuple[dict, str, str, int]) -> dict:
    rec, vpath, cpath, threads = task
    t0 = time.time()
    try:
        arrays, meta = decode_video(vpath, rec["duration"], threads=threads)
        if meta["n_frames"] == 0:
            raise RuntimeError("no frames decoded")
        meta["id"] = rec["id"]
        size = save_cache(cpath, arrays, meta)
        return {"id": rec["id"], "ok": True, "seconds": round(time.time() - t0, 2), "n_steps": meta["n_steps"],
                "n_frames": meta["n_frames"], "decode_errors": meta["n_decode_errors"],
                "steps_without_frames": meta["steps_without_frames"], "bytes": size, "version": CACHE_VERSION}
    except Exception as exc:  # noqa: BLE001 - one bad video must never stop the run
        return {"id": rec["id"], "ok": False, "seconds": round(time.time() - t0, 2),
                "error": f"{type(exc).__name__}: {exc}"}


def check_one(rec: dict, cpath: Path) -> str | None:
    """Return a problem description, or None if the cache file is sound."""
    try:
        arrays, meta = load_cache(cpath)
    except Exception as exc:  # noqa: BLE001
        return f"unreadable: {exc}"
    T = n_steps(rec["duration"])
    if meta["n_steps"] != T or any(len(a) != T for a in arrays.values()):
        return f"step count mismatch (expected {T})"
    if arrays["stats"].shape[1] != len(STAT_NAMES):
        return "stats width mismatch"
    if not np.isfinite(arrays["stats"]).all():
        return "non-finite stats"
    if arrays["gray"].max() == 0:
        return "all-black thumbnails"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--train", type=Path, default=ROOT / "train.json")
    ap.add_argument("--videos", type=Path, default=ROOT / "data" / "videos")
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "cache" / CACHE_VERSION)
    ap.add_argument("--log", type=Path, default=ROOT / "data" / "extract_log.jsonl")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--threads", type=int, default=1, help="decoder threads per worker")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="validate every existing cache file and exit")
    args = ap.parse_args()

    records = json.loads(args.train.read_text())
    args.cache.mkdir(parents=True, exist_ok=True)

    if args.check:
        bad = 0
        have = 0
        for rec in tqdm(records, desc="check", unit="vid"):
            cpath = args.cache / f"{rec['id']}.npz"
            if cpath.exists():
                have += 1
                problem = check_one(rec, cpath)
                if problem:
                    bad += 1
                    print(f"PROBLEM {rec['id']}: {problem}")
        print(f"{have}/{len(records)} cache files present, {bad} with problems")
        return

    tasks = []
    for rec in sorted(records, key=lambda r: -r["duration"]):
        cpath = args.cache / f"{rec['id']}.npz"
        vpath = video_file(args.videos, rec)
        if cpath.exists() or vpath is None:
            continue
        tasks.append((rec, str(vpath), str(cpath), args.threads))
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"{len(tasks)} videos to extract with {args.workers} workers", flush=True)

    ok = failed = 0
    nbytes = 0
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool, open(args.log, "a") as log, tqdm(total=len(tasks), unit="vid") as bar:
        for res in pool.imap_unordered(work, tasks, chunksize=1):
            log.write(json.dumps(res) + "\n")
            log.flush()
            if res["ok"]:
                ok += 1
                nbytes += res["bytes"]
            else:
                failed += 1
                print(f"FAILED {res['id']}: {res['error']}", flush=True)
            bar.update(1)
            bar.set_postfix(ok=ok, failed=failed, GB=round(nbytes / 1e9, 2))
    print(f"done: {ok} ok, {failed} failed, {nbytes / 1e9:.2f} GB cache in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
