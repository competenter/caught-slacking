#!/usr/bin/env python
"""Predict unfocused intervals for timelapse videos.

PROVISIONAL INTERFACE.  The organisers have not published how predict.py is called or what input it
receives ("what your code gets and how it runs comes with shipping").  Until they do, this script
supports two clearly documented modes and makes no claim to be the official contract:

  python predict.py VIDEO.mp4 [--models models]
      prints  {"segments": [[start, end], ...]}  for that video

  python predict.py --batch INPUT.json OUTPUT.json [--models models] [--workers N]
      INPUT.json is a list whose items are either a path string or an object with a "path" or
      "video_path" key (and optional "id").  OUTPUT.json receives a list of
      {"id": ..., "segments": [[start, end], ...]} in the same order.  Videos are processed by N
      worker processes (default: all cores but one, at most 8); each loads the models once.

Intervals are sorted, clipped to the video and never overlap.  A video that cannot be decoded gets an
empty segment list (and a warning on stderr) instead of aborting the whole run.  No network is used.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from slacking.inference import load_bundle, predict_segments  # noqa: E402

_BUNDLE = None


def _path_of(item) -> tuple[str, str]:
    if isinstance(item, str):
        return item, item
    path = item.get("path") or item.get("video_path") or item.get("file")
    if path is None:
        raise KeyError(f"no video path in item {item!r}")
    return str(item.get("id", path)), path


def _init_worker(models: str) -> None:
    global _BUNDLE
    _BUNDLE = load_bundle(models)


def _run_one(job: tuple[str, str]) -> dict:
    vid, path = job
    try:
        segs = predict_segments(path, _BUNDLE)
    except Exception as exc:  # noqa: BLE001 - never lose the whole batch to one bad video
        print(f"warning: could not process {path}: {exc}", file=sys.stderr)
        segs = []
    return {"id": vid, "segments": segs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="VIDEO, or INPUT.json OUTPUT.json with --batch")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    args = ap.parse_args()

    if not args.batch:
        print(json.dumps({"segments": predict_segments(args.inputs[0], load_bundle(args.models))}))
        return
    src, dst = args.inputs
    jobs = [_path_of(item) for item in json.loads(Path(src).read_text())]
    if args.workers <= 1:
        _init_worker(args.models)
        out = [_run_one(j) for j in jobs]
    else:
        # longest-first would need durations; chunksize 1 keeps workers busy, order is preserved by map
        with get_context("spawn").Pool(args.workers, _init_worker, (args.models,)) as pool:
            out = pool.map(_run_one, jobs, chunksize=1)
    Path(dst).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
