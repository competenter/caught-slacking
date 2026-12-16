#!/usr/bin/env python
"""Measure where inference time and memory go, and how it scales with worker processes.

  python scripts/profile_inference.py --n 24                 # stage breakdown in one process
  python scripts/profile_inference.py --n 24 --scaling 1,2,4,8   # also run predict.py with N workers

Videos are a seeded sample of train.json that exist under data/videos (the data is not in the
repository).  Output is JSON on stdout plus a readable table on stderr.  Peak memory is the process's
maximum resident set size; for the scaling runs it is the largest worker.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slacking.inference import load_bundle, predict_video  # noqa: E402


def rss_mb(who=resource.RUSAGE_SELF) -> float:
    r = resource.getrusage(who).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024  # macOS reports bytes


def sample(n: int, seed: int) -> list[tuple[str, str, float]]:
    rows = json.loads((ROOT / "train.json").read_text())
    random.Random(seed).shuffle(rows)
    out = []
    for r in rows:
        hit = glob.glob(str(ROOT / "data" / "videos" / f"{r['id']}.*"))
        if hit:
            out.append((r["id"], hit[0], r["duration"]))
        if len(out) == n:
            break
    return out


def stage_breakdown(videos, models: str) -> dict:
    t = time.perf_counter()
    bundle = load_bundle(models)
    load_s = time.perf_counter() - t
    rss_after_load = rss_mb()
    totals = {"decode": 0.0, "features": 0.0, "model": 0.0, "post": 0.0}
    video_s = 0.0
    start = time.perf_counter()
    for _, path, duration in videos:
        res = predict_video(path, bundle, duration)
        video_s += res.duration
        for k in totals:
            totals[k] += res.timings[k]
    wall = time.perf_counter() - start
    return {"videos": len(videos), "video_seconds": round(video_s, 1), "model_load_s": round(load_s, 3),
            "wall_s": round(wall, 2), "realtime_factor": round(video_s / wall, 1),
            "stage_seconds": {k: round(v, 3) for k, v in totals.items()},
            "stage_share_pct": {k: round(100 * v / wall, 1) for k, v in totals.items()},
            "peak_rss_mb_after_load": round(rss_after_load), "peak_rss_mb": round(rss_mb())}


def scaling(videos, models: str, workers: list[int]) -> list[dict]:
    video_s = sum(d for _, _, d in videos)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.json", Path(tmp) / "out.json"
        src.write_text(json.dumps([p for _, p, _ in videos]))
        for w in workers:
            before = rss_mb(resource.RUSAGE_CHILDREN)
            t = time.perf_counter()
            subprocess.run([sys.executable, str(ROOT / "predict.py"), "--batch", str(src), str(dst),
                            "--models", models, "--workers", str(w)], check=True, capture_output=True)
            wall = time.perf_counter() - t
            rows.append({"workers": w, "wall_s": round(wall, 2), "realtime_factor": round(video_s / wall, 1),
                         "peak_worker_rss_mb": round(max(before, rss_mb(resource.RUSAGE_CHILDREN)))})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--scaling", default="", help="comma-separated worker counts, e.g. 1,2,4,8")
    args = ap.parse_args()
    videos = sample(args.n, args.seed)
    if not videos:
        sys.exit("no videos found under data/videos")
    report = {"stages": stage_breakdown(videos, args.models)}
    print(json.dumps(report["stages"], indent=1), file=sys.stderr)
    if args.scaling:
        report["scaling"] = scaling(videos, args.models, [int(w) for w in args.scaling.split(",")])
        for row in report["scaling"]:
            print(row, file=sys.stderr)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
