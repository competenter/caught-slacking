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

Intervals are sorted, clipped to the video and never overlap.  No network is used.

Failure handling.  The bundle is validated before any video is touched.  A video that cannot be
processed does not abort the batch: its entry gets "segments": [] plus
"error": {"category": ..., "message": ...} and a log line on stderr.  Because an empty list is also a
legitimate prediction, failures are never silent: they are counted, summarised at the end, and the exit
status says whether the run can be trusted.

  exit 0  every video processed, or failures within --max-failure-rate (default 0.5)
  exit 2  unusable arguments or input file (nothing was processed)
  exit 3  more than --max-failure-rate of the videos failed (output is still written)
  exit 4  the model bundle is missing, incomplete or incompatible (nothing was processed)
  exit 130 interrupted (no output written)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import signal
import sys
import time
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from slacking.inference import InferenceError, ModelError, load_bundle, predict_video  # noqa: E402

log = logging.getLogger("predict")

EXIT_OK, EXIT_INPUT, EXIT_FAILURES, EXIT_MODEL, EXIT_INTERRUPT = 0, 2, 3, 4, 130

_BUNDLE = None
_TIMEOUT = 0.0


class UsageError(Exception):
    """Unusable command line or input file."""


def _path_of(item) -> tuple[str, str]:
    if isinstance(item, str) and item:
        return item, item
    if isinstance(item, dict):
        path = item.get("path") or item.get("video_path") or item.get("file")
        if isinstance(path, str) and path:
            return str(item.get("id", path)), path
    raise UsageError(f"input item has no usable video path: {item!r}")


def read_jobs(src: str) -> list[tuple[str, str]]:
    try:
        spec = json.loads(Path(src).read_text())
    except (OSError, ValueError) as exc:
        raise UsageError(f"cannot read input list {src}: {exc}") from exc
    if not isinstance(spec, list):
        raise UsageError(f"{src}: expected a JSON list of videos")
    jobs = [_path_of(item) for item in spec]
    dup = [k for k, n in Counter(j[0] for j in jobs).items() if n > 1]
    if dup:
        log.warning("duplicate ids in input (first few): %s", dup[:3])
    return jobs


@contextlib.contextmanager
def _deadline(seconds: float):
    """Raise TimeoutError in the current process after `seconds` (no-op if 0 or unsupported)."""
    if not seconds or not hasattr(signal, "setitimer"):
        yield
        return

    def _expired(signum, frame):
        raise TimeoutError(f"exceeded the {seconds:g} s per-video limit")

    previous = signal.signal(signal.SIGALRM, _expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _init_worker(models: str, timeout: float) -> None:
    global _BUNDLE, _TIMEOUT
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent owns Ctrl-C and terminates the pool
    _BUNDLE = load_bundle(models)
    _TIMEOUT = timeout


def _run_one(job: tuple[str, str]) -> dict:
    vid, path = job
    start = time.perf_counter()
    try:
        with _deadline(_TIMEOUT):
            res = predict_video(path, _BUNDLE)
    except InferenceError as exc:
        category, message = exc.category, str(exc)
    except TimeoutError as exc:
        category, message = "timeout", f"{path}: {exc}"
    except MemoryError:
        category, message = "memory", f"{path}: out of memory"
    except Exception as exc:  # noqa: BLE001 - isolate the video; the failure is reported, not hidden
        category, message = "internal", f"{path}: {type(exc).__name__}: {exc}"
    else:
        out = {"id": vid, "segments": res.segments}
        if res.warnings:
            out["warnings"] = res.warnings
        log.debug("ok id=%s seconds=%.2f video_seconds=%.1f segments=%d timings=%s", vid,
                  time.perf_counter() - start, res.duration, len(res.segments),
                  {k: round(v, 3) for k, v in res.timings.items()})
        return out
    log.error("video failed id=%s category=%s reason=%s", vid, category, message)
    return {"id": vid, "segments": [], "error": {"category": category, "message": message}}


def _write_json_atomic(dst: Path, obj) -> None:
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, dst)


def run_batch(jobs, models: str, workers: int, timeout: float) -> list[dict]:
    if workers <= 1:
        _init_worker(models, timeout)
        return [_run_one(j) for j in jobs]
    pool = get_context("spawn").Pool(workers, _init_worker, (models, timeout))
    try:
        out = list(pool.imap(_run_one, jobs, chunksize=1))
    except BaseException:
        pool.terminate()
        raise
    else:
        pool.close()
    finally:
        pool.join()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="VIDEO, or INPUT.json OUTPUT.json with --batch")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--video-timeout", type=float, default=0.0, metavar="SECONDS",
                    help="fail a video that takes longer than this (0 = no limit)")
    ap.add_argument("--max-failure-rate", type=float, default=0.5,
                    help="exit 3 when more than this fraction of the videos failed")
    ap.add_argument("-v", "--verbose", action="store_true", help="per-video timings")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        if args.workers < 1 or args.video_timeout < 0 or not 0 <= args.max_failure_rate <= 1:
            raise UsageError("--workers must be >= 1, --video-timeout >= 0 and --max-failure-rate in [0, 1]")
        if args.batch and len(args.inputs) != 2:
            raise UsageError("--batch needs INPUT.json OUTPUT.json")
        if not args.batch and len(args.inputs) != 1:
            raise UsageError("expected exactly one VIDEO (use --batch for lists)")
        if args.batch:
            jobs = read_jobs(args.inputs[0])
            dst = Path(args.inputs[1])
            if not dst.resolve().parent.is_dir():
                raise UsageError(f"output directory {dst.resolve().parent} does not exist")
    except UsageError as exc:
        log.error("%s", exc)
        return EXIT_INPUT

    try:
        bundle = load_bundle(args.models)  # fail fast, before any worker starts
    except ModelError as exc:
        log.error("model bundle unusable: %s", exc)
        return EXIT_MODEL

    if not args.batch:
        try:
            print(json.dumps({"segments": predict_video(args.inputs[0], bundle).segments}))
        except ModelError as exc:
            log.error("model bundle unusable: %s", exc)
            return EXIT_MODEL
        except InferenceError as exc:
            log.error("%s failed (%s): %s", args.inputs[0], exc.category, exc)
            return EXIT_INPUT
        return EXIT_OK

    start = time.perf_counter()
    try:
        out = run_batch(jobs, args.models, args.workers, args.video_timeout)
    except KeyboardInterrupt:
        log.error("interrupted; no output written")
        return EXIT_INTERRUPT
    _write_json_atomic(dst, out)
    failed = Counter(o["error"]["category"] for o in out if "error" in o)
    n_failed = sum(failed.values())
    log.info("processed %d videos in %.1f s: %d ok, %d failed %s", len(out), time.perf_counter() - start,
             len(out) - n_failed, n_failed, dict(failed) if failed else "")
    if out and n_failed / len(out) > args.max_failure_rate:
        log.error("%d of %d videos failed (limit %.0f%%): treat this output as unreliable",
                  n_failed, len(out), 100 * args.max_failure_rate)
        return EXIT_FAILURES
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
