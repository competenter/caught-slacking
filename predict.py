#!/usr/bin/env python
"""Predict unfocused intervals for timelapse videos.

OFFICIAL SCORING-BOX MODE (no arguments, or --box):

  python predict.py [--box] [--model x3|lgb] [--workers N]

  Reads test/videos.csv, test/embeddings.npz and test/frames/<id>/*.jpg beside this file, runs the E220 candidate
  (mr.py with bundle_mr/; --model x3 runs X3 from bundle_x3/, --model lgb its LightGBM component alone) and writes predictions.csv (columns id,start,end;
  times in seconds) beside this file, and also into the working directory when that is a different directory (the
  organisers do not say where it is read from). Implementation: bt/box.py.  Exit 0, or 2 with nothing written when
  the inputs or the bundle are unusable.

LEGACY PROVISIONAL INTERFACE (the Stage 12 video-file model in models/).  The organisers have not published how predict.py is called or what input it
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

Concurrent runs are independent.  Each writes its result to its own temporary file (OUTPUT.<pid>.tmp) and renames
it into place atomically, so a reader never sees a partial file.  Runs that share one OUTPUT path do not fail; the
last to finish wins.  A run killed with SIGKILL can leave its OUTPUT.<pid>.tmp behind; it is safe to delete.

Failure handling.  The bundle is validated before any video is touched.  A video that cannot be
processed does not abort the batch: its entry gets "segments": [] plus
"error": {"category": ..., "message": ...} and a log line on stderr.  Because an empty list is also a
legitimate prediction, failures are never silent: they are counted, summarised at the end, and the exit
status says whether the run can be trusted.

  exit 0  every video processed, or failures within --max-failure-rate (default 0.5)
  exit 2  unusable arguments, input file or output location (nothing was processed)
  exit 3  more than --max-failure-rate of the videos failed (output is still written)
  exit 4  the model bundle is missing, incomplete or incompatible (nothing was processed)
  exit 5  every video was processed but the output file could not be written (the results are lost)
  exit 130 interrupted with Ctrl-C, exit 143 terminated by SIGTERM (no output written, workers stopped)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import signal
import sys
import threading
import time
from collections import Counter, deque
from multiprocessing import get_context
from multiprocessing.connection import wait as wait_ready
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from slacking.inference import InferenceError, ModelError, load_bundle, predict_video  # noqa: E402

log = logging.getLogger("predict")

EXIT_OK, EXIT_INPUT, EXIT_FAILURES, EXIT_MODEL, EXIT_INTERRUPT, EXIT_TERMINATED = 0, 2, 3, 4, 130, 143
EXIT_OUTPUT = 5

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


def _init_worker(models: str, timeout: float, ignore_sigint: bool = False) -> None:
    global _BUNDLE, _TIMEOUT
    if ignore_sigint:  # pool workers only: the parent owns Ctrl-C and stops them
        signal.signal(signal.SIGINT, signal.SIG_IGN)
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


def _tmp_path(dst: Path) -> Path:
    """Per-process temporary name, so two runs that share an output path cannot trample each other's file."""
    return dst.with_name(f"{dst.name}.{os.getpid()}.tmp")


def _write_json_atomic(dst: Path, obj) -> None:
    tmp = _tmp_path(dst)
    try:
        tmp.write_text(json.dumps(obj))
        os.replace(tmp, dst)
    except BaseException:  # never leave a half-written .tmp next to the destination
        tmp.unlink(missing_ok=True)
        raise


def _check_output_writable(dst: Path) -> None:
    """Fail before any video is processed if the result file could not be written afterwards.

    Without this a read-only folder, or a directory at the destination path, is only discovered once the whole
    batch has run, and every result is lost."""
    if dst.is_dir():
        raise UsageError(f"output path {dst} is a directory")
    probe = _tmp_path(dst)
    try:
        probe.write_text("")
        probe.unlink()
    except OSError as exc:
        raise UsageError(f"cannot write to {dst.parent}: {exc}") from exc


class _Terminated(BaseException):
    """SIGTERM received; unwinds like Ctrl-C so that workers are stopped before the process exits."""


@contextlib.contextmanager
def _terminate_as_exception():
    def _raise(signum, frame):
        raise _Terminated()

    try:
        previous = signal.signal(signal.SIGTERM, _raise)
    except ValueError:  # not the main thread
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _watch_parent(ppid: int) -> None:
    """Exit when the parent disappears (even by SIGKILL), so that no orphaned worker keeps running."""
    while True:
        time.sleep(2.0)
        if os.getppid() != ppid:
            os._exit(1)


def _worker_main(conn, models: str, timeout: float, ppid: int) -> None:
    threading.Thread(target=_watch_parent, args=(ppid,), daemon=True).start()
    try:
        _init_worker(models, timeout, ignore_sigint=True)
    except BaseException as exc:  # noqa: BLE001 - reported to the parent, which stops the batch
        conn.send(("init_failed", f"{type(exc).__name__}: {exc}"))
        return
    conn.send(("ready", None))
    while True:
        try:
            job = conn.recv()
        except (EOFError, OSError):
            return
        if job is None:
            return
        conn.send(("done", _run_one(job)))


class _Slot:
    """One worker process with a private pipe, so that the job it was running is always known."""

    def __init__(self, ctx, models: str, timeout: float):
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker_main, args=(child, models, timeout, os.getpid()), daemon=True)
        self.proc.start()
        child.close()
        self.ready = False
        self.job: int | None = None

    def stop(self) -> None:
        with contextlib.suppress(Exception):
            if self.proc.is_alive():
                self.proc.terminate()
        with contextlib.suppress(Exception):
            self.proc.join(5)
            if self.proc.is_alive():
                self.proc.kill()
                self.proc.join(5)
        with contextlib.suppress(Exception):
            self.conn.close()


def _crash_record(vid: str, path: str, code) -> dict:
    how = f"signal {signal.Signals(-code).name}" if isinstance(code, int) and code < 0 else f"exit code {code}"
    message = f"{path}: worker process died ({how}); possibly a crash or the system running out of memory"
    log.error("video failed id=%s category=worker_crash reason=%s", vid, message)
    return {"id": vid, "segments": [], "error": {"category": "worker_crash", "message": message}}


def _run_pool(jobs, models: str, workers: int, timeout: float) -> list[dict]:
    """Run jobs in `workers` processes.  A worker that dies fails only the job it was running."""
    ctx = get_context("spawn")
    results: list[dict | None] = [None] * len(jobs)
    todo = deque(range(len(jobs)))
    slots = [_Slot(ctx, models, timeout) for _ in range(min(workers, len(jobs)))]
    startup_deaths = 0
    try:
        while any(r is None for r in results):
            for slot in slots:
                if slot.ready and slot.job is None and todo:
                    idx = todo.popleft()
                    try:
                        slot.conn.send(jobs[idx])
                        slot.job = idx
                    except (BrokenPipeError, OSError):
                        todo.appendleft(idx)
            wait_ready([s.conn for s in slots] + [s.proc.sentinel for s in slots], timeout=1.0)
            for pos, slot in enumerate(slots):
                try:
                    while slot.conn.poll():
                        kind, payload = slot.conn.recv()
                        if kind == "ready":
                            slot.ready = True
                        elif kind == "init_failed":
                            raise ModelError(f"worker could not load the model bundle: {payload}")
                        else:
                            results[slot.job], slot.job = payload, None
                except (EOFError, OSError):
                    pass
                if slot.proc.is_alive():
                    continue
                if slot.job is not None:
                    vid, path = jobs[slot.job]
                    results[slot.job] = _crash_record(vid, path, slot.proc.exitcode)
                elif not slot.ready:
                    startup_deaths += 1
                    if startup_deaths >= 3:
                        raise ModelError("workers keep dying while starting up")
                slot.stop()
                if todo or any(s.job is not None for i, s in enumerate(slots) if i != pos):
                    slots[pos] = _Slot(ctx, models, timeout)
                else:
                    slots[pos] = slot  # nothing left to do; the loop ends
    finally:
        for slot in slots:
            slot.stop()
    return results  # type: ignore[return-value]


def run_batch(jobs, models: str, workers: int, timeout: float) -> list[dict]:
    if workers <= 1:
        _init_worker(models, timeout)
        return [_run_one(j) for j in jobs]
    return _run_pool(jobs, models, workers, timeout)


def main(argv: list[str] | None = None) -> int:
    args_in = sys.argv[1:] if argv is None else list(argv)
    if not args_in or args_in[0] in ("--box", "--model", "--test-dir", "--bundle", "--out"):
        from bt import box  # imported only here, so the legacy video path never needs it
        rest = args_in[1:] if args_in and args_in[0] == "--box" else args_in
        if not any(a.split("=")[0] in ("--model", "--bundle") for a in rest):  # default: E220, no fallback to X3
            import mr
            box.predict_probs = mr.predict_probs
            print("candidate E220 (mr.py, bundle_mr)", file=sys.stderr)  # bt.box itself logs this run as x3
            rest = ["--model", "x3", "--bundle", str(ROOT / "bundle_mr"), *rest]
        return box.main(rest, root=ROOT)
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
            _check_output_writable(dst)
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
            with _terminate_as_exception():
                print(json.dumps({"segments": predict_video(args.inputs[0], bundle).segments}))
        except _Terminated:
            log.error("terminated")
            return EXIT_TERMINATED
        except KeyboardInterrupt:
            log.error("interrupted")
            return EXIT_INTERRUPT
        except ModelError as exc:
            log.error("model bundle unusable: %s", exc)
            return EXIT_MODEL
        except InferenceError as exc:
            log.error("%s failed (%s): %s", args.inputs[0], exc.category, exc)
            return EXIT_INPUT
        return EXIT_OK

    start = time.perf_counter()
    try:
        with _terminate_as_exception():
            out = run_batch(jobs, args.models, args.workers, args.video_timeout)
    except KeyboardInterrupt:
        log.error("interrupted; no output written")
        return EXIT_INTERRUPT
    except _Terminated:
        log.error("terminated; no output written")
        return EXIT_TERMINATED
    except ModelError as exc:
        log.error("model bundle unusable: %s", exc)
        return EXIT_MODEL
    try:
        _write_json_atomic(dst, out)
    except OSError as exc:
        log.error("cannot write %s: %s; the %d results are lost", dst, exc, len(out))
        return EXIT_OUTPUT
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