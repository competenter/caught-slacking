"""Scoring-box inference: test/ (videos.csv, embeddings.npz, frames/<id>/*.jpg) -> predictions.csv.

The model bundle (directory) holds:
  bundle.json        feature list, component models, blend, post-processing config, versions
  pca64.npz          PCA of training embeddings (no labels)
  prompts.npy        CLIP text embeddings of the activity prompts
  lgb_*.txt          LightGBM boosters (averaged within a component)
  seq_*.pt           TemporalNet state dicts (averaged within a component)

Component probabilities are averaged with their "weight" (default 1; a component's own files are averaged
equally first), then post-processed per video.
Videos with zero frames get no rows. The writer never emits a row the scorer would reject.

Input handling. A defect in the input of one video (unreadable or wrong-width embeddings, a duration that is not a
positive number) gives that video no rows and a logged warning; the other videos are unaffected. A single
undecodable frame is replaced by its neighbour (see `feats_pix`). Problems that make every prediction meaningless
(no videos.csv, no id/duration column, no embeddings.npz, an unusable bundle) raise `BoxInputError`: nothing is
written, because predictions would have to be invented.
`model="lgb"` runs the LightGBM component alone (no torch) from the same bundle.

Failures while working (memory runs out, a worker process is killed, any error in a video whose input is usable) are
not input defects. The video is tried once more in a new process; if that fails too, `PredictionError` ends the run.
Exit codes: 0 complete, 2 unusable inputs or bundle, 3 any other failure. predictions.csv is written under another
name, read back and compared, and only then renamed, so it exists complete or not at all.

X5b (experimental): `bundle_x5b/` holds six equal members, the three of X3 (its files are referenced in ../bundle_x3) and three that
also read DINOv2 features (`feats_dino`, block "dino"). It is the default for this ship; `--model x3` runs X3. X5b never falls back
to X3 by itself: if its bundle is missing or DINOv2 cannot be used, nothing is written.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from . import core, feats_clip, feats_pix, feats_sem, memlog

log = logging.getLogger("bt.box")
EMB_DIM = 512
PIX_STALL_TIMEOUT = 300.0  # seconds without any video finishing its pixel features, after which the processes are killed


class BoxInputError(Exception):
    """The inputs or the model bundle are unusable as a whole; no predictions are written."""


class PredictionError(Exception):
    """A video with usable input got no complete prediction; no predictions are written."""


def load_bundle(bdir: Path, model: str = "x3") -> dict:
    """Load and validate a bundle. `model="lgb"` keeps only the LightGBM component."""
    bdir = Path(bdir)
    try:
        b = json.load(open(bdir / "bundle.json"))
        z = np.load(bdir / b.get("pca", "pca64.npz"))
        b["_pca"] = (z["mean"], z["comps"])
        b["_T"] = np.load(bdir / b.get("prompts", "prompts.npy"))
        if "dino" in b["blocks"]:
            d = np.load(bdir / "dino_pca.npy")  # (1 + 64 + 1 + 48) rows of 384: mean and axes of the frame token, then of the changed patches
            b["_dino"] = (d[0], d[1:65].T, d[65], d[66:114].T)
            b["_probe"] = np.load(bdir / "dino_probe.npy")
    except Exception as e:  # noqa: BLE001
        raise BoxInputError(f"model bundle {bdir} is missing or unreadable: {type(e).__name__}: {e}") from e
    if model == "lgb":
        b["components"] = [c for c in b["components"] if c["kind"] == "lgb"]
    elif model not in ("x3", "x5b"):
        raise BoxInputError(f"unknown model {model!r} (expected 'x5b', 'x3' or 'lgb')")
    if (model == "x5b") != ("dino" in b["blocks"]):
        raise BoxInputError(f"bundle {bdir} is not a bundle for model {model!r}")
    if not b["components"]:
        raise BoxInputError(f"bundle {bdir} has no component for model {model!r}")
    for c in b["components"]:
        for f in c["files"]:
            if not (bdir / f).is_file():
                raise BoxInputError(f"model file {bdir / f} is missing")
    return b


def _pix_job(args):
    """(pixel features of one video or None, reason)."""
    frame_dir, n = args
    try:
        return feats_pix.video_features(Path(frame_dir), n)[0], ""
    except Exception as e:  # noqa: BLE001 - reported to the main process, which decides
        return None, f"{type(e).__name__}: {e}"


def _pixel_features(jobs: list[tuple[str, int]], workers: int, tick) -> list[np.ndarray]:
    """Pixel features per (frame folder, rows). Videos that fail, or whose process is killed, are tried once more in new processes, half
    as many. `tick(frames done)` is called at least once a second. If no video at all finishes for PIX_STALL_TIMEOUT seconds, the
    processes are killed, which makes the unfinished videos failed ones."""
    out: list = [None] * len(jobs)
    todo, why, done = range(len(jobs)), {}, 0
    for count in (workers, max(1, workers // 2)):
        why = {}
        with ProcessPoolExecutor(count) as ex:
            futures = []
            for k in todo:
                try:
                    futures.append((k, ex.submit(_pix_job, jobs[k])))
                except Exception as e:  # noqa: BLE001 - the pool is broken, or a process could not be started
                    why[k] = f"{type(e).__name__}: {e}"
            finished, moved = 0, time.monotonic()
            for k, f in futures:
                while not wait([f], timeout=1).done:
                    tick(done)
                    if (now := sum(g.done() for _, g in futures)) != finished:
                        finished, moved = now, time.monotonic()
                    elif time.monotonic() - moved > PIX_STALL_TIMEOUT:
                        log.warning("pixel features: no video finished in %g s, killing the processes", PIX_STALL_TIMEOUT)
                        for process in list((ex._processes or {}).values()):  # the pool has no public way to do this
                            process.kill()
                        moved = time.monotonic()
                try:
                    out[k], reason = f.result()
                except Exception as e:  # noqa: BLE001 - a killed process breaks the pool and all its open jobs
                    reason = f"{type(e).__name__}: {e}"
                if reason:
                    why[k] = reason
                else:
                    done += jobs[k][1]
                tick(done)
        if not why:
            return out
        todo, first = sorted(why), min(why)
        log.warning("pixel features failed for %d videos, first %s: %s", len(why), jobs[first][0], why[first])
    raise PredictionError(f"no pixel features for {len(why)} videos after a second try, first {jobs[first][0]}: {why[first]}")


def video_feature_blocks(x: np.ndarray, pix: np.ndarray | None, bundle: dict, dino: np.ndarray | None = None) -> dict[str, np.ndarray]:
    blocks = {"clip": feats_clip.video_features(x)[0], "sem": feats_sem.video_features(x, bundle["_T"], bundle["_pca"])[0]}
    if pix is not None:
        blocks["pix"] = pix
    if dino is not None:
        blocks["dino"] = dino
    return blocks


def predict_probs(bundle: dict, bdir: Path, blocks_per_video: list[dict], embs: list[np.ndarray]) -> list[np.ndarray]:
    import lightgbm as lgb
    names_all = bundle["feature_names"]
    lens = [len(e) for e in embs]
    if not any(lens):
        return [np.zeros(0) for _ in lens]
    comps, weights = [], []
    for comp in bundle["components"]:
        weights.append(float(comp.get("weight", 1.0)))
        if comp["kind"] == "lgb":
            cols = comp["columns"]
            X = np.concatenate([np.concatenate([b[k] for k in bundle["blocks"]], 1) for b, n in zip(blocks_per_video, lens) if n])
            idx = [names_all.index(c) for c in cols]
            Xs = X[:, idx]
            p = np.mean([lgb.Booster(model_file=str(bdir / f)).predict(Xs, num_threads=8) for f in comp["files"]], 0)
            comps.append(p)
        elif comp["kind"] == "seq":
            import torch
            from .seq import TemporalNet
            torch.set_num_threads(8)
            mu, sd = np.array(comp["mu"], np.float32), np.array(comp["sd"], np.float32)
            outs = []
            for f in comp["files"]:
                net = TemporalNet(comp["d_in"], d=comp["d"], gru=comp["gru"])
                net.load_state_dict(torch.load(bdir / f, map_location="cpu"))
                net.eval()
                pv = []
                with torch.no_grad():
                    for b, e in zip(blocks_per_video, embs):
                        if not len(e):
                            continue
                        Z = np.concatenate([b[k] for k in comp["blocks"]], 1)
                        Z = np.nan_to_num((Z - mu) / sd).astype(np.float32)
                        if comp.get("emb"):
                            Z = np.concatenate([e.astype(np.float32) * 10, Z], 1)
                        t = torch.from_numpy(Z)[None]
                        pv.append(torch.sigmoid(net(t, torch.ones(1, len(Z)))).numpy()[0])
                outs.append(np.concatenate(pv))
            comps.append(np.mean(outs, 0))
    p = np.average(np.stack(comps), axis=0, weights=weights) if comps else np.zeros(0)
    out, i = [], 0
    for n in lens:
        out.append(p[i:i + n])
        i += n
    return out


def post_one(p: np.ndarray, duration: float, cfg: core.Post) -> list[tuple[float, float]]:
    if len(p) == 0:
        return []
    lens = np.array([len(p)])
    g = _OneGrid(lens)
    keep = g.mask(g.smooth(p.astype(np.float64), cfg.smooth), cfg)
    return core.mask_to_segments(keep, duration)


class _OneGrid(core.Grid):
    """Grid over one unlabelled video (only the post-processing methods are used)."""

    def __init__(self, lens: np.ndarray):  # noqa: D401 - minimal init
        self.lens = lens
        n = int(lens.sum())
        self.vid_local = np.zeros(n, np.int64)
        self.first = np.zeros(n, bool)
        self.last = np.zeros(n, bool)
        if n:
            self.first[0] = True
            self.last[-1] = True


def _publish(path: Path, write) -> None:
    """`write(temporary path)`, then the final name in one step: a reader sees the whole file or none."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_predictions(path: Path, ids: list[str], durations: list[float], segs: list[list]) -> int:
    """Writes the intervals of every video once and returns how many. Raises PredictionError, and leaves `path` alone, if the ids are not
    unique, a video has no result, or the file does not hold exactly what was meant to be written."""
    if len(set(ids)) != len(ids):
        raise PredictionError(f"video ids occur more than once: {sorted({i for i in ids if ids.count(i) > 1})[:5]}")
    if not len(ids) == len(durations) == len(segs) or any(s is None for s in segs):
        raise PredictionError(f"{len(ids)} videos, but results for {sum(s is not None for s in segs)}")
    want = [["id", "start", "end"]]
    for vid, dur, ss in zip(ids, durations, segs):
        for s, e in ss:
            s, e = round(float(s), 3), round(min(float(e), float(dur)), 3)
            if math.isfinite(s) and math.isfinite(e) and s < e:
                want.append([vid, s, e])

    def write(tmp: Path) -> None:
        with open(tmp, "w", newline="") as fh:
            csv.writer(fh).writerows(want)
            fh.flush()
            os.fsync(fh.fileno())
        with open(tmp, newline="") as fh:
            got = list(csv.reader(fh))
        if got != [[str(x) for x in row] for row in want]:
            raise PredictionError(f"{path.name} was not written completely: {len(got)} of {len(want)} lines")
    _publish(Path(path), write)
    return len(want) - 1


def check_complete(ids: list[str], rows: list[int], **parts: list) -> None:
    """Every part (features or probabilities) must have one entry per video, with one line per second of that video."""
    for name, part in parts.items():
        if len(part) != len(ids):
            raise PredictionError(f"{name}: {len(part)} entries for {len(ids)} videos")
        bad = [i for i, n, x in zip(ids, rows, part) if n and (x is None or len(x) != n)]
        if bad:
            raise PredictionError(f"{name} missing or incomplete for {len(bad)} videos, first {bad[0]}")


def _read_videos(test_dir: Path) -> list[dict]:
    path = test_dir / "videos.csv"
    try:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            fields = [(f or "").strip() for f in (reader.fieldnames or [])]
            if "id" not in fields or "duration" not in fields:
                raise BoxInputError(f"{path} must have the columns id and duration (found {fields})")
            reader.fieldnames = fields
            rows = [{"id": (r.get("id") or "").strip(), "duration": (r.get("duration") or "").strip()} for r in reader]
    except OSError as e:
        raise BoxInputError(f"cannot read {path}: {e}") from e
    seen, vids = set(), []
    for r in rows:
        if not r["id"]:
            log.warning("videos.csv row without an id ignored")
        elif r["id"] in seen:
            log.warning("duplicate id %s in videos.csv: only the first row is used", r["id"])
        else:
            seen.add(r["id"])
            vids.append(r)
    return vids


def _duration(text) -> float:
    """Positive finite duration in seconds, or NaN if the field is not one."""
    try:
        d = float(text)
    except (TypeError, ValueError):
        return float("nan")
    return d if math.isfinite(d) and d > 0 else float("nan")


def run(test_dir: Path, bdir: Path, out_csv: Path, workers: int = 8, log=print, model: str = "x3") -> dict:
    t0 = time.perf_counter()
    test_dir = Path(test_dir)
    bundle = load_bundle(bdir, model)
    vids = _read_videos(test_dir)
    try:
        emb = np.load(test_dir / "embeddings.npz")
        have = set(emb.files)
    except Exception as e:  # noqa: BLE001
        raise BoxInputError(f"cannot read {test_dir / 'embeddings.npz'}: {type(e).__name__}: {e}") from e
    ids = [v["id"] for v in vids]
    durs = [_duration(v["duration"]) for v in vids]
    embs, skipped = [], {}
    for i, d in zip(ids, durs):
        e = np.zeros((0, EMB_DIM), np.float32)
        why = None
        if i not in have:
            why = "no embeddings"
        elif not math.isfinite(d):
            why = "duration is not a positive number"
        else:
            try:
                e = emb[i].astype(np.float32)
                if e.size == 0:
                    e = np.zeros((0, EMB_DIM), np.float32)  # a video with no frames: legitimately no rows
                elif e.ndim != 2 or e.shape[1] != EMB_DIM:
                    why = f"embeddings have shape {e.shape}, expected (n, {EMB_DIM})"
                elif not np.isfinite(e).all():
                    why = "embeddings contain non-finite values"
            except Exception as ex:  # noqa: BLE001
                if memlog.out_of_memory(ex):
                    raise PredictionError(f"no memory left to read the embeddings of {i}") from ex
                why = f"embeddings unreadable: {type(ex).__name__}"
            if why:
                e = np.zeros((0, EMB_DIM), np.float32)
        if why == "no embeddings" and next((test_dir / "frames" / i).glob("*.jpg"), None) is None:
            why = None  # a video without frames
        if why:
            skipped[i] = why
            logging.getLogger("bt.box").warning("video %s gets no rows: %s", i, why)
        embs.append(e)
    timing = {"load": time.perf_counter() - t0}
    lens = [len(e) for e in embs]
    jobs = [(str(test_dir / "frames" / i), n) for i, n in zip(ids, lens)]
    monitor = memlog.Monitor(log)
    pix = [None] * len(ids)
    if "pix" in bundle["blocks"]:
        t = time.perf_counter()
        monitor.start("pixel features", sum(lens))
        pix = _pixel_features(jobs, workers, monitor.tick)
        monitor.end()
        check_complete(ids, lens, pixel_features=pix)
        timing["pix"] = time.perf_counter() - t
    dino = [None] * len(ids)
    if "dino" in bundle["blocks"]:
        from . import feats_dino
        t = time.perf_counter()
        monitor.start("DINOv2", sum(lens))
        try:
            dino = feats_dino.run(jobs, bundle["_dino"], bundle["_probe"], workers=max(1, workers // 2), threads=2 if workers > 1 else 1,
                                  say=log, tick=monitor.tick)
        except feats_dino.DinoError as e:
            raise BoxInputError(f"DINOv2 is unusable, X5b cannot run: {e}") from e
        except feats_dino.WorkerError as e:
            raise PredictionError(f"DINOv2 features: {e}") from e
        finally:
            monitor.end()
        check_complete(ids, lens, dino_features=dino)
        timing["dino"] = time.perf_counter() - t
    monitor.start("models")
    with monitor.watching():
        t = time.perf_counter()
        blocks = [video_feature_blocks(e, px, bundle, dn) if len(e) else {} for e, px, dn in zip(embs, pix, dino)]
        timing["clip_sem"] = time.perf_counter() - t
        t = time.perf_counter()
        probs = predict_probs(bundle, bdir, blocks, embs)
        timing["model"] = time.perf_counter() - t
    monitor.end()
    cfg = core.Post(**bundle["post"])
    # probs holds one array per video in input order (empty for videos with no frames)
    check_complete(ids, lens, probabilities=probs)
    if not all(np.isfinite(p).all() for p in probs):
        raise PredictionError("some probabilities are not finite")
    segs = [post_one(p, d, cfg) if n else [] for p, n, d in zip(probs, lens, durs)]
    rows = write_predictions(out_csv, ids, durs, segs)
    timing["total"] = time.perf_counter() - t0
    log(f"complete: {sum(n > 0 for n in lens)} of {len(ids)} videos predicted, {sum(map(bool, segs))} of them with intervals; "
        f"{sum(not n for n in lens) - len(skipped)} without frames, {len(skipped)} with unusable input")
    log(f"model {model}: {len(ids)} videos, {rows} rows, {len(skipped)} skipped, timing {json.dumps({k: round(v, 1) for k, v in timing.items()})}")
    return {"rows": rows, "timing": timing, "segments": dict(zip(ids, segs)), "skipped": skipped}


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    """Official layout: <root>/test/{videos.csv,embeddings.npz,frames/} -> <root>/predictions.csv.
    Exit 0 when complete, 2 for unusable inputs or bundle, 3 for any other failure; nothing is written unless it is 0."""
    import argparse
    import sys
    import traceback
    root = Path(root) if root else Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Scoring-box prediction with X5b (default), X3 or X3's LightGBM only.")
    ap.add_argument("--model", choices=("x5b", "x3", "lgb"), default="x5b")  # never chosen by which folders exist
    ap.add_argument("--test-dir", default=str(root / "test"))
    ap.add_argument("--bundle", default=None, help="default: bundle_x5b/ for x5b, else bundle_x3/")
    ap.add_argument("--out", default=str(root / "predictions.csv"))
    ap.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    out = Path(a.out)
    bundle = Path(a.bundle) if a.bundle else root / ("bundle_x5b" if a.model == "x5b" else "bundle_x3")
    try:
        run(Path(a.test_dir), bundle, out, workers=a.workers,
            log=lambda m: print(m, file=sys.stderr), model=a.model)
    except BoxInputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - memory, a killed worker, a full disk, a bug: never a success
        if not isinstance(e, PredictionError):
            traceback.print_exc()
        print(f"error: the predictions are not complete, nothing was written: {type(e).__name__}: {e}"
              + (f" ({out} is from an earlier run)" if out.exists() else ""), file=sys.stderr)
        return 3
    here = Path.cwd() / "predictions.csv"
    if a.out == str(root / "predictions.csv") and here.resolve() != out.resolve() and here.parent.is_dir():
        try:  # the organisers do not say where predictions.csv is read from: leave a copy in the working directory
            _publish(here, lambda tmp: tmp.write_bytes(out.read_bytes()))
        except OSError as e:
            print(f"warning: could not write {here}: {e}", file=sys.stderr)
    return 0