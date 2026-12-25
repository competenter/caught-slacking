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

Input handling. A problem confined to one video (unreadable or wrong-width embeddings, a duration that is not a
positive number, a frame folder that cannot be processed) gives that video no rows and a logged warning; the
other videos are unaffected. A single undecodable frame is replaced by its neighbour (see `feats_pix`). Problems
that make every prediction meaningless (no videos.csv, no id/duration column, no embeddings.npz, an unusable
bundle) raise `BoxInputError`: nothing is written, because predictions would have to be invented.
`model="lgb"` runs the LightGBM component alone (no torch) from the same bundle.

X5b (experimental): `bundle_x5b/` holds six equal members, the three of X3 (its files are referenced in ../bundle_x3) and three that
also read DINOv2 features (`feats_dino`, block "dino"). It is the default when that folder exists; `--model x3` runs X3 as before and
removing the folder restores X3 as the default. X5b never falls back to X3 by itself: if DINOv2 cannot be used, nothing is written.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import core, feats_clip, feats_pix, feats_sem, memlog

log = logging.getLogger("bt.box")
EMB_DIM = 512


class BoxInputError(Exception):
    """The inputs or the model bundle are unusable as a whole; no predictions are written."""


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
    """Pixel features of one video, or None if its frame folder cannot be processed at all."""
    frame_dir, n = args
    try:
        return feats_pix.video_features(Path(frame_dir), n)[0]
    except Exception as e:  # noqa: BLE001
        log.warning("pixel features failed for %s: %s: %s", frame_dir, type(e).__name__, e)
        return None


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


def write_predictions(path: Path, ids: list[str], durations: list[float], segs: list[list]) -> int:
    rows = 0
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "start", "end"])
        for vid, dur, ss in zip(ids, durations, segs):
            for s, e in ss:
                s, e = round(float(s), 3), round(min(float(e), float(dur)), 3)
                if math.isfinite(s) and math.isfinite(e) and s < e:
                    w.writerow([vid, s, e])
                    rows += 1
    return rows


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
                why = f"embeddings unreadable: {type(ex).__name__}"
            if why:
                e = np.zeros((0, EMB_DIM), np.float32)
        if why and why != "no embeddings":
            skipped[i] = why
            logging.getLogger("bt.box").warning("video %s gets no rows: %s", i, why)
        embs.append(e)
    timing = {"load": time.perf_counter() - t0}
    pix = [None] * len(ids)
    if "pix" in bundle["blocks"]:
        t = time.perf_counter()
        jobs = [(str(test_dir / "frames" / i), len(e)) for i, e in zip(ids, embs)]
        with ProcessPoolExecutor(workers) as ex:
            pix = list(ex.map(_pix_job, jobs, chunksize=4))
        for k, (p, e) in enumerate(zip(pix, embs)):
            if len(e) and p is None:
                skipped[ids[k]] = "pixel features failed"
                embs[k] = np.zeros((0, EMB_DIM), np.float32)
        timing["pix"] = time.perf_counter() - t
        log(memlog.line("pixel features"))
    dino = [None] * len(ids)
    if "dino" in bundle["blocks"]:
        from . import feats_dino
        t = time.perf_counter()
        try:
            dino = feats_dino.run([(str(test_dir / "frames" / i), len(e)) for i, e in zip(ids, embs)], bundle["_dino"], bundle["_probe"],
                                  workers=max(1, workers // 2), threads=2 if workers > 1 else 1, say=log)
        except feats_dino.DinoError as e:
            raise BoxInputError(f"DINOv2 is unusable, X5b cannot run: {e}") from e
        for k, (p, e) in enumerate(zip(dino, embs)):
            if len(e) and p is None:
                skipped[ids[k]] = "DINOv2 features failed"
                embs[k] = np.zeros((0, EMB_DIM), np.float32)
        timing["dino"] = time.perf_counter() - t
        log(memlog.line("DINOv2"))
    t = time.perf_counter()
    blocks = [video_feature_blocks(e, px, bundle, dn) if len(e) else {} for e, px, dn in zip(embs, pix, dino)]
    timing["clip_sem"] = time.perf_counter() - t
    t = time.perf_counter()
    probs = predict_probs(bundle, bdir, blocks, embs)
    timing["model"] = time.perf_counter() - t
    log(memlog.line("the models"))
    cfg = core.Post(**bundle["post"])
    # probs holds one array per video in input order (empty for videos with no frames)
    assert len(probs) == len(embs)
    segs = [post_one(p, d, cfg) if len(e) else [] for p, e, d in zip(probs, embs, durs)]
    rows = write_predictions(out_csv, ids, durs, segs)
    timing["total"] = time.perf_counter() - t0
    log(f"model {model}: {len(ids)} videos, {rows} rows, {len(skipped)} skipped, timing {json.dumps({k: round(v, 1) for k, v in timing.items()})}")
    return {"rows": rows, "timing": timing, "segments": dict(zip(ids, segs)), "skipped": skipped}


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    """Official layout: <root>/test/{videos.csv,embeddings.npz,frames/} -> <root>/predictions.csv.
    Exit 0 on success, 2 for unusable inputs or bundle (nothing written)."""
    import argparse
    import os
    import sys
    root = Path(root) if root else Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Scoring-box prediction with X5b, X3 or X3's LightGBM only.")
    ap.add_argument("--model", choices=("x5b", "x3", "lgb"), default="x5b" if (root / "bundle_x5b").is_dir() else "x3")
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
    here = Path.cwd() / "predictions.csv"
    if a.out == str(root / "predictions.csv") and here.resolve() != out.resolve() and here.parent.is_dir():
        try:  # the organisers do not say where predictions.csv is read from: leave a copy in the working directory
            here.write_bytes(out.read_bytes())
        except OSError as e:
            print(f"warning: could not write {here}: {e}", file=sys.stderr)
    return 0