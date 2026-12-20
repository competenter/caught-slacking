"""Breakthrough research core: per-second rows that match the scoring box, labels, folds, post-processing
and nested evaluation.

Row k of a video is frame k of the box (one frame per second) and covers video time [k, k+1), clipped to
the duration. The number of rows is the number of box frames (= rows of embeddings.npz), not the duration.

Scoring is exact for predictions that are unions of whole cells: the official overlap of a predicted cell
with the labels equals the label coverage of that cell times its length, so pooled F1 is
2 * sum(mask * cov * w) / (actual seconds + sum(mask * w)). `tests/test_bt_core.py` checks this against
`slacking.metric.f1` with real interval arithmetic.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OFFICIAL = ROOT / "data" / "official" / "train"
FOLDS = ROOT / "data" / "folds.json"
LOCKBOX = -1


# ----------------------------------------------------------------------------------------------- data

@lru_cache(maxsize=1)
def records() -> list[dict]:
    with open(ROOT / "train.json") as fh:
        return json.load(fh)


@lru_cache(maxsize=1)
def embeddings():
    return np.load(OFFICIAL / "embeddings.npz")


@lru_cache(maxsize=1)
def lengths() -> np.ndarray:
    """Rows per video (= box frames), in record order."""
    e = embeddings()
    return np.array([e[r["id"]].shape[0] for r in records()], dtype=np.int64)


def offsets() -> np.ndarray:
    return np.concatenate([[0], np.cumsum(lengths())])


def cell_coverage(segments, duration: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(coverage fraction, seconds) for cells [k, k+1) clipped to duration, k < n."""
    starts = np.arange(n, dtype=np.float64)
    w = np.clip(np.minimum(starts + 1, duration) - starts, 0, 1)
    cov = np.zeros(n)
    for s, e in segments:
        s, e = max(0.0, s), min(float(duration), e)
        if e <= s:
            continue
        for i in range(int(s), min(n, int(math.ceil(e)))):
            cov[i] += max(0.0, min(e, i + 1.0) - max(s, float(i)))
    covf = np.divide(cov, w, out=np.zeros(n), where=w > 0).clip(0, 1)
    return covf.astype(np.float32), w.astype(np.float32)


@lru_cache(maxsize=1)
def labels() -> tuple[np.ndarray, np.ndarray]:
    """Concatenated per-row label coverage and row seconds."""
    ys, ws = [], []
    for r, n in zip(records(), lengths()):
        c, w = cell_coverage(r["segments"], r["duration"], int(n))
        ys.append(c)
        ws.append(w)
    return np.concatenate(ys), np.concatenate(ws)


def actual_seconds() -> np.ndarray:
    """Labelled unfocused seconds per video (clipped to duration), what the scorer counts."""
    return np.array([sum(max(0.0, min(e, r["duration"]) - max(0.0, s)) for s, e in r["segments"])
                     for r in records()])


def video_fold(cv_seed: int) -> np.ndarray:
    with open(FOLDS) as fh:
        folds = json.load(fh)
    lock = set(folds["lockbox"])
    cv = folds["cv"][str(cv_seed)]
    return np.array([LOCKBOX if r["person"] in lock else cv[r["person"]] for r in records()])


def video_of_row() -> np.ndarray:
    return np.repeat(np.arange(len(records())), lengths())


# ------------------------------------------------------------------------------------- post-processing

@dataclass(frozen=True)
class Post:
    smooth: int = 1        # centred moving average, in cells
    high: float = 0.5      # a run must reach this ...
    low_ratio: float = 1.0  # ... while staying above high * low_ratio
    gap: int = 0           # fill interior gaps of up to this many cells
    min_len: int = 0       # drop runs shorter than this many cells


class Grid:
    """Per-row bookkeeping for a subset of videos, laid out contiguously."""

    def __init__(self, vids: np.ndarray, y: np.ndarray, w: np.ndarray, act: np.ndarray):
        self.vids = np.asarray(vids)
        lens = lengths()[self.vids]
        self.lens = lens
        off = offsets()
        self.rows = np.concatenate([np.arange(off[v], off[v + 1]) for v in self.vids]) if len(vids) else np.zeros(0, int)
        self.y = y[self.rows].astype(np.float64)
        self.w = w[self.rows].astype(np.float64)
        self.yw = self.y * self.w
        self.act_total = float(act[self.vids].sum())
        self.vid_local = np.repeat(np.arange(len(self.vids)), lens)
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        self.first = np.zeros(len(self.rows), bool)
        self.first[starts[lens > 0]] = True
        self.last = np.zeros(len(self.rows), bool)
        self.last[(starts + lens - 1)[lens > 0]] = True

    # runs of True that never cross a video boundary: (start, end) exclusive
    def runs(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = mask.astype(np.int8)
        prev = np.concatenate([[0], m[:-1]])
        prev[self.first] = 0
        nxt = np.concatenate([m[1:], [0]])
        nxt[self.last] = 0
        s = np.flatnonzero((m == 1) & (prev == 0))
        e = np.flatnonzero((m == 1) & (nxt == 0)) + 1
        return s, e

    def smooth(self, p: np.ndarray, k: int) -> np.ndarray:
        if k <= 1:
            return p
        h = (k - 1) // 2
        out = np.empty_like(p, dtype=np.float64)
        cs = np.concatenate([[0.0], np.cumsum(p, dtype=np.float64)])
        idx = np.arange(len(p))
        starts = np.concatenate([[0], np.cumsum(self.lens)[:-1]])
        vs = starts[self.vid_local]
        ve = vs + self.lens[self.vid_local]
        lo = np.maximum(idx - h, vs)
        hi = np.minimum(idx + h + 1, ve)
        out = (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)
        return out

    def _run_ids(self, mask: np.ndarray):
        """Run index per row (valid where mask is True), plus run starts, ends and lengths."""
        s, e = self.runs(mask)
        flag = np.zeros(len(mask), np.int64)
        flag[s] = 1
        rid = np.cumsum(flag) - 1
        return rid, s, e

    def mask(self, ps: np.ndarray, cfg: Post) -> np.ndarray:
        above = ps >= cfg.high * cfg.low_ratio
        if not above.any():
            return above
        rid, s, e = self._run_ids(above)
        mx = np.full(len(s), -np.inf)
        np.maximum.at(mx, rid[above], ps[above])
        keep = above & (mx[np.maximum(rid, 0)] >= cfg.high)
        if cfg.gap > 0 and keep.any() and not keep.all():
            gap = ~keep
            rid, s, e = self._run_ids(gap)
            ok = ((e - s) <= cfg.gap) & ~self.first[s] & ~self.last[e - 1]
            keep = keep | (gap & ok[np.maximum(rid, 0)])
        if cfg.min_len > 1 and keep.any():
            rid, s, e = self._run_ids(keep)
            long_ = (e - s) >= cfg.min_len
            keep = keep & long_[np.maximum(rid, 0)]
        return keep

    def score_mask(self, keep: np.ndarray) -> dict:
        found = float(self.yw[keep].sum())
        pred = float(self.w[keep].sum())
        tot = self.act_total + pred
        return {"f1": 2 * found / tot if tot else 1.0, "found": found, "pred": pred, "act": self.act_total}

    def per_video_stats(self, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nv = len(self.vids)
        found = np.bincount(self.vid_local, weights=self.yw * keep, minlength=nv)
        pred = np.bincount(self.vid_local, weights=self.w * keep, minlength=nv)
        return found, pred


SEARCH = dict(smooths=(1, 3, 5, 7), highs=tuple(np.round(np.arange(0.10, 0.71, 0.05), 2)),
              low_ratios=(0.5, 0.7, 1.0), gaps=(0, 1, 2, 3), min_lens=(0, 2, 3, 4))


def search(grid: Grid, p: np.ndarray, top: int = 4, **kw) -> tuple[Post, float]:
    g = {**SEARCH, **kw}
    cache = {k: grid.smooth(p, k) for k in g["smooths"]}
    stage1 = []
    for sm, hi, lr in itertools.product(g["smooths"], g["highs"], g["low_ratios"]):
        cfg = Post(sm, float(hi), lr)
        stage1.append((grid.score_mask(grid.mask(cache[sm], cfg))["f1"], cfg))
    stage1.sort(key=lambda t: -t[0])
    best = (stage1[0][1], stage1[0][0])
    for _, base in stage1[:top]:
        for ga, ml in itertools.product(g["gaps"], g["min_lens"]):
            cfg = Post(base.smooth, base.high, base.low_ratio, ga, ml)
            f = grid.score_mask(grid.mask(cache[cfg.smooth], cfg))["f1"]
            if f > best[1]:
                best = (cfg, f)
    return best


def nested_eval(p_rows: np.ndarray, cv_seed: int, only: np.ndarray | None = None, **kw) -> dict:
    """Nested participant-grouped F1 of out-of-fold row probabilities for one fold seed.

    For each held-out fold, the post-processing is tuned on the OOF rows of the other four folds and
    applied unchanged to the held-out fold. Lockbox videos are never touched. `only` (bool per video)
    restricts tuning and scoring to a subset of videos (used for pilots on partial feature coverage).
    """
    y, w = labels()
    act = actual_seconds()
    fold = video_fold(cv_seed).copy()
    if only is not None:
        fold[~only] = LOCKBOX
    nv = len(records())
    found = np.zeros(nv)
    pred = np.zeros(nv)
    per_fold, chosen = {}, {}
    for k in range(5):
        tr = np.flatnonzero((fold != LOCKBOX) & (fold != k))
        te = np.flatnonzero(fold == k)
        gtr, gte = Grid(tr, y, w, act), Grid(te, y, w, act)
        cfg, _ = search(gtr, p_rows[gtr.rows], **kw)
        keep = gte.mask(gte.smooth(p_rows[gte.rows], cfg.smooth), cfg)
        f, pr = gte.per_video_stats(keep)
        found[te], pred[te] = f, pr
        per_fold[k] = gte.score_mask(keep)["f1"]
        chosen[k] = asdict(cfg)
    sel = fold != LOCKBOX
    tot = act[sel].sum() + pred[sel].sum()
    return {"nested_f1": float(2 * found[sel].sum() / tot), "per_fold": per_fold, "chosen": chosen,
            "found": found, "pred": pred, "act": act, "precision": float(found[sel].sum() / max(pred[sel].sum(), 1e-9)),
            "recall": float(found[sel].sum() / act[sel].sum())}


def mask_to_segments(keep: np.ndarray, duration: float) -> list[tuple[float, float]]:
    """Cells -> sorted, clipped, non-overlapping [start, end) intervals in seconds."""
    segs = []
    i, n = 0, len(keep)
    while i < n:
        if keep[i]:
            j = i
            while j + 1 < n and keep[j + 1]:
                j += 1
            s, e = float(i), min(float(j + 1), float(duration))
            if e > s:
                segs.append((s, e))
            i = j + 1
        else:
            i += 1
    return segs
"]]]"