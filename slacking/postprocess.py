"""Turn per-step probabilities into scored, non-overlapping intervals.

Pipeline per video: moving-average smoothing -> hysteresis threshold (a run above `low` is kept only
if it reaches `high`) -> merge small gaps -> drop short runs -> boundary shifts -> optional whole-video
rule.  `search` optimises the configuration against the official pooled F1 on out-of-fold predictions.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np

from .labels import STEP, mask_to_segments
from .metric import clean_segments, overlap


@dataclass(frozen=True)
class PostCfg:
    smooth: int = 3          # moving-average window in steps (1 = off)
    high: float = 0.30       # a run must reach this probability ...
    low_ratio: float = 0.8   # ... while staying above low = high * low_ratio
    gap: float = 1.0         # fill gaps up to this many seconds between runs
    min_len: float = 1.0     # drop runs shorter than this many seconds
    start_shift: float = 0.0  # seconds added to each start (negative = earlier)
    end_shift: float = 0.0   # seconds added to each end
    whole_thr: float = 2.0   # predict the whole video when mean probability exceeds this (>1 = off)


def smooth_probs(p: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or len(p) == 0:
        return p
    n, off = len(p), (w - 1) // 2
    k = np.ones(w, np.float64)
    # mode="same" would return max(n, w) values for a series shorter than the window; slicing the full
    # convolution gives the same numbers for n >= w and always exactly n values
    num = np.convolve(p, k, mode="full")[off:off + n]
    den = np.convolve(np.ones(n), k, mode="full")[off:off + n]
    return (num / den).astype(np.float32)


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start (inclusive) and end (exclusive) indices of the True runs."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def hysteresis_mask(p: np.ndarray, high: float, low: float) -> np.ndarray:
    above_low = p >= low
    out = np.zeros(len(p), bool)
    for s, e in zip(*_runs(above_low)):
        if p[s:e].max() >= high:
            out[s:e] = True
    return out


def fill_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    if max_gap <= 0 or not mask.any():
        return mask
    out = mask.copy()
    starts, ends = _runs(~mask)
    for s, e in zip(starts, ends):
        if s > 0 and e < len(mask) and (e - s) <= max_gap:
            out[s:e] = True
    return out


def drop_short(mask: np.ndarray, min_steps: int) -> np.ndarray:
    if min_steps <= 1 or not mask.any():
        return mask
    out = mask.copy()
    for s, e in zip(*_runs(mask)):
        if e - s < min_steps:
            out[s:e] = False
    return out


def probs_to_segments(p: np.ndarray, duration: float, cfg: PostCfg, smoothed: np.ndarray | None = None):
    """Sorted, clipped, non-overlapping (start, end) intervals for one video."""
    if cfg.whole_thr <= 1.0 and len(p) and float(np.mean(p)) >= cfg.whole_thr:
        return [(0.0, float(duration))]
    ps = smoothed if smoothed is not None else smooth_probs(p, cfg.smooth)
    if len(ps) == 0 or ps.max() < cfg.high:
        return []
    mask = hysteresis_mask(ps, cfg.high, cfg.high * cfg.low_ratio)
    mask = fill_gaps(mask, int(round(cfg.gap / STEP)))
    mask = drop_short(mask, int(round(cfg.min_len / STEP)))
    segs = mask_to_segments(mask, duration)
    if cfg.start_shift or cfg.end_shift:
        segs = [(s + cfg.start_shift, e + cfg.end_shift) for s, e in segs]
    return clean_segments(segs, duration)


class SmoothCache:
    """Memoises smoothed probabilities per (video index, window) across many configurations."""

    def __init__(self, probs: list[np.ndarray]):
        self.probs = probs
        self._store: dict[tuple[int, int], np.ndarray] = {}

    def get(self, i: int, w: int) -> np.ndarray:
        key = (i, w)
        if key not in self._store:
            self._store[key] = smooth_probs(self.probs[i], w)
        return self._store[key]


def score(probs: list[np.ndarray], videos: list[dict], cfg: PostCfg, cache: SmoothCache | None = None) -> dict:
    """Official pooled F1 (plus precision/recall in seconds) of `cfg` on aligned probs/videos."""
    cache = cache or SmoothCache(probs)
    found = pred_total = 0.0
    actual_total = sum(e - s for v in videos for s, e in v["segments"])
    for i, (p, v) in enumerate(zip(probs, videos)):
        segs = probs_to_segments(p, v["duration"], cfg, cache.get(i, cfg.smooth))
        if segs:
            found += overlap(v["segments"], segs)
            pred_total += sum(e - s for s, e in segs)
    total = actual_total + pred_total
    return {"f1": 2 * found / total if total else 1.0,
            "precision": found / pred_total if pred_total else 1.0,
            "recall": found / actual_total if actual_total else 1.0,
            "pred_seconds": pred_total, "actual_seconds": actual_total, "found_seconds": found}


def search(probs, videos, smooths=(1, 3, 5, 9), highs=tuple(np.round(np.arange(0.10, 0.61, 0.05), 2)),
           low_ratios=(0.6, 0.8, 1.0), gaps=(0, 1, 2, 4), min_lens=(0, 0.5, 1, 2, 3), top=5):
    """Two-stage search: (smooth, high, low_ratio) first, then (gap, min_len) for the best few."""
    cache = SmoothCache(probs)
    stage1 = []
    for sm, hi, lr in itertools.product(smooths, highs, low_ratios):
        cfg = PostCfg(smooth=sm, high=float(hi), low_ratio=lr, gap=0.0, min_len=0.0)
        stage1.append((score(probs, videos, cfg, cache)["f1"], cfg))
    stage1.sort(key=lambda t: -t[0])
    results = []
    for _, base in stage1[:top]:
        for g, m in itertools.product(gaps, min_lens):
            cfg = PostCfg(**{**asdict(base), "gap": float(g), "min_len": float(m)})
            results.append((score(probs, videos, cfg, cache)["f1"], cfg))
    results.sort(key=lambda t: -t[0])
    return results[0][1], results[0][0], results[:top]
