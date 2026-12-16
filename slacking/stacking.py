"""Stage 2 inputs: auto-context features from stage-1 probabilities and a video-level feature table.

Stage 1 gives a probability per 0.5 s step.  Stage 2 re-predicts each step from (a) its own
probability, (b) rolling statistics of the neighbouring probabilities, (c) whole-video summaries of the
probabilities, (d) the video-level model's estimate of the unfocused fraction and (e) a few of the
strongest original features.  The stage-1 probabilities used for training must be out-of-fold;
see scripts/train_stack.py for how that is enforced and checked.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from .features import _k, roll_max, roll_mean, run_lengths
from .labels import STEP

VIDEO_QUANTILES = (0.5, 0.75, 0.9, 0.95, 0.99)


def video_summary(p: np.ndarray) -> dict[str, float]:
    """Scalar summaries of one video's stage-1 probabilities."""
    out = {"mean": float(p.mean()), "max": float(p.max()), "std": float(p.std())}
    for q, v in zip(VIDEO_QUANTILES, np.quantile(p, VIDEO_QUANTILES)):
        out[f"q{int(q * 100)}"] = float(v)
    for t in (0.1, 0.3, 0.5, 0.7):
        out[f"frac_gt{int(t * 10)}"] = float((p > t).mean())
    longest = run_lengths(p > 0.3)[0]
    out["longest_run_gt3_s"] = float(longest.max())
    return out


def video_table(probs: list[np.ndarray], vid_feats: list[np.ndarray], vid_names: list[str], durations) -> tuple[np.ndarray, list[str]]:
    """One row per video: stage-1 probability summaries + averaged video-level features + duration."""
    rows, names = [], None
    for p, vf, d in zip(probs, vid_feats, durations):
        if len(p) == 0:
            rows.append(None)
            continue
        s = video_summary(p)
        names = names or ([f"p1_{k}" for k in s] + [f"avg_{n}" for n in vid_names] + ["duration", "n_steps"])
        rows.append(np.concatenate([list(s.values()), vf.mean(axis=0), [d, len(p)]]).astype(np.float32))
    width = len(names)
    return np.stack([r if r is not None else np.full(width, np.nan, np.float32) for r in rows]), names


def stage2_matrix(p: np.ndarray, video_pred: float, orig: np.ndarray, orig_names: list[str], duration: float):
    """Auto-context feature matrix [T, F2] for one video."""
    T = len(p)
    cols: list[tuple[str, np.ndarray]] = [("p1", p)]
    for w in (1, 3, 10, 30, 120):
        h = _k(w)
        cols.append((f"p1_mean_pm{w}s", roll_mean(p, h, h)))
    for w in (1, 3, 10):
        h = _k(w)
        cols.append((f"p1_max_pm{w}s", roll_max(p, h, h)))
    for w in (3, 10, 30):
        h = _k(w)
        cols.append((f"p1_past_{w}s", roll_mean(p, h, 0)))
        cols.append((f"p1_future_{w}s", roll_mean(p, 0, h)))
    cols.append(("p1_minus_mean30", p - roll_mean(p, _k(30), _k(30))))
    cols.append(("p1_pct_in_video", rankdata(p) / T))
    s = video_summary(p)
    for k, v in s.items():
        cols.append((f"p1v_{k}", np.full(T, v)))
    for thr in (0.2, 0.4):
        length, since, until = run_lengths(roll_mean(p, 1, 1) > thr)
        cols += [(f"p1_run{thr}_len", length), (f"p1_run{thr}_since", since), (f"p1_run{thr}_until", until)]
    cols.append(("video_pred", np.full(T, video_pred)))
    t = np.arange(T) * STEP
    cols += [("pos_t", t), ("pos_frac", t / max(duration, STEP)), ("duration", np.full(T, duration))]
    for j, n in enumerate(orig_names):
        cols.append((f"x_{n}", orig[:, j]))
    names = [n for n, _ in cols]
    return np.stack([np.asarray(v, np.float32) for _, v in cols], axis=1), names
