"""Per-second features computed only from the box's CLIP embeddings (one L2-normalised vector per frame).

Groups (column-name prefixes):
  lag_     cosine similarity to the frame k +/- {1,2,3,5,10} seconds (the organisers' guide baseline)
  roll_    multi-scale rolling statistics of the 1-second change (1 - cos to previous frame)
  still_   length of the current run of near-identical frames, backwards and forwards
  vid_     video-level context: similarity to the video's mean embedding, video length, position
  pca_     the embedding projected on principal components fitted on training rows (fit per fold!)
"""

from __future__ import annotations

import numpy as np

LAGS = (1, 2, 3, 5, 10)
WINDOWS = (3, 7, 15, 31, 61)
STILL_THR = (0.995, 0.98)


def _shift_cos(x: np.ndarray, lag: int) -> np.ndarray:
    """cos(x_k, x_{k+lag}); edge rows use the nearest available frame (similarity 1 if none)."""
    n = len(x)
    j = np.clip(np.arange(n) + lag, 0, n - 1)
    return (x * x[j]).sum(1)


def _roll(v: np.ndarray, k: int, fn: str) -> np.ndarray:
    n = len(v)
    h = k // 2
    cs = np.concatenate([[0.0], np.cumsum(v)])
    idx = np.arange(n)
    lo, hi = np.maximum(idx - h, 0), np.minimum(idx + h + 1, n)
    if fn == "mean":
        return (cs[hi] - cs[lo]) / (hi - lo)
    # max via a sliding window (short series, k small): use stride tricks on a padded array
    pad = np.pad(v, (h, h), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * h + 1)
    return win.max(1)


def _run_lengths(flag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each row, the number of consecutive True rows ending here (back) and starting here (fwd)."""
    n = len(flag)
    back = np.zeros(n)
    fwd = np.zeros(n)
    c = 0
    for i in range(n):
        c = c + 1 if flag[i] else 0
        back[i] = c
    c = 0
    for i in range(n - 1, -1, -1):
        c = c + 1 if flag[i] else 0
        fwd[i] = c
    return back, fwd


def video_features(x: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Feature rows for one video's [n, 512] float32 embeddings."""
    n = len(x)
    cols, names = [], []
    for lag in LAGS:
        for sgn, tag in ((-1, "m"), (1, "p")):
            cols.append(_shift_cos(x, sgn * lag))
            names.append(f"lag_{tag}{lag}")
    d1 = 1 - _shift_cos(x, -1)
    d1[0] = 1 - _shift_cos(x, 1)[0] if n > 1 else 0.0
    for k in WINDOWS:
        cols.append(_roll(d1, k, "mean"))
        names.append(f"roll_mean{k}")
        cols.append(_roll(d1, k, "max"))
        names.append(f"roll_max{k}")
    for thr in STILL_THR:
        same = np.concatenate([[False], (x[1:] * x[:-1]).sum(1) >= thr]) if n else np.zeros(0, bool)
        b, f = _run_lengths(same)
        cols += [np.log1p(b), np.log1p(f), np.log1p(b + f)]
        names += [f"still_b{thr}", f"still_f{thr}", f"still_len{thr}"]
    mu = x.mean(0)
    mu_n = mu / max(np.linalg.norm(mu), 1e-9)
    sim_mu = x @ mu_n
    cols += [sim_mu, sim_mu - np.median(sim_mu), np.full(n, np.log1p(n)), np.arange(n) / max(n - 1, 1),
             np.full(n, float(np.linalg.norm(mu))), np.full(n, float(d1.mean())),
             np.full(n, float((d1 < 0.005).mean()))]
    names += ["vid_sim_mean", "vid_sim_mean_rel", "vid_logn", "vid_pos", "vid_mean_norm", "vid_d1_mean",
              "vid_still_share"]
    return np.stack(cols, 1).astype(np.float32), names


def build(emb, ids: list[str]) -> tuple[np.ndarray, list[str]]:
    mats = []
    names = None
    for vid in ids:
        x = emb[vid].astype(np.float32)
        if len(x) == 0:
            continue
        m, names = video_features(x)
        mats.append(m)
    return np.concatenate(mats), names