"""Video-relative state features (group `vst_`), computed from one video's own visual history.

The video's steps are clustered by appearance (64x36 colour thumbnail, PCA, k-means) and each step is
described by the recurring layout ("state") it belongs to: how long the current state has lasted, how
often and how recently the video has been in it, how its activity compares with that state's usual
activity, and how much the video as a whole moves between states.  Nothing here uses the identity of
the content, a participant or a host; every value is relative to the same video.

`build_vst(arrays, meta, info)` returns (matrix [T, F], names).  It needs the same inputs as
`slacking.features.build_features` and is appended to its output when a model asks for `vst_` columns.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from .features import _BIG, _k, roll_mean, run_lengths
from .labels import STEP

VST_VERSION = "vst1"


def _states(rgb: np.ndarray, seed: int = 0):
    """Cluster labels [T] (flicker removed), PCA coordinates [T, c], centroids [k, c]."""
    T = len(rgb)
    pooled = rgb.reshape(T, 9, 4, 16, 4, 3).mean(axis=(2, 4)).reshape(T, -1).astype(np.float32)
    ncomp = min(16, T - 1, pooled.shape[1])
    z = PCA(n_components=ncomp, random_state=seed).fit_transform(pooled)
    k = int(min(6, max(2, T // 8)))
    km = KMeans(n_clusters=k, n_init=1, random_state=seed).fit(z)
    lab = km.labels_.astype(np.int64)
    if T >= 5:  # a 2.5 s median filter removes one-step flicker between neighbouring states
        lab = median_filter(lab, size=5, mode="nearest")
    return lab, z, km.cluster_centers_


def _segment_runs(lab: np.ndarray):
    """Per step: length, steps since start and steps until end of the constant-label run it is in."""
    T = len(lab)
    idx = np.arange(T)
    chg = np.concatenate([[True], lab[1:] != lab[:-1]])
    start = np.maximum.accumulate(np.where(chg, idx, 0))
    last = np.concatenate([lab[1:] != lab[:-1], [True]])
    end = np.minimum.accumulate(np.where(last, idx, T)[::-1])[::-1]
    return (end - start + 1), idx - start, end - idx, chg


def build_vst(arrays: dict[str, np.ndarray], meta: dict, info: dict) -> tuple[np.ndarray, list[str]]:
    rgb, gray, stats = arrays["rgb"], arrays["gray"], arrays["stats"]
    T = len(rgb)
    names: list[str] = []
    cols: list[np.ndarray] = []

    def add(n, v):
        v = np.asarray(v, np.float32)
        assert v.shape == (T,), (n, v.shape)
        names.append("vst_" + n)
        cols.append(v)

    if T < 12:
        lab = np.zeros(T, np.int64)
        z = np.zeros((T, 1), np.float32)
        cent = np.zeros((1, 1), np.float32)
    else:
        lab, z, cent = _states(rgb)
    k = int(lab.max()) + 1
    idx = np.arange(T)
    counts = np.bincount(lab, minlength=k).astype(np.float64)
    share = counts / T
    order = np.argsort(-counts)
    rank = np.empty(k, np.int64)
    rank[order] = np.arange(k)
    dom = int(order[0])
    seg_len, since, until, chg = _segment_runs(lab)
    n_start = max(1, min(T, _k(10)))
    start_lab = int(np.bincount(lab[:n_start]).argmax())

    # how long the current state has lasted and how long it still will
    add("seg_len", np.minimum(seg_len * STEP, _BIG))
    add("seg_since", np.minimum(since * STEP, _BIG))
    add("seg_until", np.minimum(until * STEP, _BIG))
    add("seg_len_frac", seg_len / T)
    # how this state relates to the start of the video and to the video as a whole
    first_seen = np.array([np.argmax(lab == c) if (lab == c).any() else T for c in range(k)])
    add("first_seen_frac", first_seen[lab] / T)
    add("is_start_state", lab == start_lab)
    n_visits = np.array([int(((lab == c) & chg).sum()) for c in range(k)])
    add("n_visits", n_visits[lab])
    add("state_rank", rank[lab])
    add("state_share", share[lab])
    add("rare_state", share[lab] < 0.1)
    # activity relative to the state's own usual activity
    d1 = np.abs(gray[1:].astype(np.int16) - gray[:-1].astype(np.int16)).reshape(T - 1, -1).mean(axis=1) if T > 1 else np.zeros(0)
    d1 = np.concatenate([[0.0], d1]).astype(np.float32)
    still = d1 < 0.5
    med_d1 = np.array([np.median(d1[lab == c]) if (lab == c).any() else 0.0 for c in range(k)])
    still_frac = np.array([still[lab == c].mean() if (lab == c).any() else 0.0 for c in range(k)])
    add("act_over_state_median", np.minimum(d1 / np.maximum(med_d1[lab], 1e-2), 50.0))
    add("state_still_frac", still_frac[lab])
    add("state_still_minus_video", still_frac[lab] - still.mean())
    # distance of the current step to the start state and to the dominant state, in units of typical spread
    spread = max(float(np.median(np.linalg.norm(z - cent[lab], axis=1))), 1e-6)
    add("dist_start_state", np.linalg.norm(z - cent[start_lab], axis=1) / spread)
    add("dist_dominant_state", np.linalg.norm(z - cent[dom], axis=1) / spread)
    # transition activity around the step
    trans = chg.astype(np.float32)
    trans[0] = 0.0
    nondom = (lab != dom).astype(np.float32)
    for w in (10, 30, 120):
        h = _k(w)
        add(f"trans_rate_pm{w}s", roll_mean(trans, h, h) / STEP * 60.0)
    for w in (30, 120):
        h = _k(w)
        add(f"nondom_pm{w}s", roll_mean(nondom, h, h))
    # video-level summaries of how much the video moves between states
    dur_min = max(T * STEP / 60.0, 1e-3)
    p = share[share > 0]
    add("vid_trans_per_min", np.full(T, trans.sum() / dur_min))
    add("vid_nondom_frac", np.full(T, nondom.mean()))
    add("vid_state_entropy", np.full(T, float(-(p * np.log(p)).sum())))
    add("vid_start_share", np.full(T, share[start_lab]))
    add("vid_n_states_5pct", np.full(T, float((share > 0.05).sum())))
    add("vid_longest_seg_frac", np.full(T, float(np.max(seg_len)) / T))
    # time since / until the state last/next changed to a different one (coarse transitions)
    last = np.maximum.accumulate(np.where(chg, idx, -10**9))
    nxt = np.minimum.accumulate(np.where(np.concatenate([chg[1:], [True]]), idx + 1, 10**9)[::-1])[::-1]
    add("since_transition", np.minimum((idx - last) * STEP, _BIG))
    add("until_transition", np.minimum((nxt - idx) * STEP, _BIG))
    return np.stack(cols, axis=1), names
