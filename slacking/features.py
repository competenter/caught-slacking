"""Per-step feature engineering from the decode cache.

`build_features` turns one video's cache (see decode.py) into a float32 matrix [T, F], one row per
0.5 s step, plus the feature names.  Groups:

  stat_*  native-frame-rate change statistics straight from the cache
  chg_*   step-to-step / longer-lag thumbnail differences, past and future (stillness and change)
  run_*   lengths of stillness runs and time since / until the last / next major change
  app_*   appearance: brightness, colour, entropy, edges, spatial luminance
  rel_*   video-relative: distance to the video's own typical appearance, cluster membership,
          per-video percentile ranks (these should generalise better than raw appearance)
  ctx_*   multi-scale temporal context (centred +-1,3,10,30,120 s; past-only and future-only)
  vid_*   whole-video aggregates broadcast to every step
  pos_*, meta_*  position in the video and global video metadata

Participant and video ids are never used.  Everything is computable at inference time from the video.
"""

from __future__ import annotations

import threading

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from .decode import STAT_NAMES
from .labels import STEP

FEATURE_VERSION = "fe1"
_SI = {n: i for i, n in enumerate(STAT_NAMES)}
_BIG = 600.0  # seconds, used when no event exists in a direction
CENTER_WINDOWS_S = (1, 3, 10, 30, 120)
# threadpool_limits changes process-wide state (and restores it on exit).  Two Python threads inside it at once
# could each save the other's lowered limit as "previous" and leave the whole process stuck at one thread, so the
# scoped block in _cluster_features is serialised.  Other threads (e.g. LightGBM prediction) are merely limited
# to one thread while it runs; their results do not depend on the thread count.
_THREAD_LIMIT_LOCK = threading.Lock()


def _k(sec: float) -> int:
    return max(1, int(round(sec / STEP)))


class _Cols:
    def __init__(self, T: int):
        self.T, self.names, self.cols = T, [], []

    def add(self, name: str, v) -> None:
        v = np.asarray(v, np.float32)
        assert v.shape == (self.T,), (name, v.shape)
        self.names.append(name)
        self.cols.append(v)

    def matrix(self) -> np.ndarray:
        return np.stack(self.cols, axis=1)


def roll_mean(x: np.ndarray, left: int, right: int) -> np.ndarray:
    """Mean over [t-left, t+right], clipped at the video edges."""
    T = len(x)
    c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    i = np.arange(T)
    lo, hi = np.clip(i - left, 0, T), np.clip(i + right + 1, 0, T)
    return ((c[hi] - c[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)


def roll_max(x: np.ndarray, left: int, right: int) -> np.ndarray:
    pad = np.pad(x.astype(np.float32), (left, right), constant_values=-np.inf)
    return sliding_window_view(pad, left + right + 1).max(axis=1)


def roll_std(x: np.ndarray, left: int, right: int) -> np.ndarray:
    m = roll_mean(x, left, right)
    m2 = roll_mean(x.astype(np.float64) ** 2, left, right)
    return np.sqrt(np.maximum(m2 - m.astype(np.float64) ** 2, 0)).astype(np.float32)


def run_lengths(flag: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For a boolean series: (length of the run containing t, time since run start, time until run end),
    in seconds; zeros where the flag is False."""
    T = len(flag)
    idx = np.arange(T)
    prev = np.concatenate([[False], flag[:-1]])
    nxt = np.concatenate([flag[1:], [False]])
    start = np.maximum.accumulate(np.where(flag & ~prev, idx, -1))
    end = np.minimum.accumulate(np.where(flag & ~nxt, idx, T + 10)[::-1])[::-1]
    on = flag
    length = np.where(on, (end - start + 1) * STEP, 0.0)
    since = np.where(on, (idx - start) * STEP, 0.0)
    until = np.where(on, (end - idx) * STEP, 0.0)
    return length, since, until


def time_since_until(event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Seconds since the last and until the next True in `event` (capped at _BIG)."""
    T = len(event)
    idx = np.arange(T)
    last = np.maximum.accumulate(np.where(event, idx, -10**9))
    nxt = np.minimum.accumulate(np.where(event, idx, 10**9)[::-1])[::-1]
    since = np.minimum((idx - last) * STEP, _BIG)
    until = np.minimum((nxt - idx) * STEP, _BIG)
    return since, until


def _lag_diff(a: np.ndarray, k: int, forward: bool = False) -> np.ndarray:
    T = len(a)
    j = np.minimum(np.arange(T) + k, T - 1) if forward else np.maximum(np.arange(T) - k, 0)
    d = np.abs(a - a[j]).reshape(T, -1)
    return d.mean(axis=1, dtype=np.float32)


def _cluster_features(rgb: np.ndarray, rng_seed: int = 0) -> dict[str, np.ndarray]:
    """Cluster the video's own steps by appearance; describe each step relative to the clusters."""
    T = len(rgb)
    out = {k: np.zeros(T, np.float32) for k in ("share", "dominant", "dist_own", "dist_dom", "change", "n_clusters")}
    if T < 12:
        out["share"][:] = 1.0
        out["dominant"][:] = 1.0
        return out
    pooled = rgb.reshape(T, 9, 4, 16, 4, 3).mean(axis=(2, 4)).reshape(T, -1).astype(np.float32)
    ncomp = min(16, T - 1, pooled.shape[1])
    k = int(min(6, max(2, T // 8)))
    # PCA (BLAS) and KMeans (OpenMP) add floating-point sums in an order that depends on the thread count, so on
    # another machine the same video gave slightly different distances, divided below by a scale that can be ~1e-6
    # for near-static videos (a dist_own/dist_dom change of up to 1e6 and, rarely, a flipped cluster label).
    # One thread gives the same numbers everywhere; it costs nothing measurable (80 ms for the longest video).
    with _THREAD_LIMIT_LOCK, threadpool_limits(limits=1):
        z = PCA(n_components=ncomp, random_state=rng_seed).fit_transform(pooled)
        km = KMeans(n_clusters=k, n_init=1, random_state=rng_seed).fit(z)
    lab = km.labels_
    dist = np.linalg.norm(z[:, None, :] - km.cluster_centers_[None], axis=2)  # [T, k]
    counts = np.bincount(lab, minlength=k)
    dom = int(np.argmax(counts))
    scale = max(float(np.median(dist[np.arange(T), lab])), 1e-6)
    out["share"] = (counts[lab] / T).astype(np.float32)
    out["dominant"] = (lab == dom).astype(np.float32)
    out["dist_own"] = (dist[np.arange(T), lab] / scale).astype(np.float32)
    out["dist_dom"] = (dist[:, dom] / scale).astype(np.float32)
    out["change"] = np.concatenate([[0], (lab[1:] != lab[:-1])]).astype(np.float32)
    out["n_clusters"][:] = float((counts > 0.02 * T).sum())
    return out


def build_features(arrays: dict[str, np.ndarray], meta: dict, info: dict) -> tuple[np.ndarray, list[str]]:
    """Feature matrix [T, F] and names for one video.  `info` needs: duration, host, ext."""
    gray, rgb, stats = arrays["gray"], arrays["rgb"], arrays["stats"]
    T = len(gray)
    C = _Cols(T)
    idx = np.arange(T)
    sig: dict[str, np.ndarray] = {}  # base signals that get temporal context

    # ---- stat_* : straight from the decoder ------------------------------------------------
    for n, i in _SI.items():
        C.add(f"stat_{n}", stats[:, i])
    fps_eff = max(meta.get("avg_fps") or 0.0, 1e-3)
    C.add("stat_frame_rate_ratio", stats[:, _SI["n_frames"]] / (fps_eff * STEP))
    C.add("stat_dup_frac", stats[:, _SI["n_dup"]] / np.maximum(stats[:, _SI["n_frames"]], 1))
    C.add("stat_dup_hi_frac", stats[:, _SI["n_dup_hi"]] / np.maximum(stats[:, _SI["n_frames"]], 1))
    for n in ("mad_mean", "nz_mean", "blk_mean", "f8_mean", "mad_max", "blk_max", "center_mad", "top_mad",
              "bottom_mad", "left_mad", "right_mad"):
        sig[n] = stats[:, _SI[n]]

    # ---- chg_* : thumbnail differences ------------------------------------------------------
    g = gray.astype(np.int16)
    rgb16 = rgb.astype(np.int16)
    for k in (1, 2, 4, 10):
        d = _lag_diff(g, k)
        C.add(f"chg_back{k}", d)
        if k == 1:
            sig["d1"] = d
    for k in (1, 2, 4):
        C.add(f"chg_fwd{k}", _lag_diff(g, k, forward=True))
    gl = np.abs(g - g[np.maximum(idx - 1, 0)])
    cf8 = (gl > 8).reshape(T, -1).mean(axis=1)
    cf24 = (gl > 24).reshape(T, -1).mean(axis=1)
    C.add("chg_frac8", cf8)
    C.add("chg_frac24", cf24)
    C.add("chg_rgb1", _lag_diff(rgb16, 1))
    del gl
    sig["cf8"] = cf8.astype(np.float32)

    # ---- run_* : stillness runs and time to major changes ------------------------------------
    still_a = sig["d1"] < 0.5
    still_b = stats[:, _SI["blk_max"]] <= 2.5 / 540
    still_c = (stats[:, _SI["n_dup_hi"]] >= stats[:, _SI["n_frames"]] - 1) & (stats[:, _SI["n_frames"]] > 0)
    major = (stats[:, _SI["n_major"]] > 0) | (cf24 > 0.2)
    for name, flag in (("a", still_a), ("b", still_b), ("c", still_c)):
        length, since, until = run_lengths(flag)
        C.add(f"run_still_{name}_len", length)
        C.add(f"run_still_{name}_since", since)
        C.add(f"run_still_{name}_until", until)
        sig[f"still_{name}"] = flag.astype(np.float32)
    since, until = time_since_until(major)
    C.add("run_major_since", since)
    C.add("run_major_until", until)
    sig["major"] = major.astype(np.float32)
    long_still = run_lengths(still_b)[0]
    C.add("run_gap_between_majors", np.minimum(since + until, _BIG))
    C.add("run_longstill_flag10", long_still >= 10)

    # ---- app_* : appearance -------------------------------------------------------------------
    gf = gray.astype(np.float32)
    bright = gf.mean(axis=(1, 2))
    C.add("app_bright", bright)
    C.add("app_bright_std", gf.std(axis=(1, 2)))
    C.add("app_dark_frac", (gray < 40).mean(axis=(1, 2)))
    C.add("app_light_frac", (gray > 215).mean(axis=(1, 2)))
    # 16-level grey histogram per step, counted in blocks of steps: one int64 index array for the whole video was
    # 327 MB at 1,400 s, and adding the per-step offset made a second copy.  The counts are exact integers, so the
    # result is identical to counting everything at once.
    counts = np.empty((T, 16), np.int64)
    for lo in range(0, T, 256):
        blk = gray[lo:lo + 256]
        cells = (blk // 16).reshape(len(blk), -1).astype(np.int64) + 16 * np.arange(len(blk))[:, None]
        counts[lo:lo + 256] = np.bincount(cells.ravel(), minlength=16 * len(blk)).reshape(len(blk), 16)
    p = counts / (gray.shape[1] * gray.shape[2])
    ent = -(p * np.log(np.maximum(p, 1e-12))).sum(axis=1)
    C.add("app_entropy", ent)
    gx = np.abs(np.diff(g, axis=2))
    gy = np.abs(np.diff(g, axis=1))
    C.add("app_hgrad", gx.mean(axis=(1, 2)))
    C.add("app_vgrad", gy.mean(axis=(1, 2)))
    edge_x = (gx > 20).mean(axis=(1, 2))
    C.add("app_edge_x", edge_x)
    C.add("app_edge_y", (gy > 20).mean(axis=(1, 2)))
    C.add("app_edge_ratio", edge_x / np.maximum((gy > 20).mean(axis=(1, 2)), 1e-4))
    del gx, gy
    grid = gf[:, :, :159].reshape(T, 3, 30, 3, 53).mean(axis=(2, 4)).reshape(T, 9)
    for i in range(9):
        C.add(f"app_lum_{i // 3}{i % 3}", grid[:, i])
    rf = rgb.astype(np.float32)
    mean_rgb = rf.mean(axis=(1, 2))
    for i, c in enumerate("rgb"):
        C.add(f"app_mean_{c}", mean_rgb[:, i])
    mx, mn = rf.max(axis=3), rf.min(axis=3)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    C.add("app_sat", sat.mean(axis=(1, 2)))
    C.add("app_colourful_frac", (sat > 0.3).mean(axis=(1, 2)))
    share = mean_rgb / np.maximum(mean_rgb.sum(axis=1, keepdims=True), 1.0)
    for i, c in enumerate("rgb"):
        C.add(f"app_share_{c}", share[:, i])
    sig["bright"] = bright
    sig["entropy"] = ent.astype(np.float32)
    sig["edge_x"] = edge_x.astype(np.float32)

    # ---- rel_* : relative to this video's own content ---------------------------------------
    sub = np.linspace(0, T - 1, min(T, 200)).astype(int)
    med = np.median(g[sub], axis=0)
    dist_med = np.abs(g - med[None]).reshape(T, -1).mean(axis=1, dtype=np.float32)
    C.add("rel_dist_median_frame", dist_med)
    C.add("rel_dist_first_frame", np.abs(g - g[:1]).reshape(T, -1).mean(axis=1, dtype=np.float32))
    sig["dist_med"] = dist_med
    cl = _cluster_features(rgb)
    for n, v in cl.items():
        C.add(f"rel_cluster_{n}", v)
    sig["dominant"], sig["cl_change"], sig["dist_own"] = cl["dominant"], cl["change"], cl["dist_own"]
    for n in ("d1", "nz_mean", "mad_mean", "blk_mean"):
        x = sig[n]
        C.add(f"rel_{n}_over_median", x / max(float(np.median(x)), 1e-3))
        C.add(f"rel_{n}_pct", rankdata(x) / T)
    C.add("rel_bright_z", (bright - bright.mean()) / max(float(bright.std()), 1e-3))
    C.add("rel_dist_median_pct", rankdata(dist_med) / T)

    # ---- ctx_* : temporal context -------------------------------------------------------------
    for name, x in sig.items():
        for w in CENTER_WINDOWS_S:
            h = _k(w)
            C.add(f"ctx_{name}_mean_pm{w}s", roll_mean(x, h, h))
    for name in ("d1", "mad_mean", "nz_mean", "blk_mean", "mad_max", "cf8"):
        for w in (1, 3, 10):
            h = _k(w)
            C.add(f"ctx_{name}_max_pm{w}s", roll_max(sig[name], h, h))
    for name in ("d1", "nz_mean", "blk_mean", "dist_med"):
        for w in (3, 10, 30):
            h = _k(w)
            C.add(f"ctx_{name}_std_pm{w}s", roll_std(sig[name], h, h))
    for name in ("d1", "nz_mean", "blk_mean", "mad_mean", "still_b", "still_a", "major", "dominant", "dist_med", "cl_change"):
        for w in (3, 10):
            h = _k(w)
            C.add(f"ctx_{name}_past_{w}s", roll_mean(sig[name], h, 0))
            C.add(f"ctx_{name}_future_{w}s", roll_mean(sig[name], 0, h))
    for name in ("d1", "nz_mean", "blk_mean", "dist_med", "bright"):
        C.add(f"ctx_{name}_contrast30s", sig[name] - roll_mean(sig[name], _k(30), _k(30)))

    # ---- vid_* : whole-video aggregates -------------------------------------------------------
    for name in ("d1", "nz_mean", "blk_mean", "mad_mean", "dist_med"):
        x = sig[name]
        C.add(f"vid_{name}_median", np.full(T, np.median(x)))
        C.add(f"vid_{name}_p90", np.full(T, np.percentile(x, 90)))
    for name in ("still_a", "still_b", "still_c", "major", "dominant", "cl_change"):
        C.add(f"vid_{name}_frac", np.full(T, sig[name].mean()))
    C.add("vid_bright_mean", np.full(T, bright.mean()))
    C.add("vid_n_clusters", cl["n_clusters"])

    # ---- pos_* / meta_* -------------------------------------------------------------------------
    dur = float(info["duration"])
    t = idx * STEP
    C.add("pos_t", t)
    C.add("pos_frac", t / max(dur, STEP))
    C.add("pos_to_end", np.maximum(dur - t, 0))
    C.add("pos_n_steps", np.full(T, T))
    w, h = float(meta.get("width") or 0), float(meta.get("height") or 0)
    C.add("meta_duration", np.full(T, dur))
    C.add("meta_fps", np.full(T, meta.get("avg_fps") or 0.0))
    C.add("meta_width", np.full(T, w))
    C.add("meta_height", np.full(T, h))
    C.add("meta_aspect", np.full(T, w / h if h else 0.0))
    C.add("meta_is_webm", np.full(T, float(info.get("ext", "") == ".webm")))
    C.add("meta_host_lookout", np.full(T, float("lookout" in info.get("host", ""))))
    C.add("meta_log_dur_per_frame", np.full(T, np.log1p(dur / max(meta.get("n_frames", 1), 1))))
    return C.matrix(), C.names
