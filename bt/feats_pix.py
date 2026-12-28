"""Per-second pixel features from the box's 1 fps, 448 px JPEG frames (the champion's idea, rebuilt for the
inputs the scorer actually provides).

Per frame k (prefix px_):
  static   brightness, contrast, dark/bright share, saturation, colourfulness, edge density (text proxy),
           JPEG bytes per pixel (visual complexity), coarse hue histogram
  change   vs frame k-1 at full resolution: mean abs difference, share of pixels changed by > 8 and > 40,
           a 16x9 block change map (blocks changed, largest block change, bounding-box share, spread),
           vertical scroll estimate and the residual after undoing it, coarse change vs k-1 and k-5
Temporal context (prefix pxr_): rolling means and maxima of the main change signals over 3 to 61 s, and
pixel-level still-run lengths. Video context (prefix pxv_): each static signal minus the video median.

`video_features(frame_dir, n_rows)` returns exactly n_rows rows (the number of embedding rows): missing
trailing frames repeat the last frame, extra frames are dropped.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

from . import memlog

log = logging.getLogger("bt.feats_pix")

BW, BH = 16, 9
WINDOWS = (3, 7, 15, 31, 61)


def _load(f: Path) -> tuple[np.ndarray, np.ndarray, int]:
    im = Image.open(f)
    im.draft("RGB", (448, 448))
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    hsv = np.asarray(im.convert("HSV"), dtype=np.float32)
    return rgb, hsv, f.stat().st_size


def _try_load(f: Path):
    """`_load`, or None if this one frame cannot be read or decoded (corrupt, truncated, wrong format)."""
    try:
        return _load(f)
    except Exception as e:  # noqa: BLE001 - any decoder failure is a bad frame, not a bad run
        if memlog.out_of_memory(e):  # the frame may be fine
            raise
        log.warning("unreadable frame %s: %s: %s", f, type(e).__name__, e)
        return None


def _frames(files):
    """Yield one decoded frame per file. An unreadable frame repeats the previous readable one (so it adds no
    change signal); leading unreadable frames repeat the first readable one. Yields nothing if none is readable.
    When every file decodes this is exactly `_load(f)` for each file."""
    last, pending = None, 0
    for f in files:
        got = _try_load(f)
        if got is None:
            if last is None:
                pending += 1
                continue
            got = last
        elif last is None and pending:
            for _ in range(pending):
                yield got
            pending = 0
        last = got
        yield got


def _static(rgb: np.ndarray, hsv: np.ndarray, nbytes: int) -> list[float]:
    g = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    h, w = g.shape
    s = hsv[..., 1] / 255.0
    r, gg, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg, yb = r - gg, 0.5 * (r + gg) - b
    colourful = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    gx = np.abs(np.diff(g, axis=1))
    gy = np.abs(np.diff(g, axis=0))
    edges = 0.5 * ((gx > 30).mean() + (gy > 30).mean())
    sat = s > 0.25
    hue = hsv[..., 0][sat]
    hist = np.histogram(hue, bins=6, range=(0, 256))[0] / max(h * w, 1)
    return [g.mean(), g.std(), (g < 40).mean(), (g > 215).mean(), s.mean(), sat.mean(), colourful, edges,
            nbytes / (h * w), *hist]


STATIC_NAMES = ["bright", "contrast", "dark", "white", "sat", "sat_share", "colourful", "edges", "jpeg_bpp",
                *[f"hue{i}" for i in range(6)]]


def _gray(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114], np.float32)


def _coarse(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    h2, w2 = h // 8 * 8, w // 8 * 8
    return g[:h2, :w2].reshape(h2 // 8, 8, w2 // 8, 8).mean((1, 3))


def _scroll(a: np.ndarray, b: np.ndarray, max_shift: int = 60) -> tuple[float, float]:
    """Vertical shift that best aligns b to a (row profiles of the central columns) and the residual."""
    h, w = a.shape
    ca, cb = a[:, w // 4: 3 * w // 4], b[:, w // 4: 3 * w // 4]
    pa, pb = ca.mean(1), cb.mean(1)
    best, best_err = 0, np.abs(pa - pb).mean()
    base = best_err
    for s in range(-max_shift, max_shift + 1, 2):
        if s == 0:
            continue
        if s > 0:
            e = np.abs(pa[s:] - pb[:-s]).mean()
        else:
            e = np.abs(pa[:s] - pb[-s:]).mean()
        if e < best_err:
            best, best_err = s, e
    if best == 0:
        return 0.0, float(np.abs(ca - cb).mean())
    if best > 0:
        res = np.abs(ca[best:] - cb[:-best]).mean()
    else:
        res = np.abs(ca[:best] - cb[-best:]).mean()
    return float(abs(best)), float(res) if base > 0 else 0.0


def _change(g0: np.ndarray, g1: np.ndarray) -> list[float]:
    d = np.abs(g1 - g0)
    h, w = d.shape
    bh, bw = h // BH, w // BW
    blocks = d[:bh * BH, :bw * BW].reshape(BH, bh, BW, bw).mean((1, 3))
    on = blocks > 2.0
    if on.any():
        rows, cols = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
        bbox = (rows[-1] - rows[0] + 1) * (cols[-1] - cols[0] + 1) / (BH * BW)
        ys, xs = np.nonzero(on)
        spread = float(np.std(ys) + np.std(xs))
    else:
        bbox, spread = 0.0, 0.0
    sh, res = _scroll(g0, g1)
    return [d.mean(), (d > 8).mean(), (d > 40).mean(), on.mean(), blocks.max(), bbox, spread, sh, res]


CHANGE_NAMES = ["mad", "chg8", "chg40", "blocks_on", "block_max", "bbox", "spread", "scroll", "scroll_res"]


def _roll(v: np.ndarray, k: int, fn: str) -> np.ndarray:
    n = len(v)
    h = k // 2
    if fn == "mean":
        cs = np.concatenate([[0.0], np.cumsum(v)])
        idx = np.arange(n)
        lo, hi = np.maximum(idx - h, 0), np.minimum(idx + h + 1, n)
        return (cs[hi] - cs[lo]) / (hi - lo)
    pad = np.pad(v, (h, h), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(pad, 2 * h + 1).max(1)


def _runs(flag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(flag)
    back, fwd = np.zeros(n), np.zeros(n)
    c = 0
    for i in range(n):
        c = c + 1 if flag[i] else 0
        back[i] = c
    c = 0
    for i in range(n - 1, -1, -1):
        c = c + 1 if flag[i] else 0
        fwd[i] = c
    return back, fwd


def frame_table(frame_dir: Path, n_rows: int) -> np.ndarray:
    """Raw per-frame static + change values, [n_rows, len(STATIC)+len(CHANGE)+1]."""
    files = sorted(Path(frame_dir).glob("*.jpg"))
    if not files or n_rows == 0:
        return np.zeros((n_rows, len(STATIC_NAMES) + len(CHANGE_NAMES) + 1), np.float32)
    files = files[:n_rows] + [files[-1]] * max(0, n_rows - len(files))
    stat, chg, c5 = [], [], []
    prev, coarse_hist = None, []
    for rgb, hsv, nb in _frames(files):
        g = _gray(rgb)
        stat.append(_static(rgb, hsv, nb))
        if prev is None or prev.shape != g.shape:
            chg.append([0.0] * len(CHANGE_NAMES))
        else:
            chg.append(_change(prev, g))
        cg = _coarse(g)
        coarse_hist.append(cg)
        j = len(coarse_hist) - 6
        c5.append(float(np.abs(cg - coarse_hist[j]).mean()) if j >= 0 and coarse_hist[j].shape == cg.shape else 0.0)
        prev = g
    if not stat:  # no frame in this folder could be decoded
        return np.zeros((n_rows, len(STATIC_NAMES) + len(CHANGE_NAMES) + 1), np.float32)
    return np.concatenate([np.array(stat), np.array(chg), np.array(c5)[:, None]], 1).astype(np.float32)


def table_features(T: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Per-frame table -> model features with temporal and video context."""
    if len(T) == 0:
        X, names = table_features(np.zeros((1, T.shape[1]), np.float32))
        return X[:0], names
    ns = len(STATIC_NAMES)
    names = [f"px_{n}" for n in STATIC_NAMES] + [f"px_{n}" for n in CHANGE_NAMES] + ["px_coarse5"]
    cols = [T[:, i] for i in range(T.shape[1])]
    n = len(T)
    # the change into the NEXT frame as well (k -> k+1)
    mad = T[:, ns + 0]
    chg8 = T[:, ns + 1]
    nxt = np.concatenate([mad[1:], [0.0]]) if n else mad
    cols.append(nxt)
    names.append("px_mad_next")
    for sig, nm in ((mad, "mad"), (chg8, "chg8"), (T[:, ns + 3], "blocks"), (T[:, ns + 7], "scroll")):
        for k in WINDOWS:
            cols.append(_roll(sig, k, "mean"))
            names.append(f"pxr_{nm}_mean{k}")
        for k in (7, 31):
            cols.append(_roll(sig, k, "max"))
            names.append(f"pxr_{nm}_max{k}")
    for thr, tag in ((0.0005, "a"), (0.005, "b")):
        b, f = _runs(chg8 <= thr)
        cols += [np.log1p(b), np.log1p(f), np.log1p(b + f)]
        names += [f"pxr_still{tag}_b", f"pxr_still{tag}_f", f"pxr_still{tag}_len"]
    med = np.median(T[:, :ns], 0) if n else np.zeros(ns)
    for i, nm in enumerate(STATIC_NAMES):
        cols.append(T[:, i] - med[i])
        names.append(f"pxv_{nm}")
    cols += [np.full(n, float(np.mean(chg8 <= 0.0005)) if n else 0.0), np.full(n, float(np.median(mad)) if n else 0.0)]
    names += ["pxv_still_share", "pxv_mad_median"]
    return np.stack(cols, 1).astype(np.float32), names


def video_features(frame_dir: Path, n_rows: int) -> tuple[np.ndarray, list[str]]:
    return table_features(frame_table(frame_dir, n_rows))