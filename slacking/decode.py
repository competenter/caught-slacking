"""Decode a screen timelapse into a compact, versioned per-step cache.

For every 0.5 s step of the label grid (step i covers [i*0.5, (i+1)*0.5) seconds of video time)
the cache holds:

* ``gray``  uint8 [T, 90, 160]   thumbnail of the LAST frame shown in the step (the screen state at
                                  the end of the step); steps with no new frame repeat the previous one
* ``rgb``   uint8 [T, 36, 64, 3] colour thumbnail of the same frame
* ``stats`` float32 [T, len(STAT_NAMES)]  frame-to-frame change statistics computed at the NATIVE
                                  frame rate (see STAT_NAMES).  Coarse ones use the 160x90 gray frame,
                                  fine ones (nz/blk/dup_hi) use a 480x270 gray frame so that tiny changes
                                  such as typing or a blinking cursor are not rounded away
* ``meta``  JSON string with codec, resolution, fps, timing and decode diagnostics

Frame times come from the stream PTS (not frame counts), so variable frame rate and dropped frames
stay correctly aligned.  Corrupt packets are skipped and counted, never fatal.  Bump CACHE_VERSION
whenever anything above changes so stale caches are never silently reused.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import av
import numpy as np
from av.video.reformatter import VideoReformatter

from .labels import STEP, n_steps

CACHE_VERSION = "dec2"
GRAY_W, GRAY_H = 160, 90
RGB_W, RGB_H = 64, 36
HI_W, HI_H = 480, 270  # analysis resolution for fine change statistics (not stored)
BLK_H, BLK_W = 15, 16  # block size at HI resolution -> an 18 x 30 grid of blocks

# Per-step statistics.  "diff" is |frame - previous frame| (uint8, 0-255); a frame's mad is its mean
# diff on the 160x90 gray image; fK is the fraction of those pixels whose diff exceeds K.
STAT_NAMES = (
    "n_frames",      # frames whose timestamp falls in the step
    "n_dup",         # of those, frames identical to their predecessor at 160x90
    "mad_mean",      # mean over frames of mean abs diff
    "mad_max",       # max over frames of mean abs diff
    "f2_mean",       # mean over frames of fraction of pixels with diff > 2
    "f8_mean",       # ... > 8
    "f24_mean",      # ... > 24
    "f8_max",
    "f24_max",
    "center_mad",    # mean abs diff in the central 50% x 50% of the screen (editor area)
    "top_mad",       # top 12% strip (tab bar / menu bar)
    "bottom_mad",    # bottom 12% strip (status bar / dock)
    "left_mad",      # left 15% strip (sidebar / dock)
    "right_mad",     # right 15% strip
    "mad_sum",       # total change energy: sum over frames of mean abs diff
    "n_major",       # frames where more than 25% of pixels changed by > 8 (window/app switch)
    "n_dup_hi",      # frames identical to their predecessor at 480x270 (truly nothing moved)
    "nz_mean",       # mean over frames of the fraction of 480x270 pixels that changed at all
    "nz_max",
    "blk_mean",      # mean over frames of the fraction of 16x15-pixel blocks (480x270) changed by > 2
    "blk_max",       # (a typing cursor touches 1-2 blocks, scrolling or a window switch touches many)
)
# per-frame feature vector: mad, f2, f8, f24, center, top, bottom, left, right, nz, blk, dup_hi
_FRAME_FEATS = 12

_CENTER = (slice(22, 68), slice(40, 120))
_TOP = (slice(0, 11), slice(None))
_BOTTOM = (slice(79, 90), slice(None))
_LEFT = (slice(None), slice(0, 24))
_RIGHT = (slice(None), slice(136, 160))
_NPIX = GRAY_W * GRAY_H
_NHI = HI_W * HI_H


def _frame_features(
    cur: np.ndarray, prev: np.ndarray, cur_hi: np.ndarray, prev_hi: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Change features between consecutive frames; the bool is True if identical at 160x90."""
    feats = np.zeros(_FRAME_FEATS, np.float32)
    d = np.maximum(cur, prev) - np.minimum(cur, prev)  # uint8 |a-b|
    total = int(d.sum(dtype=np.int64))
    dup_lo = total == 0
    if not dup_lo:
        feats[0] = total / _NPIX
        feats[1] = np.count_nonzero(d > 2) / _NPIX
        feats[2] = np.count_nonzero(d > 8) / _NPIX
        feats[3] = np.count_nonzero(d > 24) / _NPIX
        for k, region in enumerate((_CENTER, _TOP, _BOTTOM, _LEFT, _RIGHT)):
            feats[4 + k] = d[region].mean()
    dh = np.maximum(cur_hi, prev_hi) - np.minimum(cur_hi, prev_hi)
    nz = np.count_nonzero(dh)
    if nz == 0:
        feats[11] = 1.0
    else:
        feats[9] = nz / _NHI
        blocks = dh.reshape(HI_H // BLK_H, BLK_H, HI_W // BLK_W, BLK_W).max(axis=(1, 3))
        feats[10] = np.count_nonzero(blocks > 2) / blocks.size
    return feats, dup_lo


def _step_row(buf: list[np.ndarray], n_dup: int, n_frames: int) -> np.ndarray:
    row = np.zeros(len(STAT_NAMES), np.float32)
    row[0] = n_frames
    row[1] = n_dup
    if not buf:
        return row
    a = np.stack(buf)  # [frames with a predecessor, _FRAME_FEATS]
    row[2] = a[:, 0].mean()
    row[3] = a[:, 0].max()
    row[4] = a[:, 1].mean()
    row[5] = a[:, 2].mean()
    row[6] = a[:, 3].mean()
    row[7] = a[:, 2].max()
    row[8] = a[:, 3].max()
    row[9:14] = a[:, 4:9].mean(axis=0)
    row[14] = a[:, 0].sum()
    row[15] = np.count_nonzero(a[:, 2] > 0.25)
    row[16] = a[:, 11].sum()
    row[17] = a[:, 9].mean()
    row[18] = a[:, 9].max()
    row[19] = a[:, 10].mean()
    row[20] = a[:, 10].max()
    return row


def decode_video(
    path: str | Path, duration: float, step: float = STEP, threads: int = 1
) -> tuple[dict[str, np.ndarray], dict]:
    """Decode `path` into per-step arrays aligned to the label grid for a video of `duration` s."""
    t_start = time.time()
    T = n_steps(duration, step)
    gray = np.zeros((T, GRAY_H, GRAY_W), np.uint8)
    rgb = np.zeros((T, RGB_H, RGB_W, 3), np.uint8)
    stats = np.zeros((T, len(STAT_NAMES)), np.float32)
    have_thumb = np.zeros(T, bool)

    n_frames = n_errors = 0
    first_time = last_time = None
    prev_gray = prev_hi = None
    cur_idx = -1
    cur_buf: list[np.ndarray] = []
    cur_dup = 0
    cur_count = 0
    last_frame = None
    last_gray = None

    def finalize(idx: int) -> None:
        if idx < 0 or last_gray is None:
            return
        stats[idx] = _step_row(cur_buf, cur_dup, cur_count)
        gray[idx] = last_gray
        rgb[idx] = rf_rgb.reformat(
            last_frame, width=RGB_W, height=RGB_H, format="rgb24", interpolation="AREA"
        ).to_ndarray()
        have_thumb[idx] = True

    # One reformatter per output size: frame.reformat() builds a new swscale context (and its AREA filter
    # tables) for every call, which cost about 85% of the scaling time; reusing the context gives the same
    # pixels (checked against stored caches, docs/STAGE12_REPORT.md).  Do not share one across sizes.
    rf_gray, rf_hi, rf_rgb = VideoReformatter(), VideoReformatter(), VideoReformatter()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = threads
        start_offset = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        meta = {
            "codec": stream.codec_context.name,
            "width": stream.codec_context.width,
            "height": stream.codec_context.height,
            "avg_fps": fps,
            "container": container.format.name,
            "stream_duration": float(container.duration / 1e6) if container.duration else None,
            "start_offset": start_offset,
        }
        for packet in container.demux(stream):
            try:
                frames = packet.decode()
            except av.error.FFmpegError:
                n_errors += 1
                continue
            for frame in frames:
                if frame.time is not None:
                    t = float(frame.time) - start_offset
                else:  # no timestamp: fall back to the frame counter
                    t = n_frames / fps if fps else 0.0
                if t >= duration + step:  # beyond the labelled range
                    continue
                idx = min(max(int(t // step), 0), T - 1)
                if idx < cur_idx:
                    idx = cur_idx  # timestamps went backwards: keep it in the current step
                if idx != cur_idx:
                    finalize(cur_idx)
                    cur_idx, cur_buf, cur_dup, cur_count = idx, [], 0, 0
                g = rf_gray.reformat(
                    frame, width=GRAY_W, height=GRAY_H, format="gray", interpolation="AREA"
                ).to_ndarray()
                h = rf_hi.reformat(
                    frame, width=HI_W, height=HI_H, format="gray", interpolation="AREA"
                ).to_ndarray()
                if prev_gray is not None:
                    feats, dup = _frame_features(g, prev_gray, h, prev_hi)
                    cur_buf.append(feats)
                    cur_dup += dup
                cur_count += 1
                prev_gray, prev_hi, last_gray, last_frame = g, h, g, frame
                n_frames += 1
                first_time = t if first_time is None else first_time
                last_time = t
        finalize(cur_idx)

    # Steps with no frame repeat the previous thumbnail; leading gaps copy the first one.
    if have_thumb.any():
        first = int(np.argmax(have_thumb))
        for i in range(first - 1, -1, -1):
            gray[i], rgb[i] = gray[first], rgb[first]
        for i in range(first + 1, T):
            if not have_thumb[i]:
                gray[i], rgb[i] = gray[i - 1], rgb[i - 1]

    meta.update(
        version=CACHE_VERSION, step=step, n_steps=T, label_duration=duration,
        n_frames=n_frames, n_decode_errors=n_errors, first_time=first_time, last_time=last_time,
        steps_without_frames=int((stats[:, 0] == 0).sum()), decode_seconds=round(time.time() - t_start, 3),
    )
    return {"gray": gray, "rgb": rgb, "stats": stats}, meta


def save_cache(path: str | Path, arrays: dict[str, np.ndarray], meta: dict) -> int:
    """Atomically write a cache file; returns its size in bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, path)
    return path.stat().st_size


def load_cache(path: str | Path, version: str = CACHE_VERSION) -> tuple[dict[str, np.ndarray], dict]:
    """Load a cache file, refusing files written by an incompatible version."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("version") != version:
            raise ValueError(f"{path}: cache version {meta.get('version')!r} != {version!r}")
        arrays = {k: z[k] for k in ("gray", "rgb", "stats")}
    return arrays, meta
