"""Stillness and idle-structure features (group `idl_`), relative to the same video.

The champion only describes the current stillness run and fixed windows around the step.  These add how
the current run compares with the other runs of the same video, how the video's stillness is spread
(many short pauses or a few long ones), distance to the nearest long stillness in both directions, the
length of the activity burst the step is in, and very long windows (300 s and the whole video).
"""

from __future__ import annotations

import numpy as np

from .decode import STAT_NAMES
from .features import _BIG, _k, roll_mean, run_lengths, time_since_until
from .labels import STEP

IDLE_VERSION = "idl1"
_SI = {n: i for i, n in enumerate(STAT_NAMES)}


def build_idle(arrays: dict[str, np.ndarray], meta: dict, info: dict) -> tuple[np.ndarray, list[str]]:
    gray, stats = arrays["gray"], arrays["stats"]
    T = len(gray)
    names: list[str] = []
    cols: list[np.ndarray] = []

    def add(n, v):
        v = np.asarray(v, np.float32)
        assert v.shape == (T,), (n, v.shape)
        names.append("idl_" + n)
        cols.append(v)

    g = gray.astype(np.int16)
    d1 = np.concatenate([[0.0], np.abs(g[1:] - g[:-1]).reshape(T - 1, -1).mean(axis=1)]) if T > 1 else np.zeros(T)
    flags = {"a": d1 < 0.5, "b": stats[:, _SI["blk_max"]] <= 2.5 / 540}
    idx = np.arange(T)
    for tag, flag in flags.items():
        length, since, until = run_lengths(flag)
        runs = np.unique(length[flag]) if flag.any() else np.zeros(0)
        # lengths of every run of this video (one entry per run)
        starts = flag & ~np.concatenate([[False], flag[:-1]])
        run_len_list = length[starts]
        if len(run_len_list):
            srt = np.sort(run_len_list)
            pct = np.searchsorted(srt, length, side="right") / len(srt)
            add(f"{tag}_run_pct_in_video", np.where(flag, pct, 0.0))
            add(f"{tag}_run_over_video_median", np.where(flag, length / max(float(np.median(run_len_list)), STEP), 0.0))
            long_share = run_len_list[run_len_list >= 16].sum() / (T * STEP)
        else:
            add(f"{tag}_run_pct_in_video", np.zeros(T))
            add(f"{tag}_run_over_video_median", np.zeros(T))
            long_share = 0.0
        add(f"{tag}_vid_n_runs_8s", np.full(T, float((run_len_list >= 8).sum())))
        add(f"{tag}_vid_long_share", np.full(T, long_share))
        add(f"{tag}_vid_median_run", np.full(T, float(np.median(run_len_list)) if len(run_len_list) else 0.0))
        # distance to the nearest long stillness (>= 8 s) before and after the step
        long_flag = flag & (length >= 8)
        s_l, u_l = time_since_until(long_flag)
        add(f"{tag}_since_long", s_l)
        add(f"{tag}_until_long", u_l)
        # activity burst containing the step: its length, and the stillness lengths on either side
        burst = ~flag
        b_len, b_since, b_until = run_lengths(burst)
        add(f"{tag}_burst_len", b_len)
        prev_len = np.zeros(T)
        next_len = np.zeros(T)
        last = 0.0
        for t in range(T):
            if flag[t]:
                last = length[t]
            prev_len[t] = last if not flag[t] else 0.0
        nxt = 0.0
        for t in range(T - 1, -1, -1):
            if flag[t]:
                nxt = length[t]
            next_len[t] = nxt if not flag[t] else 0.0
        add(f"{tag}_before_burst_still", prev_len)
        add(f"{tag}_after_burst_still", next_len)
        # very long windows
        for w in (300,):
            h = _k(w)
            add(f"{tag}_still_mean_pm{w}s", roll_mean(flag.astype(np.float32), h, h))
        add(f"{tag}_still_mean_past120s", roll_mean(flag.astype(np.float32), _k(120), 0))
        add(f"{tag}_still_mean_future120s", roll_mean(flag.astype(np.float32), 0, _k(120)))
    return np.stack(cols, axis=1), names
