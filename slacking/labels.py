"""Training labels and the 0.5 s temporal grid.

A video of `duration` seconds is split into `n_steps` steps of `step` seconds (the last step may
be shorter).  `coverage` is the fraction of each step lying inside an unfocused interval.  Step
weights are the number of seconds each step represents, so a weighted loss tracks the metric.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .metric import Segment, clean_segments, f1

STEP = 0.5


def load_train(path: str | Path) -> list[dict]:
    """Read train.json: a list of {id, person, video_url, duration, segments}."""
    with open(path) as fh:
        return json.load(fh)


def n_steps(duration: float, step: float = STEP) -> int:
    """Number of grid steps covering [0, duration]; the last one may be partial."""
    return max(1, math.ceil(duration / step - 1e-9))


def step_weights(duration: float, step: float = STEP) -> np.ndarray:
    """Seconds represented by each step (equals `step` except possibly the last)."""
    n = n_steps(duration, step)
    starts = np.arange(n) * step
    return np.minimum(step, duration - starts).clip(min=0).astype(np.float32)


def segments_to_coverage(
    segments: list[Segment], duration: float, step: float = STEP
) -> np.ndarray:
    """Fraction of each grid step covered by the (clipped, merged) unfocused intervals."""
    n = n_steps(duration, step)
    w = step_weights(duration, step)
    cov = np.zeros(n, dtype=np.float64)
    for s, e in clean_segments(segments, duration):
        i0 = int(s // step)
        i1 = min(n - 1, int(math.ceil(e / step)) - 1)
        for i in range(i0, i1 + 1):
            a, b = i * step, i * step + step
            cov[i] += max(0.0, min(e, b) - max(s, a))
    return (cov / np.maximum(w, 1e-9)).clip(0, 1).astype(np.float32)


def mask_to_segments(mask: np.ndarray, duration: float, step: float = STEP) -> list[Segment]:
    """Turn a boolean per-step mask into sorted, non-overlapping intervals clipped to duration."""
    segs: list[Segment] = []
    m = np.asarray(mask, dtype=bool)
    i = 0
    n = len(m)
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]:
                j += 1
            segs.append((i * step, min((j + 1) * step, duration)))
            i = j + 1
        else:
            i += 1
    return segs


def oracle_f1(videos: list[dict], step: float = STEP, threshold: float = 0.5) -> float:
    """Pooled F1 obtained by predicting the ground truth after quantising it to the grid.

    This is the ceiling of any model that predicts on this grid; it should be about 0.985 for
    step=0.5.  A much lower value would indicate a label or metric bug.
    """
    actual = [v["segments"] for v in videos]
    pred = []
    for v in videos:
        cov = segments_to_coverage(v["segments"], v["duration"], step)
        pred.append(mask_to_segments(cov >= threshold, v["duration"], step))
    return f1(actual, pred)
