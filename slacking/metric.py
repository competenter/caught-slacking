"""The official competition metric, reproduced exactly, plus pooled-statistics helpers.

The score is a duration-weighted F1 pooled over all videos: every overlapping second counts
once toward `found`, and every second of every actual and predicted interval counts toward
`total`.  Predicted intervals within one video must not overlap each other, otherwise
`found` double counts; use `clean_segments` before scoring.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

Segment = tuple[float, float]
Segments = Sequence[Segment]


def overlap(a: Segments, b: Segments) -> float:
    """Total seconds shared by two lists of intervals (official implementation)."""
    return sum(
        max(0, min(e1, e2) - max(s1, s2))
        for s1, e1 in a
        for s2, e2 in b
    )


def f1(actual: Sequence[Segments], predicted: Sequence[Segments]) -> float:
    """Official pooled, duration-weighted F1 over aligned lists of per-video intervals."""
    found = sum(
        overlap(a, p)
        for a, p in zip(actual, predicted)
    )

    total = sum(
        e - s
        for v in list(actual) + list(predicted)
        for s, e in v
    )

    return 2 * found / total if total else 1.0


def video_stats(actual: Segments, predicted: Segments) -> tuple[float, float]:
    """The two quantities `f1` pools for one video: (found seconds, total seconds)."""
    found = overlap(actual, predicted)
    total = sum(e - s for s, e in actual) + sum(e - s for s, e in predicted)
    return found, total


def pooled_f1(stats: Iterable[tuple[float, float]]) -> float:
    """Pooled F1 from per-video (found, total) pairs; identical to `f1` on the same videos."""
    found = 0.0
    total = 0.0
    for f, t in stats:
        found += f
        total += t
    return 2 * found / total if total else 1.0


def clean_segments(segments: Iterable[Segment], duration: float) -> list[Segment]:
    """Sort, clip to [0, duration], drop empty intervals and merge overlapping/touching ones."""
    clipped = []
    for s, e in segments:
        s = max(0.0, float(s))
        e = min(float(duration), float(e))
        if e > s:
            clipped.append((s, e))
    clipped.sort()
    merged: list[Segment] = []
    for s, e in clipped:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def precision_recall(
    actual: Sequence[Segments], predicted: Sequence[Segments]
) -> tuple[float, float]:
    """Pooled precision and recall in seconds (diagnostics only)."""
    found = sum(overlap(a, p) for a, p in zip(actual, predicted))
    pred_total = sum(e - s for v in predicted for s, e in v)
    act_total = sum(e - s for v in actual for s, e in v)
    precision = found / pred_total if pred_total else 1.0
    recall = found / act_total if act_total else 1.0
    return precision, recall
