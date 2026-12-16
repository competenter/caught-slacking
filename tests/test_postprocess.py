import numpy as np
import pytest

from slacking.metric import f1
from slacking.postprocess import (
    PostCfg,
    drop_short,
    fill_gaps,
    hysteresis_mask,
    probs_to_segments,
    score,
    search,
    smooth_probs,
)


def test_smoothing_preserves_length_and_constants():
    p = np.full(10, 0.4, np.float32)
    assert np.allclose(smooth_probs(p, 5), 0.4)
    assert len(smooth_probs(np.arange(7, dtype=np.float32), 3)) == 7


def test_hysteresis_keeps_runs_that_reach_high_only():
    p = np.array([0, 0.5, 0.9, 0.5, 0, 0.5, 0.5, 0], np.float32)
    m = hysteresis_mask(p, high=0.8, low=0.4)
    assert m.tolist() == [0, 1, 1, 1, 0, 0, 0, 0]


def test_fill_gaps_only_interior_and_short():
    m = np.array([1, 0, 1, 0, 0, 0, 1, 0], bool)
    assert fill_gaps(m, 1).tolist() == [1, 1, 1, 0, 0, 0, 1, 0]
    assert fill_gaps(m, 3).tolist() == [1, 1, 1, 1, 1, 1, 1, 0]


def test_drop_short():
    m = np.array([1, 0, 1, 1, 1, 0], bool)
    assert drop_short(m, 2).tolist() == [0, 0, 1, 1, 1, 0]


def test_segments_are_sorted_clipped_and_non_overlapping():
    p = np.zeros(21, np.float32)
    p[2:6] = 0.9
    p[8:12] = 0.9
    p[19:] = 0.9
    segs = probs_to_segments(p, duration=10.2, cfg=PostCfg(smooth=1, high=0.5, gap=0.5, min_len=0.5))
    assert segs == [(1.0, 3.0), (4.0, 6.0), (9.5, 10.2)]
    assert all(a[1] <= b[0] for a, b in zip(segs, segs[1:]))
    assert all(0 <= s < e <= 10.2 for s, e in segs)


def test_gap_merging_joins_close_runs():
    p = np.zeros(21, np.float32)
    p[2:6] = 0.9
    p[8:12] = 0.9
    segs = probs_to_segments(p, duration=10.5, cfg=PostCfg(smooth=1, high=0.5, gap=1.0, min_len=0.5))
    assert segs == [(1.0, 6.0)]


def test_whole_video_rule():
    p = np.full(20, 0.8, np.float32)
    assert probs_to_segments(p, 10.0, PostCfg(whole_thr=0.7)) == [(0.0, 10.0)]
    assert probs_to_segments(np.zeros(20, np.float32), 10.0, PostCfg(whole_thr=0.7)) == []


def test_score_matches_official_f1():
    videos = [{"duration": 10.0, "segments": [(2.0, 4.0)]}, {"duration": 10.0, "segments": []}]
    p0 = np.zeros(20, np.float32)
    p0[4:8] = 0.9
    probs = [p0, np.zeros(20, np.float32)]
    cfg = PostCfg(smooth=1, high=0.5, gap=0, min_len=0)
    expected = f1([v["segments"] for v in videos], [probs_to_segments(p, 10.0, cfg) for p in probs])
    assert score(probs, videos, cfg)["f1"] == pytest.approx(expected) == pytest.approx(1.0)


def test_search_finds_a_good_threshold_on_separable_data():
    rng = np.random.default_rng(0)
    videos, probs = [], []
    for _ in range(30):
        p = rng.uniform(0, 0.15, 60).astype(np.float32)
        s = int(rng.integers(5, 40))
        p[s:s + 8] = rng.uniform(0.6, 0.95, 8)
        videos.append({"duration": 30.0, "segments": [(s * 0.5, (s + 8) * 0.5)]})
        probs.append(p)
    cfg, f, _ = search(probs, videos, smooths=(1, 3), highs=(0.2, 0.4), low_ratios=(0.8,), gaps=(0, 1), min_lens=(0, 1))
    assert f > 0.95
