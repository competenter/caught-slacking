"""Metric and post-processing edge cases, plus randomized properties of the interval output."""

from __future__ import annotations

import numpy as np
import pytest

from slacking.labels import STEP, mask_to_segments, n_steps, segments_to_coverage
from slacking.metric import clean_segments, f1, overlap, pooled_f1, video_stats
from slacking.postprocess import PostCfg, drop_short, fill_gaps, hysteresis_mask, probs_to_segments, smooth_probs


# ---- metric ------------------------------------------------------------------------------------

def test_f1_known_value():
    # actual 0-10, predicted 5-15: overlap 5, total 20 -> 2*5/20
    assert f1([[(0, 10)]], [[(5, 15)]]) == pytest.approx(0.5)


def test_f1_both_empty_is_one_and_one_empty_is_zero():
    assert f1([[]], [[]]) == 1.0
    assert f1([[(0, 5)]], [[]]) == 0.0
    assert f1([[]], [[(0, 5)]]) == 0.0


def test_f1_is_pooled_by_seconds_not_averaged_per_video():
    actual = [[(0, 100)], [(0, 2)]]
    pred = [[(0, 100)], []]
    assert f1(actual, pred) == pytest.approx(2 * 100 / (100 + 2 + 100))
    assert f1(actual, pred) != pytest.approx((1.0 + 0.0) / 2)


def test_overlapping_predictions_would_double_count_so_cleaning_matters():
    actual = [[(0, 10)]]
    sloppy = [[(0, 10), (0, 10)]]
    assert f1(actual, sloppy) > 1.0 or f1(actual, sloppy) != f1(actual, [clean_segments(sloppy[0], 10)])
    assert f1(actual, [clean_segments(sloppy[0], 10)]) == 1.0


def test_pooled_f1_matches_f1():
    actual = [[(0, 4), (6, 9)], [(1, 3)], []]
    pred = [[(2, 7)], [(0, 5)], [(0, 1)]]
    stats = [video_stats(a, p) for a, p in zip(actual, pred)]
    assert pooled_f1(stats) == pytest.approx(f1(actual, pred))


def test_overlap_is_symmetric_and_zero_for_touching_intervals():
    a, b = [(0, 3), (5, 9)], [(2, 6)]
    assert overlap(a, b) == overlap(b, a) == pytest.approx(2.0)
    assert overlap([(0, 3)], [(3, 6)]) == 0


def test_clean_segments_merge_sort_clip():
    assert clean_segments([(5, 8), (0, 2), (1, 3), (3, 4), (7, 20), (-3, -1), (9, 9)], 10.0) == [(0, 4), (5, 10)]
    assert clean_segments([], 10.0) == []
    assert clean_segments([(2, 1)], 10.0) == []  # reversed interval is dropped, not flipped


# ---- label grid --------------------------------------------------------------------------------

@pytest.mark.parametrize("duration,expected", [(0.1, 1), (0.5, 1), (0.5001, 2), (1.0, 2), (43.2, 87), (1419.8, 2840)])
def test_n_steps_boundaries(duration, expected):
    assert n_steps(duration) == expected


def test_coverage_and_mask_round_trip_on_grid_aligned_segments():
    segs = [(1.0, 3.0), (5.5, 6.5)]
    cov = segments_to_coverage(segs, 10.0)
    assert mask_to_segments(cov >= 0.5, 10.0) == segs


def test_last_partial_step_is_clipped_to_duration():
    assert mask_to_segments(np.array([False, True, True]), 1.2) == [(0.5, 1.2)]


# ---- post-processing building blocks -----------------------------------------------------------

def test_hysteresis_keeps_runs_that_reach_high_only():
    p = np.array([0.0, 0.2, 0.25, 0.0, 0.2, 0.5, 0.2, 0.0])
    assert hysteresis_mask(p, high=0.4, low=0.15).tolist() == [False, False, False, False, True, True, True, False]


def test_fill_gaps_does_not_fill_edges():
    m = np.array([False, False, True, False, True, False, False])
    assert fill_gaps(m, 1).tolist() == [False, False, True, True, True, False, False]


def test_drop_short_boundaries():
    m = np.array([True, False, True, True, False, True, True, True])
    assert drop_short(m, 3).tolist() == [False, False, False, False, False, True, True, True]


def test_smoothing_preserves_length_and_handles_tiny_inputs():
    for n in (0, 1, 2, 5):
        out = smooth_probs(np.linspace(0, 1, n).astype(np.float32), 5)
        assert len(out) == n
    assert np.allclose(smooth_probs(np.ones(4, np.float32), 3), 1.0)  # edges are not pulled down


def test_all_zero_and_all_one_probabilities():
    cfg = PostCfg(smooth=1, high=0.3, low_ratio=0.6, gap=4.0, min_len=3.0)
    assert probs_to_segments(np.zeros(40, np.float32), 20.0, cfg) == []
    assert probs_to_segments(np.ones(40, np.float32), 20.0, cfg) == [(0.0, 20.0)]


def test_empty_probabilities_give_no_segments():
    assert probs_to_segments(np.zeros(0, np.float32), 1.0, PostCfg()) == []


def test_whole_video_rule():
    cfg = PostCfg(whole_thr=0.5)
    assert probs_to_segments(np.full(10, 0.6, np.float32), 5.0, cfg) == [(0.0, 5.0)]


def test_segment_at_end_of_a_partial_last_step_is_clipped():
    cfg = PostCfg(smooth=1, high=0.3, low_ratio=0.6, gap=0.0, min_len=0.0)
    p = np.array([0, 0, 0, 0, 1, 1, 1], np.float32)  # 7 steps for a 3.2 s video
    assert probs_to_segments(p, 3.2, cfg) == [(2.0, 3.2)]


def test_shifts_stay_inside_the_video():
    cfg = PostCfg(smooth=1, high=0.3, low_ratio=0.6, gap=0.0, min_len=0.0, start_shift=-5.0, end_shift=5.0)
    p = np.array([0, 0, 1, 1, 0, 0], np.float32)
    assert probs_to_segments(p, 3.0, cfg) == [(0.0, 3.0)]


# ---- randomized properties ---------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_output_is_always_sorted_disjoint_and_inside_the_video(seed):
    rng = np.random.default_rng(seed)
    for _ in range(200):
        duration = float(rng.uniform(0.1, 300))
        n = n_steps(duration)
        p = rng.random(n).astype(np.float32)
        if rng.random() < 0.5:  # make it blocky like real predictions
            p = np.repeat(rng.random(max(1, n // 7 + 1)), 7)[:n].astype(np.float32)
        cfg = PostCfg(smooth=int(rng.choice([1, 3, 5, 9])), high=float(rng.uniform(0.1, 0.9)),
                      low_ratio=float(rng.choice([0.6, 0.8, 1.0])), gap=float(rng.choice([0, 1, 4])),
                      min_len=float(rng.choice([0, 1, 3])), start_shift=float(rng.choice([0, -1.0])),
                      end_shift=float(rng.choice([0, 1.0])))
        segs = probs_to_segments(p, duration, cfg)
        prev = -1.0
        for s, e in segs:
            assert 0.0 <= s < e <= duration + 1e-9
            assert s > prev, "overlapping, touching or unsorted"
            prev = e
        # scoring a prediction against itself is perfect and never exceeds 1
        assert f1([segs], [segs]) == 1.0


def test_min_len_is_respected():
    rng = np.random.default_rng(11)
    cfg = PostCfg(smooth=1, high=0.3, low_ratio=0.6, gap=0.0, min_len=3.0)
    for _ in range(100):
        p = (rng.random(120) > 0.6).astype(np.float32)
        for s, e in probs_to_segments(p, 60.0, cfg):
            assert e - s >= 3.0 - 1e-9


def test_gap_merging_never_leaves_a_gap_within_the_limit():
    rng = np.random.default_rng(5)
    cfg = PostCfg(smooth=1, high=0.3, low_ratio=0.6, gap=2.0, min_len=0.0)
    for _ in range(100):
        p = (rng.random(120) > 0.5).astype(np.float32)
        segs = probs_to_segments(p, 60.0, cfg)
        for (s1, e1), (s2, e2) in zip(segs, segs[1:]):
            assert s2 - e1 > 2.0 - 1e-9
