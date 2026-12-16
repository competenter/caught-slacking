import math

import pytest

from slacking.metric import (
    clean_segments,
    f1,
    overlap,
    pooled_f1,
    precision_recall,
    video_stats,
)


def test_empty_everything_is_perfect():
    assert f1([[]], [[]]) == 1.0
    assert f1([], []) == 1.0


def test_empty_prediction_scores_zero_when_there_are_positives():
    assert f1([[(1, 3)]], [[]]) == 0.0


def test_false_positives_only_scores_zero():
    assert f1([[]], [[(0, 5)]]) == 0.0


def test_perfect_prediction():
    segs = [[(1.0, 2.5), (10.0, 12.0)], [(0.0, 4.0)]]
    assert f1(segs, segs) == pytest.approx(1.0)


def test_partial_overlap_value():
    # actual [0,4], predicted [2,6]: found=2, total=4+4 -> 2*2/8
    assert f1([[(0, 4)]], [[(2, 6)]]) == pytest.approx(0.5)


def test_false_negative_and_false_positive_mix():
    # video 1: actual [0,2] predicted [0,2] (found 2); video 2: actual [] predicted [0,2]
    # found=2, total=2+2+2=6 -> 2*2/6
    assert f1([[(0, 2)], []], [[(0, 2)], [(0, 2)]]) == pytest.approx(4 / 6)


def test_multiple_segments_overlap_sum():
    a = [(0, 2), (5, 8)]
    p = [(1, 6)]
    assert overlap(a, p) == pytest.approx(1 + 1)


def test_pooling_is_duration_weighted_not_per_video_mean():
    long_actual = [(0, 100)]
    short_actual = [(0, 1)]
    # long video predicted perfectly, short video predicted wrongly
    score = f1([long_actual, short_actual], [long_actual, []])
    assert score == pytest.approx(2 * 100 / (100 + 1 + 100))


def test_pooled_f1_equals_official_f1():
    actual = [[(0, 3), (7, 9)], [], [(2, 5)]]
    pred = [[(1, 4)], [(0, 1)], [(2, 5)]]
    stats = [video_stats(a, p) for a, p in zip(actual, pred)]
    assert pooled_f1(stats) == pytest.approx(f1(actual, pred))


def test_precision_recall():
    p, r = precision_recall([[(0, 4)]], [[(2, 6)]])
    assert p == pytest.approx(0.5) and r == pytest.approx(0.5)


def test_clean_segments_sorts_clips_merges():
    out = clean_segments([(8, 12), (-1, 2), (1.5, 3), (4, 4), (11, 20)], duration=10)
    assert out == [(0.0, 3.0), (8.0, 10.0)]


def test_clean_segments_output_has_no_overlap():
    out = clean_segments([(0, 5), (3, 9), (9, 12), (20, 25)], duration=30)
    assert out == [(0.0, 12.0), (20.0, 25.0)]
    assert all(a[1] < b[0] for a, b in zip(out, out[1:]))


def test_overlap_duplicates_double_count_so_cleaning_matters():
    # Overlapping predicted intervals inflate `found`; clean_segments prevents it.
    dirty = [(0, 4), (2, 6)]
    assert overlap([(0, 6)], dirty) == pytest.approx(8)
    assert overlap([(0, 6)], clean_segments(dirty, 10)) == pytest.approx(6)


def test_f1_never_exceeds_one_for_clean_inputs():
    score = f1([[(0, 10)]], [clean_segments([(0, 6), (4, 10)], 10)])
    assert math.isclose(score, 1.0)
