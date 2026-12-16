import numpy as np
import pytest

from slacking.validation import (
    LOCKBOX,
    assignments,
    bootstrap_f1,
    check_grouped,
    make_folds,
    paired_bootstrap,
)


def _records(n_people=60, seed=0):
    rng = np.random.default_rng(seed)
    recs = []
    for p in range(n_people):
        for v in range(rng.integers(1, 6)):
            dur = float(rng.integers(20, 200))
            segs = [(1.0, 1.0 + float(rng.integers(1, 10)))] if rng.random() < 0.3 else []
            recs.append({"id": f"{p}-{v}", "person": f"p{p}", "duration": dur, "segments": segs})
    return recs


def test_folds_are_participant_grouped_and_cover_everyone():
    recs = _records()
    folds = make_folds(recs)
    check_grouped(folds, recs)
    for seed in folds["cv"]:
        fid = assignments(folds, recs, int(seed))
        by_person = {}
        for r, f in zip(recs, fid):
            by_person.setdefault(r["person"], set()).add(f)
        assert all(len(s) == 1 for s in by_person.values()), "a participant spans several folds"
        assert set(fid) == {*range(folds["n_folds"]), LOCKBOX}


def test_lockbox_is_identical_across_cv_seeds_and_about_15_percent():
    recs = _records()
    folds = make_folds(recs)
    n_people = len({r["person"] for r in recs})
    assert abs(len(folds["lockbox"]) - 0.15 * n_people) <= 1
    for seed in folds["cv"]:
        assert not (set(folds["cv"][seed]) & set(folds["lockbox"]))


def test_leak_is_detected():
    recs = _records()
    folds = make_folds(recs)
    victim = folds["lockbox"][0]
    folds["cv"]["0"][victim] = 0
    with pytest.raises(AssertionError):
        check_grouped(folds, recs)


def test_make_folds_is_deterministic():
    recs = _records()
    assert make_folds(recs) == make_folds(recs)


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(1)
    person = np.repeat(np.arange(40), 5)
    total = rng.uniform(5, 20, 200)
    found = total * rng.uniform(0.2, 0.45, 200)
    boots = bootstrap_f1(found, total, person, n_boot=500)
    point = 2 * found.sum() / total.sum()
    assert np.percentile(boots, 2.5) <= point <= np.percentile(boots, 97.5)


def test_paired_bootstrap_detects_clear_improvement_and_no_change():
    rng = np.random.default_rng(2)
    person = np.repeat(np.arange(50), 4)
    total = rng.uniform(5, 20, 200)
    found_a = total * 0.30
    res_same = paired_bootstrap(found_a, total, found_a, total, person)
    assert res_same["delta"] == 0 and res_same["p_improve"] == 0.0
    res_better = paired_bootstrap(found_a, total, total * 0.40, total, person)
    assert res_better["delta"] > 0.05 and res_better["p_improve"] > 0.99
