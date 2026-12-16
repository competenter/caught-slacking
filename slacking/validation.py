"""Participant-grouped validation: a protected lockbox, grouped K-fold CV and paired bootstrap.

The hidden evaluation set contains different people, so every split is made at PARTICIPANT level.
`make_folds` fixes a lockbox (a share of participants that is only used at designated decision
gates) and, for each of several CV seeds, assigns the remaining participants to folds.  Each seed
keeps the best-balanced (video seconds and unfocused seconds) of many random greedy packings, so
different seeds give genuinely different partitions.  The assignment is saved to data/folds.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LOCKBOX = -1
_TRIALS = 400


def person_table(records: list[dict]) -> dict[str, dict]:
    table: dict[str, dict] = {}
    for r in records:
        t = table.setdefault(r["person"], {"n": 0, "dur": 0.0, "pos": 0.0})
        t["n"] += 1
        t["dur"] += r["duration"]
        t["pos"] += sum(e - s for s, e in r["segments"])
    return table


def _balanced_assignment(
    people: list[str], table: dict[str, dict], n_folds: int, rng: np.random.Generator
) -> dict[str, int]:
    """Best of `_TRIALS` random-order greedy packings, balancing seconds and unfocused seconds."""
    dur = np.array([table[p]["dur"] for p in people])
    pos = np.array([table[p]["pos"] for p in people])
    cost = dur / dur.sum() + pos / max(pos.sum(), 1e-9)  # both targets weigh equally
    best, best_score = None, np.inf
    for _ in range(_TRIALS):
        order = rng.permutation(len(people))
        load = np.zeros(n_folds)
        fold = np.empty(len(people), int)
        for i in order:
            k = int(np.argmin(load))
            fold[i] = k
            load[k] += cost[i]
        d = np.bincount(fold, weights=dur, minlength=n_folds)
        q = np.bincount(fold, weights=pos, minlength=n_folds)
        score = d.std() / d.mean() + q.std() / max(q.mean(), 1e-9)
        if score < best_score:
            best, best_score = fold.copy(), score
    return {p: int(k) for p, k in zip(people, best)}


def make_folds(
    records: list[dict],
    lockbox_frac: float = 0.15,
    n_folds: int = 5,
    lockbox_seed: int = 0,
    cv_seeds: tuple[int, ...] = (0, 1, 2),
) -> dict:
    """Lockbox participants (fixed) + per-seed participant->fold assignments."""
    table = person_table(records)
    people = sorted(table)
    rng = np.random.default_rng(1000 + lockbox_seed)
    order = list(rng.permutation(people))
    n_lock = int(round(lockbox_frac * len(people)))
    lockbox = sorted(order[:n_lock])
    rest = sorted(order[n_lock:])
    cv = {str(s): _balanced_assignment(rest, table, n_folds, np.random.default_rng(s)) for s in cv_seeds}
    return {"version": 1, "lockbox_frac": lockbox_frac, "n_folds": n_folds,
            "lockbox_seed": lockbox_seed, "lockbox": lockbox, "cv": cv}


def save_folds(folds: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(folds, fh, indent=1, sort_keys=True)


def load_folds(path: str | Path) -> dict:
    with open(path) as fh:
        return json.load(fh)


def fold_of(folds: dict, person: str, cv_seed: int = 0) -> int:
    """Fold index of a participant for a CV seed; LOCKBOX (-1) for protected participants."""
    if person in set(folds["lockbox"]):
        return LOCKBOX
    return folds["cv"][str(cv_seed)][person]


def assignments(folds: dict, records: list[dict], cv_seed: int = 0) -> np.ndarray:
    """Fold index per record (LOCKBOX = -1), in record order."""
    lock = set(folds["lockbox"])
    cv = folds["cv"][str(cv_seed)]
    return np.array([LOCKBOX if r["person"] in lock else cv[r["person"]] for r in records])


def check_grouped(folds: dict, records: list[dict]) -> None:
    """Raise AssertionError if any participant could appear on both sides of a split."""
    people = {r["person"] for r in records}
    lock = set(folds["lockbox"])
    assert lock <= people, "lockbox contains unknown participants"
    for seed, assign in folds["cv"].items():
        assert set(assign) == people - lock, f"seed {seed}: CV participants != non-lockbox participants"
        assert not (set(assign) & lock), f"seed {seed}: participant in both CV and lockbox"
        assert set(assign.values()) == set(range(folds["n_folds"])), f"seed {seed}: empty fold"


def fold_report(folds: dict, records: list[dict], cv_seed: int = 0) -> list[dict]:
    fid = assignments(folds, records, cv_seed)
    rows = []
    for k in [*range(folds["n_folds"]), LOCKBOX]:
        sel = [r for r, f in zip(records, fid) if f == k]
        rows.append({
            "fold": "lockbox" if k == LOCKBOX else k,
            "persons": len({r["person"] for r in sel}), "videos": len(sel),
            "seconds": round(sum(r["duration"] for r in sel)),
            "unfocused_seconds": round(sum(e - s for r in sel for s, e in r["segments"])),
        })
    return rows


def _person_sums(values: np.ndarray, person_idx: np.ndarray, n_persons: int) -> np.ndarray:
    return np.bincount(person_idx, weights=values, minlength=n_persons)


def bootstrap_f1(found, total, person_idx, n_boot=2000, seed=0) -> np.ndarray:
    """Distribution of pooled F1 over participant-level bootstrap resamples."""
    n_p = int(person_idx.max()) + 1
    f = _person_sums(np.asarray(found, float), person_idx, n_p)
    t = _person_sums(np.asarray(total, float), person_idx, n_p)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, n_p, size=(n_boot, n_p))
    ft, tt = f[draw].sum(axis=1), t[draw].sum(axis=1)
    return np.where(tt > 0, 2 * ft / np.maximum(tt, 1e-12), 1.0)


def paired_bootstrap(found_a, total_a, found_b, total_b, person_idx, n_boot=2000, seed=0) -> dict:
    """Paired participant-level comparison of model B against model A (delta = F1_B - F1_A)."""
    n_p = int(person_idx.max()) + 1
    sums = [_person_sums(np.asarray(x, float), person_idx, n_p) for x in (found_a, total_a, found_b, total_b)]
    fa, ta, fb, tb = sums
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, n_p, size=(n_boot, n_p))
    f1a = 2 * fa[draw].sum(1) / np.maximum(ta[draw].sum(1), 1e-12)
    f1b = 2 * fb[draw].sum(1) / np.maximum(tb[draw].sum(1), 1e-12)
    delta = f1b - f1a
    return {
        "f1_a": float(2 * fa.sum() / ta.sum()), "f1_b": float(2 * fb.sum() / tb.sum()),
        "delta": float(2 * fb.sum() / tb.sum() - 2 * fa.sum() / ta.sum()),
        "delta_ci95": [float(np.percentile(delta, 2.5)), float(np.percentile(delta, 97.5))],
        "p_improve": float((delta > 0).mean()),
    }
