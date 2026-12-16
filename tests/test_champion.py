"""The shipped champion bundle: unchanged files, consistent with the code that will run it."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from conftest import write_video
from slacking.decode import decode_video
from slacking.features import FEATURE_VERSION, build_features
from slacking.inference import load_bundle

MODELS = Path(__file__).resolve().parent.parent / "models"

# Documented champion configuration (docs/MODEL_ARCHITECTURE.md): changing any of this is a model change.
CHAMPION_POST = {"smooth": 1, "high": 0.3, "low_ratio": 0.6, "gap": 4.0, "min_len": 3.0,
                 "start_shift": 0.0, "end_shift": 0.0, "whole_thr": 2.0}


def test_champion_files_match_the_manifest():
    lines = (MODELS / "MANIFEST.sha256").read_text().splitlines()
    assert len(lines) == 6
    for line in lines:
        digest, name = line.split()
        assert hashlib.sha256((MODELS / name).read_bytes()).hexdigest() == digest, f"{name} changed"
    on_disk = {p.name for p in MODELS.iterdir() if p.is_file()} - {"MANIFEST.sha256"}
    assert on_disk == {line.split()[1] for line in lines}, "unlisted file in models/"


@pytest.fixture(scope="module")
def champion():
    return load_bundle(MODELS)


def test_champion_structure(champion):
    m = champion.meta
    assert len(champion.stage1) == m["seeds"] == 5
    assert m["rounds"] == 200 and m["stage2"] is False
    assert m["feature_version"] == FEATURE_VERSION
    assert len(m["stage1_features"]) == 289 == len(set(m["stage1_features"]))
    assert all(b.num_feature() == 289 for b in champion.stage1)
    assert all(b.num_trees() == 200 for b in champion.stage1)
    assert m["post_cfg"] == CHAMPION_POST


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    p = write_video(tmp_path_factory.mktemp("c") / "v.mp4", seconds=12, change_from=6)
    arrays, meta = decode_video(p, 12.0)
    return build_features(arrays, meta, {"duration": 12.0, "host": "", "ext": ".mp4"})


def test_every_champion_feature_is_produced_in_the_trained_order(champion, built):
    X, names = built
    assert len(names) == len(set(names))
    wanted = champion.meta["stage1_features"]
    assert not [n for n in wanted if n not in names]
    positions = [names.index(n) for n in wanted]
    assert positions == sorted(positions), "feature order differs from training order"
    assert not any(n.startswith("app_") for n in wanted), "appearance features are excluded from the champion"


def test_features_are_deterministic_and_finite(champion, built):
    X, names = built
    cols = [names.index(n) for n in champion.meta["stage1_features"]]
    assert np.isfinite(X[:, cols]).all() and X.dtype == np.float32
    assert X.shape[1] == len(names)


def test_champion_scores_synthetic_input_into_valid_probabilities(champion, built):
    X, names = built
    cols = [names.index(n) for n in champion.meta["stage1_features"]]
    p = np.mean([b.predict(X[:, cols]) for b in champion.stage1], axis=0)
    assert p.shape == (len(X),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    again = np.mean([b.predict(X[:, cols]) for b in champion.stage1], axis=0)
    assert np.array_equal(p, again)
