"""Inference reliability: bundle validation, hostile inputs, numeric guards, reproducibility."""

from __future__ import annotations

import json
import math
import socket
import wave

import numpy as np
import pytest

from conftest import write_video
from slacking.features import FEATURE_VERSION
from slacking.inference import (
    InferenceError,
    InputError,
    ModelError,
    NumericError,
    _check_probs,
    finalize_segments,
    load_bundle,
    predict_video,
    probe_duration,
    step_probabilities,
)
from slacking.labels import n_steps


def assert_valid_segments(segs, duration):
    prev_end = -1.0
    for s, e in segs:
        assert 0.0 <= s < e <= duration + 1e-9, (s, e, duration)
        assert s > prev_end, f"segments overlap or touch or are unsorted: {segs}"
        prev_end = e


# ---- bundle loading ------------------------------------------------------------------------------

def test_tiny_bundle_loads(tiny_bundle_dir):
    b = load_bundle(tiny_bundle_dir)
    assert len(b.stage1) == 2 and not b.stage2
    assert b.cfg.high == 0.5


def test_missing_bundle_directory(tmp_path):
    with pytest.raises(ModelError, match="not found"):
        load_bundle(tmp_path / "nope")


def test_corrupt_bundle_json(bundle_copy):
    (bundle_copy / "bundle.json").write_text("{not json")
    with pytest.raises(ModelError, match="unreadable"):
        load_bundle(bundle_copy)


@pytest.mark.parametrize("key", ["feature_version", "stage1_features", "post_cfg"])
def test_bundle_missing_required_key(bundle_copy, key):
    meta = json.loads((bundle_copy / "bundle.json").read_text())
    del meta[key]
    (bundle_copy / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ModelError, match=key):
        load_bundle(bundle_copy)


def test_feature_version_mismatch_is_refused(bundle_copy):
    meta = json.loads((bundle_copy / "bundle.json").read_text())
    meta["feature_version"] = FEATURE_VERSION + "-old"
    (bundle_copy / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ModelError, match="feature version"):
        load_bundle(bundle_copy)


def test_no_model_files(bundle_copy):
    for f in bundle_copy.glob("stage1_fold*.txt"):
        f.unlink()
    with pytest.raises(ModelError, match="no stage1_fold"):
        load_bundle(bundle_copy)


def test_missing_one_model_file_is_detected(bundle_copy):
    (bundle_copy / "stage1_fold1.txt").unlink()
    with pytest.raises(ModelError, match="lists 2 models"):
        load_bundle(bundle_copy)


def test_corrupted_model_file(bundle_copy):
    (bundle_copy / "stage1_fold0.txt").write_text("this is not a lightgbm model")
    with pytest.raises(ModelError, match="cannot load"):
        load_bundle(bundle_copy)


def test_feature_count_mismatch(bundle_copy):
    meta = json.loads((bundle_copy / "bundle.json").read_text())
    meta["stage1_features"] = meta["stage1_features"][:-1]
    (bundle_copy / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ModelError, match=r"expects \d+ features, bundle lists \d+"):
        load_bundle(bundle_copy)


def test_duplicate_feature_names(bundle_copy):
    meta = json.loads((bundle_copy / "bundle.json").read_text())
    meta["stage1_features"][1] = meta["stage1_features"][0]
    (bundle_copy / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ModelError, match="duplicate"):
        load_bundle(bundle_copy)


def test_bad_post_cfg(bundle_copy):
    meta = json.loads((bundle_copy / "bundle.json").read_text())
    meta["post_cfg"]["bogus"] = 1
    (bundle_copy / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ModelError, match="post_cfg"):
        load_bundle(bundle_copy)


def test_stage2_declared_without_models(bundle_copy):
    meta = json.loads((bundle_copy / "bundle.json").read_text())
    meta["stage2"] = True
    (bundle_copy / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ModelError, match="stage 2"):
        load_bundle(bundle_copy)


def test_unknown_feature_name_is_a_model_error_at_predict_time(bundle_copy, video):
    meta = json.loads((bundle_copy / "bundle.json").read_text())
    meta["stage1_features"][0] = "stat_does_not_exist"
    (bundle_copy / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ModelError, match="does not produce"):
        predict_video(video, load_bundle(bundle_copy))


# ---- hostile inputs ------------------------------------------------------------------------------

def test_missing_video(tiny_bundle_dir, tmp_path):
    with pytest.raises(InputError, match="not found"):
        predict_video(tmp_path / "gone.mp4", load_bundle(tiny_bundle_dir))


def test_directory_instead_of_video(tiny_bundle_dir, tmp_path):
    with pytest.raises(InputError, match="not a regular file"):
        predict_video(tmp_path, load_bundle(tiny_bundle_dir))


def test_empty_file(tiny_bundle_dir, tmp_path):
    p = tmp_path / "zero_bytes.mp4"  # the name must not contain the words the message is matched on
    p.touch()
    with pytest.raises(InputError, match="file is empty"):
        predict_video(p, load_bundle(tiny_bundle_dir))


@pytest.mark.parametrize("name,content", [("text.mp4", b"hello world\n" * 50), ("noise.webm", bytes(range(256)) * 40)])
def test_garbage_files(tiny_bundle_dir, tmp_path, name, content):
    p = tmp_path / name
    p.write_bytes(content)
    with pytest.raises(InputError):
        predict_video(p, load_bundle(tiny_bundle_dir))


def test_audio_only_container_has_no_video_stream(tiny_bundle_dir, tmp_path):
    p = tmp_path / "audio.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 8000)
    with pytest.raises(InputError, match="no video stream"):
        predict_video(p, load_bundle(tiny_bundle_dir))


@pytest.mark.parametrize("bad", [0, -3.0, float("nan"), float("inf")])
def test_invalid_explicit_duration(tiny_bundle_dir, video, bad):
    with pytest.raises(InputError, match="invalid duration"):
        step_probabilities(video, load_bundle(tiny_bundle_dir), duration=bad)


@pytest.mark.parametrize("suffix,codec", [(".mp4", "mpeg4"), (".mkv", "mpeg4"), (".webm", "libvpx")])
def test_supported_containers(tiny_bundle_dir, tmp_path, suffix, codec):
    p = write_video(tmp_path / f"v{suffix}", seconds=6, change_from=3, codec=codec)
    r = predict_video(p, load_bundle(tiny_bundle_dir))
    assert_valid_segments(r.segments, r.duration)
    assert r.n_steps == n_steps(r.duration)


# ---- video boundary conditions ---------------------------------------------------------------------

@pytest.mark.parametrize("frames", [1, 2, 3, 5])
def test_very_short_videos(tiny_bundle_dir, tmp_path, frames):
    p = write_video(tmp_path / "short.mp4", frames=frames, change_from=0.0)
    r = predict_video(p, load_bundle(tiny_bundle_dir))
    assert r.n_steps >= 1 and r.duration > 0
    assert_valid_segments(r.segments, r.duration)


def test_video_shorter_than_one_step(tiny_bundle_dir, tmp_path):
    p = write_video(tmp_path / "tiny.mp4", fps=20, frames=2, change_from=0.0)  # 0.1 s
    r = predict_video(p, load_bundle(tiny_bundle_dir))
    assert r.n_steps == 1
    assert_valid_segments(r.segments, r.duration)


def test_longer_video_scales(tiny_bundle_dir, tmp_path):
    p = write_video(tmp_path / "long.mp4", seconds=120, fps=5, change_from=60, w=64, h=36)
    r = predict_video(p, load_bundle(tiny_bundle_dir))
    assert r.n_steps == n_steps(r.duration) == 240
    assert_valid_segments(r.segments, r.duration)


def test_explicit_duration_longer_than_file_leaves_empty_steps(tiny_bundle_dir, video):
    r = predict_video(video, load_bundle(tiny_bundle_dir), duration=30.0)
    assert r.n_steps == n_steps(30.0)
    assert any("no frame" in w for w in r.warnings)
    assert_valid_segments(r.segments, 30.0)


def test_truncated_file_is_handled_predictably(tiny_bundle_dir, tmp_path):
    full = write_video(tmp_path / "full.mkv", seconds=20, change_from=10)
    cut = tmp_path / "cut.mkv"
    cut.write_bytes(full.read_bytes()[: int(full.stat().st_size * 0.6)])
    try:
        r = predict_video(cut, load_bundle(tiny_bundle_dir))
    except InputError:
        return  # refusing a damaged file is an acceptable, typed outcome
    assert_valid_segments(r.segments, r.duration)


def test_probe_duration_matches_container(video):
    assert probe_duration(video) == pytest.approx(12.0, abs=0.2)


def test_probe_duration_of_missing_file(tmp_path):
    with pytest.raises(InputError):
        probe_duration(tmp_path / "nope.mp4")


# ---- integration: decode -> features -> model -> post-processing ------------------------------------

def test_probabilities_rise_when_the_picture_starts_changing(tiny_bundle_dir, video):
    probs, duration = step_probabilities(video, load_bundle(tiny_bundle_dir))
    assert len(probs) == n_steps(duration) and probs.dtype == np.float32
    assert probs[: 8].mean() < 0.3 < 0.7 < probs[16:].mean()


def test_predicted_segment_covers_the_noisy_half(tiny_bundle_dir, video):
    r = predict_video(video, load_bundle(tiny_bundle_dir))
    assert_valid_segments(r.segments, r.duration)
    assert len(r.segments) == 1
    start, end = r.segments[0]
    assert 5.0 <= start <= 7.0 and end == pytest.approx(r.duration, abs=0.01)
    assert set(r.timings) == {"decode", "features", "model", "post"}


def test_prediction_is_reproducible(tiny_bundle_dir, video):
    b = load_bundle(tiny_bundle_dir)
    p1, _ = step_probabilities(video, b)
    p2, _ = step_probabilities(video, b)
    assert np.array_equal(p1, p2)
    assert predict_video(video, b).segments == predict_video(video, b).segments


def test_inference_needs_no_network(tiny_bundle_dir, video, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network access attempted during inference")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    r = predict_video(video, load_bundle(tiny_bundle_dir))
    assert_valid_segments(r.segments, r.duration)


# ---- numeric guards --------------------------------------------------------------------------------

def test_nan_probabilities_are_an_error_not_an_empty_prediction(tiny_bundle_dir, video, monkeypatch):
    b = load_bundle(tiny_bundle_dir)
    monkeypatch.setattr(type(b.stage1[0]), "predict", lambda self, X, *a, **k: np.full(len(X), np.nan))
    with pytest.raises(NumericError, match="non-finite"):
        predict_video(video, b)


def test_out_of_range_probabilities_are_an_error(tiny_bundle_dir, video, monkeypatch):
    b = load_bundle(tiny_bundle_dir)
    monkeypatch.setattr(type(b.stage1[0]), "predict", lambda self, X, *a, **k: np.full(len(X), 1.5))
    with pytest.raises(NumericError, match="outside"):
        predict_video(video, b)


def test_check_probs_clips_rounding_noise_only():
    out = _check_probs(np.array([-1e-9, 0.5, 1 + 1e-9]), 3)
    assert out.min() == 0.0 and out.max() == 1.0
    with pytest.raises(NumericError):
        _check_probs(np.array([0.1, 0.2]), 3)  # wrong length
    with pytest.raises(NumericError):
        _check_probs(np.array([0.1, np.inf, 0.2]), 3)


def test_error_categories_are_stable():
    assert {InputError.category, ModelError.category, NumericError.category, InferenceError.category} == {
        "input", "model", "numeric", "internal"}


# ---- output construction ---------------------------------------------------------------------------

def test_finalize_sorts_clips_and_merges():
    segs = [(8.0, 12.0), (0.0, 2.0), (1.5, 3.0), (3.0, 4.0), (-1.0, 0.0), (9.0, 9.0)]
    assert finalize_segments(segs, 10.0) == [[0.0, 4.0], [8.0, 10.0]]


def test_finalize_never_exceeds_a_fractional_duration():
    # rounding 10.0006 to milliseconds gives 10.001, which would lie beyond the video
    out = finalize_segments([(2.0, 10.0006)], 10.0006)
    assert out == [[2.0, 10.0]]
    assert all(e <= 10.0006 for _, e in out)


def test_finalize_drops_intervals_that_vanish_when_rounded():
    assert finalize_segments([(1.00001, 1.00002)], 5.0) == []


@pytest.mark.parametrize("duration", [0.1, 0.5, 0.7, 3.3333, 10.0006, 1419.8])
def test_finalize_property_on_random_segments(duration):
    rng = np.random.default_rng(int(duration * 1000))
    for _ in range(50):
        raw = [tuple(sorted(rng.uniform(-2, duration + 2, 2))) for _ in range(rng.integers(0, 8))]
        out = finalize_segments(raw, duration)
        assert_valid_segments(out, math.floor(duration * 1000) / 1000)
