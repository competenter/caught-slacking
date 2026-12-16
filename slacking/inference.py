"""Offline inference: video file -> unfocused intervals, from a model bundle in `models/`.

The same decode, feature and stacking code as training is used, so features cannot drift between
training and prediction.  A bundle directory holds `bundle.json` and LightGBM text models:

  stage1_fold*.txt   fold models whose average is the stage-1 probability
  video_fold*.txt    (optional) video-level models
  stage2_fold*.txt   (optional) auto-context models

No network access is needed or attempted.

Failures are typed so callers can tell a bad video from a broken installation:

  InputError    this video cannot be processed (missing, empty, unreadable, no frames, bad duration)
  ModelError    the bundle is missing, incomplete or incompatible with this code (affects every video)
  NumericError  the models produced non-finite or out-of-range probabilities
  InferenceError  anything else raised while processing one video
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import av
import lightgbm as lgb
import numpy as np

from .decode import decode_video
from .features import FEATURE_VERSION, build_features
from .labels import n_steps
from .metric import clean_segments
from .postprocess import PostCfg, probs_to_segments, smooth_probs
from .stacking import stage2_matrix, video_table

log = logging.getLogger("slacking.inference")

_PROB_TOLERANCE = 1e-6  # LightGBM outputs may differ from [0, 1] by float rounding only


class InferenceError(Exception):
    """Base class; `category` is a short stable label used in logs and batch output."""

    category = "internal"


class InputError(InferenceError):
    category = "input"


class ModelError(InferenceError):
    category = "model"


class NumericError(InferenceError):
    category = "numeric"


@dataclass
class Bundle:
    meta: dict
    stage1: list[lgb.Booster]
    video: list[lgb.Booster] = field(default_factory=list)
    stage2: list[lgb.Booster] = field(default_factory=list)

    @property
    def cfg(self) -> PostCfg:
        return PostCfg(**self.meta["post_cfg"])


@dataclass
class VideoResult:
    segments: list[list[float]]
    duration: float
    n_steps: int
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)  # seconds: decode, features, model, post


_REQUIRED_META = ("feature_version", "stage1_features", "post_cfg")
_STAGE2_META = ("video_features", "stage2_orig_features")


def load_bundle(model_dir: str | Path) -> Bundle:
    """Load and validate a model bundle; raises ModelError rather than returning a half-usable one."""
    d = Path(model_dir)
    meta_path = d / "bundle.json"
    if not meta_path.is_file():
        raise ModelError(f"{meta_path}: bundle.json not found")
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, ValueError) as exc:
        raise ModelError(f"{meta_path}: unreadable ({exc})") from exc
    if not isinstance(meta, dict):
        raise ModelError(f"{meta_path}: expected a JSON object")
    missing = [k for k in _REQUIRED_META if k not in meta]
    if missing:
        raise ModelError(f"{meta_path}: missing keys {missing}")
    if meta["feature_version"] != FEATURE_VERSION:
        raise ModelError(
            f"bundle was trained with feature version {meta['feature_version']!r} but this code "
            f"produces {FEATURE_VERSION!r}; predictions would be meaningless"
        )
    names = meta["stage1_features"]
    if not (isinstance(names, list) and names and all(isinstance(n, str) for n in names)):
        raise ModelError("stage1_features must be a non-empty list of names")
    if len(set(names)) != len(names):
        raise ModelError("stage1_features contains duplicate names")
    try:
        PostCfg(**meta["post_cfg"])
    except TypeError as exc:
        raise ModelError(f"post_cfg does not match PostCfg: {exc}") from exc

    def boosters(prefix: str) -> list[lgb.Booster]:
        out = []
        for f in sorted(d.glob(f"{prefix}*.txt")):
            try:
                out.append(lgb.Booster(model_file=str(f)))
            except (lgb.basic.LightGBMError, OSError) as exc:
                raise ModelError(f"{f}: cannot load model ({exc})") from exc
        return out

    bundle = Bundle(meta, boosters("stage1_fold"), boosters("video_fold"), boosters("stage2_fold"))
    if not bundle.stage1:
        raise ModelError(f"{d}: no stage1_fold*.txt model files")
    expected = meta.get("seeds")
    if isinstance(expected, int) and expected != len(bundle.stage1):
        raise ModelError(f"bundle lists {expected} models but {len(bundle.stage1)} stage-1 files were found")
    for i, b in enumerate(bundle.stage1):
        if b.num_feature() != len(names):
            raise ModelError(f"stage-1 model {i} expects {b.num_feature()} features, bundle lists {len(names)}")
    if meta.get("stage2"):
        absent = [k for k in _STAGE2_META if k not in meta]
        if absent or not bundle.stage2:
            raise ModelError(f"bundle declares stage 2 but lacks {absent or 'stage2_fold*.txt files'}")
    return bundle


def _check_file(path: str | Path) -> Path:
    p = Path(path)
    if not p.exists():
        raise InputError(f"{p}: file not found")
    if not p.is_file():
        raise InputError(f"{p}: not a regular file")
    if p.stat().st_size == 0:
        raise InputError(f"{p}: file is empty")
    return p


def probe_duration(path: str | Path) -> float:
    """Video duration in seconds: container value, else the last packet timestamp.

    Raises InputError for a missing, empty, unreadable or videoless file and for a non-positive duration.
    """
    p = _check_file(path)
    try:
        with av.open(str(p)) as c:
            if not c.streams.video:
                raise InputError(f"{p}: no video stream")
            dur = float(c.duration / 1e6) if c.duration else 0.0
            if not (math.isfinite(dur) and dur > 0):
                s = c.streams.video[0]
                dur = 0.0
                for pkt in c.demux(s):
                    if pkt.pts is not None:
                        dur = max(dur, float((pkt.pts + (pkt.duration or 0)) * s.time_base))
    except InferenceError:
        raise
    except (av.error.FFmpegError, OSError, ValueError) as exc:
        raise InputError(f"{p}: cannot open as video ({exc})") from exc
    if not (math.isfinite(dur) and dur > 0):
        raise InputError(f"{p}: duration is zero or unknown")
    return dur


def _check_probs(p: np.ndarray, expected: int) -> np.ndarray:
    p = np.asarray(p, np.float32)
    if p.shape != (expected,):
        raise NumericError(f"expected {expected} probabilities, got shape {p.shape}")
    if not np.isfinite(p).all():
        raise NumericError(f"{int((~np.isfinite(p)).sum())} non-finite probabilities")
    if p.min() < -_PROB_TOLERANCE or p.max() > 1 + _PROB_TOLERANCE:
        raise NumericError(f"probabilities outside [0, 1]: min {p.min():.6f}, max {p.max():.6f}")
    return np.clip(p, 0.0, 1.0)


def _predict_steps(
    path: str | Path, bundle: Bundle, duration: float | None, warnings: list[str], timings: dict[str, float]
) -> tuple[np.ndarray, float]:
    p = _check_file(path)
    t = time.perf_counter()
    probed = probe_duration(p)  # also verifies that a video stream exists
    if duration is None:
        duration = probed
    elif not (math.isfinite(duration) and duration > 0):
        raise InputError(f"{p}: invalid duration {duration!r}")
    try:
        arrays, meta = decode_video(p, duration)
    except (av.error.FFmpegError, OSError) as exc:
        raise InputError(f"{p}: decoding failed ({exc})") from exc
    timings["decode"] = time.perf_counter() - t
    if meta["n_frames"] == 0:
        raise InputError(f"{p}: no decodable frames")
    if meta["n_decode_errors"]:
        warnings.append(f"{meta['n_decode_errors']} undecodable packets skipped")
    empty = meta["steps_without_frames"] / meta["n_steps"]
    if empty > 0.5:
        warnings.append(f"{empty:.0%} of time steps contain no frame")

    t = time.perf_counter()
    info = {"duration": duration, "host": "", "ext": Path(p).suffix.lower()}
    try:
        X, names = build_features(arrays, meta, info)
    except Exception as exc:  # noqa: BLE001 - re-raised with the video named
        raise InferenceError(f"{p}: feature extraction failed ({type(exc).__name__}: {exc})") from exc
    timings["features"] = time.perf_counter() - t
    steps = n_steps(duration)
    if X.ndim != 2 or X.shape[0] != steps:
        raise InferenceError(f"{p}: feature matrix has shape {X.shape}, expected {steps} rows")

    t = time.perf_counter()
    col = {n: i for i, n in enumerate(names)}
    absent = [n for n in bundle.meta["stage1_features"] if n not in col]
    if absent:
        raise ModelError(f"bundle needs {len(absent)} features this code does not produce, e.g. {absent[:3]}")
    s1_cols = [col[n] for n in bundle.meta["stage1_features"]]
    p1 = _check_probs(np.mean([b.predict(X[:, s1_cols]) for b in bundle.stage1], axis=0), steps)
    if not bundle.stage2:
        timings["model"] = time.perf_counter() - t
        return p1, duration
    vid_cols = [col[n] for n in bundle.meta["video_features"]]
    video_pred = 0.0
    if bundle.video:
        table, _ = video_table([p1], [X[:, vid_cols]], bundle.meta["video_features"], [duration])
        video_pred = float(np.mean([b.predict(table)[0] for b in bundle.video]))
    orig_names = bundle.meta["stage2_orig_features"]
    M, _ = stage2_matrix(p1, video_pred, X[:, [col[n] for n in orig_names]], orig_names, duration)
    p2 = _check_probs(np.mean([b.predict(M) for b in bundle.stage2], axis=0), steps)
    timings["model"] = time.perf_counter() - t
    return p2, duration


def step_probabilities(path: str | Path, bundle: Bundle, duration: float | None = None) -> tuple[np.ndarray, float]:
    """Per-step probability of being unfocused for one video (stage 1, optionally refined by stage 2)."""
    return _predict_steps(path, bundle, duration, [], {})


def finalize_segments(segs: list[tuple[float, float]], duration: float) -> list[list[float]]:
    """Round to milliseconds without ever exceeding the video, then sort, clip and merge."""
    limit = math.floor(duration * 1000) / 1000
    rounded = [(round(float(s), 3), round(float(e), 3)) for s, e in segs]
    return [[s, e] for s, e in clean_segments(rounded, limit)]


def predict_video(path: str | Path, bundle: Bundle, duration: float | None = None) -> VideoResult:
    """Full prediction for one video with warnings and per-stage timings."""
    warnings: list[str] = []
    timings: dict[str, float] = {}
    probs, duration = _predict_steps(path, bundle, duration, warnings, timings)
    t = time.perf_counter()
    segs = probs_to_segments(probs, duration, bundle.cfg, smooth_probs(probs, bundle.cfg.smooth))
    out = finalize_segments(segs, duration)
    timings["post"] = time.perf_counter() - t
    for w in warnings:
        log.warning("%s: %s", path, w)
    return VideoResult(out, duration, len(probs), warnings, timings)


def predict_segments(path: str | Path, bundle: Bundle) -> list[list[float]]:
    """Sorted, clipped, non-overlapping [start, end] pairs in seconds."""
    return predict_video(path, bundle).segments
