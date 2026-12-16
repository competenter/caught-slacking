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

import hashlib
import json
import logging
import math
import time
from functools import lru_cache
from dataclasses import dataclass, field
from pathlib import Path

import av
import lightgbm as lgb
import numpy as np

from .decode import STAT_NAMES, decode_video
from .features import FEATURE_VERSION, build_features
from .labels import n_steps
from .metric import clean_segments
from .postprocess import PostCfg, probs_to_segments, smooth_probs
from .stacking import stage2_matrix, video_table

log = logging.getLogger("slacking.inference")

_PROB_TOLERANCE = 1e-6  # LightGBM outputs may differ from [0, 1] by float rounding only
# Safety limit, not a competition rule: the longest training video is 1420 s and peak memory grows by about
# 1.3 GB per 1000 s of video, so a header claiming many hours would exhaust memory long before it finished.
MAX_DURATION_S = 7200.0
MIN_TRUNCATION_GAP_S = 10.0  # frames ending this long (and 5%) before the stated duration trigger a warning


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


def _check_number(name: str, v, lo: float, hi: float = math.inf, *, lo_open: bool = False) -> None:
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if ok:
        ok = (v > lo if lo_open else v >= lo) and v <= hi
    if not ok:
        raise ModelError(f"post_cfg.{name} = {v!r} is not a finite number in {'(' if lo_open else '['}{lo}, {hi}]")


def _validate_post_cfg(cfg) -> PostCfg:
    """Build the post-processing configuration, rejecting wrong types and out-of-range values."""
    if not isinstance(cfg, dict):
        raise ModelError("post_cfg must be a JSON object")
    try:
        post = PostCfg(**cfg)
    except TypeError as exc:
        raise ModelError(f"post_cfg does not match PostCfg: {exc}") from exc
    if isinstance(post.smooth, bool) or not isinstance(post.smooth, int) or post.smooth < 1:
        raise ModelError(f"post_cfg.smooth = {post.smooth!r} must be an integer >= 1")
    _check_number("high", post.high, 0.0, 1.0, lo_open=True)
    _check_number("low_ratio", post.low_ratio, 0.0, 1.0, lo_open=True)
    _check_number("gap", post.gap, 0.0)
    _check_number("min_len", post.min_len, 0.0)
    _check_number("start_shift", post.start_shift, -math.inf)
    _check_number("end_shift", post.end_shift, -math.inf)
    _check_number("whole_thr", post.whole_thr, 0.0, lo_open=True)
    return post


@lru_cache(maxsize=1)
def known_feature_names() -> frozenset[str]:
    """Names of every feature this code produces (found by running it on one blank step)."""
    arrays = {"gray": np.zeros((1, 90, 160), np.uint8), "rgb": np.zeros((1, 36, 64, 3), np.uint8),
              "stats": np.zeros((1, len(STAT_NAMES)), np.float32)}
    meta = {"avg_fps": 10.0, "width": 160, "height": 90, "n_frames": 1}
    return frozenset(build_features(arrays, meta, {"duration": 0.5, "host": "", "ext": ".mp4"})[1])


def _verify_manifest(d: Path) -> None:
    """If the bundle directory has a MANIFEST.sha256, every model file must match it exactly."""
    manifest = d / "MANIFEST.sha256"
    if not manifest.is_file():
        return
    listed: dict[str, str] = {}
    try:
        for line in manifest.read_text().splitlines():
            if line.strip():
                digest, name = line.split(None, 1)
                name = name.strip().lstrip("*")
                if len(digest) != 64 or "/" in name or name in ("", ".", ".."):
                    raise ValueError(line)
                listed[name] = digest
    except (OSError, ValueError) as exc:
        raise ModelError(f"{manifest}: unreadable or malformed ({exc})") from exc
    for name, digest in listed.items():
        f = d / name
        if not f.is_file():
            raise ModelError(f"{f}: listed in MANIFEST.sha256 but missing")
        if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise ModelError(f"{f}: does not match MANIFEST.sha256 (changed after the manifest was written)")
    extra = sorted(({p.name for p in d.glob("*.txt")} | {"bundle.json"}) - set(listed))
    if extra:
        raise ModelError(f"{d}: files not listed in MANIFEST.sha256: {extra}")


def _check_stage2(bundle: "Bundle") -> None:
    """Names and widths of the video-level and stage-2 models must match what this code feeds them."""
    meta, known = bundle.meta, known_feature_names()
    for key in _STAGE2_META:
        names = meta[key]
        if not (isinstance(names, list) and names and all(isinstance(n, str) for n in names)):
            raise ModelError(f"{key} must be a non-empty list of names")
        unknown = [n for n in names if n not in known]
        if unknown:
            raise ModelError(f"{key} names features this code does not produce, e.g. {unknown[:3]}")
    p, steps = np.full(8, 0.5, np.float32), 8
    orig = meta["stage2_orig_features"]
    width2 = stage2_matrix(p, 0.0, np.zeros((steps, len(orig)), np.float32), orig, 4.0)[0].shape[1]
    for i, b in enumerate(bundle.stage2):
        if b.num_feature() != width2:
            raise ModelError(f"stage-2 model {i} expects {b.num_feature()} features, this code builds {width2}")
    vf = meta["video_features"]
    widthv = video_table([p], [np.zeros((steps, len(vf)), np.float32)], vf, [4.0])[0].shape[1]
    for i, b in enumerate(bundle.video):
        if b.num_feature() != widthv:
            raise ModelError(f"video model {i} expects {b.num_feature()} features, this code builds {widthv}")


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
    _validate_post_cfg(meta["post_cfg"])
    unknown = [n for n in names if n not in known_feature_names()]
    if unknown:
        raise ModelError(f"bundle needs {len(unknown)} features this code does not produce, e.g. {unknown[:3]}")
    _verify_manifest(d)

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
    if expected is not None and not (isinstance(expected, int) and not isinstance(expected, bool)):
        raise ModelError(f"seeds must be an integer, got {expected!r}")
    if expected is not None and expected != len(bundle.stage1):
        raise ModelError(f"bundle lists {expected} models but {len(bundle.stage1)} stage-1 files were found")
    for i, b in enumerate(bundle.stage1):
        if b.num_feature() != len(names):
            raise ModelError(f"stage-1 model {i} expects {b.num_feature()} features, bundle lists {len(names)}")
    if meta.get("stage2"):
        absent = [k for k in _STAGE2_META if k not in meta]
        if absent or not bundle.stage2:
            raise ModelError(f"bundle declares stage 2 but lacks {absent or 'stage2_fold*.txt files'}")
        _check_stage2(bundle)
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
    if duration > MAX_DURATION_S:
        raise InputError(f"{p}: duration {duration:.0f} s exceeds the supported maximum of {MAX_DURATION_S:.0f} s")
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
    tail = duration - meta["last_time"]
    if tail > max(MIN_TRUNCATION_GAP_S, 0.05 * duration):
        warnings.append(
            f"video data ends at {meta['last_time']:.1f} s but the duration is {duration:.1f} s; the last "
            f"{tail:.0f} s are filled from the final frame (truncated file?)"
        )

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
