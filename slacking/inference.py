"""Offline inference: video file -> unfocused intervals, from a model bundle in `models/`.

The same decode, feature and stacking code as training is used, so features cannot drift between
training and prediction.  A bundle directory holds `bundle.json` and LightGBM text models:

  stage1_fold*.txt   fold models whose average is the stage-1 probability
  video_fold*.txt    (optional) video-level models
  stage2_fold*.txt   (optional) auto-context models

No network access is needed or attempted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import av
import lightgbm as lgb
import numpy as np

from .decode import decode_video
from .features import build_features
from .labels import STEP, n_steps
from .postprocess import PostCfg, probs_to_segments, smooth_probs
from .stacking import stage2_matrix, video_table


@dataclass
class Bundle:
    meta: dict
    stage1: list[lgb.Booster]
    video: list[lgb.Booster] = field(default_factory=list)
    stage2: list[lgb.Booster] = field(default_factory=list)

    @property
    def cfg(self) -> PostCfg:
        return PostCfg(**self.meta["post_cfg"])


def load_bundle(model_dir: str | Path) -> Bundle:
    d = Path(model_dir)
    meta = json.loads((d / "bundle.json").read_text())

    def boosters(prefix: str) -> list[lgb.Booster]:
        return [lgb.Booster(model_file=str(f)) for f in sorted(d.glob(f"{prefix}*.txt"))]

    return Bundle(meta, boosters("stage1_fold"), boosters("video_fold"), boosters("stage2_fold"))


def probe_duration(path: str | Path) -> float:
    """Video duration in seconds: container value, else the last packet timestamp."""
    with av.open(str(path)) as c:
        if c.duration:
            return float(c.duration / 1e6)
        s = c.streams.video[0]
        last = 0.0
        for pkt in c.demux(s):
            if pkt.pts is not None:
                last = max(last, float((pkt.pts + (pkt.duration or 0)) * s.time_base))
        return last


def step_probabilities(path: str | Path, bundle: Bundle, duration: float | None = None) -> tuple[np.ndarray, float]:
    """Per-step probability of being unfocused for one video (stage 1, optionally refined by stage 2)."""
    duration = duration or probe_duration(path)
    arrays, meta = decode_video(path, duration)
    info = {"duration": duration, "host": "", "ext": Path(path).suffix.lower()}
    X, names = build_features(arrays, meta, info)
    col = {n: i for i, n in enumerate(names)}
    s1_cols = [col[n] for n in bundle.meta["stage1_features"]]
    p1 = np.mean([b.predict(X[:, s1_cols]) for b in bundle.stage1], axis=0).astype(np.float32)
    if not bundle.stage2:
        return p1, duration
    vid_cols = [col[n] for n in bundle.meta["video_features"]]
    video_pred = 0.0
    if bundle.video:
        table, _ = video_table([p1], [X[:, vid_cols]], bundle.meta["video_features"], [duration])
        video_pred = float(np.mean([b.predict(table)[0] for b in bundle.video]))
    orig_names = bundle.meta["stage2_orig_features"]
    M, _ = stage2_matrix(p1, video_pred, X[:, [col[n] for n in orig_names]], orig_names, duration)
    p2 = np.mean([b.predict(M) for b in bundle.stage2], axis=0).astype(np.float32)
    return p2, duration


def predict_segments(path: str | Path, bundle: Bundle) -> list[list[float]]:
    """Sorted, clipped, non-overlapping [start, end] pairs in seconds."""
    probs, duration = step_probabilities(path, bundle)
    assert len(probs) == n_steps(duration)
    segs = probs_to_segments(probs, duration, bundle.cfg, smooth_probs(probs, bundle.cfg.smooth))
    return [[round(float(s), 3), round(float(e), 3)] for s, e in segs]
