"""Shared fixtures: tiny synthetic videos and a tiny model bundle built on the real feature names.

Nothing here needs competition data.  The tiny bundle is trained on a synthetic video whose second
half is noisy, so its probabilities rise where the picture starts changing; that makes the whole
decode -> features -> model -> post-processing path checkable end to end.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import av
import lightgbm as lgb
import numpy as np
import pytest

from slacking.decode import decode_video
from slacking.features import FEATURE_VERSION, build_features
from slacking.labels import n_steps
from slacking.postprocess import PostCfg

TINY_POST = PostCfg(smooth=1, high=0.5, low_ratio=0.8, gap=0.0, min_len=0.0, whole_thr=2.0)


def write_video(path, seconds=10.0, fps=10, change_from=5.0, w=160, h=90, codec="mpeg4", seed=0, frames=None):
    """Static random picture until `change_from`, fresh noise on every frame afterwards."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    c = av.open(str(path), "w")
    s = c.add_stream(codec, rate=fps)
    cc = s.codec_context
    cc.width, cc.height, cc.pix_fmt, cc.gop_size = w, h, "yuv420p", 10_000
    for i in range(frames if frames is not None else int(round(fps * seconds))):
        img = base if i / fps < change_from else rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        for p in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()
    return Path(path)


@pytest.fixture(scope="session")
def video(tmp_path_factory):
    """A 12 s video: static for 6 s, then noise (10 fps, mp4)."""
    return write_video(tmp_path_factory.mktemp("vid") / "synthetic.mp4", seconds=12, change_from=6)


@pytest.fixture(scope="session")
def tiny_bundle_dir(tmp_path_factory, video):
    d = tmp_path_factory.mktemp("bundle")
    arrays, meta = decode_video(video, 12.0)
    X, names = build_features(arrays, meta, {"duration": 12.0, "host": "", "ext": ".mp4"})
    cols = [i for i, n in enumerate(names) if n.startswith("stat_")][:30]
    y = (np.arange(len(X)) * 0.5 >= 6.0).astype(int)
    for seed in range(2):
        params = {"objective": "binary", "num_leaves": 7, "min_data_in_leaf": 2, "verbose": -1,
                  "seed": seed, "deterministic": True, "num_threads": 1}
        b = lgb.train(params, lgb.Dataset(X[:, cols], y), num_boost_round=20)
        b.save_model(str(d / f"stage1_fold{seed}.txt"))
    (d / "bundle.json").write_text(json.dumps({
        "kind": "stage1_gbdt_seed_ensemble", "feature_version": FEATURE_VERSION,
        "stage1_features": [names[i] for i in cols], "rounds": 20, "seeds": 2,
        "post_cfg": asdict(TINY_POST), "trained_on_videos": 1, "stage2": False,
    }))
    assert n_steps(12.0) == len(X)
    return d


@pytest.fixture
def bundle_copy(tiny_bundle_dir, tmp_path):
    """A private copy of the tiny bundle that a test may damage."""
    import shutil

    d = tmp_path / "bundle"
    shutil.copytree(tiny_bundle_dir, d)
    return d
