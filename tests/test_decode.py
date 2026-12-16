import av
import numpy as np
import pytest

from slacking.decode import CACHE_VERSION, STAT_NAMES, decode_video, load_cache, save_cache

SI = {n: i for i, n in enumerate(STAT_NAMES)}


def make_video(path, fps=10, seconds=10, change_from=5.0, codec="mpeg4", w=320, h=180):
    """Static random image until `change_from`, fresh random noise on every frame afterwards.

    Periodic keyframes are disabled: a keyframe re-encodes the whole picture and shows up as a burst
    of tiny changes, which real videos have too but would make this ground truth ambiguous.
    """
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    c = av.open(str(path), "w")
    s = c.add_stream(codec, rate=fps)
    cc = s.codec_context
    cc.width, cc.height, cc.pix_fmt, cc.gop_size = w, h, "yuv420p", 10_000
    for i in range(fps * seconds):
        img = base if i / fps < change_from else rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        for p in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()


@pytest.fixture(scope="module")
def decoded(tmp_path_factory):
    path = tmp_path_factory.mktemp("vid") / "synthetic.mp4"
    make_video(path)
    return decode_video(path, duration=10.0), path


def test_shapes_and_alignment(decoded):
    (arrays, meta), _ = decoded
    assert arrays["gray"].shape == (20, 90, 160)
    assert arrays["rgb"].shape == (20, 36, 64, 3)
    assert arrays["stats"].shape == (20, len(STAT_NAMES))
    assert meta["n_frames"] == 100 and meta["n_decode_errors"] == 0
    assert meta["steps_without_frames"] == 0
    assert (arrays["stats"][:, SI["n_frames"]] == 5).all()  # 10 fps -> 5 frames per 0.5 s step


def test_change_detected_in_the_right_step(decoded):
    (arrays, _), _ = decoded
    mad = arrays["stats"][:, SI["mad_mean"]]
    assert mad[1:10].max() < 3.0           # static part (small codec noise only)
    assert mad[10] > 20 and mad[11:].min() > 20   # change begins exactly at t = 5.0 s (step 10)
    assert arrays["stats"][10:, SI["n_major"]].min() >= 1


def test_fine_change_statistics_separate_static_from_changing(decoded):
    (arrays, _), _ = decoded
    st = arrays["stats"]
    assert st[1:10, SI["blk_max"]].max() < st[10:, SI["blk_max"]].min()
    assert st[10:, SI["n_dup_hi"]].max() == 0


def test_cache_roundtrip_and_version_guard(decoded, tmp_path):
    (arrays, meta), _ = decoded
    path = tmp_path / "x.npz"
    size = save_cache(path, arrays, meta)
    assert size > 0 and not list(tmp_path.glob("*.tmp.npz"))
    out, m2 = load_cache(path)
    assert m2["version"] == CACHE_VERSION
    assert np.array_equal(out["gray"], arrays["gray"]) and np.allclose(out["stats"], arrays["stats"])
    with pytest.raises(ValueError):
        load_cache(path, version="other")


def test_decode_tolerates_label_duration_longer_than_video(tmp_path):
    path = tmp_path / "short.mp4"
    make_video(path, seconds=4, change_from=2.0)
    arrays, meta = decode_video(path, duration=6.0)
    assert arrays["gray"].shape[0] == 12
    # steps after the real end repeat the last thumbnail rather than being empty
    assert np.array_equal(arrays["gray"][-1], arrays["gray"][7])
    assert meta["steps_without_frames"] == 4
