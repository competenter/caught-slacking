import numpy as np
import pytest

from slacking.decode import decode_video
from slacking.features import build_features, roll_max, roll_mean, run_lengths, time_since_until

from test_decode import make_video


@pytest.fixture(scope="module")
def feats(tmp_path_factory):
    path = tmp_path_factory.mktemp("vid") / "synthetic.mp4"
    make_video(path, seconds=20, change_from=10.0)
    arrays, meta = decode_video(path, duration=20.0)
    info = {"duration": 20.0, "host": "https://lookout.example/x.mp4", "ext": ".mp4"}
    X, names = build_features(arrays, meta, info)
    return X, names


def test_feature_matrix_is_finite_and_named_uniquely(feats):
    X, names = feats
    assert X.shape == (40, len(names)) and X.dtype == np.float32
    assert np.isfinite(X).all()
    assert len(set(names)) == len(names)


def test_no_identifier_features(feats):
    _, names = feats
    assert not any(("person" in n) or n.endswith("_id") or n == "id" for n in names)


def test_stillness_run_features_track_the_static_part(feats):
    X, names = feats
    col = {n: X[:, i] for i, n in enumerate(names)}
    run = col["run_still_a_len"]
    assert run[2:18].min() > 5.0 and run[25:].max() == 0.0     # static for the first ~10 s only
    assert col["run_major_since"][30] < col["run_major_since"][5]
    assert col["pos_t"].tolist() == [0.5 * i for i in range(40)]


def test_run_lengths_helper():
    flag = np.array([0, 1, 1, 1, 0, 1], bool)
    length, since, until = run_lengths(flag)
    assert length.tolist() == [0, 1.5, 1.5, 1.5, 0, 0.5]
    assert since.tolist() == [0, 0, 0.5, 1.0, 0, 0]
    assert until.tolist() == [0, 1.0, 0.5, 0, 0, 0]


def test_time_since_until_helper():
    event = np.array([0, 1, 0, 0, 1, 0], bool)
    since, until = time_since_until(event)
    assert since[2] == 0.5 and since[0] == 600.0 and until[2] == 1.0 and until[5] == 600.0


def test_rolling_helpers_respect_edges():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert roll_mean(x, 1, 1).tolist() == pytest.approx([1.5, 2.0, 3.0, 3.5])
    assert roll_mean(x, 1, 0).tolist() == pytest.approx([1.0, 1.5, 2.5, 3.5])
    assert roll_max(x, 0, 1).tolist() == [2.0, 3.0, 4.0, 4.0]


def _four_screens(T, seed, noise):
    """T steps cycling through 4 fixed pictures; `noise` jitters every 7th step (so clusters are not exact)."""
    rng = np.random.default_rng(seed)
    pics = rng.integers(0, 255, (4, 36, 64, 3), dtype=np.uint8)
    rgb = pics[np.repeat(np.arange(4), T // 4 + 1)[:T]].copy()
    if noise:
        rgb[::7] = np.clip(rgb[::7].astype(int) + rng.integers(-3, 4, rgb[::7].shape), 0, 255).astype(np.uint8)
    return rgb


@pytest.mark.parametrize("T,seed,noise", [(600, 0, False), (1500, 1, False), (1500, 0, True), (2800, 2, True)])
def test_cluster_features_do_not_depend_on_the_thread_count(T, seed, noise):
    """PCA/KMeans sums depend on the thread count; before the fix these inputs gave dist_dom differences of up to
    1e6 (near-static pictures make the scale ~1e-6) and, for (1500, 0, True), a different cluster label."""
    from threadpoolctl import threadpool_limits

    from slacking.features import _cluster_features

    rgb = _four_screens(T, seed, noise)
    with threadpool_limits(limits=1):
        one = _cluster_features(rgb)
    with threadpool_limits(limits=4):
        four = _cluster_features(rgb)
    for key in one:
        assert np.array_equal(one[key], four[key]), key


def test_the_thread_limit_is_never_entered_by_two_python_threads_at_once(monkeypatch):
    """threadpool_limits is process-wide: overlapping use could leave the process stuck at one thread."""
    import contextlib
    import threading
    import time

    from slacking import features

    state = {"inside": 0, "max_inside": 0}

    @contextlib.contextmanager
    def slow_limits(limits):
        state["inside"] += 1
        state["max_inside"] = max(state["max_inside"], state["inside"])
        time.sleep(0.05)  # long enough that unserialised threads are certain to overlap
        try:
            yield
        finally:
            state["inside"] -= 1

    monkeypatch.setattr(features, "threadpool_limits", slow_limits)
    rgb = _four_screens(60, 0, True)
    threads = [threading.Thread(target=features._cluster_features, args=(rgb,)) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert state["max_inside"] == 1


def test_grey_level_entropy_is_exact_across_the_internal_blocks_of_steps():
    """The histogram is counted in blocks of 256 steps to bound memory; 600 steps cross two block boundaries."""
    from slacking.decode import STAT_NAMES

    rng = np.random.default_rng(3)
    T = 600
    gray = rng.integers(0, 256, (T, 90, 160), dtype=np.uint8)
    gray[100:300] = 17                      # constant steps: all pixels in one bin, entropy exactly 0
    arrays = {"gray": gray, "rgb": rng.integers(0, 256, (T, 36, 64, 3), dtype=np.uint8),
              "stats": np.zeros((T, len(STAT_NAMES)), np.float32)}
    meta = {"avg_fps": 10.0, "width": 160, "height": 90, "n_frames": T}
    X, names = build_features(arrays, meta, {"duration": T * 0.5, "host": "", "ext": ".mp4"})
    expected = np.empty(T)
    for t in range(T):
        p = np.bincount((gray[t] // 16).ravel(), minlength=16) / (90 * 160)
        expected[t] = -(p * np.log(np.maximum(p, 1e-12))).sum()
    got = X[:, names.index("app_entropy")]
    assert np.array_equal(got, expected.astype(np.float32))
    assert (got[100:300] == 0).all() and (got[:100] > 2.7).all()


def test_concurrent_feature_building_matches_serial_and_leaves_thread_limits_unchanged():
    import threading

    from threadpoolctl import threadpool_info

    from slacking.features import _cluster_features

    def limits():
        return sorted((i["internal_api"], i["num_threads"]) for i in threadpool_info())

    rgb = _four_screens(1500, 0, True)
    before = limits()
    serial = _cluster_features(rgb)
    results = []
    threads = [threading.Thread(target=lambda: results.append(_cluster_features(rgb))) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(results) == 4
    for r in results:
        assert all(np.array_equal(r[k], serial[k]) for k in serial)
    assert limits() == before
