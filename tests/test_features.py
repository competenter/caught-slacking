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
