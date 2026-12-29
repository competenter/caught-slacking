"""X5b as the scoring box would run it, plus its bundle and features. Synthetic inputs, except one parity test that needs data/.
Needs timm with the DINOv2 weights in the local cache (the box has them)."""
import csv, hashlib, json, shutil, subprocess, sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from bt import box, feats_dino

ROOT = Path(__file__).resolve().parent.parent
B5, B3 = ROOT / "bundle_x5b", ROOT / "bundle_x3"
pytestmark = pytest.mark.skipif(not (B5 / "bundle.json").exists(), reason="needs bundle_x5b/")


@pytest.fixture(scope="module")
def net():
    pytest.importorskip("timm")
    try:
        return feats_dino.load_net()
    except feats_dino.DinoError as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    pytest.importorskip("torch")
    s = tmp_path_factory.mktemp("site")
    shutil.copy(ROOT / "predict.py", s)
    for d in ("bt", "slacking", "bundle_x3", "bundle_x5b", "models"):
        if (ROOT / d).is_dir():
            shutil.copytree(ROOT / d, s / d, ignore=shutil.ignore_patterns("__pycache__"))
    rng, embs = np.random.default_rng(0), {}
    vids = {"a": 40, "one": 1, "empty": 0, "nofolder": 12, "badframe": 25, "short": 30}
    for v, n in vids.items():
        x = rng.normal(size=(n, 512)).astype(np.float32)
        embs[v] = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float16) if n else x.astype(np.float16)
        if v == "nofolder":
            continue
        d = s / "test" / "frames" / v
        d.mkdir(parents=True)
        for k in range(n - 10 if v == "short" else n):  # `short` has fewer frames than rows
            Image.fromarray(rng.integers(0, 255, (252, 448, 3), np.uint8) if k % 7 == 0 else np.full((252, 448, 3), k * 5 % 255, np.uint8)).save(d / f"{k:06d}.jpg")
    (s / "test" / "frames" / "badframe" / "000003.jpg").write_bytes(b"not a jpeg")
    np.savez(s / "test" / "embeddings.npz", **embs)
    with open(s / "test" / "videos.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["id", "duration", "frames"], *[[v, max(n - 0.4, 0.5), n] for v, n in vids.items()]])
    return s, vids


def _predict(s, *args):
    (s / "predictions.csv").unlink(missing_ok=True)
    return subprocess.run([sys.executable, "predict.py", *args], cwd=s, capture_output=True, text=True, timeout=300)


def _rows(s, vids):
    rows = list(csv.reader(open(s / "predictions.csv")))
    assert rows[0] == ["id", "start", "end"]
    last = {}
    for v, a, b in rows[1:]:
        a, b = float(a), float(b)
        assert v in vids and np.isfinite([a, b]).all() and last.get(v, 0) <= a < b <= max(vids[v] - 0.4, 0.5) + 1e-6
        last[v] = b
    return rows[1:]


def test_x5b_runs_when_asked_for_and_handles_odd_videos(site, net):
    s, vids = site
    r = _predict(s, "--model", "x5b")
    assert r.returncode == 0, r.stderr
    assert "model x5b: 6 videos" in r.stderr and " 0 skipped" in r.stderr
    _rows(s, vids)


def test_x3_is_the_default_with_or_without_the_x5b_folder(site):
    s, vids = site
    a = _predict(s, "--model", "x3")
    assert a.returncode == 0 and "model x3:" in a.stderr
    want = (s / "predictions.csv").read_bytes()
    c = _predict(s)
    assert c.returncode == 0 and "model x3:" in c.stderr and (s / "predictions.csv").read_bytes() == want
    (s / "bundle_x5b").rename(s / "off")
    try:
        b = _predict(s)
    finally:
        (s / "off").rename(s / "bundle_x5b")
    assert b.returncode == 0 and "model x3:" in b.stderr and (s / "predictions.csv").read_bytes() == want


def test_other_weights_are_refused_and_nothing_is_written(site, net):
    s, _ = site
    f = s / "bundle_x5b" / "dino_probe.npy"
    good = f.read_bytes()
    np.save(f, np.load(f) * 1.05)
    try:
        r = _predict(s, "--model", "x5b")
    finally:
        f.write_bytes(good)
    assert r.returncode == 2 and "other values than in training" in r.stderr and not (s / "predictions.csv").exists()


def test_bundle_has_six_equal_members_and_the_shipped_x3_files():
    b = json.loads((B5 / "bundle.json").read_text())
    share = [c["weight"] / len(c["files"]) for c in b["components"] for _ in c["files"]]
    assert share == [1.0] * 6
    assert all(hashlib.sha256((B3 / f).read_bytes()).hexdigest() == h for f, h in b["x3_files"].items())
    assert b["feature_names"][297:] == feats_dino.names() and len(b["feature_names"]) == 470
    assert np.load(B5 / "dino_pca.npy").shape == (114, 384)


def test_bundle_and_model_must_agree():
    with pytest.raises(box.BoxInputError):
        box.load_bundle(B3, "x5b")
    with pytest.raises(box.BoxInputError):
        box.load_bundle(B5, "x3")


def test_feature_code_equals_the_training_code():
    train = pytest.importorskip("x5.feats_dino")
    c = np.random.default_rng(1).random((50, 299)) ** 6
    a, b = feats_dino.change_features(c), train.video_features(c)
    assert a[1] == b[1] and np.array_equal(a[0], b[0], equal_nan=True)


def test_token_features_equal_the_stored_training_features():
    D, F = ROOT / "data" / "x5" / "dino", ROOT / "data" / "bt" / "feats_dino.npz"
    if not F.exists() or not D.exists():
        pytest.skip("needs the training feature files")
    from bt import core
    X, off, lens = np.load(F)["X"], core.offsets(), core.lengths()
    pca = box.load_bundle(B5, "x5b")["_dino"]
    for v in np.flatnonzero((core.video_fold(0) != core.LOCKBOX) & (lens > 3))[:200:40]:
        a, b = off[v], off[v + 1]
        t = [np.load(D / f"{n}.npy", mmap_mode="r")[a:b] for n in ("cls", "chg", "cmap")]
        np.testing.assert_allclose(feats_dino.token_features(*t, pca), X[a:b], rtol=1e-4, atol=1e-4)


def test_each_video_gets_its_own_features_whatever_finishes_first(site, net):
    s, vids = site
    pca = box.load_bundle(B5, "x5b")["_dino"]
    jobs = [(str(s / "test" / "frames" / v), vids[v]) for v in ("one", "a", "empty", "short")]
    got = feats_dino.run(jobs, pca, feats_dino.probe(net), workers=2)
    assert got[2] is None
    for k in (0, 1, 3):
        want = feats_dino.token_features(*feats_dino.video_tokens(net, Path(jobs[k][0]), jobs[k][1]), pca)
        np.testing.assert_allclose(got[k], want, rtol=1e-3, atol=1e-3)
