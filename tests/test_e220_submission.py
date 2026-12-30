"""The E220 candidate as the scoring box would run it: `python predict.py` with no arguments. Synthetic inputs only."""

import csv
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FILES = ("bundle.json", "pca64.npz", "prompts.npy", "me.txt", "reg1.txt", "ri.pt", "ema.pt")
VIDS = {"a": 70, "b": 45, "one": 1, "empty": 0}


@pytest.fixture
def site(tmp_path):
    pytest.importorskip("torch")
    s = tmp_path / "site"
    s.mkdir()
    for f in ("predict.py", "mr.py"):
        shutil.copy(ROOT / f, s / f)
    for d in ("bt", "slacking", "bundle_x3", "bundle_mr"):
        shutil.copytree(ROOT / d, s / d, ignore=shutil.ignore_patterns("__pycache__"))
    rng, embs = np.random.default_rng(0), {}
    for v, n in VIDS.items():
        x = rng.normal(size=(n, 512)).astype(np.float32)
        embs[v] = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float16) if n else x.astype(np.float16)
        d = s / "test" / "frames" / v
        d.mkdir(parents=True)
        for k in range(n):
            Image.new("RGB", (448, 252), (0 if (k // 10) % 2 == 0 else 200, 30, k % 255)).save(d / f"{k:06d}.jpg")
    np.savez(s / "test" / "embeddings.npz", **embs)
    with open(s / "test" / "videos.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["id", "duration"], *[[v, max(n - 0.4, 0.5)] for v, n in VIDS.items()]])
    return s


def _predict(s, *args):
    (s / "predictions.csv").unlink(missing_ok=True)
    return subprocess.run([sys.executable, "predict.py", *args], cwd=s, capture_output=True, text=True, timeout=600)


def _check_rows(s):
    rows = list(csv.reader(open(s / "predictions.csv")))
    assert rows[0] == ["id", "start", "end"]
    for v, a, b in rows[1:]:
        assert v in VIDS and 0 <= float(a) < float(b) <= max(VIDS[v] - 0.4, 0.5) + 1e-6


def test_candidate_is_the_default_and_is_deterministic(site):
    a = _predict(site)
    assert a.returncode == 0, a.stderr
    assert "candidate E220" in a.stderr
    _check_rows(site)
    first = (site / "predictions.csv").read_bytes()
    assert _predict(site).returncode == 0 and (site / "predictions.csv").read_bytes() == first


def test_x3_is_still_available_on_request(site):
    r = _predict(site, "--model", "x3")
    assert r.returncode == 0, r.stderr
    assert "candidate E220" not in r.stderr
    _check_rows(site)


@pytest.mark.parametrize("name", FILES)
def test_a_missing_bundle_file_writes_nothing_and_does_not_fall_back(site, name):
    (site / "bundle_mr" / name).unlink()
    r = _predict(site)
    assert r.returncode == 2 and "error:" in r.stderr
    assert not (site / "predictions.csv").exists()


def test_a_corrupt_frame_and_bad_embeddings_do_not_abort(site):
    (site / "test" / "frames" / "a" / "000012.jpg").write_bytes(b"not a jpeg")
    embs = dict(np.load(site / "test" / "embeddings.npz"))
    embs["b"] = embs["b"][:, :10]
    np.savez(site / "test" / "embeddings.npz", **embs)
    r = _predict(site)
    assert r.returncode == 0, r.stderr
    assert "unreadable frame" in r.stderr and "video b gets no rows" in r.stderr
    _check_rows(site)


def test_missing_test_inputs_write_nothing(site):
    shutil.rmtree(site / "test")
    r = _predict(site)
    assert r.returncode == 2 and not (site / "predictions.csv").exists()


def test_the_bundle_would_be_committed():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    for f in FILES:
        r = subprocess.run(["git", "check-ignore", "-q", f"bundle_mr/{f}"], cwd=ROOT)
        assert r.returncode == 1, f"bundle_mr/{f} is ignored by git"
