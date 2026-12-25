"""The submission as the scoring box would run it: `python predict.py` with no arguments next to test/ and the
committed bundle_x3/. Uses synthetic frames and embeddings only (no competition data). Local simulation, not a
verification on the real box."""

import csv
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "bundle_x3"
pytestmark = pytest.mark.skipif(not (BUNDLE / "bundle.json").exists(), reason="needs bundle_x3/")


def _site(tmp_path, vids):
    """A directory laid out like the submission repository: predict.py, bt/, slacking/, bundle_x3/, test/."""
    site = tmp_path / "site"
    site.mkdir()
    shutil.copy(ROOT / "predict.py", site / "predict.py")
    shutil.copytree(ROOT / "bt", site / "bt", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "slacking", site / "slacking", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(BUNDLE, site / "bundle_x3")
    shutil.copytree(ROOT / "models", site / "models")
    rng = np.random.default_rng(0)
    test = site / "test"
    (test / "frames").mkdir(parents=True)
    embs = {}
    for vid, n in vids.items():
        x = rng.normal(size=(n, 512)).astype(np.float32)
        for a in range(0, n, 20):                       # alternate still and changing stretches
            x[a:a + 10] = x[a]
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        embs[vid] = x.astype(np.float16)
        (test / "frames" / vid).mkdir()
        for k in range(n):
            Image.new("RGB", (448, 252), (0 if (k // 10) % 2 == 0 else 200, 30, k % 255)).save(
                test / "frames" / vid / f"{k:06d}.jpg")
    np.savez(test / "embeddings.npz", **embs)
    with open(test / "videos.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "duration", "frames"])
        for vid, n in vids.items():
            w.writerow([vid, n - 0.4, n])
    return site


def _run(site, *args, cwd=None):
    return subprocess.run([sys.executable, str(site / "predict.py"), *args], cwd=cwd or site, capture_output=True,
                          text=True, timeout=600)


def _check_csv(path, vids):
    rows = list(csv.reader(open(path)))
    assert rows[0] == ["id", "start", "end"]
    for vid, s, e in rows[1:]:
        assert vid in vids and 0 <= float(s) < float(e) <= vids[vid] - 0.4 + 1e-9
    return rows


@pytest.mark.parametrize("model", ["lgb", "x3"])
def test_predict_py_without_arguments_writes_a_valid_csv(tmp_path, model):
    if model == "x3":
        pytest.importorskip("torch")
    vids = {"v1": 70, "v2": 45, "v3": 90}
    site = _site(tmp_path, vids)
    r = _run(site, *([] if model == "x3" else ["--model", "lgb"]), cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    rows = _check_csv(site / "predictions.csv", vids)
    first = (site / "predictions.csv").read_bytes()
    assert (tmp_path / "predictions.csv").read_bytes() == first          # copy in the working directory
    assert _run(site, *([] if model == "x3" else ["--model", "lgb"]), cwd=tmp_path).returncode == 0
    assert (site / "predictions.csv").read_bytes() == first              # deterministic
    assert len(rows) >= 1


def test_lightgbm_only_run_does_not_import_torch(tmp_path):
    site = _site(tmp_path, {"v1": 40})
    code = ("import sys; sys.path.insert(0, %r); from bt import box; "
            "rc = box.main(['--model', 'lgb', '--workers', '1'], root=__import__('pathlib').Path(%r)); "
            "print(rc, 'torch' in sys.modules)" % (str(site), str(site)))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path, timeout=300)
    assert r.stdout.split() == ["0", "False"], r.stdout + r.stderr


def test_predict_py_exits_2_and_writes_nothing_when_test_inputs_are_missing(tmp_path):
    site = _site(tmp_path, {"v1": 20})
    shutil.rmtree(site / "test")
    r = _run(site, "--model", "lgb", cwd=tmp_path)
    assert r.returncode == 2 and "error:" in r.stderr
    assert not (site / "predictions.csv").exists()


def test_a_corrupt_frame_does_not_abort_the_submission(tmp_path):
    vids = {"v1": 40, "v2": 40}
    site = _site(tmp_path, vids)
    (site / "test" / "frames" / "v1" / "000012.jpg").write_bytes(b"not a jpeg")
    r = _run(site, "--model", "lgb", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    _check_csv(site / "predictions.csv", vids)
    assert "unreadable frame" in r.stderr


def test_legacy_video_interface_is_still_reachable(tmp_path):
    site = _site(tmp_path, {"v1": 20})
    r = _run(site, "--batch", str(tmp_path / "missing.json"), str(tmp_path / "o.json"), cwd=tmp_path)
    assert r.returncode == 2          # the champion's own usage error, not the box mode