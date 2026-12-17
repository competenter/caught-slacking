"""Stage 12 hardening: bundle validation, resource guards, worker crashes, cancellation and odd inputs.

Everything uses synthetic videos and a tiny synthetic bundle.  Process-level behaviour (crashes, signals)
is checked by running predict.py as a real subprocess with a watchdog, so a regression shows up as a failed
test and not as a test run that never ends.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest

from slacking import inference
from slacking.inference import InputError, ModelError, load_bundle, predict_video
from slacking.stacking import stage2_matrix, video_table

from conftest import write_video

ROOT = Path(__file__).resolve().parent.parent


# ---- post-processing configuration is validated when the bundle loads -------------------------------

def _edit_meta(d: Path, fn) -> None:
    meta = json.loads((d / "bundle.json").read_text())
    fn(meta)
    (d / "bundle.json").write_text(json.dumps(meta))


@pytest.mark.parametrize("key,value", [
    ("smooth", "3"), ("smooth", 0), ("smooth", 2.5), ("smooth", True),
    ("high", 7.0), ("high", 0.0), ("high", float("nan")), ("high", "0.3"),
    ("low_ratio", 0.0), ("low_ratio", 1.5),
    ("gap", -1.0), ("min_len", -0.5), ("gap", float("inf")),
    ("start_shift", float("nan")), ("end_shift", "1"),
    ("whole_thr", 0.0), ("whole_thr", None),
])
def test_unusable_post_cfg_is_refused_at_load(bundle_copy, key, value):
    _edit_meta(bundle_copy, lambda m: m["post_cfg"].__setitem__(key, value))
    with pytest.raises(ModelError, match="post_cfg"):
        load_bundle(bundle_copy)


def test_post_cfg_must_be_an_object(bundle_copy):
    _edit_meta(bundle_copy, lambda m: m.__setitem__("post_cfg", [1, 2]))
    with pytest.raises(ModelError, match="post_cfg"):
        load_bundle(bundle_copy)


def test_seeds_must_be_an_integer(bundle_copy):
    _edit_meta(bundle_copy, lambda m: m.__setitem__("seeds", "2"))
    with pytest.raises(ModelError, match="seeds"):
        load_bundle(bundle_copy)


def test_unknown_stage1_feature_is_refused_at_load(bundle_copy):
    _edit_meta(bundle_copy, lambda m: m["stage1_features"].__setitem__(0, "stat_does_not_exist"))
    with pytest.raises(ModelError, match="does not produce"):
        load_bundle(bundle_copy)


def test_known_feature_names_cover_the_champion():
    champion = json.loads((ROOT / "models" / "bundle.json").read_text())["stage1_features"]
    assert set(champion) <= inference.known_feature_names()


# ---- stage 2 and video-level models ------------------------------------------------------------------

ORIG = ["stat_n_frames", "stat_mad_mean"]
VIDEO = ["stat_n_frames", "stat_mad_mean", "stat_blk_mean"]


def _widths() -> tuple[int, int]:
    p = np.full(8, 0.5, np.float32)
    w2 = stage2_matrix(p, 0.0, np.zeros((8, len(ORIG)), np.float32), ORIG, 4.0)[0].shape[1]
    wv = video_table([p], [np.zeros((8, len(VIDEO)), np.float32)], VIDEO, [4.0])[0].shape[1]
    return w2, wv


def _train(path: Path, width: int, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    X, y = rng.random((60, width)), (rng.random(60) > 0.5).astype(int)
    params = {"objective": "binary", "num_leaves": 4, "min_data_in_leaf": 2, "verbose": -1, "num_threads": 1}
    lgb.train(params, lgb.Dataset(X, y), 5).save_model(str(path))


@pytest.fixture
def stage2_bundle(bundle_copy):
    w2, wv = _widths()
    _train(bundle_copy / "stage2_fold0.txt", w2)
    _train(bundle_copy / "video_fold0.txt", wv)
    _edit_meta(bundle_copy, lambda m: m.update(stage2=True, video_features=VIDEO, stage2_orig_features=ORIG))
    return bundle_copy


def test_valid_stage2_bundle_loads_and_predicts_end_to_end(stage2_bundle, video):
    res = predict_video(video, load_bundle(stage2_bundle))
    assert res.n_steps == 24 and res.duration == 12.0
    for s, e in res.segments:
        assert 0 <= s < e <= 12.0


def test_stage2_model_with_wrong_width_is_refused_at_load(stage2_bundle):
    _train(stage2_bundle / "stage2_fold0.txt", _widths()[0] + 1)
    with pytest.raises(ModelError, match="stage-2 model 0 expects"):
        load_bundle(stage2_bundle)


def test_video_model_with_wrong_width_is_refused_at_load(stage2_bundle):
    _train(stage2_bundle / "video_fold0.txt", _widths()[1] - 1)
    with pytest.raises(ModelError, match="video model 0 expects"):
        load_bundle(stage2_bundle)


@pytest.mark.parametrize("key", ["video_features", "stage2_orig_features"])
def test_stage2_unknown_feature_names_are_refused_at_load(stage2_bundle, key):
    _edit_meta(stage2_bundle, lambda m: m[key].__setitem__(0, "nope"))
    with pytest.raises(ModelError, match="does not produce"):
        load_bundle(stage2_bundle)


@pytest.mark.parametrize("key", ["video_features", "stage2_orig_features"])
def test_stage2_feature_lists_must_be_non_empty_name_lists(stage2_bundle, key):
    _edit_meta(stage2_bundle, lambda m: m.__setitem__(key, []))
    with pytest.raises(ModelError, match=key):
        load_bundle(stage2_bundle)


# ---- manifest integrity ------------------------------------------------------------------------------

def _write_manifest(d: Path) -> None:
    names = ["bundle.json"] + sorted(p.name for p in d.glob("*.txt"))
    (d / "MANIFEST.sha256").write_text(
        "".join(f"{hashlib.sha256((d / n).read_bytes()).hexdigest()}  {n}\n" for n in names))


def test_matching_manifest_is_accepted(bundle_copy):
    _write_manifest(bundle_copy)
    load_bundle(bundle_copy)


def test_modified_bundle_json_is_detected_by_the_manifest(bundle_copy):
    _write_manifest(bundle_copy)
    _edit_meta(bundle_copy, lambda m: m["stage1_features"].reverse())  # silently wrong without a manifest
    with pytest.raises(ModelError, match="does not match MANIFEST"):
        load_bundle(bundle_copy)


def test_modified_model_file_is_detected_by_the_manifest(bundle_copy):
    _write_manifest(bundle_copy)
    f = bundle_copy / "stage1_fold0.txt"
    f.write_text(f.read_text() + "\n")
    with pytest.raises(ModelError, match="does not match MANIFEST"):
        load_bundle(bundle_copy)


def test_unlisted_and_missing_model_files_are_detected_by_the_manifest(bundle_copy):
    _write_manifest(bundle_copy)
    shutil.copy(bundle_copy / "stage1_fold0.txt", bundle_copy / "stage1_fold9.txt")
    with pytest.raises(ModelError, match="not listed"):
        load_bundle(bundle_copy)
    (bundle_copy / "stage1_fold9.txt").unlink()
    (bundle_copy / "stage1_fold1.txt").unlink()
    with pytest.raises(ModelError, match="missing"):
        load_bundle(bundle_copy)


@pytest.mark.parametrize("text", ["garbage\n", "abc  stage1_fold0.txt\n", f"{'0' * 64}  ../escape.txt\n"])
def test_malformed_manifest_is_a_model_error(bundle_copy, text):
    (bundle_copy / "MANIFEST.sha256").write_text(text)
    with pytest.raises(ModelError, match="MANIFEST"):
        load_bundle(bundle_copy)


# ---- resource guard -----------------------------------------------------------------------------------

def test_absurd_explicit_duration_is_refused_before_any_allocation(tiny_bundle_dir, video):
    started = time.perf_counter()
    with pytest.raises(InputError, match="exceeds the supported maximum"):
        predict_video(video, load_bundle(tiny_bundle_dir), duration=1e12)
    assert time.perf_counter() - started < 5


def test_container_claiming_too_long_a_duration_is_refused(tiny_bundle_dir, video, monkeypatch):
    monkeypatch.setattr(inference, "MAX_DURATION_S", 5.0)  # the 12 s fixture now counts as too long
    with pytest.raises(InputError, match="exceeds the supported maximum of 5 s"):
        predict_video(video, load_bundle(tiny_bundle_dir))


def test_the_longest_real_video_is_far_below_the_limit():
    assert 1420 * 4 < inference.MAX_DURATION_S


# ---- unusual but valid videos produce valid output -----------------------------------------------------

def _assert_valid(res, duration=None):
    last = 0.0
    for s, e in res.segments:
        assert math.isfinite(s) and math.isfinite(e)
        assert last <= s < e <= res.duration + 1e-9
        last = e
    if duration is not None:
        assert res.duration == pytest.approx(duration, abs=0.05)


@pytest.mark.parametrize("name,kw", [
    ("fps1", dict(seconds=12, fps=1, change_from=6)),
    ("fps120", dict(seconds=3, fps=120, change_from=1.5)),
    ("res_2x2", dict(seconds=4, fps=10, w=2, h=2)),
    ("res_wide", dict(seconds=4, fps=10, w=640, h=32)),
    ("res_tall", dict(seconds=4, fps=10, w=32, h=640)),
    ("res_1080p", dict(seconds=2, fps=5, w=1920, h=1080)),
    ("one_frame", dict(seconds=0.1, fps=10, frames=1)),
    ("webm", dict(seconds=6, fps=10, codec="libvpx-vp9")),
])
def test_unusual_videos_give_valid_finite_output(tmp_path, tiny_bundle_dir, name, kw):
    path = write_video(tmp_path / (name + (".webm" if kw.get("codec") else ".mp4")), **kw)
    _assert_valid(predict_video(path, load_bundle(tiny_bundle_dir)))


def test_features_are_finite_for_degenerate_pictures(tmp_path):
    from slacking.decode import decode_video
    from slacking.features import build_features

    for name, kw in {"tiny": dict(seconds=4, w=2, h=2), "static": dict(seconds=14, change_from=99),
                     "noise": dict(seconds=14, change_from=0)}.items():
        path = write_video(tmp_path / f"{name}.mp4", **kw)
        arrays, meta = decode_video(path, 14.0 if name != "tiny" else 4.0)
        X, _ = build_features(arrays, meta, {"duration": 14.0 if name != "tiny" else 4.0, "host": "", "ext": ".mp4"})
        assert np.isfinite(X).all(), name


def test_repeated_predictions_are_identical(tiny_bundle_dir, video):
    bundle = load_bundle(tiny_bundle_dir)
    results = [predict_video(video, bundle).segments for _ in range(3)]
    assert results[0] == results[1] == results[2]


def test_a_corrupted_middle_is_survivable_and_reported(tmp_path, tiny_bundle_dir, video):
    data = bytearray(video.read_bytes())
    mid = len(data) // 2
    data[mid:mid + 2000] = os.urandom(2000)
    bad = tmp_path / "damaged.mp4"
    bad.write_bytes(bytes(data))
    try:
        res = predict_video(bad, load_bundle(tiny_bundle_dir))
    except InputError:
        return  # refusing a damaged file with a clear error is also acceptable
    _assert_valid(res)


# ---- process-level behaviour: run predict.py for real ----------------------------------------------------

@pytest.fixture
def inject(tmp_path, monkeypatch):
    """Spawned workers import this sitecustomize, which kills or stalls them on files named crash*/hang*."""
    d = tmp_path / "inject"
    d.mkdir()
    (d / "sitecustomize.py").write_text(
        "import os, sys, time\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import slacking.inference as inf\n"
        "_orig = inf.predict_video\n"
        "def patched(path, bundle, duration=None):\n"
        "    n = os.path.basename(str(path))\n"
        "    if n.startswith('crash'): os._exit(139)\n"
        "    if n.startswith('hang'):\n"
        f"        open(os.path.join({str(d)!r}, 'hanging_%d' % os.getpid()), 'w').close()  # readiness marker\n"
        "        time.sleep(10000)\n"
        "    return _orig(path, bundle, duration)\n"
        "inf.predict_video = patched\n")
    monkeypatch.setenv("PYTHONPATH", f"{d}{os.pathsep}{ROOT}")
    return d


@pytest.fixture
def clips(tmp_path, video):
    out = {}
    for name in ("good_a", "good_b", "good_c", "crash_1", "hang_1"):
        out[name] = tmp_path / f"{name}.mp4"
        shutil.copy(video, out[name])
    return out


def _cli(tmp_path, jobs, models, *extra, timeout=120):
    src, dst = tmp_path / "jobs.json", tmp_path / "out.json"
    src.write_text(json.dumps([str(j) for j in jobs]))
    dst.unlink(missing_ok=True)
    proc = subprocess.run([sys.executable, str(ROOT / "predict.py"), "--batch", str(src), str(dst), "--models",
                           str(models), *extra], capture_output=True, text=True, timeout=timeout)
    return proc, (json.loads(dst.read_text()) if dst.exists() else None)


def test_a_worker_crash_fails_only_its_own_video(tmp_path, tiny_bundle_dir, clips, inject):
    jobs = [clips["good_a"], clips["crash_1"], clips["good_b"], clips["crash_1"], clips["good_c"]]
    proc, out = _cli(tmp_path, jobs, tiny_bundle_dir, "--workers", "2", "--max-failure-rate", "0.5")
    assert proc.returncode == 0, proc.stderr
    assert [o["id"] for o in out] == [str(j) for j in jobs]
    assert [o.get("error", {}).get("category") for o in out] == [None, "worker_crash", None, "worker_crash", None]
    assert "signal SIGSEGV" in out[1]["error"]["message"] or "exit code 139" in out[1]["error"]["message"]
    assert out[1]["segments"] == []
    assert out[0]["segments"] == out[2]["segments"] == out[4]["segments"] != []
    assert "2 failed" in proc.stderr


def test_a_crash_that_fails_most_of_the_batch_is_not_a_success(tmp_path, tiny_bundle_dir, clips, inject):
    proc, out = _cli(tmp_path, [clips["crash_1"], clips["crash_1"], clips["good_a"]], tiny_bundle_dir, "--workers", "2")
    assert proc.returncode == 3 and out is not None
    assert sum("error" in o for o in out) == 2


def test_per_video_timeout_stops_a_stalled_worker(tmp_path, tiny_bundle_dir, clips, inject):
    proc, out = _cli(tmp_path, [clips["hang_1"], clips["good_a"]], tiny_bundle_dir, "--workers", "2",
                     "--video-timeout", "3", "--max-failure-rate", "0.5")
    assert proc.returncode == 0, proc.stderr
    assert out[0]["error"]["category"] == "timeout" and "error" not in out[1]


def _children_of(pid):
    """Direct children of a process: `pgrep -P` where it exists, else /proc (minimal Linux images have no procps)."""
    if shutil.which("pgrep"):
        return [int(x) for x in subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()]
    kids = []
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                stat = Path(f"/proc/{entry}/stat").read_text()
            except OSError:  # the process ended while we looked
                continue
            if int(stat.rsplit(")", 1)[1].split()[1]) == pid:  # fields after the command: state, ppid, ...
                kids.append(int(entry))
    return kids


def _wait_for_children(proc, n, limit=30.0):
    """PIDs of the batch's child processes once at least n exist (they take a moment to spawn)."""
    deadline = time.time() + limit
    while time.time() < deadline:
        kids = _children_of(proc.pid)
        if len(kids) >= n:
            return kids
        time.sleep(0.2)
    return []


def _wait_for_hangs(inject_dir, n, limit=60.0):
    """Block until n videos are provably stuck in the injected hang (so a signal cannot land during start-up).

    A fixed sleep is not enough: on a slow or loaded machine the imports and the model load alone can outlast it,
    and the signal then hits the default handler before predict.py has installed its own."""
    deadline = time.time() + limit
    while time.time() < deadline:
        if len(list(inject_dir.glob("hanging_*"))) >= n:
            return
        time.sleep(0.1)
    raise AssertionError(f"fewer than {n} videos reached the hang within {limit:.0f} s")


def _alive(pids):
    out = []
    for p in pids:
        try:
            os.kill(p, 0)  # signal 0 only checks that the process exists
        except ProcessLookupError:
            continue
        except PermissionError:  # exists, owned by someone else
            pass
        out.append(p)
    return out


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("sig,code", [(signal.SIGINT, 130), (signal.SIGTERM, 143)])
@pytest.mark.parametrize("workers", ["1", "2"])
def test_cancelling_a_running_batch_stops_everything_and_writes_nothing(tmp_path, tiny_bundle_dir, clips, inject,
                                                                        sig, code, workers):
    src, dst = tmp_path / "jobs.json", tmp_path / "out.json"
    src.write_text(json.dumps([str(clips["good_a"]), str(clips["hang_1"]), str(clips["hang_1"])]))
    proc = subprocess.Popen([sys.executable, str(ROOT / "predict.py"), "--batch", str(src), str(dst), "--models",
                             str(tiny_bundle_dir), "--workers", workers], stderr=subprocess.DEVNULL)
    kids = _wait_for_children(proc, int(workers) if workers != "1" else 0)
    _wait_for_hangs(inject, 1)  # the first hanging video is running; start-up (imports, model load) is over
    proc.send_signal(sig)
    try:
        assert proc.wait(timeout=30) == code
    finally:
        if proc.poll() is None:
            proc.kill()
        for k in _alive(kids):
            os.kill(k, signal.SIGKILL)
    time.sleep(1)
    assert not dst.exists() and not list(tmp_path.glob("*.tmp"))
    assert _alive(kids) == [], "worker processes were left running"
    # recovery: the same command works afterwards, with the hanging videos failing by timeout
    proc2, out = _cli(tmp_path, [clips["good_a"]], tiny_bundle_dir, "--workers", workers)
    assert proc2.returncode == 0 and out[0]["segments"]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("sig,code", [(signal.SIGINT, 130), (signal.SIGTERM, 143)])
def test_cancelling_a_single_video_run_exits_with_the_documented_code(tiny_bundle_dir, clips, inject, sig, code):
    """Single-video mode has its own signal handling (no batch, no workers): nothing may reach stdout."""
    proc = subprocess.Popen([sys.executable, str(ROOT / "predict.py"), str(clips["hang_1"]), "--models",
                             str(tiny_bundle_dir)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        _wait_for_hangs(inject, 1)
        proc.send_signal(sig)
        out, _ = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == code and out == ""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_workers_exit_when_the_parent_is_killed(tmp_path, tiny_bundle_dir, clips, inject):
    src, dst = tmp_path / "jobs.json", tmp_path / "out.json"
    src.write_text(json.dumps([str(clips["hang_1"]), str(clips["hang_1"])]))
    proc = subprocess.Popen([sys.executable, str(ROOT / "predict.py"), "--batch", str(src), str(dst), "--models",
                             str(tiny_bundle_dir), "--workers", "2"], stderr=subprocess.DEVNULL)
    kids = _wait_for_children(proc, 2)
    _wait_for_hangs(inject, 2)
    assert kids
    proc.kill()
    proc.wait()
    try:
        deadline = time.time() + 15
        while _alive(kids) and time.time() < deadline:
            time.sleep(0.5)
        assert _alive(kids) == []
    finally:
        for k in _alive(kids):
            os.kill(k, signal.SIGKILL)


def test_bad_videos_do_not_change_other_results(tmp_path, tiny_bundle_dir, clips):
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(os.urandom(4000))
    _, alone = _cli(tmp_path, [clips["good_a"], clips["good_b"]], tiny_bundle_dir, "--workers", "2")
    proc, mixed = _cli(tmp_path, [clips["good_a"], empty, junk, tmp_path / "gone.mp4", tmp_path, clips["good_b"]],
                       tiny_bundle_dir, "--workers", "2", "--max-failure-rate", "1")
    assert proc.returncode == 0
    assert mixed[0] == alone[0] and mixed[5] == alone[1]
    assert [o.get("error", {}).get("category") for o in mixed[1:5]] == ["input"] * 4
    assert all(o["error"]["message"] for o in mixed[1:5]) and all(o["segments"] == [] for o in mixed[1:5])


def test_unusable_bundle_runs_nothing_and_writes_nothing(tmp_path, bundle_copy, clips):
    (bundle_copy / "stage1_fold0.txt").write_text("not a model")
    proc, out = _cli(tmp_path, [clips["good_a"]], bundle_copy, "--workers", "2")
    assert proc.returncode == 4 and out is None
    assert "model bundle unusable" in proc.stderr


# ---- decoder: reusing one swscale context per output size must not change a single pixel -------------------

def test_decoder_matches_a_per_frame_reformat_reference(tmp_path):
    import av

    from slacking import decode as dec

    path = write_video(tmp_path / "ref.mp4", seconds=6, fps=10, change_from=3, w=640, h=360, seed=4)
    arrays, _ = dec.decode_video(path, 6.0)
    T = len(arrays["gray"])
    gray, rgb, bufs, dups, counts = {}, {}, {}, {}, {}
    prev = None
    with av.open(str(path)) as container:
        for packet in container.demux(container.streams.video[0]):
            for frame in packet.decode():
                idx = min(int(float(frame.time) // dec.STEP), T - 1)
                g = frame.reformat(width=dec.GRAY_W, height=dec.GRAY_H, format="gray", interpolation="AREA").to_ndarray()
                h = frame.reformat(width=dec.HI_W, height=dec.HI_H, format="gray", interpolation="AREA").to_ndarray()
                gray[idx] = g
                rgb[idx] = frame.reformat(width=dec.RGB_W, height=dec.RGB_H, format="rgb24",
                                          interpolation="AREA").to_ndarray()
                counts[idx] = counts.get(idx, 0) + 1
                if prev is not None:
                    feats, dup = dec._frame_features(g, prev[0], h, prev[1])
                    bufs.setdefault(idx, []).append(feats)
                    dups[idx] = dups.get(idx, 0) + dup
                prev = (g, h)
    assert gray, "reference decoder found no frames"
    for idx in gray:
        assert np.array_equal(arrays["gray"][idx], gray[idx]), f"gray thumbnail differs at step {idx}"
        assert np.array_equal(arrays["rgb"][idx], rgb[idx]), f"colour thumbnail differs at step {idx}"
        ref = dec._step_row(bufs.get(idx, []), dups.get(idx, 0), counts[idx])
        assert arrays["stats"][idx].tobytes() == ref.tobytes(), f"stats differ at step {idx}"


# ---- truncated files: missing footage must be reported, not silently filled in ------------------------------

def _write_faststart(path, seconds=30, fps=10):
    import av

    rng = np.random.default_rng(0)
    c = av.open(str(path), "w", options={"movflags": "faststart"})  # header first, so a cut file still opens
    s = c.add_stream("mpeg4", rate=fps)
    s.width, s.height, s.pix_fmt, s.codec_context.gop_size = 160, 90, "yuv420p", 10
    for _ in range(seconds * fps):
        for p in s.encode(av.VideoFrame.from_ndarray(rng.integers(0, 255, (90, 160, 3), dtype=np.uint8), format="rgb24")):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()
    return Path(path)


def test_a_cut_off_file_is_flagged_as_extrapolated(tmp_path, tiny_bundle_dir):
    full = _write_faststart(tmp_path / "full.mp4")
    cut = tmp_path / "cut.mp4"
    cut.write_bytes(full.read_bytes()[: len(full.read_bytes()) * 4 // 10])
    bundle = load_bundle(tiny_bundle_dir)
    whole, damaged = predict_video(full, bundle), predict_video(cut, bundle)
    assert not any("data ends" in w for w in whole.warnings)
    assert damaged.duration == pytest.approx(30.0, abs=0.1)
    assert any("data ends at" in w and "truncated" in w for w in damaged.warnings), damaged.warnings
