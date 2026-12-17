"""predict.py: failure isolation, exit codes, ordering, atomic output, timeouts, multiprocessing."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import predict
from conftest import write_video

ROOT = Path(predict.__file__).resolve().parent


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    d = tmp_path_factory.mktemp("clips")
    return [
        write_video(d / "a.mp4", seconds=8, change_from=4, seed=1),
        write_video(d / "b.mp4", seconds=6, change_from=2, seed=2),
        write_video(d / "c.mp4", seconds=9, change_from=5, seed=3),
    ]


def run(tmp_path, items, models, *extra):
    src, dst = tmp_path / "in.json", tmp_path / "out.json"
    src.write_text(json.dumps(items))
    code = predict.main(["--batch", str(src), str(dst), "--models", str(models), "--workers", "1", *extra])
    return code, (json.loads(dst.read_text()) if dst.exists() else None)


def test_batch_preserves_order_and_ids(tmp_path, tiny_bundle_dir, videos):
    items = [{"id": "z", "path": str(videos[2])}, str(videos[0]), {"id": "m", "video_path": str(videos[1])}]
    code, out = run(tmp_path, items, tiny_bundle_dir)
    assert code == 0
    assert [o["id"] for o in out] == ["z", str(videos[0]), "m"]
    assert all("error" not in o and o["segments"] for o in out)
    assert not list(tmp_path.glob("*.tmp")), "temporary output file left behind"


def test_failure_is_isolated_and_reported(tmp_path, tiny_bundle_dir, videos, caplog):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"junk" * 100)
    items = [str(videos[0]), str(bad), str(tmp_path / "missing.mp4"), str(videos[1])]
    caplog.set_level(logging.INFO)
    code, out = run(tmp_path, items, tiny_bundle_dir, "--max-failure-rate", "0.9")
    assert code == 0
    assert out[0]["segments"] and out[3]["segments"]
    for o in out[1:3]:
        assert o["segments"] == [] and o["error"]["category"] == "input" and o["error"]["message"]
    assert "2 failed" in caplog.text and "category=input" in caplog.text


def test_widespread_failure_is_not_reported_as_success(tmp_path, tiny_bundle_dir, videos):
    items = [str(videos[0])] + [str(tmp_path / f"missing{i}.mp4") for i in range(3)]
    code, out = run(tmp_path, items, tiny_bundle_dir)  # default limit 50%
    assert code == predict.EXIT_FAILURES
    assert len(out) == 4 and sum("error" in o for o in out) == 3  # output is still written


def test_all_videos_failing_is_an_error(tmp_path, tiny_bundle_dir):
    code, out = run(tmp_path, [str(tmp_path / "x.mp4"), str(tmp_path / "y.mp4")], tiny_bundle_dir)
    assert code == predict.EXIT_FAILURES


def test_empty_batch_is_ok(tmp_path, tiny_bundle_dir):
    code, out = run(tmp_path, [], tiny_bundle_dir)
    assert code == 0 and out == []


def test_missing_bundle_stops_before_any_video(tmp_path, videos):
    code, out = run(tmp_path, [str(videos[0])], tmp_path / "no_models")
    assert code == predict.EXIT_MODEL and out is None


def test_incompatible_bundle_stops_the_run(tmp_path, bundle_copy, videos):
    meta = json.loads((bundle_copy / "bundle.json").read_text())
    meta["feature_version"] = "other"
    (bundle_copy / "bundle.json").write_text(json.dumps(meta))
    code, out = run(tmp_path, [str(videos[0])], bundle_copy)
    assert code == predict.EXIT_MODEL and out is None


@pytest.mark.parametrize("payload", ['{"a": 1}', "not json", '[{"id": "no path"}]', "[42]", '[""]'])
def test_malformed_input_list_exits_2(tmp_path, tiny_bundle_dir, payload):
    src, dst = tmp_path / "in.json", tmp_path / "out.json"
    src.write_text(payload)
    assert predict.main(["--batch", str(src), str(dst), "--models", str(tiny_bundle_dir)]) == predict.EXIT_INPUT
    assert not dst.exists()


def test_missing_input_list_and_missing_output_dir(tmp_path, tiny_bundle_dir):
    m = str(tiny_bundle_dir)
    assert predict.main(["--batch", str(tmp_path / "none.json"), str(tmp_path / "o.json"), "--models", m]) == 2
    src = tmp_path / "in.json"
    src.write_text("[]")
    assert predict.main(["--batch", str(src), str(tmp_path / "nodir" / "o.json"), "--models", m]) == 2


@pytest.mark.parametrize("argv", [["--workers", "0"], ["--video-timeout", "-1"], ["--max-failure-rate", "1.5"]])
def test_bad_options_exit_2(tmp_path, tiny_bundle_dir, videos, argv):
    assert predict.main([str(videos[0]), "--models", str(tiny_bundle_dir), *argv]) == predict.EXIT_INPUT


def test_batch_needs_two_paths(tiny_bundle_dir, videos):
    assert predict.main(["--batch", str(videos[0]), "--models", str(tiny_bundle_dir)]) == predict.EXIT_INPUT


def test_single_video_mode(tiny_bundle_dir, videos, capsys):
    assert predict.main([str(videos[0]), "--models", str(tiny_bundle_dir)]) == 0
    segs = json.loads(capsys.readouterr().out)["segments"]
    assert segs and all(0 <= s < e <= 8.0 for s, e in segs)


def test_single_bad_video_exits_2_with_message(tiny_bundle_dir, tmp_path, caplog):
    p = tmp_path / "bad.mp4"
    p.write_bytes(b"x" * 64)
    assert predict.main([str(p), "--models", str(tiny_bundle_dir)]) == predict.EXIT_INPUT
    assert "failed (input)" in caplog.text


def test_multiprocess_matches_single_process(tmp_path, tiny_bundle_dir, videos):
    items = [str(v) for v in videos] + [str(tmp_path / "missing.mp4")]
    src = tmp_path / "in.json"
    src.write_text(json.dumps(items))
    outs = []
    for workers in ("1", "2"):
        dst = tmp_path / f"out{workers}.json"
        code = predict.main(["--batch", str(src), str(dst), "--models", str(tiny_bundle_dir),
                             "--workers", workers, "--max-failure-rate", "0.5"])
        assert code == 0
        outs.append(json.loads(dst.read_text()))
    assert outs[0] == outs[1]


@pytest.mark.skipif(not hasattr(__import__("signal"), "setitimer"), reason="needs POSIX timers")
def test_deadline_interrupts_a_slow_call():
    with pytest.raises(TimeoutError, match="0.2"):
        with predict._deadline(0.2):
            time.sleep(5)
    time.sleep(0.3)  # the alarm must have been cancelled: nothing fires afterwards


def test_deadline_disabled_is_a_no_op():
    with predict._deadline(0):
        pass


def test_video_timeout_reports_a_timeout_category(tmp_path, tiny_bundle_dir, videos, monkeypatch):
    def slow(path, bundle, duration=None):
        time.sleep(5)

    monkeypatch.setattr(predict, "predict_video", slow)
    predict._init_worker(str(tiny_bundle_dir), 0.2)
    try:
        res = predict._run_one(("v", str(videos[0])))
    finally:
        predict._TIMEOUT = 0.0
    assert res["segments"] == [] and res["error"]["category"] == "timeout"


def test_unexpected_exception_is_categorised_internal(tiny_bundle_dir, videos, monkeypatch):
    def boom(path, bundle, duration=None):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(predict, "predict_video", boom)
    predict._init_worker(str(tiny_bundle_dir), 0.0)
    res = predict._run_one(("v", str(videos[0])))
    assert res["error"]["category"] == "internal" and "kaboom" in res["error"]["message"]


def test_command_line_entry_point(tiny_bundle_dir, videos):
    r = subprocess.run([sys.executable, str(ROOT / "predict.py"), str(videos[0]), "--models", str(tiny_bundle_dir)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and json.loads(r.stdout)["segments"]
    r = subprocess.run([sys.executable, str(ROOT / "predict.py"), str(videos[0]), "--models", "/nonexistent"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == predict.EXIT_MODEL and "model bundle unusable" in r.stderr


def test_train_final_refuses_to_delete_a_pinned_model_set(tmp_path):
    pinned = tmp_path / "models"
    pinned.mkdir()
    (pinned / "MANIFEST.sha256").write_text("0" * 64 + "  stage1_fold0.txt\n")
    (pinned / "stage1_fold0.txt").write_text("a model")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train_final.py"), "--from-run", "does_not_exist",
                        "--out", str(pinned)], capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "pinned model set" in r.stderr
    assert (pinned / "stage1_fold0.txt").read_text() == "a model"  # nothing was deleted


# ---- the output location is checked before any work, and a failed write never leaves debris -------------------

@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0), reason="needs POSIX permissions, not root")
def test_a_read_only_output_folder_is_refused_before_any_video_is_processed(tmp_path, tiny_bundle_dir, videos, caplog):
    locked = tmp_path / "locked"
    locked.mkdir()
    src = tmp_path / "in.json"
    src.write_text(json.dumps([str(videos[0])]))
    locked.chmod(0o555)
    try:
        with caplog.at_level(logging.INFO):
            code = predict.main(["--batch", str(src), str(locked / "out.json"), "--models", str(tiny_bundle_dir),
                                 "--workers", "1"])
    finally:
        locked.chmod(0o755)
    assert code == predict.EXIT_INPUT
    assert "cannot write to" in caplog.text and "processed" not in caplog.text
    assert list(locked.iterdir()) == []


def test_a_directory_at_the_output_path_is_refused_without_debris(tmp_path, tiny_bundle_dir, videos, caplog):
    src, dst = tmp_path / "in.json", tmp_path / "result"
    src.write_text(json.dumps([str(videos[0])]))
    dst.mkdir()
    code = predict.main(["--batch", str(src), str(dst), "--models", str(tiny_bundle_dir), "--workers", "1"])
    assert code == predict.EXIT_INPUT and "is a directory" in caplog.text
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.json", "result"]


def test_a_write_failure_after_processing_exits_5_and_removes_the_temporary_file(tmp_path, tiny_bundle_dir, videos,
                                                                                caplog, monkeypatch):
    src, dst = tmp_path / "in.json", tmp_path / "out.json"
    src.write_text(json.dumps([str(videos[0])]))

    def disk_full(a, b):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(predict.os, "replace", disk_full)
    code = predict.main(["--batch", str(src), str(dst), "--models", str(tiny_bundle_dir), "--workers", "1"])
    assert code == predict.EXIT_OUTPUT == 5
    assert "cannot write" in caplog.text and "results are lost" in caplog.text
    assert not dst.exists() and not list(tmp_path.glob("*.tmp"))


def test_temporary_output_names_differ_between_processes(tmp_path, monkeypatch):
    dst = tmp_path / "out.json"
    names = set()
    for pid in (101, 102, 103):
        monkeypatch.setattr(predict.os, "getpid", lambda pid=pid: pid)
        names.add(predict._tmp_path(dst).name)
    assert len(names) == 3 and all(n.startswith("out.json.") and n.endswith(".tmp") for n in names)


def test_a_second_writer_finishing_inside_the_first_writers_window_does_not_break_it(tmp_path, monkeypatch):
    """Deterministic replay of the race: process 101 has written its temporary file and is about to rename it when
    process 102 completes its whole write.  With one shared temporary name 101's rename then failed."""
    dst = tmp_path / "out.json"
    real_replace, depth = predict.os.replace, {"n": 0}

    def replace_with_interference(src, to):
        if depth["n"] == 0:
            depth["n"] = 1
            monkeypatch.setattr(predict.os, "getpid", lambda: 102)
            predict._write_json_atomic(dst, ["second"])
            monkeypatch.setattr(predict.os, "getpid", lambda: 101)
        real_replace(src, to)

    monkeypatch.setattr(predict.os, "getpid", lambda: 101)
    monkeypatch.setattr(predict.os, "replace", replace_with_interference)
    predict._write_json_atomic(dst, ["first"])
    assert json.loads(dst.read_text()) == ["first"]  # the last writer to finish wins, and the file is complete
    assert not list(tmp_path.glob("*.tmp"))


def test_concurrent_runs_sharing_one_output_path_all_succeed(tmp_path, tiny_bundle_dir, videos):
    """Three simultaneous batches write the same result file: each must exit 0 and the file must be complete."""
    src, dst = tmp_path / "in.json", tmp_path / "out.json"
    src.write_text(json.dumps([str(v) for v in videos]))
    cmd = [sys.executable, str(ROOT / "predict.py"), "--batch", str(src), str(dst), "--models", str(tiny_bundle_dir),
           "--workers", "1"]
    procs = [subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True) for _ in range(3)]
    results = [(p.wait(timeout=180), p.stderr.read()) for p in procs]
    assert [code for code, _ in results] == [0, 0, 0], results
    out = json.loads(dst.read_text())
    assert [o["id"] for o in out] == [str(v) for v in videos] and all(o["segments"] for o in out)
    assert not list(tmp_path.glob("*.tmp"))

