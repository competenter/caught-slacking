"""A run that cannot predict every video must end with an error and leave no predictions.csv: real worker processes that are killed, leak or
run out of memory, results that are missing or doubled, and output files that are cut off. No weights and no competition data are needed."""
import csv
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest

from bt import box, feats_dino, feats_pix, memlog
from tests_bt_box import _bundle, _make_test

# ----------------------------------------------------------------------------------------------- jobs that run in real worker processes
# They stand in for feats_dino._job and box._pix_job. The folder name says what goes wrong; a file beside it counts the tries.

_KEPT = []


def _no_network(*args):
    pass


def _tries(folder):
    with open(f"{folder}.tries", "a") as fh:
        fh.write(f"{os.getpid()}\n")
    return len(Path(f"{folder}.tries").read_text().split())


def _trouble(folder):
    name, first = Path(folder).name, _tries(folder) == 1
    if "kill" in name and (first or "always" in name):
        os.kill(os.getpid(), signal.SIGKILL)
    if "memory" in name and (first or "always" in name):
        raise MemoryError("no memory")
    if "torch" in name and (first or "always" in name):
        raise RuntimeError("DefaultCPUAllocator: can't allocate memory")
    if "leak" in name:
        _KEPT.append(np.ones(60 * 2 ** 20, np.uint8))


def dino_job(args):
    k, folder, n = args
    try:
        _trouble(folder)
        return k, np.full((n, 3), k, np.float32), "", memlog.current()
    except Exception as e:  # noqa: BLE001 - as in feats_dino._job
        return k, None, f"{type(e).__name__}: {e}", memlog.current()


def pix_job(args):
    folder, n = args
    try:
        _trouble(folder)
        return feats_pix.video_features(Path(folder), n)[0], ""
    except Exception as e:  # noqa: BLE001 - as in box._pix_job
        return None, f"{type(e).__name__}: {e}"


@pytest.fixture
def dino(monkeypatch):
    monkeypatch.setattr(feats_dino, "_job", dino_job)
    monkeypatch.setattr(feats_dino, "_init", _no_network)
    monkeypatch.setattr(feats_dino, "RETRY_PAUSE", 0)


def _dino_run(tmp_path, names, workers=2, **kw):
    said = []
    out = feats_dino.run([(str(tmp_path / v), 5 + k) for k, v in enumerate(names)], None, None, workers=workers, say=said.append, **kw)
    assert all((x == k).all() and len(x) == 5 + k for k, x in enumerate(out))
    return {v: Path(f"{tmp_path / v}.tries").read_text().split() for v in names}, said[-1]


def test_killed_and_starved_workers_cost_one_retry_and_no_video(tmp_path, dino):
    ticks = []
    tries, _ = _dino_run(tmp_path, ["a", "kill", "b", "memory", "c", "torch", "d"], tick=ticks.append)
    assert {v: len(t) for v, t in tries.items()} == {"a": 1, "kill": 2, "b": 1, "memory": 2, "c": 1, "torch": 2, "d": 1}
    assert all(len(set(tries[v])) == 2 for v in ("kill", "memory", "torch"))  # the second try is another process
    assert ticks[-1] == sum(range(5, 12)) and ticks == sorted(ticks)


@pytest.mark.parametrize("name", ["kill always", "memory always", "torch always"])
def test_a_video_that_fails_twice_stops_the_run(tmp_path, dino, name):
    with pytest.raises(feats_dino.WorkerError, match="failed twice"):
        _dino_run(tmp_path, ["a", name, "b"])


def test_a_leak_in_a_real_worker_is_bounded(tmp_path, dino, monkeypatch):
    monkeypatch.setattr(feats_dino, "MAX_GROWTH_MB", 150)
    names = [f"leak{k:02d}" for k in range(20)]
    tries, last = _dino_run(tmp_path, names, workers=1)
    pids = [p for t in tries.values() for p in t]
    assert len(pids) == 20  # each video once
    share = [pids.count(p) for p in set(pids)]
    assert 5 <= len(share) <= 7 and max(share) <= 4, share  # 1,200 MB in total: 180 MB more after three further videos, then a new process
    assert f"{len(share) - 1} replaced" in last or f"{len(share)} replaced" in last


@pytest.mark.skipif(memlog.processes() is None, reason="needs /proc")
def test_the_log_sees_a_real_worker_while_it_works(tmp_path, dino, monkeypatch):
    lines = []
    m = memlog.Monitor(lines.append)
    m.EVERY = 0
    m.start("DINOv2", 1000)
    _dino_run(tmp_path, [f"leak{k}" for k in range(6)], workers=1, tick=m.tick)
    high = m.end()
    assert high["workers"] >= 1 and high["worker"] > 360 and high["all"] > high["worker"], lines


# ----------------------------------------------------------------------------------------------- the whole run

@pytest.fixture
def site(tmp_path):
    """A folder like the scoring box's, with a small LightGBM bundle that also asks for the pixel stage."""
    import json
    root = tmp_path / "root"
    root.mkdir()
    bdir = _bundle(root, np.random.default_rng(0)).rename(root / "bundle_x3")
    b = json.loads((bdir / "bundle.json").read_text())
    b["blocks"].append("pix")
    b["feature_names"] += feats_pix.video_features(tmp_path / "none", 1)[1]
    (bdir / "bundle.json").write_text(json.dumps(b))
    _make_test(root, np.random.default_rng(1), {"aaa": 30, "bbb": 25, "ccc": 40})
    return root


def _main(site, monkeypatch, capsys):
    monkeypatch.chdir(site)
    code = box.main(["--workers", "2"], root=site)
    return code, capsys.readouterr().err


def _leftovers(site):
    return sorted(p.name for p in site.iterdir() if "predictions" in p.name)


def _rename(site, old, new):
    """Gives a video a name that makes its job fail."""
    test = site / "test"
    (test / "frames" / old).rename(test / "frames" / new)
    (test / "videos.csv").write_text((test / "videos.csv").read_text().replace(old, new))
    embs = dict(np.load(test / "embeddings.npz"))
    embs[new] = embs.pop(old)
    np.savez(test / "embeddings.npz", **embs)


@pytest.mark.parametrize("name", ["kill", "memory"])
def test_the_pixel_stage_survives_one_failure_with_the_same_output(site, monkeypatch, capsys, name):
    code, err = _main(site, monkeypatch, capsys)
    assert code == 0 and "complete: 3 of 3 videos predicted" in err
    want = (site / "predictions.csv").read_text()
    assert want.count("\n") > 1
    monkeypatch.setattr(box, "_pix_job", pix_job)
    _rename(site, "bbb", name)
    code, err = _main(site, monkeypatch, capsys)
    assert code == 0 and "complete: 3 of 3 videos predicted" in err
    assert (site / "predictions.csv").read_text() == want.replace("bbb", name)
    assert _leftovers(site) == ["predictions.csv"]


@pytest.mark.parametrize("name", ["kill always", "memory always", "torch always"])
def test_a_video_without_pixel_features_is_an_error_and_not_a_gap(site, monkeypatch, capsys, name):
    monkeypatch.setattr(box, "_pix_job", pix_job)
    _rename(site, "bbb", name)
    code, err = _main(site, monkeypatch, capsys)
    assert code == 3 and "nothing was written: PredictionError: no pixel features" in err and "complete:" not in err
    assert _leftovers(site) == []


def _raise(e):
    def f(*args, **kw):
        raise e
    return f


@pytest.mark.parametrize("error", [MemoryError("x"), RuntimeError("DefaultCPUAllocator: can't allocate memory"), KeyError("a bug")])
def test_a_failure_in_the_main_process_is_never_a_success(site, monkeypatch, capsys, error):
    monkeypatch.setattr(box, "predict_probs", _raise(error))
    code, err = _main(site, monkeypatch, capsys)
    assert code == 3 and type(error).__name__ in err and _leftovers(site) == []


@pytest.mark.parametrize("what", ["one video missing", "one video twice", "one video short", "one video empty", "not a number"])
def test_incomplete_probabilities_are_an_error(site, monkeypatch, capsys, what):
    right = box.predict_probs

    def wrong(*args):
        p = right(*args)
        if what == "not a number":
            p[1] = np.where(np.arange(len(p[1])) == 3, np.nan, p[1])
            return p
        return {"one video missing": p[:2], "one video twice": [*p, p[0]], "one video short": [p[0], p[1][:-1], p[2]],
                "one video empty": [p[0], p[1][:0], p[2]]}[what]
    monkeypatch.setattr(box, "predict_probs", wrong)
    code, err = _main(site, monkeypatch, capsys)
    assert code == 3 and "PredictionError" in err and _leftovers(site) == []


def test_running_out_of_memory_while_reading_is_not_a_defect_of_the_input(site, monkeypatch, capsys):
    class Embeddings:
        files = ["aaa", "bbb", "ccc"]
        __getitem__ = _raise(MemoryError())
    load = np.load
    monkeypatch.setattr(np, "load", lambda f, *a, **k: Embeddings() if str(f).endswith("embeddings.npz") else load(f, *a, **k))
    code, err = _main(site, monkeypatch, capsys)
    assert code == 3 and "no memory left to read the embeddings of aaa" in err and _leftovers(site) == []


def test_a_video_with_frames_but_without_embeddings_is_named(site, monkeypatch, capsys):
    embs = dict(np.load(site / "test" / "embeddings.npz"))
    del embs["bbb"]
    np.savez(site / "test" / "embeddings.npz", **embs)
    code, err = _main(site, monkeypatch, capsys)
    assert code == 0 and "complete: 2 of 3 videos predicted" in err and "0 without frames, 1 with unusable input" in err


# ----------------------------------------------------------------------------------------------- the output file

SEGS = [[(0.0, 5.0), (7.0, 9.5)], [], [(1.0, 2.0)]]


def test_output_must_have_every_video_once(tmp_path):
    out = tmp_path / "predictions.csv"
    out.write_text("older\n")
    for ids, segs, what in ((["a", "b", "a"], SEGS, "more than once"), (["a", "b", "c"], SEGS[:2], "results for 2"),
                            (["a", "b", "c"], [SEGS[0], None, SEGS[2]], "results for 2")):
        with pytest.raises(box.PredictionError, match=what):
            box.write_predictions(out, ids, [10.0] * 3, segs)
    assert out.read_text() == "older\n" and len(list(tmp_path.iterdir())) == 1
    assert box.write_predictions(out, ["a", "b", "c"], [10.0] * 3, SEGS) == 3
    assert list(csv.reader(open(out))) == [["id", "start", "end"], ["a", "0.0", "5.0"], ["a", "7.0", "9.5"], ["c", "1.0", "2.0"]]


@pytest.mark.parametrize("how", ["disk full", "cut off", "line twice"])
def test_a_partial_file_never_gets_the_final_name(tmp_path, monkeypatch, how):
    out = tmp_path / "predictions.csv"

    def damage(fd):
        if how == "disk full":
            raise OSError(28, "No space left on device")
        name = next(tmp_path.glob("*.tmp"))
        lines = name.read_text().splitlines(keepends=True)
        name.write_text("".join(lines[:-1] if how == "cut off" else [*lines, lines[-1]]))
    monkeypatch.setattr(box.os, "fsync", damage)
    with pytest.raises(OSError if how == "disk full" else box.PredictionError):
        box.write_predictions(out, ["a", "b", "c"], [10.0] * 3, SEGS)
    assert list(tmp_path.iterdir()) == []


def test_a_run_killed_while_it_works_leaves_no_output(site):
    import subprocess
    import sys
    code = (f"import sys, time; sys.path.insert(0, {str(Path(box.__file__).parent.parent)!r}); from pathlib import Path; from bt import box\n"
            f"box.predict_probs = lambda *a: (print('ready', flush=True), time.sleep(60))\n"
            f"if __name__ == '__main__': box.main(['--workers', '1'], root=Path({str(site)!r}))")
    script = site / "run.py"
    script.write_text(code)
    p = subprocess.Popen([sys.executable, str(script)], cwd=site, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    assert p.stdout.readline() == "ready\n"
    p.kill()
    assert p.wait() == -signal.SIGKILL
    time.sleep(0.2)
    assert _leftovers(site) == []
