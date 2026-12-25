"""Memory limits of the DINOv2 stage: one batch of frames at a time, worker processes with a bounded life, and the same numbers as before.
The network and the worker processes are replaced by stand-ins, so neither weights nor competition data are needed."""
import os
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pytest
from PIL import Image

from bt import feats_dino as fd
from bt import memlog


# ----------------------------------------------------------------------------------------------- one video

def _fake_tokens(net, images):
    """Tokens that depend on the image and on nothing else, in the network's shape."""
    torch = pytest.importorskip("torch")
    net.append(len(images))
    basis = np.random.default_rng(5).normal(size=(1 + fd.GH * fd.GW, 384)).astype(np.float32)
    level = images.reshape(len(images), -1)[:, ::977].astype(np.float32)
    mix = np.sin(level @ np.random.default_rng(6).normal(size=(level.shape[1], 384)).astype(np.float32) / 500)
    return torch.from_numpy(basis[None] + mix[:, None] * np.linspace(0, 1, len(basis), dtype=np.float32)[None, :, None])


def _whole_video(frame_dir, n):
    """The first released version of video_tokens (commit 5b04395): every image of the video in memory at once."""
    import torch
    ims, idx, prev = [], [], None
    for f in sorted(frame_dir.glob("*.jpg"))[:n]:
        try:
            b = f.read_bytes()
            if b != prev:
                with Image.open(f) as im:
                    ims.append(fd.resize(im))
                prev = b
        except Exception:  # noqa: BLE001
            pass
        idx.append(max(len(ims) - 1, 0))
    idx = np.array(idx + [len(ims) - 1] * (n - len(idx)))
    cls, chg, cmap = np.zeros((n, 384), np.float16), np.zeros((n, 384), np.float16), np.zeros((n, fd.GH * fd.GW), np.uint8)
    last = None
    for s in range(0, len(ims), fd.BATCH):
        t = _fake_tokens([], np.stack(ims[s:s + fd.BATCH]))
        c, p = t[:, 0], t[:, 1:]
        q = torch.nn.functional.normalize(p, dim=-1)
        pq = torch.cat([q[:1] if last is None else last, q[:-1]])
        last = q[-1:]
        d = (1 - (q * pq).sum(-1)).clamp(0, 1)
        w = d + 1e-6
        g = (p * w[..., None]).sum(1) / w.sum(1, keepdim=True)
        c, m, g, d = (v.numpy() for v in (c, p.mean(1), g, d))
        for u in range(len(c)):
            r = np.flatnonzero(idx == s + u)
            cls[r] = c[u]
            chg[r[0]], cmap[r[0]] = g[u], np.round(d[u] * 255)
            chg[r[1:]] = m[u]
    return cls, chg, cmap


def _folder(path, levels, broken=()):
    path.mkdir()
    for k, v in enumerate(levels):
        a = np.full((90, 160, 3), v % 256, np.uint8)
        a[: 10 + v % 60] = 255 - v % 256
        Image.fromarray(a).save(path / f"{k:06d}.jpg")
    for k in broken:
        (path / f"{k:06d}.jpg").write_bytes(b"not a jpeg")
    return path


CASES = {
    "all different": (list(range(50)), (), 50),
    "exactly two batches": (list(range(32)), (), 32),
    "one frame": ([3], (), 1),
    "repeats, also across a batch edge": ([k // 3 * 7 for k in range(70)], (), 70),
    "one still picture": ([9] * 40, (), 40),
    "unreadable at the start, inside and at the end": (list(range(40)), (0, 1, 15, 16, 17, 39), 40),
    "fewer frames than rows": (list(range(20)), (), 33),
    "more frames than rows": (list(range(40)), (), 21),
}


@pytest.mark.parametrize("name", CASES)
def test_one_batch_at_a_time_gives_the_same_bytes_as_the_whole_video(tmp_path, monkeypatch, name):
    pytest.importorskip("torch")
    levels, broken, n = CASES[name]
    d, sizes = _folder(tmp_path / "v", levels, broken), []
    monkeypatch.setattr(fd, "tokens", _fake_tokens)
    got, want = fd.video_tokens(sizes, d, n), _whole_video(d, n)
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and g.shape == w.shape and g.tobytes() == w.tobytes()
    assert max(sizes) <= fd.BATCH and all(s == fd.BATCH for s in sizes[:-1])  # the same batches as before


def test_no_readable_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(fd, "tokens", _fake_tokens)
    pytest.importorskip("torch")
    assert fd.video_tokens([], _folder(tmp_path / "v", [1, 2, 3], (0, 1, 2)), 3) is None
    assert fd.video_tokens([], tmp_path / "missing", 3) is None


# ----------------------------------------------------------------------------------------------- worker processes

class _Pool:
    """Stands in for ProcessPoolExecutor(1): runs the job at once and remembers which process did what."""
    made: list = []
    job = None

    def __init__(self, workers, **kw):
        assert workers == 1
        self.jobs, self.open = [], True
        _Pool.made.append(self)

    def submit(self, fn, job):
        assert self.open
        self.jobs.append(job)
        f = Future()
        try:
            f.set_result(_Pool.job(self, job))
        except BaseException as e:  # noqa: BLE001
            f.set_exception(e)
        return f

    def shutdown(self, **kw):
        self.open = False


@pytest.fixture
def pool(monkeypatch):
    _Pool.made = []
    _Pool.job = staticmethod(lambda self, job: (job[0], np.full((job[2], 2), job[0]), "", 600.0))
    monkeypatch.setattr(fd, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(fd, "RETRY_PAUSE", 0)
    return _Pool


def _run(lengths, workers=1):
    return fd.run([(f"v{k}", n) for k, n in enumerate(lengths)], None, None, workers=workers, say=lambda m: None)


@pytest.mark.parametrize("normal", [600.0, 1600.0, 4000.0])
def test_a_healthy_worker_is_never_replaced_whatever_its_size(pool, normal):
    pool.job = staticmethod(lambda self, job: (job[0], np.full((job[2], 2), job[0]), "", normal + 150 * (len(self.jobs) % 3)))
    lengths = [60, 50, 40, 30, 0, 20, 10] * 50
    out = _run(lengths)
    assert [0 if x is None else len(x) for x in out] == lengths
    assert all((x == k).all() for k, x in enumerate(out) if x is not None)
    assert len(pool.made) == 1 and not pool.made[0].open


def test_a_worker_that_grows_is_replaced(pool):
    said = []

    def grow(self, job):
        return job[0], np.zeros((job[2], 2)), "", 1000.0 + 300 * len(self.jobs)
    pool.job = staticmethod(grow)
    out = fd.run([(f"v{k}", 10) for k in range(7)], None, None, workers=1, say=said.append)
    assert all(x is not None for x in out)
    assert [len(p.jobs) for p in pool.made] == [3, 3, 1]  # 600 MB more after the third video than after the first
    assert "largest worker 1900 MB, 2 replaced" in said[-1]


def test_a_killed_worker_costs_one_retry(pool):
    def die_once(self, job):
        if job[0] == 2 and len(pool.made) == 1:
            raise BrokenProcessPool("killed")
        return job[0], np.zeros((job[2], 2)), "", 600.0
    pool.job = staticmethod(die_once)
    assert [len(x) for x in _run([30, 20, 10, 5])] == [30, 20, 10, 5]
    assert len(pool.made) == 2


def test_a_worker_killed_twice_on_a_video_stops_the_run(pool):
    def die(self, job):
        raise BrokenProcessPool("killed")
    pool.job = staticmethod(die)
    with pytest.raises(fd.WorkerError, match="v0 failed twice, last: the worker process died"):
        _run([30, 20, 10, 5])
    assert len(pool.made) == 2


@pytest.mark.parametrize("why", ["MemoryError: ", "RuntimeError: DefaultCPUAllocator: can't allocate memory", "ValueError: anything else"])
def test_a_failed_video_is_tried_again_in_a_new_process_and_never_left_out(pool, why):
    pool.job = staticmethod(lambda self, job: (job[0], None, why, 1.0) if job[0] == 2 and len(pool.made) == 1 else
                            (job[0], np.full((job[2], 2), job[0]), "", 600.0))
    out = _run([30, 20, 10, 5])
    assert [len(x) for x in out] == [30, 20, 10, 5] and all((x == k).all() for k, x in enumerate(out))
    assert len(pool.made) == 2
    pool.made.clear()
    pool.job = staticmethod(lambda self, job: (job[0], None, why, 1.0) if job[0] == 2 else (job[0], np.zeros((job[2], 2)), "", 600.0))
    with pytest.raises(fd.WorkerError, match="v2 failed twice"):
        _run([30, 20, 10, 5])


def test_a_worker_that_cannot_be_started_is_tried_again_then_stops_the_run(pool, monkeypatch):
    starts = []

    def start(*a, **k):
        starts.append(1)
        if len(starts) <= fail:
            raise OSError(12, "Cannot allocate memory")
        return pool(*a, **k)
    monkeypatch.setattr(fd, "ProcessPoolExecutor", start)
    fail = 1
    assert [len(x) for x in _run([30, 20])] == [30, 20]
    starts.clear()
    fail = 9
    with pytest.raises(fd.WorkerError, match="Cannot allocate memory"):
        _run([30, 20])


@pytest.mark.parametrize("wrong", ["twice", "short"])
def test_a_second_or_incomplete_result_stops_the_run(pool, monkeypatch, wrong):
    lane = fd._lane

    def bad(todo, results, initargs):
        if wrong == "twice":
            results.put((0, np.zeros((5, 2)), 1.0, False))
        lane(todo, results, initargs)
    monkeypatch.setattr(fd, "_lane", bad)
    if wrong == "short":
        pool.job = staticmethod(lambda self, job: (job[0], np.zeros((job[2] - 1, 2)), "", 600.0))
    with pytest.raises(fd.WorkerError, match="a second result" if wrong == "twice" else "4 rows"):
        _run([5, 5])


def test_with_random_deaths_every_video_is_complete_and_done_once_or_the_run_stops(pool):
    from threading import Lock
    lock, stopped = Lock(), 0
    for trial in range(60):
        rng, finished = np.random.default_rng(trial), []

        def job(self, j):
            with lock:
                if rng.random() < 0.08:
                    raise BrokenProcessPool("killed")
                finished.append(j[0])
            return j[0], np.full((j[2], 2), j[0]), "", 600.0
        pool.job = staticmethod(job)
        lengths = [int(n) for n in rng.integers(0, 40, 60)]
        try:
            out = _run(lengths, workers=4)
        except fd.WorkerError:
            stopped += 1
            continue
        assert sorted(finished) == [k for k, n in enumerate(lengths) if n]
        assert all((x is None) if n == 0 else len(x) == n and (x == k).all() for k, (n, x) in enumerate(zip(lengths, out)))
    assert 0 < stopped < 60


def test_an_unusable_network_stops_all_workers(pool):
    pool.job = staticmethod(lambda self, job: (job[0], None, "network: no weights", 1.0))
    with pytest.raises(fd.DinoError, match="no weights"):
        _run([5] * 400, workers=3)
    assert not any(p.open for p in pool.made)


def test_every_video_is_done_once_with_several_workers(pool):
    lengths = [int(n) for n in np.random.default_rng(0).integers(0, 40, 200)]
    out = _run(lengths, workers=4)
    assert [0 if x is None else len(x) for x in out] == lengths
    assert sorted(j[0] for p in pool.made for j in p.jobs) == [k for k, n in enumerate(lengths) if n]


# ----------------------------------------------------------------------------------------------- the log

def _process(proc, pid, parent, rss, peak=None, swap=0, command="python"):
    d = proc / str(pid)
    d.mkdir(parents=True)
    (d / "status").write_text(f"Name:\tpython\nPPid:\t{parent}\nVmHWM:\t{(peak or rss) * 1024} kB\nVmRSS:\t{rss * 1024} kB\n"
                              f"RssAnon:\t{rss * 512} kB\nVmSwap:\t{swap * 1024} kB\n")
    (d / "cmdline").write_bytes(command.encode() + b"\0")


@pytest.fixture
def linux(tmp_path, monkeypatch):
    """A made-up /proc: this process, two workers, a child of one of them, Python's tracker, and a process that is not ours."""
    proc, cgroup, me = tmp_path / "proc", tmp_path / "cgroup", os.getpid()
    _process(proc, me, 1, 200)
    _process(proc, 900001, me, 600, peak=750, swap=30)
    _process(proc, 900002, me, 500)
    _process(proc, 900003, 900001, 40)
    _process(proc, 900004, me, 10, command="python -c from multiprocessing.resource_tracker import main;main(5)")
    _process(proc, 900005, 1, 9000)
    (proc / "900006").mkdir()  # ended while we looked
    (proc / "self").mkdir()
    (proc / "self" / "status").write_text((proc / str(me) / "status").read_text())
    monkeypatch.setattr(memlog, "PROC", proc)
    monkeypatch.setattr(memlog, "CGROUP", cgroup)
    return proc, cgroup


def _cgroup2(d, used=3000, limit="16384", **files):
    d.mkdir(parents=True, exist_ok=True)
    mb = 2 ** 20
    for name, text in {"memory.current": used * mb, "memory.max": limit if limit == "max" else int(limit) * mb, "memory.peak": 3500 * mb,
                       "memory.swap.current": 7 * mb, "memory.events": "low 0\noom 2\noom_kill 1",
                       "memory.stat": f"anon {1200 * mb}\nfile {1700 * mb}\nkernel {60 * mb}\nshmem {5 * mb}", **files}.items():
        if text is not None:
            (d / name).write_text(f"{text}\n")


def test_the_log_counts_our_processes_and_nobody_elses(linux):
    proc, cgroup = linux
    _cgroup2(cgroup)
    lines = []
    m = memlog.Monitor(lines.append)
    assert lines == []  # nothing is missing
    m.start("DINOv2", 90000)
    m.tick(1234)
    m.EVERY = 0
    m.tick()
    assert len(lines) == 1 and ", 1234 of 90000 frames: main process 200 MB, 3 workers (600 500 40), all processes 1350 MB, swap 30" in lines[0]
    assert lines[0].endswith("; container 3000 of 16384 MB (peak 3500, anonymous 1200, files 1700, shared memory 5, kernel 60, swap 7, killed 1)")
    (proc / "900001" / "status").unlink()  # the largest worker ends: its maximum stays
    high = m.end()
    assert (high["workers"], high["worker"], high["all"], high["used"]) == (3, 750, 1350, 3000)
    assert "3 worker processes, largest 750 MB, all processes 1350 MB" in lines[-1] and "processes killed for memory 1" in lines[-1]
    m.start("models")
    assert m.end()["workers"] == 1  # the maxima belong to one stage


def test_the_workers_of_a_very_short_stage_are_seen(linux):
    proc, _ = linux
    m = memlog.Monitor(lambda line: None)
    m.start("pixel features", 10)
    _process(proc, 900008, os.getpid(), 1000)
    m.tick(10)  # right after the start
    (proc / "900008" / "status").unlink()
    assert m.end()["worker"] == 1000


def test_the_log_writes_at_once_when_memory_jumps(linux):
    proc, _ = linux
    lines = []
    m = memlog.Monitor(lines.append)
    m.EVERY = 0
    lines.clear()
    m.start("DINOv2", 10)
    for _ in range(5):
        m.tick()
    assert len(lines) == 1  # the first line, then nothing until LOG_EVERY
    _process(proc, 900007, os.getpid(), 800)
    m.tick()
    m.tick()
    assert len(lines) == 2 and "all processes 2150 MB" in lines[1]


def test_container_counters_of_cgroup_v2(linux):
    proc, cgroup = linux
    (proc / "self" / "cgroup").write_text("0::/jobs/run7\n")
    _cgroup2(cgroup / "jobs", used=9000, limit="8000")
    _cgroup2(cgroup / "jobs" / "run7", limit="max", **{"memory.peak": None, "memory.swap.current": None})
    c = memlog.Container().read()
    assert (c["used"], c["limit"], c["peak"], c["swap"], c["killed"]) == (3000, 8000, None, None, 1)  # the limit is one level up
    lines = []
    memlog.Monitor(lines.append)
    assert lines == ["memory log: not available on this system: container peak, container swap"]


def test_container_counters_of_cgroup_v1(linux):
    proc, cgroup = linux
    d, mb = cgroup / "memory" / "docker" / "abc", 2 ** 20
    d.mkdir(parents=True)
    (proc / "self" / "cgroup").write_text("5:cpu,cpuacct:/x\n4:memory:/docker/abc\n0::/other\n")
    for name, text in {"memory.usage_in_bytes": 3000 * mb, "memory.max_usage_in_bytes": 3400 * mb, "memory.limit_in_bytes": 16384 * mb,
                       "memory.memsw.usage_in_bytes": 3100 * mb, "memory.kmem.usage_in_bytes": 50 * mb,
                       "memory.oom_control": "oom_kill_disable 0\nunder_oom 0\noom_kill 2",
                       "memory.stat": f"cache 1\nrss 1\ntotal_cache {1700 * mb}\ntotal_rss {1200 * mb}\ntotal_shmem 0"}.items():
        (d / name).write_text(f"{text}\n")
    (cgroup / "memory" / "memory.limit_in_bytes").write_text("9223372036854771712\n")  # how v1 writes "no limit"
    assert memlog.Container().read() == {"used": 3000, "peak": 3400, "limit": 16384, "swap": 100, "anon": 1200, "file": 1700, "shmem": 0,
                                         "kernel": 50, "killed": 2}


def test_without_proc_and_cgroup_the_log_says_what_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(memlog, "PROC", tmp_path / "none")
    monkeypatch.setattr(memlog, "CGROUP", tmp_path / "none")
    lines = []
    m = memlog.Monitor(lines.append)
    assert "memory and number of worker processes" in lines[0] and "container counters" in lines[0]
    m.EVERY = m.LOG_EVERY = 0
    m.start("models")
    m.tick()
    assert m.end()["main"] > 5 and memlog.current() == memlog.peak()
    assert "workers" not in lines[1] and "container" not in lines[1]


def test_the_log_itself_needs_no_growing_memory(linux):
    import tracemalloc
    _cgroup2(linux[1])
    m = memlog.Monitor(lambda line: None)
    m.EVERY = m.LOG_EVERY = 0
    m.start("DINOv2", 90000)
    for k in range(50):
        m.tick(k)
    tracemalloc.start()
    for k in range(1000):
        m.tick(k)
    grown = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    assert grown < 50_000


def test_running_out_of_memory_is_told_apart_from_a_bad_input():
    assert memlog.out_of_memory(MemoryError()) and memlog.out_of_memory(OSError(12, "Cannot allocate memory"))
    assert memlog.out_of_memory(RuntimeError("[enforce fail at alloc_cpu.cpp] DefaultCPUAllocator: can't allocate memory: you tried to"))
    from PIL import ImageFile
    assert memlog.out_of_memory(OSError(f"{ImageFile.ERRORS[-9]} when reading image file"))
    assert not any(map(memlog.out_of_memory, (OSError(f"{ImageFile.ERRORS[-2]} when reading image file"), OSError("cannot identify image file"), ValueError("bad"), FileNotFoundError(2, "no file"), None)))
    try:
        try:
            raise MemoryError
        except MemoryError as e:
            raise fd.DinoError("cannot load") from e
    except fd.DinoError as e:
        assert memlog.out_of_memory(e)


def test_no_memory_for_a_frame_is_not_an_unreadable_frame(tmp_path, monkeypatch):
    from bt import feats_pix
    d = _folder(tmp_path / "v", [1, 2, 3])

    def no_memory(*a, **k):
        raise MemoryError
    monkeypatch.setattr(fd, "resize", no_memory)
    monkeypatch.setattr(feats_pix, "_load", no_memory)
    with pytest.raises(MemoryError):
        list(fd._batches(d, 3, []))
    with pytest.raises(MemoryError):
        feats_pix.video_features(d, 3)
