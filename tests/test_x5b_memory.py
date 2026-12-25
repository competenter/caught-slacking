"""Memory limits of the DINOv2 stage: one batch of frames at a time, worker processes with a bounded life, and the same numbers as before.
The network and the worker processes are replaced by stand-ins, so neither weights nor competition data are needed."""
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
    return _Pool


def _run(lengths, workers=1):
    return fd.run([(f"v{k}", n) for k, n in enumerate(lengths)], None, None, workers=workers, say=lambda m: None)


def test_a_worker_is_replaced_after_its_share_of_frames(pool, monkeypatch):
    monkeypatch.setattr(fd, "FRAMES_PER_PROCESS", 100)
    lengths = [60, 50, 40, 30, 0, 20, 10]
    out = _run(lengths)
    assert [None if x is None else len(x) for x in out] == [60, 50, 40, 30, None, 20, 10]
    assert all((x == k).all() for k, x in enumerate(out) if x is not None)
    assert [[j[2] for j in p.jobs] for p in pool.made] == [[60, 50], [40, 30, 20, 10]]
    assert not any(p.open for p in pool.made)


def test_a_worker_that_grew_too_large_is_replaced_at_once(pool):
    def grow(self, job):
        return job[0], np.zeros((job[2], 2)), "", 600.0 + 500 * len(self.jobs)
    pool.job = staticmethod(grow)
    assert all(x is not None for x in _run([10] * 7))
    assert [len(p.jobs) for p in pool.made] == [2, 2, 2, 1]  # 1600 MB after the second video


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
    with pytest.raises(fd.DinoError, match="died twice"):
        _run([30, 20, 10, 5])
    assert len(pool.made) == 2


def test_an_unusable_network_stops_all_workers(pool):
    pool.job = staticmethod(lambda self, job: (job[0], None, "network: no weights", 1.0))
    with pytest.raises(fd.DinoError, match="no weights"):
        _run([5] * 400, workers=3)
    assert not any(p.open for p in pool.made)


def test_every_video_is_done_once_with_several_workers(pool, monkeypatch):
    monkeypatch.setattr(fd, "FRAMES_PER_PROCESS", 50)
    lengths = [int(n) for n in np.random.default_rng(0).integers(0, 40, 200)]
    out = _run(lengths, workers=4)
    assert [0 if x is None else len(x) for x in out] == lengths
    assert sorted(j[0] for p in pool.made for j in p.jobs) == [k for k, n in enumerate(lengths) if n]


# ----------------------------------------------------------------------------------------------- the log

def test_memory_line_is_always_available(monkeypatch, tmp_path):
    assert memlog.line("x").startswith("memory after x: main process ")
    assert 5 < memlog.current() < 20000 and memlog.peak() > 5
    monkeypatch.setattr(memlog, "PROC", tmp_path / "nothing here")
    assert memlog.tree() is None and memlog.current() == memlog.peak()
    assert memlog.line("x").startswith("memory after x: main process ")
