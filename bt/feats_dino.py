"""DINOv2 features of the scoring box's 1 fps frames, on the CPU. Used by the X5b bundle only.

The network is timm's `vit_small_patch14_dinov2.lvd142m` with its published weights, unchanged. The organisers list it among the weights
already in the box, so it is loaded with the usual timm call and is not part of this repository.

Per second (173 columns), row-aligned with the CLIP vectors:
  dpc_ dpr_   PCA-64 of the frame token, and its first 16 components minus the video's median
  gpc_        PCA-48 of the patch tokens averaged with each patch's own change, smoothed over +/-2 s
  dn_         similarity to the video's medoid, share of the video that looks alike, change at 1/3/10 s
  cm_ cp_     size, place and persistence of the changing region on the 13 x 23 patch grid

This is the inference twin of scripts/x5/build_dino.py, scripts/x5/build_dino_feats.py and x5/feats_dino.py in the research project,
including their float16 and uint8 rounding. There the network ran on the GPU in half precision, here on the CPU in full precision.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import time
from collections import deque
from multiprocessing.connection import wait as wait_ready
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread, Timer

import numpy as np
from PIL import Image

from . import memlog
from .feats_sem import _novelty

log = logging.getLogger("bt.feats_dino")

MODEL, REPO = "vit_small_patch14_dinov2.lvd142m", "timm/vit_small_patch14_dinov2.lvd142m"
H, W, GH, GW = 182, 322, 13, 23
MU = np.array([.485, .456, .406], np.float32) * 255
SD = np.array([.229, .224, .225], np.float32) * 255
THR, WIN = (0.1, 0.3), (5, 15, 45)
YY, XX = (g.ravel().astype(np.float32) for g in np.mgrid[0:GH, 0:GW])
BATCH = 16
RETRY_PAUSE = 2.0  # seconds before a failed video is tried again
MAX_GROWTH_MB = 500  # a worker process is replaced once it holds this much more than after its first video; a healthy one varies by about 150
STARTUP_TIMEOUT = 180.0  # seconds a new worker has to import, load the network and check it; about 7 s were measured on a GitHub runner
STALL_TIMEOUT = 180.0  # seconds a ready worker may be silent; it reports after every batch, which took under 4 s wherever it was measured
BEAT = "beat"  # what a worker sends after a batch
EXIT_TIMEOUT = 10.0  # seconds a worker has to end by itself before it is killed


class DinoError(Exception):
    """The network cannot be used at all: weights missing, or not the ones the models were trained with."""


class WorkerError(Exception):
    """A video could not be processed, also not in a second, new process. Predictions without it would be incomplete."""


# ----------------------------------------------------------------------------------------------- network

def load_net():
    """The network, from the local Hugging Face cache if the file is there (no network request), else with the usual timm call."""
    import timm
    kw = dict(pretrained=True, img_size=(H, W), num_classes=0)
    path = None
    try:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(REPO, "model.safetensors")
    except Exception as e:  # noqa: BLE001 - only a shortcut; the usual call below decides
        log.warning("cache lookup failed: %s: %s", type(e).__name__, e)
    if isinstance(path, str):
        try:
            return timm.create_model(MODEL, pretrained_cfg_overlay=dict(file=path), **kw).eval()
        except Exception as e:  # noqa: BLE001
            if memlog.out_of_memory(e):
                raise
            log.warning("loading %s failed, trying the usual call: %s: %s", path, type(e).__name__, e)
    try:
        return timm.create_model(MODEL, **kw).eval()
    except Exception as e:  # noqa: BLE001
        raise DinoError(f"cannot load {MODEL}: {type(e).__name__}: {e}") from e


def tokens(net, images: np.ndarray):
    """uint8 [b, H, W, 3] -> torch tokens [b, 1 + 299, 384]."""
    import torch
    x = (torch.from_numpy(images).permute(0, 3, 1, 2).float() - torch.from_numpy(MU)[:, None, None]) / torch.from_numpy(SD)[:, None, None]
    with torch.inference_mode():
        return net.forward_features(x).float()


def resize(im: Image.Image) -> np.ndarray:
    return np.array(im.convert("RGB").resize((W, H), Image.BICUBIC))


def probe(net) -> np.ndarray:
    """Frame token and mean patch token of a fixed drawing, resized like a frame: a fingerprint of weights, resizing and arithmetic."""
    y, x = np.mgrid[0:252, 0:448]
    a = np.stack([(x * 255 // 447), (y * 255 // 251), ((x // 32 + y // 28) % 2) * 200], 2).astype(np.uint8)
    a[60:120, 80:300] = (240, 240, 240)
    a[70:110:8, 90:280] = (20, 20, 20)
    t = tokens(net, resize(Image.fromarray(a))[None])[0].numpy()
    return np.concatenate([t[0], t[1:].mean(0)]).astype(np.float32)


def check_probe(net, expected: np.ndarray) -> float:
    got = probe(net)
    err = float(np.linalg.norm(got - expected) / np.linalg.norm(expected))
    if not err < 0.01:
        raise DinoError(f"{MODEL} gives other values than in training (relative difference {err:.3g}, allowed 0.01)")
    return err


# ----------------------------------------------------------------------------------------------- one video

def _batches(frame_dir: Path, n: int, idx: list):
    """Yields the resized images, one per run of byte-identical frames, in arrays of at most BATCH. Only one batch is in memory at a time:
    a whole video would be 0.18 MB per frame. Appends to `idx`, for each of the n rows, the run it belongs to (complete at the end).
    Missing trailing frames repeat the last one, extra ones are dropped. An unreadable frame counts as a repeat of its predecessor
    (leading ones as the first readable frame). Yields nothing without a readable frame."""
    ims, runs, prev = [], 0, None
    for f in sorted(Path(frame_dir).glob("*.jpg"))[:n]:
        try:
            b = f.read_bytes()
            if b != prev:
                with Image.open(f) as im:
                    ims.append(resize(im))
                prev, runs = b, runs + 1
        except Exception as e:  # noqa: BLE001 - a bad frame, not a bad run
            if memlog.out_of_memory(e):  # the frame may be fine
                raise
            log.warning("unreadable frame %s: %s: %s", f, type(e).__name__, e)
        idx.append(max(runs - 1, 0))
        if len(ims) == BATCH:
            yield np.stack(ims)
            ims = []
    if ims:
        yield np.stack(ims)
    idx += [max(runs - 1, 0)] * (n - len(idx))


def video_tokens(net, frame_dir: Path, n: int):
    """cls [n, 384], chg [n, 384] and cmap [n, 299] exactly as stored for training (float16, float16, uint8); None without frames."""
    import torch
    rows, C, M, G, D = [], [], [], [], []  # per run: frame token, mean patch, changed patches, change map
    last = None
    for images in _batches(frame_dir, n, rows):
        t = tokens(net, images)
        c, p = t[:, 0], t[:, 1:]
        q = torch.nn.functional.normalize(p, dim=-1)
        pq = torch.cat([q[:1] if last is None else last, q[:-1]])
        last = q[-1:].clone()  # a view would keep the whole batch alive
        d = (1 - (q * pq).sum(-1)).clamp(0, 1)
        w = d + 1e-6
        g = (p * w[..., None]).sum(1) / w.sum(1, keepdim=True)
        for kept, v in ((C, c), (M, p.mean(1)), (G, g)):
            kept.append(v.numpy().astype(np.float16))
        D.append(np.round(d.numpy() * 255).astype(np.uint8))
        _beat()
    if not C:
        return None
    C, M, G, D = (np.concatenate(v) for v in (C, M, G, D))
    idx = np.array(rows)
    first = np.concatenate([[True], idx[1:] != idx[:-1]])
    # a repeated frame: nothing changed
    return C[idx], np.where(first[:, None], G[idx], M[idx]), D[idx] * first[:, None]


# ----------------------------------------------------------------------------------------------- features

def _box_mean(v, k):
    """Centred moving average over rows with truncated edges."""
    n, h = len(v), k // 2
    cs = np.concatenate([np.zeros((1, v.shape[1]), np.float32), np.cumsum(v, 0, dtype=np.float32)])
    i = np.arange(n)
    lo, hi = np.maximum(i - h, 0), np.minimum(i + h + 1, n)
    return (cs[hi] - cs[lo]) / (hi - lo)[:, None]


def change_features(cmap):
    """[n, 299] patch change in 0..1 -> (features [n, 36], names)."""
    c = np.asarray(cmap, np.float32)
    cols, names = [], []

    def add(name, v):
        cols.append(np.asarray(v, np.float32))
        names.append(name)

    tot = c.sum(1)
    p = c / np.maximum(tot, 1e-6)[:, None]
    cx, cy = p @ XX, p @ YY
    add("cm_mean", c.mean(1))
    add("cm_max", c.max(1))
    add("cm_x", np.where(tot > .5, cx / GW, np.nan))
    add("cm_y", np.where(tot > .5, cy / GH, np.nan))
    add("cm_spread", np.where(tot > .5, np.sqrt(np.maximum(p @ (XX ** 2) - cx ** 2 + p @ (YY ** 2) - cy ** 2, 0)), np.nan))
    add("cm_entropy", np.where(tot > .5, -(p * np.log(p + 1e-9)).sum(1), np.nan))
    for t in THR:
        on = (c > t).astype(np.float32)
        add(f"cm_share{t}", on.mean(1))
        for k in WIN:
            r = _box_mean(on, k)
            for q in (0.5, 0.8):
                add(f"cp_area{t}_{k}_{q}", (r >= q - 1e-6).mean(1))
            add(f"cp_max{t}_{k}", r.max(1))
            add(f"cp_union{t}_{k}", (r > 0).mean(1))
        # bounding box and fill of the 15 s persistent region: a player or game window is a solid rectangle
        keep = (_box_mean(on, 15) >= 0.5).reshape(-1, GH, GW)
        ry, rx = keep.any(2), keep.any(1)
        hh = np.where(ry.any(1), GH - ry.argmax(1) - ry[:, ::-1].argmax(1), 0)
        ww = np.where(rx.any(1), GW - rx.argmax(1) - rx[:, ::-1].argmax(1), 0)
        add(f"cp_box{t}", hh * ww / (GH * GW))
        add(f"cp_fill{t}", keep.sum((1, 2)) / np.maximum(hh * ww, 1))
    return np.stack(cols, 1), names


BASE_NAMES = ([f"dpc_{k}" for k in range(64)] + [f"dpr_{k}" for k in range(16)] + [f"gpc_{k}" for k in range(48)]
              + ["dn_medoid", "dn_share90", "dn_share95", "dn_m1", "dn_p1", "dn_m3", "dn_p3", "dn_m10", "dn_p10"])


def names() -> list[str]:
    return BASE_NAMES + change_features(np.zeros((1, GH * GW)))[1]


def token_features(cls, chg, cmap, pca) -> np.ndarray:
    """[n, 173] features from one video's stored tokens. pca = (mean and axes of cls, mean and axes of chg)."""
    mc, Vc, mg, Vg = pca
    n = len(cls)
    x, g, c = cls.astype(np.float32), chg.astype(np.float32), cmap.astype(np.float32) / 255
    pc = (x - mc) @ Vc
    w = c.mean(1) + 1e-4
    gp, i = (g - mg) @ Vg, np.arange(n)
    cs, cw = np.concatenate([np.zeros((1, Vg.shape[1])), np.cumsum(gp * w[:, None], 0)]), np.concatenate([[0], np.cumsum(w)])
    lo, hi = np.maximum(i - 2, 0), np.minimum(i + 3, n)
    gs = (cs[hi] - cs[lo]) / (cw[hi] - cw[lo])[:, None]
    u = x / np.linalg.norm(x, axis=1, keepdims=True)
    lag = [1 - (u * u[np.clip(i + s, 0, n - 1)]).sum(1) for s in (-1, 1, -3, 3, -10, 10)]
    return np.concatenate([pc, pc[:, :16] - np.median(pc[:, :16], 0), gs, np.stack([*_novelty(u), *lag], 1), change_features(c)[0]], 1).astype(np.float32)


# ----------------------------------------------------------------------------------------------- all videos

_W: dict = {}


def _beat() -> None:
    """In a worker process: tells the main process that the video is getting on. Elsewhere it does nothing."""
    if "beat" in _W:
        _W["beat"]()


def _init(threads: int, pca, expected):
    import torch
    torch.set_num_threads(threads)
    _W["pca"] = pca
    try:
        _W["net"] = load_net()
        check_probe(_W["net"], expected)
    except Exception as e:  # noqa: BLE001 - an exception here would only surface as a broken pool, without the reason
        # "network: " means that a new process would fail in the same way
        _W["error"] = ("" if memlog.out_of_memory(e) else "network: ") + f"{type(e).__name__}: {e}"


def _job(args):
    """(position, features or None, reason, memory of this process in MB). A failure of one video is reported, not raised."""
    k, frame_dir, n = args
    if "error" in _W:
        return k, None, _W["error"], memlog.current()
    try:
        t = video_tokens(_W["net"], frame_dir, n)
        if t is None:  # like an all-zero pixel table: the other inputs still count, these are missing
            log.warning("no readable frame in %s: DINOv2 inputs are missing for this video", frame_dir)
            return k, np.full((n, len(names())), np.nan, np.float32), "", memlog.current()
        return k, token_features(*t, _W["pca"]), "", memlog.current()
    except Exception as e:  # noqa: BLE001
        return k, None, f"{type(e).__name__}: {e}", memlog.current()


class WorkerDied(Exception):
    """The worker process ended, or was not ready in time."""


def _serve(conn) -> None:
    """A worker process: says that it runs, receives what to run, gets ready, says so (or why it cannot), then does one video per message."""
    try:
        conn.send("running")
        try:
            init, job, initargs = conn.recv()
            init(*initargs)
            why = _W.get("error", "")
        except Exception as e:  # noqa: BLE001
            why = f"{type(e).__name__}: {e}"
        conn.send(why)
        _W["beat"] = lambda: conn.send(BEAT)
        while not why and (args := conn.recv()) is not None:
            conn.send(job(args))
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass  # the main process is gone


class _Worker:
    """One spawned worker process and the pipe to it. `why` says why a worker that started cannot do any work.

    The process is started with nothing but the pipe. Python writes a new process's arguments into a pipe whose reading end it still holds
    itself, so with arguments larger than that pipe (64 KB; the PCA is 178 KB) the main process waits forever for a process that has died.
    Everything else is sent once the worker says that it runs, and a timer that kills it at the deadline ends any wait, read or write."""

    def __init__(self, init, job, initargs: tuple, timeout: float):
        ctx = mp.get_context("spawn")
        self.conn, theirs = ctx.Pipe()
        try:
            self.process = ctx.Process(target=_serve, args=(theirs,), daemon=True)
            self.process.start()
        except BaseException:
            self.conn.close()
            raise
        finally:
            theirs.close()  # so that the end of the worker closes the pipe
        def start_up():
            self._receive()
            self._send((init, job, initargs))
            return self._receive()
        try:
            self.why = self._within(timeout, start_up, f"the worker process was not ready after {timeout:g} s")
        except BaseException:
            self.kill()
            raise

    def _within(self, seconds: float, step, too_late: str):
        """step(), with the process killed if it takes longer, which ends any wait, read or write. What arrives too late is not used."""
        late = Event()

        def expire():
            late.set()
            self.process.kill()
        timer = Timer(seconds, expire)
        timer.daemon = True
        timer.start()
        died = value = None
        try:
            value = step()
        except WorkerDied as e:
            died = e
        finally:
            timer.cancel()
            timer.join()
        if late.is_set():
            raise WorkerDied(too_late)
        if died:
            raise died
        return value

    def _died(self) -> WorkerDied:
        self.process.join(EXIT_TIMEOUT)
        return WorkerDied(f"the worker process died (exit code {self.process.exitcode})")

    def _send(self, message) -> None:
        try:
            self.conn.send(message)
        except (BrokenPipeError, ConnectionResetError):
            raise self._died() from None

    def _receive(self):
        """The next message; WorkerDied if the process ends without one."""
        wait_ready([self.conn, self.process.sentinel])
        try:
            if self.conn.poll():
                return self.conn.recv()
        except (EOFError, OSError) as e:  # OSError: it ended in the middle of a message
            if memlog.out_of_memory(e):
                raise
        raise self._died()

    def call(self, args, stall: float):
        """The result of one video. WorkerDied if the process ends, or says nothing for `stall` seconds."""
        silent = f"the worker process made no progress for {stall:g} s"
        self._within(stall, lambda: self._send(args), silent)
        while (message := self._within(stall, self._receive, silent)) == BEAT:
            pass
        return message

    def close(self) -> None:
        """Asks the worker to end, kills it if it does not, and collects it."""
        try:
            self.conn.send(None)
        except OSError:
            pass
        self.process.join(EXIT_TIMEOUT)
        self.kill()

    def kill(self) -> None:
        if self.process.is_alive():
            self.process.kill()
        self.process.join(EXIT_TIMEOUT)
        self.conn.close()


def _lane(todo: deque, results: SimpleQueue, initargs: tuple, timeout: float, stall: float) -> None:
    """Works through `todo` with one worker process at a time and puts (position, features, memory, replaced or not) for each video, then
    None. An exception instead of a result ends the run.

    A process is replaced when it has grown by MAX_GROWTH_MB since its first video, so nothing that builds up inside it can last, and a
    healthy one stays however large it is. A video that fails for any reason, including a killed process or one that does not get ready, is
    tried once more in a new one."""
    worker, fresh = None, None
    try:
        while True:
            try:
                job = todo.popleft()
            except IndexError:
                return
            for last_try in (False, True):
                try:
                    if worker is None:
                        fresh = None
                        worker = _Worker(_init, _job, initargs, timeout)
                    why = worker.why
                    if not why:
                        _, X, why, mb = worker.call(job, stall)
                except WorkerDied as e:
                    why = str(e)  # killed from outside, most likely for memory, or stuck while starting
                except (OSError, MemoryError, RuntimeError) as e:
                    why = f"the worker process could not be used: {type(e).__name__}: {e}"
                if not why:
                    break
                if worker is not None:
                    worker.close()
                    worker = None
                if why.startswith("network: "):
                    raise DinoError(why[9:])
                if last_try:
                    raise WorkerError(f"{job[1]} failed twice, last: {why}")
                log.warning("%s failed, trying it again in a new process: %s", job[1], why)
                time.sleep(RETRY_PAUSE)
            fresh = mb if fresh is None else fresh
            grown = mb - fresh > MAX_GROWTH_MB
            results.put((job[0], X, mb, grown))
            if grown:
                worker.close()
                worker = None
    except Exception as e:  # noqa: BLE001 - raised again by run()
        results.put(e)
    finally:
        if worker is not None:
            worker.close()
        results.put(None)


def run(jobs: list[tuple[str, int]], pca, expected: np.ndarray, workers: int, threads: int = 1, say=log.info, tick=lambda done: None,
        startup_timeout: float | None = None, stall_timeout: float | None = None) -> list:
    """Features per (frame folder, rows); None only for a video without rows. Raises DinoError if the network itself is unusable, and
    WorkerError if a video stays without features. `tick(frames done)` is called at least once a second. A worker that is not ready within
    `startup_timeout` seconds (STARTUP_TIMEOUT), or that is silent for `stall_timeout` seconds (STALL_TIMEOUT) while it has a video, is
    killed and counts as a failed try."""
    out: list = [None] * len(jobs)
    todo = deque(sorted(((k, d, n) for k, (d, n) in enumerate(jobs) if n), key=lambda j: -j[2]))  # longest first: workers finish together
    total, done, t0, shown = sum(j[2] for j in todo), 0, time.perf_counter(), 0.0
    results, error, largest, replaced = SimpleQueue(), None, 0.0, 0
    lanes = min(workers, len(todo))
    for _ in range(lanes):
        limits = (startup_timeout or STARTUP_TIMEOUT, stall_timeout or STALL_TIMEOUT)
        Thread(target=_lane, args=(todo, results, (threads, pca, expected), *limits), daemon=True).start()
    while lanes:
        try:
            r = results.get(timeout=1)
        except Empty:
            tick(done)
            continue
        if r is None:
            lanes -= 1
            continue
        if not isinstance(r, Exception):
            k, X, mb, grown = r
            if out[k] is not None or len(X) != jobs[k][1]:
                r = WorkerError(f"{jobs[k][0]}: {'a second result' if out[k] is not None else f'{len(X)} rows'} for {jobs[k][1]} rows")
        if isinstance(r, Exception):
            error = error or r
            todo.clear()  # the lanes finish the video they are on and stop
            continue
        out[k], done, largest, replaced = X, done + jobs[k][1], max(largest, mb), replaced + grown
        tick(done)
        t = time.perf_counter() - t0
        if t - shown > 30 or done == total:
            say(f"DINOv2: {done}/{total} frames, {t:.0f} s, {done / t:.0f} frames/s, about {(total - done) * t / done / 60:.0f} min left, "
                f"largest worker {largest:.0f} MB, {replaced} replaced")
            shown = t
    if error:
        raise error
    if missing := [d for (d, n), x in zip(jobs, out) if n and x is None]:
        raise WorkerError(f"{len(missing)} videos without features, first {missing[0]}")
    return out
