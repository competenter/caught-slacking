#!/usr/bin/env python
"""Memory and speed of a complete X5b prediction with the real DINOv2 network over many frames. Linux only; no competition data is used.

    python scripts/x5b_memory_test.py make    TEST OUT [FRAMES]   invent recordings in the scoring box's test/ layout
    python scripts/x5b_memory_test.py observe TEST OUT            predict them once and record the memory every second
    python scripts/x5b_memory_test.py again   TEST OUT            repeat some videos: undisturbed, with replaced and with killed workers

`observe` starts bt.box.main as predict.py does, with its default settings, and watches it from another process. The only addition inside
the prediction is a note per batch: when it was finished, how long it took and a hash of each image. The network, the features, the worker
processes and their replacement are the code in bt/, unchanged. This says nothing about how good the predictions are.

Exit 0 if every check passed, 1 if one failed, 70 if the run was stopped because memory or time ran out.
"""
import csv
import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bt import feats_dino, memlog  # noqa: E402

HIDDEN = 90_000  # frames in the hidden set, as the organisers state
SUSPECT = 0.15  # MB per frame that would explain the failure of Ship #3 (docs/X5B_MEMORY.md)
BOUNDED = 0.05  # MB per frame; decided before the run: more than this after the first quarter counts as growth
MAX_ANON, MIN_FREE, MAX_SECONDS = 10_000, 2_000, 2_700  # stop the run: MB held by the processes, MB left on the machine, seconds
BATCH_LOG = "X5B_TEST_BATCHES"  # folder for the notes, one file per worker process


def image_hash(image: np.ndarray) -> str:
    return hashlib.blake2b(np.ascontiguousarray(image), digest_size=8).hexdigest()


def videos(test: Path) -> dict[str, int]:
    return {r["id"]: int(r["frames"]) for r in csv.DictReader(open(test / "videos.csv"))}


# ----------------------------------------------------------------------------------------------- invented recordings

def _draw(job) -> list[str]:
    """One recording: a page of small text in which lines change, 448 pixels wide like the box's frames. Returns a hash of each frame as
    the network will see it."""
    from PIL import Image
    folder, n, height, seed = job
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True)
    page = np.empty((height, 448, 3), np.uint8)
    page[:] = rng.integers(15, 60, 3)
    page[:, :60] = rng.integers(60, 90, 3)
    ink, paper = rng.integers(120, 230, 3), page[0, 100].copy()

    def write(k):
        y, width = 6 + 9 * k, int(rng.integers(10, 180))
        page[y:y + 5, 72:440] = paper
        letters = np.repeat(rng.random((5, width)) < 0.4, 2, 1)
        page[y:y + 5, 72:72 + 2 * width][letters] = ink

    lines = (height - 24) // 9
    for k in range(lines):
        write(k)
    still = range(n // 3, n // 3 + n // 4) if seed % 2 else range(0)
    out = []
    for t in range(n):
        if t not in still:
            for k in rng.integers(0, lines, 3):
                write(int(k))
        for bit in range(16):  # a clock, so that no two frames are the same file
            page[height - 12:height - 4, 300 + 8 * bit:308 + 8 * bit] = 255 * (t >> bit & 1)
        f = folder / f"{t:06d}.jpg"
        Image.fromarray(page).save(f, quality=75)
        with Image.open(f) as im:
            out.append(image_hash(feats_dino.resize(im)))
    return out


def make(test: Path, out: Path, frames: int) -> int:
    rng = np.random.default_rng(12)
    lengths: list[int] = []
    while sum(lengths) < frames:
        lengths.append(int(np.clip(rng.lognormal(np.log(42), 0.95), 1, 450)))
    lengths[-1] -= sum(lengths) - frames
    ids = [f"synth{k:04d}" for k in range(len(lengths))]
    z = np.load(ROOT / "bundle_x3" / "pca64.npz")
    mean, axes = z["mean"], z["comps"] if z["comps"].shape[0] == 64 else z["comps"].T
    embs = {}
    for v, n in zip(ids, lengths):
        walk = np.cumsum(rng.normal(0, 0.04, (n, 64)), 0) + rng.normal(0, 0.12, 64)
        e = mean + walk @ axes + rng.normal(0, 0.006, (n, 512))
        embs[v] = (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float16)
    test.mkdir(parents=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(test / "embeddings.npz", **embs)
    with open(test / "videos.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["id", "duration", "frames"], *([v, round(n - float(rng.uniform(0, 0.9)), 3), n] for v, n in zip(ids, lengths))])
    jobs = [(test / "frames" / v, n, int(rng.choice([252] * 8 + [280, 292])), 1000 + k) for k, (v, n) in enumerate(zip(ids, lengths))]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as ex:
        hashes = dict(zip(ids, ex.map(_draw, jobs)))
    every = [h for v in ids for h in hashes[v]]
    if len(set(every)) != frames:
        raise SystemExit(f"{frames - len(set(every))} invented frames are not unique")
    (out / "expected.json").write_text(json.dumps(hashes))
    size = np.median([f.stat().st_size for v in ids[:20] for f in (test / "frames" / v).iterdir()]) / 1024
    print(f"{len(ids)} invented videos of {min(lengths)} to {max(lengths)} frames (median {np.median(lengths):.0f}), {frames} different frames of "
          f"about {size:.0f} KB, content {hashlib.sha256(''.join(every).encode()).hexdigest()[:16]}")
    return 0


# ----------------------------------------------------------------------------------------------- inside the prediction

def noted_init(*args) -> None:
    """The production start of a worker process, then a note after every batch."""
    feats_dino._init(*args)
    real, fh = feats_dino.tokens, open(Path(os.environ[BATCH_LOG]) / f"{os.getpid()}.jsonl", "a", buffering=1)

    def tokens(net, images):
        t = time.perf_counter()
        result = real(net, images)
        s = time.perf_counter() - t
        fh.write(json.dumps({"t": time.time(), "s": round(s, 4), "images": [image_hash(im) for im in images]}) + "\n")
        return result
    feats_dino.tokens = tokens


def predict(test: Path, out: Path) -> int:
    """What predict.py does, with the notes, and with a copy of the features for the later comparison."""
    from bt import box
    run = feats_dino.run

    def kept(jobs, *args, **kw):
        result = run(jobs, *args, **kw)
        np.savez(out / "features.npz", **{Path(d).name: x for (d, _), x in zip(jobs, result)})
        return result
    feats_dino.run, feats_dino._init = kept, noted_init
    return box.main(["--model", "x5b", "--test-dir", str(test), "--out", str(out / "predictions.csv")])


# ----------------------------------------------------------------------------------------------- watching it

class Notes:
    """Reads the workers' notes while they are being written."""

    def __init__(self, folder: Path):
        self.folder, self.read, self.batches = folder, {}, []  # batches: (time, seconds, process, images)

    def update(self) -> None:
        for f in self.folder.glob("*.jsonl"):
            with open(f) as fh:
                fh.seek(self.read.get(f, 0))
                text = fh.read()
            whole = text[:text.rfind("\n") + 1]
            self.read[f] = self.read.get(f, 0) + len(whole)
            self.batches += [(b["t"], b["s"], int(f.stem), b["images"]) for b in map(json.loads, whole.splitlines())]

    def frames(self) -> dict[int, int]:
        n: Counter = Counter()
        for _, _, pid, images in self.batches:
            n[pid] += len(images)
        return dict(n)


def _pss(pid: int) -> float:
    try:
        return int(re.search(r"^Pss:\s+(\d+)", Path(f"/proc/{pid}/smaps_rollup").read_text(), re.M)[1]) / 1024
    except (OSError, TypeError):
        return 0.0


def _machine() -> dict[str, float]:
    m = {k: int(v.split()[0]) / 1024 for k, v in (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())}
    return {"free": m["MemAvailable"], "ram": m["MemTotal"], "host_swap": m["SwapTotal"] - m["SwapFree"]}


def growth(x, y, skip: float) -> dict[str, float]:
    """Slope of y over x in MB per frame after the first `skip` of the frames, from the medians of 12 equal blocks, with its standard error."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    edges = np.linspace(x.max() * skip, x.max(), 13)
    b = [(np.median(x[w]), np.median(y[w])) for a, c in zip(edges[:-1], edges[1:]) if (w := (x >= a) & (x <= c)).any()]
    if len(b) < 5:
        return {"slope": float("nan"), "error": float("nan"), "first": float("nan"), "last": float("nan")}
    bx, by = np.array(b).T
    p, cov = np.polyfit(bx, by, 1, cov=True)
    return {"slope": float(p[0]), "error": float(cov[0][0] ** 0.5), "first": float(by[0]), "last": float(by[-1])}


def observe(test: Path, out: Path) -> int:
    folder = out / "batches"
    folder.mkdir(parents=True)
    notes, box, me, lines = Notes(folder), memlog.Container(), os.getpid(), []
    want = json.loads((out / "expected.json").read_text())
    total, t0, state = sum(map(len, want.values())), time.time(), {"stage": "pixel features"}
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "predict", str(test), str(out)], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True, env={**os.environ, BATCH_LOG: str(folder)})

    def listen():
        with open(out / "prediction.log", "w", buffering=1) as fh:
            for line in child.stdout:
                lines.append(line.rstrip())
                fh.write(f"[{time.time() - t0:7.1f} s] {line.rstrip()}\n")
                print(f"[{time.time() - t0:7.1f} s]   {line.rstrip()}", flush=True)
                if m := re.match(r"memory, (.+), highest values", line):
                    state["stage"] = {"pixel features": "DINOv2", "DINOv2": "models"}.get(m[1], "end")
    reader = threading.Thread(target=listen, daemon=True)
    reader.start()
    samples, stopped, shown, last_pss = [], "", -30.0, -10.0
    with open(out / "samples.jsonl", "w", buffering=1) as fh:
        while child.poll() is None:
            t, found = time.time() - t0, memlog.processes() or {}
            notes.update()
            own = found.pop(me, {"rss": 0.0, "anon": 0.0})
            work = {p: s for p, s in found.items() if p != child.pid and not memlog._is_helper(p)}
            c = {k: v for k, v in box.read().items() if v is not None}
            s = {"t": round(t, 2), "stage": state["stage"], "frames": sum(notes.frames().values()), "own": notes.frames(),
                 "main": found.get(child.pid, {}).get("rss", 0.0), "workers": {p: round(x["rss"], 1) for p, x in work.items()},
                 "rss": sum(x["rss"] for x in found.values()), "anon": sum(x["anon"] for x in found.values()),
                 "swap": sum(x["swap"] for x in found.values()), "observer": own["rss"], "observer_anon": own["anon"], "container": c, **_machine()}
            if t - last_pss >= 10:
                last_pss, s["pss"] = t, sum(map(_pss, found))
            samples.append(s)
            fh.write(json.dumps(s, default=lambda v: round(v, 1)) + "\n")
            if t - shown >= 30:
                shown = t
                print(f"[{t:7.1f} s] {s['stage']}, {s['frames']} of {total} frames: main {s['main']:.0f}, {len(work)} workers "
                      f"({' '.join(f'{v:.0f}' for v in s['workers'].values())}), sum of RSS {s['rss']:.0f} MB, not shared {s['anon']:.0f}; container "
                      + ", ".join(f"{k} {c[k]:.0f}" for k in ("used", "peak", "anon", "file", "kernel", "swap", "killed") if k in c)
                      + f"; machine {s['free']:.0f} MB free", flush=True)
            if s["anon"] > MAX_ANON or s["free"] < MIN_FREE or t > MAX_SECONDS:
                stopped = f"processes hold {s['anon']:.0f} MB, machine has {s['free']:.0f} MB left, {t:.0f} s"
                print(f"STOPPED: {stopped}", flush=True)
                os.killpg(child.pid, signal.SIGKILL)
                break
            time.sleep(max(0.0, t0 + t + 1 - time.time()))
    code = child.wait()
    reader.join(timeout=10)
    notes.update()
    return report(test, out, samples, notes, lines, want, code, stopped, box.version)


def report(test, out, samples, notes, lines, want, code, stopped, cgroup) -> int:
    log, sizes, total = "\n".join(lines), {v: len(h) for v, h in want.items()}, sum(map(len, want.values()))
    checks: dict[str, bool] = {"the run was not stopped": not stopped, "the prediction ended with exit 0": code == 0}
    seen = Counter(h for b in notes.batches for h in b[3])
    expected = {h for hashes in want.values() for h in hashes}
    checks["every frame went through the network exactly once"] = set(seen) == expected and set(seen.values()) == {1}
    done = re.search(r"complete: (\d+) of (\d+) videos predicted", log)
    checks["every video was predicted"] = bool(done) and int(done[1]) == int(done[2]) == len(want)
    try:
        X = np.load(out / "features.npz")
        checks["features: one finite row per frame, one table per video"] = (
            set(X.files) == set(want) and all(X[v].shape == (n, 173) and np.isfinite(X[v][:, :128]).all() for v, n in sizes.items()))
    except OSError:
        checks["features: one finite row per frame, one table per video"] = False
    try:
        rows = [r["id"] for r in csv.DictReader(open(out / "predictions.csv"))]
        blocks = [v for k, v in enumerate(rows) if not k or rows[k - 1] != v]
        checks["predictions.csv: known videos, each in one block"] = set(blocks) <= set(want) and len(blocks) == len(set(blocks))
    except OSError:
        checks["predictions.csv: known videos, each in one block"] = False
    replaced = int(m[-1]) if (m := re.findall(r"(\d+) replaced", log)) else 0
    retries, workers = log.count("trying it again"), len(notes.frames())
    r = {"exit": code, "stopped": stopped, "videos": len(want), "frames": total, "frames_seen": sum(seen.values()), "cgroup": cgroup, "samples": len(samples),
         "replaced": replaced, "retries": retries, "worker_processes": workers, "warnings": sum("WARNING" in line for line in lines),
         "machine": {"ram": samples[0]["ram"], "cpus": os.cpu_count()}}
    timing = re.search(r"timing (\{.*\})", log)
    r["timing"] = json.loads(timing[1]) if timing else {}
    top = {k: max(samples, key=lambda s: s[k]) for k in ("rss", "anon", "main")}
    r["peak"] = {"sum_of_rss": top["rss"]["rss"], "sum_of_rss_stage": top["rss"]["stage"], "not_shared": top["anon"]["anon"], "main": top["main"]["main"],
                 "worker": max((v for s in samples for v in s["workers"].values()), default=0.0), "pss": max(s.get("pss", 0.0) for s in samples),
                 "swap": max(s["swap"] for s in samples), "host_swap": max(s["host_swap"] for s in samples), "least_free": min(s["free"] for s in samples),
                 **{f"container_{k}": max(s["container"].get(k, 0.0) for s in samples) for k in ("used", "peak", "anon", "file", "kernel", "swap", "killed")}}
    r["stages"] = {k: {"seconds": S[-1]["t"] - S[0]["t"], "sum_of_rss": max(s["rss"] for s in S), "main": max(s["main"] for s in S),
                       "container": max(s["container"].get("used", 0.0) for s in S), "container_anon": max(s["container"].get("anon", 0.0) for s in S)}
                   for k in ("pixel features", "DINOv2", "models") if (S := [s for s in samples if s["stage"] == k])}
    D = [s for s in samples if s["stage"] == "DINOv2" and 0 < s["frames"] < total]
    B = sorted(notes.batches)
    if len(D) > 20 and B:
        x = [s["frames"] for s in D]
        series = {"container, anonymous": [s["container"].get("anon", float("nan")) for s in D], "container, all": [s["container"].get("used", float("nan")) for s in D],
                  "container, files": [s["container"].get("file", float("nan")) for s in D], "sum of RSS": [s["rss"] for s in D], "main process": [s["main"] for s in D]}
        r["growth"] = {k: {f"after {q:.0%}": growth(x, y, q) for q in (0.1, 0.25, 0.5)} for k, y in series.items()}
        for pid, n in notes.frames().items():
            W = [(s["own"][pid], s["workers"][pid]) for s in D if s["own"].get(pid) and pid in s["workers"]]
            if len(W) > 20:
                r["growth"][f"worker {pid}, {n} own frames"] = {f"after {q:.0%}": growth(*zip(*W), q) for q in (0.1, 0.25, 0.5)}
        g = [r["growth"][k]["after 25%"]["slope"] for k in ("container, anonymous", "sum of RSS") if np.isfinite(r["growth"][k]["after 25%"]["slope"])]
        checks[f"memory grew by less than {BOUNDED} MB per frame after the first quarter"] = bool(g) and max(g) < BOUNDED
        P = [s for s in D if "pss" in s and "anon" in s["container"]]
        if P:  # each page once: the kernel's count for the group against the sum over its processes
            r["consistency"] = {k: float(np.median(v)) for k, v in {
                "sum of RSS": [s["rss"] + s["observer"] for s in P], "shared pages counted once (PSS)": [s["pss"] for s in P],
                "processes, not shared": [s["anon"] + s["observer_anon"] for s in P], "container, anonymous": [s["container"]["anon"] for s in P],
                "container, files": [s["container"]["file"] for s in P], "container, kernel": [s["container"].get("kernel", 0.0) for s in P],
                "container, all": [s["container"]["used"] for s in P]}.items()}
        full = np.array([b[1] for b in B if len(b[3]) == feats_dino.BATCH])
        first, last = B[0][0] - B[0][1], B[-1][0]
        quarter = len(full) // 4
        r["speed"] = {"network_seconds": last - first, "frames_per_second": total / (last - first), "start_seconds": max(r["timing"].get("dino", 0) - (last - first), 0),
                      "batch_seconds": dict(zip(("median", "p95", "max"), map(float, np.quantile(full, (0.5, 0.95, 1))))), "batches": len(B),
                      "batch_median_first_quarter": float(np.median(full[:quarter])), "batch_median_last_quarter": float(np.median(full[-quarter:]))}
        if T := r["timing"]:
            k = HIDDEN / total
            rest = (T["pix"] + T["clip_sem"] + T["model"]) * k
            r["speed"]["hidden_minutes_on_this_machine"] = (r["speed"]["start_seconds"] + HIDDEN / r["speed"]["frames_per_second"] + rest) / 60
    else:
        checks["enough samples to judge the memory"] = False
    r["checks"] = checks
    (out / "result.json").write_text(json.dumps(r, indent=1))
    p = r["peak"]
    md = ["### X5b with the real DINOv2 network", "", "| | |", "|---|---|", f"| frames, videos | {sum(seen.values())} of {total}, {len(want)} |",
          f"| highest sum of RSS | {p['sum_of_rss']:.0f} MB ({p['sum_of_rss_stage']}) |", f"| largest worker | {p['worker']:.0f} MB |",
          f"| highest container memory | {p['container_peak'] or p['container_used']:.0f} MB, anonymous {p['container_anon']:.0f} MB |",
          f"| swap | {p['container_swap']:.0f} MB |", f"| workers replaced, videos tried again | {replaced}, {retries} |"]
    if "speed" in r:
        s = r["speed"]
        md += [f"| speed | {s['frames_per_second']:.1f} frames per second over {s['network_seconds']:.0f} s |",
               f"| batch of 16 | {s['batch_seconds']['median']:.2f} s (95%: {s['batch_seconds']['p95']:.2f}, max {s['batch_seconds']['max']:.2f}) |"]
        md += [f"| growth, {k}, after the first quarter | {v['after 25%']['slope']:+.4f} ± {v['after 25%']['error']:.4f} MB per frame |" for k, v in r["growth"].items()]
        if "hidden_minutes_on_this_machine" in s:
            md += [f"| {HIDDEN:,} frames on a machine like this one, extrapolated | {s['hidden_minutes_on_this_machine']:.0f} min |"]
        md += ["", f"Growth of {SUSPECT} MB per frame would explain the failure of Ship #3. The time says nothing certain about the scoring box."]
    show("Checks", checks, md)
    print(json.dumps(r, indent=1), flush=True)
    return 70 if stopped else 0 if all(checks.values()) else 1


def show(title: str, checks: dict[str, bool], md: list[str]) -> None:
    md = [*md, "", f"{title}:", "", *(f"* {'passed' if ok else '**FAILED**'}: {k}" for k, ok in checks.items()), ""]
    print("\n".join(md), flush=True)
    if path := os.environ.get("SUMMARY"):
        with open(path, "a") as fh:
            fh.write("\n".join(md) + "\n")


# ----------------------------------------------------------------------------------------------- the same videos again

def again(test: Path, out: Path) -> int:
    """The features must not depend on the order, on a replaced worker or on a killed one; and a video that cannot be done ends the run."""
    from bt import box
    logging.basicConfig(format="    %(levelname)s %(message)s")
    bundle, first, size = box.load_bundle(ROOT / "bundle_x5b", "x5b"), np.load(out / "features.npz"), videos(test)
    want, normal = json.loads((out / "expected.json").read_text()), feats_dino.MAX_GROWTH_MB
    workers, checks, info = max(1, min(8, os.cpu_count() or 1) // 2), {}, {}
    feats_dino._init = noted_init
    middle = [v for v, n in size.items() if 40 <= n <= 90]

    def once(label, ids, growth_mb=normal, kills=0):
        folder, stop, killed = out / f"again_{label}", threading.Event(), []
        folder.mkdir()
        os.environ[BATCH_LOG] = str(folder)

        def killer():
            while not stop.wait(0.05) and len(killed) < kills:
                for f in folder.glob("*.jsonl"):  # it has finished a batch, so it is in the middle of a video
                    if f.stem not in killed and f.stat().st_size and len(killed) < kills:
                        os.kill(int(f.stem), signal.SIGKILL)
                        killed.append(f.stem)
        th = threading.Thread(target=killer, daemon=True)
        th.start()
        feats_dino.MAX_GROWTH_MB, said, t = growth_mb, [], time.time()
        X = feats_dino.run([(str(test / "frames" / v), size[v]) for v in ids], bundle["_dino"], bundle["_probe"], workers=workers, threads=2, say=said.append)
        feats_dino.MAX_GROWTH_MB = normal
        stop.set()
        th.join()
        notes = Notes(folder)
        notes.update()
        seen = Counter(h for b in notes.batches for h in b[3])
        replaced = int(re.search(r"(\d+) replaced", said[-1])[1])
        same = [x.tobytes() == first[v].tobytes() for v, x in zip(ids, X)]
        info[label] = {"videos": len(ids), "frames": sum(size[v] for v in ids), "same_bytes": sum(same), "replaced": replaced, "killed": len(killed),
                       "processes": len(notes.read), "largest_difference": max(float(np.nanmax(np.abs(x - first[v]))) for v, x in zip(ids, X)),
                       "frames_more_than_once": sum(n > 1 for n in seen.values()), "seconds": round(time.time() - t)}
        print(label, info[label], flush=True)
        checks[f"{label}: the same bytes for all {len(ids)} videos"] = all(same) and len(X) == len(ids)
        checks[f"{label}: no frame is missing"] = {h for v in ids for h in want[v]} <= set(seen)
        return info[label]

    a = once("undisturbed", list(size)[::-1][::13])
    checks["undisturbed: every frame exactly once"] = not a["frames_more_than_once"]
    b = once("replaced", middle[:4], growth_mb=-1)  # after every video
    checks["replaced: a new process per video, every frame exactly once"] = b["replaced"] == b["processes"] == 4 and not b["frames_more_than_once"]
    c = once("killed", middle[4:8], kills=1)
    checks["killed: one worker was killed in the middle of a video and its video repeated"] = c["killed"] == 1 and c["processes"] > workers

    # Every worker is killed as soon as it has loaded torch: exit 3 and no output. Not earlier: a worker reads its start data (178 KB through
    # a pipe of 64 KB) only after its first imports, and the run waits forever if it dies before that. See docs/X5B_MEMORY.md.
    small = out / "small"
    small.mkdir()
    (small / "frames").symlink_to(test / "frames")
    (small / "embeddings.npz").symlink_to(test / "embeddings.npz")
    (small / "videos.csv").write_text("id,duration,frames\n" + "".join(f"{v},{size[v]},{size[v]}\n" for v in middle[:2]))
    p = subprocess.Popen([sys.executable, str(ROOT / "predict.py"), "--test-dir", str(small), "--out", str(small / "predictions.csv")], stderr=subprocess.PIPE, text=True)
    stop, victims = threading.Event(), set()

    def hunter():
        while not stop.wait(0.05):
            for pid in memlog.processes() or {}:
                try:
                    if b"spawn_main" in Path(f"/proc/{pid}/cmdline").read_bytes() and "libtorch_cpu" in Path(f"/proc/{pid}/maps").read_text():
                        os.kill(pid, signal.SIGKILL)
                        victims.add(pid)
                except OSError:
                    pass
    th = threading.Thread(target=hunter, daemon=True)
    th.start()
    try:
        err = p.communicate(timeout=180)[1]
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        err = "still running after 180 s"
    stop.set()
    th.join()
    print("\n".join("    " + line for line in err.splitlines() if "memory, " not in line), f"\nevery worker killed ({len(victims)}): exit {p.returncode}", flush=True)
    info["unrecoverable"] = {"exit": p.returncode, "killed": len(victims), "output": (small / "predictions.csv").exists()}
    checks["every worker killed: exit 3, no predictions.csv"] = p.returncode == 3 and not (small / "predictions.csv").exists()
    (out / "again.json").write_text(json.dumps({"checks": checks, **info}, indent=1))
    show("The same videos again", checks, [])
    return 0 if all(checks.values()) else 1


def main() -> int:
    if len(sys.argv) < 4 or sys.argv[1] not in ("make", "observe", "predict", "again") or not sys.platform.startswith("linux"):
        print(__doc__, file=sys.stderr)
        return 2
    test, out = Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
    if sys.argv[1] == "make":
        return make(test, out, int(sys.argv[4]) if len(sys.argv) > 4 else 12_000)
    return {"observe": observe, "predict": predict, "again": again}[sys.argv[1]](test, out)


if __name__ == "__main__":
    sys.exit(main())
