"""Memory of a running prediction, in MB: every process, the container, and how far the run has got.

Linux only: /proc for the processes, cgroup v2 or v1 for the container. Elsewhere only this process's own peak is known, and the log says
what is missing. Nothing here raises: a missing counter must never stop a prediction. Only the latest values and the maxima are kept.

Resident memory (RSS) counts a library that several processes share once per process, so the sum over the processes is an upper bound.
The container's counter has each page once, but includes the file cache, which the kernel can drop when memory runs short.
"""

from __future__ import annotations

import errno
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread

PROC, CGROUP = Path("/proc"), Path("/sys/fs/cgroup")
MB = 2 ** 20


def out_of_memory(e: BaseException | None) -> bool:
    """Whether an exception, or one it was raised from, says that memory (or file handles) ran out: never a property of the input."""
    while e is not None:
        if isinstance(e, MemoryError) or isinstance(e, OSError) and e.errno in (errno.ENOMEM, errno.EMFILE, errno.ENFILE):
            return True
        text = str(e).lower()  # torch raises a RuntimeError, and Pillow an OSError without a number
        if isinstance(e, (RuntimeError, OSError)) and any(s in text for s in ("allocate memory", "out of memory", "not enough memory", "bad_alloc")):
            return True
        e = e.__cause__ or e.__context__
    return False


# ----------------------------------------------------------------------------------------------- processes

def _status(pid) -> dict[str, float] | None:
    """Parent, and memory in MB, of one process; None if it is gone or there is no /proc."""
    try:
        f = dict(line.split(":", 1) for line in (PROC / str(pid) / "status").read_text().splitlines() if ":" in line)
        mb = {k: int(f[name].split()[0]) / 1024 if name in f else 0.0
              for k, name in (("rss", "VmRSS"), ("peak", "VmHWM"), ("swap", "VmSwap"), ("anon", "RssAnon"))}
        return {"parent": int(f["PPid"]), **mb}
    except (OSError, ValueError, KeyError, IndexError):
        return None


def _is_helper(pid: int) -> bool:
    """Python's own small service processes, which do no work for the prediction."""
    try:
        line = (PROC / str(pid) / "cmdline").read_bytes()
    except OSError:
        return True  # it just ended
    return b"resource_tracker" in line or b"forkserver" in line


def processes() -> dict[int, dict[str, float]] | None:
    """This process (first) and all its descendants; None where they cannot be read."""
    me = os.getpid()
    try:
        pids = [int(p.name) for p in PROC.iterdir() if p.name.isdigit()]
    except OSError:
        return None
    found = {pid: s for pid in pids if (s := _status(pid)) is not None}
    if me not in found:
        return None
    children: dict[int, list[int]] = {}
    for pid, s in found.items():
        children.setdefault(int(s["parent"]), []).append(pid)
    out, todo = {}, [me]
    while todo:
        pid = todo.pop()
        out[pid] = found[pid]
        todo += [c for c in children.get(pid, []) if c not in out]
    return out


def peak() -> float:
    """Highest resident memory of this process so far."""
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (MB if sys.platform == "darwin" else 1024)


def current() -> float:
    """Memory this process holds now, swapped-out pages included (its peak where that cannot be read)."""
    s = _status("self")
    return peak() if s is None else s["rss"] + s["swap"]


# ----------------------------------------------------------------------------------------------- container

def _number(path: Path) -> float | None:
    """A cgroup file with one number, in MB; None if it is missing or means "no limit"."""
    try:
        text = path.read_text().strip()
        return None if text == "max" or int(text) >= 2 ** 60 else int(text) / MB
    except (OSError, ValueError):
        return None


def _table(path: Path) -> dict[str, int]:
    try:
        return {k: int(v) for k, v in (line.split() for line in path.read_text().splitlines())}
    except (OSError, ValueError):
        return {}


class Container:
    """Counters of the control group this process is in. `version` is 2, 1 or None."""

    def __init__(self):
        self.version, self.dir, self.base = None, None, None
        own = {}
        try:
            for line in (PROC / "self" / "cgroup").read_text().splitlines():  # "0::/path" (v2) or "7:memory:/path" (v1)
                _, kinds, path = line.split(":", 2)
                if not kinds or "memory" in kinds.split(","):
                    own[1 if kinds else 2] = path.strip("/")
        except (OSError, ValueError):
            pass
        for version, base, name in ((2, CGROUP, "memory.current"), (1, CGROUP / "memory", "memory.usage_in_bytes")):
            for d in (base / own.get(version, ""), base):  # inside a container the group is usually mounted as the root
                if self.version is None and (d / name).is_file():
                    self.version, self.dir, self.base = version, d, base

    def limit(self) -> float | None:
        """The lowest limit of this group and the groups around it."""
        name, d, found = "memory.max" if self.version == 2 else "memory.limit_in_bytes", self.dir, []
        while d is not None:
            found.append(_number(d / name))
            d = d.parent if d != self.base and self.base in d.parents else None
        return min((x for x in found if x is not None), default=None)

    def read(self) -> dict[str, float | None]:
        """used, peak, limit, swap, anon, file, shmem, kernel in MB and the number of killed processes; None for what is not there."""
        if self.version is None:
            return {}
        if self.version == 2:
            stat, events = _table(self.dir / "memory.stat"), _table(self.dir / "memory.events")
            out = {"used": _number(self.dir / "memory.current"), "peak": _number(self.dir / "memory.peak"),
                   "swap": _number(self.dir / "memory.swap.current")}
            names = {"anon": "anon", "file": "file", "shmem": "shmem", "kernel": "kernel"}
        else:
            stat, events = _table(self.dir / "memory.stat"), _table(self.dir / "memory.oom_control")
            out = {"used": _number(self.dir / "memory.usage_in_bytes"), "peak": _number(self.dir / "memory.max_usage_in_bytes")}
            both = _number(self.dir / "memory.memsw.usage_in_bytes")
            out["swap"] = None if both is None or out["used"] is None else max(both - out["used"], 0.0)
            names = {"anon": "total_rss", "file": "total_cache", "shmem": "total_shmem"}
        out |= {k: stat[name] / MB if name in stat else None for k, name in names.items()}
        if self.version == 1:
            out["kernel"] = _number(self.dir / "memory.kmem.usage_in_bytes")
        return out | {"limit": self.limit(), "killed": events.get("oom_kill")}


# ----------------------------------------------------------------------------------------------- monitor

class Monitor:
    """Follows a run through its stages. `tick` is called by the loops that wait for worker processes: it reads the counters at most once
    a second and logs every 30 s, and at once when memory jumps. It starts no thread, because processes are forked in one of the stages.
    A stage that blocks instead of looping runs inside `with monitor.watching():`."""

    EVERY, LOG_EVERY, JUMP = 1.0, 30.0, 500.0  # seconds, seconds, MB

    def __init__(self, log):
        self.log, self.box, self.t0 = log, Container(), time.monotonic()
        self.stage, self.total, self.done = "start", None, 0
        self.highest: dict[str, dict[str, float]] = {}  # per stage
        self._sampled = self._logged = float("-inf")
        self._logged_mb = 0.0
        missing = self.missing()
        if missing:
            log("memory log: not available on this system: " + ", ".join(missing))

    def missing(self) -> list[str]:
        out = [] if processes() is not None else ["memory and number of worker processes", "current memory of the main process", "swap"]
        c = self.box.read()
        if not c:
            return out + ["container counters"]
        return out + [f"container {name}" for k, name in (("used", "memory"), ("peak", "peak"), ("limit", "limit"), ("swap", "swap"),
                                                          ("killed", "count of killed processes")) if c[k] is None]

    def start(self, stage: str, total: int | None = None) -> None:
        self.stage, self.total, self.done = stage, total, 0
        self.highest[stage] = {}
        self._logged, self._logged_mb = time.monotonic(), 0.0  # the first regular line after LOG_EVERY, or at the first jump
        self._sample()
        self._sampled = float("-inf")  # look again at the first tick, when the workers exist, also in a very short stage

    def tick(self, done: int | None = None) -> None:
        if done is not None:
            self.done = done
        now = time.monotonic()
        if now - self._sampled < self.EVERY:
            return
        s = self._sample()
        if now - self._logged >= self.LOG_EVERY or s["all"] > self._logged_mb + self.JUMP:
            self._logged, self._logged_mb = now, max(self._logged_mb, s["all"])
            self.log(self._line(s))

    def end(self) -> dict[str, float]:
        """Logs and returns the highest values of the stage."""
        self._sample()
        h = self.highest[self.stage]
        text = f"memory, {self.stage}, highest values: main process {h['main']:.0f} MB"
        if h["known"]:
            text += (f", {h['workers']:.0f} worker processes, largest {h['worker']:.0f} MB, all processes {h['all']:.0f} MB"
                     f" ({h['anon']:.0f} not shared with files), swap {h['swap']:.0f} MB")
        if "used" in h:
            text += f"; container {h['used']:.0f} MB, of which files {h.get('file', 0):.0f}, processes killed for memory {h.get('killed', 0):.0f}"
        self.log(text)
        return h

    @contextmanager
    def watching(self):
        """Samples from a thread while the main thread is busy. Not for stages that fork."""
        stop = Event()

        def watch():
            while not stop.wait(self.EVERY):
                self.tick()
        thread = Thread(target=watch, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()

    def _sample(self) -> dict:
        self._sampled = time.monotonic()
        found, c = processes(), self.box.read()
        if found is None:
            s = {"known": 0.0, "main": peak(), "all": 0.0, "sizes": []}
        else:
            main, *rest = found.items()
            work = [p for pid, p in rest if not _is_helper(pid)]
            s = {"known": 1.0, "main": main[1]["rss"], "sizes": sorted((p["rss"] for p in work), reverse=True), "workers": float(len(work)),
                 "worker": max((p["peak"] for p in work), default=0.0),  # the kernel's own maximum, so nothing between samples is missed
                 **{k: sum(p[name] for p in found.values()) for k, name in (("all", "rss"), ("anon", "anon"), ("swap", "swap"))}}
        s["box"] = c
        high = self.highest.setdefault(self.stage, {})
        for k, v in [*s.items(), *((k, c.get(k)) for k in ("used", "file", "killed"))]:
            if isinstance(v, float) or k == "killed" and v is not None:
                high[k] = max(high.get(k, v), v)
        return s

    def _line(self, s: dict) -> str:
        text = f"memory, {self.stage}, {time.monotonic() - self.t0:.0f} s"
        if self.total is not None:
            text += f", {self.done} of {self.total} frames"
        text += f": main process {s['main']:.0f} MB"
        if s["known"]:
            text += (f", {len(s['sizes'])} workers" + (f" ({' '.join(f'{x:.0f}' for x in s['sizes'][:8])})" if s["sizes"] else "")
                     + f", all processes {s['all']:.0f} MB, swap {s['swap']:.0f}")
        c = s["box"]
        if c.get("used") is not None:
            text += f"; container {c['used']:.0f}" + (f" of {c['limit']:.0f}" if c["limit"] else "") + " MB"
            parts = [f"{name} {c[k]:.0f}" for k, name in (("peak", "peak"), ("anon", "anonymous"), ("file", "files"), ("shmem", "shared memory"),
                                                           ("kernel", "kernel"), ("swap", "swap"), ("killed", "killed")) if c.get(k) is not None]
            text += f" ({', '.join(parts)})" if parts else ""
        return text
