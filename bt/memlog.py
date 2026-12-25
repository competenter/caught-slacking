"""How much memory this run uses, in MB, for the log and for limiting the life of worker processes.

Linux: read from /proc and the container's own counters. Elsewhere only this process's peak is known, and the rest is None.
Nothing here raises: a missing counter must never stop a prediction.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROC = Path("/proc")
MB = 2 ** 20


def _status(key: str) -> float | None:
    try:
        for line in (PROC / "self" / "status").read_text().splitlines():
            if line.startswith(key + ":"):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def peak() -> float:
    """Highest resident memory of this process so far."""
    import resource
    top = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return top / (MB if sys.platform == "darwin" else 1024)


def current() -> float:
    """Resident memory of this process now (its peak where the current value cannot be read)."""
    now = _status("VmRSS")
    return peak() if now is None else now


def tree() -> float | None:
    """This process and all its descendants, with shared pages counted once."""
    children: dict[int, list[int]] = {}
    try:
        pids = [int(p.name) for p in PROC.iterdir() if p.name.isdigit()]
    except OSError:
        return None
    for pid in pids:
        try:
            parent = int((PROC / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue  # it ended while we were looking
        children.setdefault(parent, []).append(pid)
    todo, total = [os.getpid()], 0.0
    while todo:
        pid = todo.pop()
        todo += children.get(pid, [])
        try:
            text = (PROC / str(pid) / "smaps_rollup").read_text()
            total += next(int(line.split()[1]) for line in text.splitlines() if line.startswith("Pss:")) / 1024
        except (OSError, ValueError, StopIteration):
            continue
    return total or None


def container() -> tuple[float, float | None] | None:
    """(used, limit) of the container; used includes the file cache, limit is None without one."""
    for used, limit in (("memory.current", "memory.max"), ("memory/memory.usage_in_bytes", "memory/memory.limit_in_bytes")):
        try:
            now = int((Path("/sys/fs/cgroup") / used).read_text()) / MB
            top = (Path("/sys/fs/cgroup") / limit).read_text().strip()
            return now, None if top == "max" or int(top) >= 2 ** 60 else int(top) / MB
        except (OSError, ValueError):
            continue
    return None


def line(stage: str) -> str:
    """One log line, e.g. `memory after pixels: main process 190 MB (peak 210), all processes 190 MB, container 2400 of 16384 MB`."""
    text = f"memory after {stage}: main process {current():.0f} MB (peak {peak():.0f})"
    if (all_processes := tree()) is not None:
        text += f", all processes {all_processes:.0f} MB"
    if (box := container()) is not None:
        text += f", container {box[0]:.0f}" + (f" of {box[1]:.0f}" if box[1] else "") + " MB"
    return text
