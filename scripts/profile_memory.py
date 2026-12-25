#!/usr/bin/env python
"""Run a command and record the memory of every process below it, four times a second. Linux only (reads /proc and the cgroup).

    python scripts/profile_memory.py samples.jsonl python predict.py --model x5b

Prints the command's own log with times, then the peak and the course of the run. `all` counts shared pages once (PSS). `anon` and `cache`
are the container's counters: the kernel can drop the cache when memory runs short, but not the anonymous memory.
"""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

CGROUP = Path("/sys/fs/cgroup")
MB = 2 ** 20


def tree(root: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                children.setdefault(int((p / "stat").read_text().rsplit(")", 1)[1].split()[1]), []).append(int(p.name))
            except (OSError, IndexError):
                pass
    todo, out = [root], []
    while todo:
        pid = todo.pop()
        out.append(pid)
        todo += children.get(pid, [])
    return out


def pss(pid: int) -> float | None:
    try:
        text = Path(f"/proc/{pid}/smaps_rollup").read_text()
        return next(int(line.split()[1]) for line in text.splitlines() if line.startswith("Pss:")) / 1024
    except (OSError, StopIteration):
        return None


def container() -> dict[str, float]:
    try:
        stat = dict(line.split() for line in (CGROUP / "memory.stat").read_text().splitlines())
        return {"anon": int(stat["anon"]) / MB, "cache": int(stat["file"]) / MB, "kernel": int(stat["kernel"]) / MB,
                "used": int((CGROUP / "memory.current").read_text()) / MB}
    except (OSError, KeyError, ValueError):
        return {}


def main() -> int:
    if len(sys.argv) < 3 or not sys.platform.startswith("linux"):
        print(__doc__, file=sys.stderr)
        return 2
    start, samples = time.time(), []
    child = subprocess.Popen(sys.argv[2:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")

    def show():
        for line in child.stdout:
            print(f"[{time.time() - start:7.1f} s] {line.rstrip()}", flush=True)
    reader = threading.Thread(target=show)
    reader.start()
    with open(sys.argv[1], "w", buffering=1) as fh:
        while child.poll() is None:
            each = {pid: round(m, 1) for pid in tree(child.pid) if (m := pss(pid)) is not None}
            samples.append({"t": round(time.time() - start, 2), "all": round(sum(each.values()), 1), "processes": each,
                            **{k: round(v, 1) for k, v in container().items()}})
            fh.write(json.dumps(samples[-1]) + "\n")
            time.sleep(0.25)
    reader.join()
    top = max(samples, key=lambda s: s["all"])
    print(f"exit {child.returncode} after {time.time() - start:.0f} s; peak of all processes {top['all']:.0f} MB at {top['t']:.0f} s, "
          f"largest single process {max(max(s['processes'].values(), default=0) for s in samples):.0f} MB, "
          + ", ".join(f"{k} at most {max(s.get(k, 0) for s in samples):.0f} MB" for k in ("anon", "cache", "kernel", "used")))
    for i in range(12):
        s = samples[i * (len(samples) - 1) // 11]
        print(f"  {s['t']:7.1f} s  all {s['all']:6.0f} MB  processes", sorted((round(v) for v in s["processes"].values()), reverse=True)[:9])
    return child.returncode


if __name__ == "__main__":
    sys.exit(main())
