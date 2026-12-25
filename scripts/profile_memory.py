#!/usr/bin/env python
"""Run a command and record the memory of every process below it, four times a second. Linux only (reads /proc and the cgroup).

    python scripts/profile_memory.py samples.jsonl python predict.py --model x5b

Prints the command's own log with times, then the peak and the course of the run. `rss` is the sum over all processes and counts shared
libraries once per process; `pss` counts them once. The container's counters are those of bt/memlog.py: the kernel can drop the file cache
when memory runs short, but not the anonymous memory.
"""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bt import memlog  # noqa: E402


def pss(pid: int) -> float:
    try:
        text = Path(f"/proc/{pid}/smaps_rollup").read_text()
        return next(int(line.split()[1]) for line in text.splitlines() if line.startswith("Pss:")) / 1024
    except (OSError, StopIteration):
        return 0.0


def main() -> int:
    if len(sys.argv) < 3 or not sys.platform.startswith("linux"):
        print(__doc__, file=sys.stderr)
        return 2
    start, samples, box = time.time(), [], memlog.Container()
    child = subprocess.Popen(sys.argv[2:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")

    def show():
        for line in child.stdout:
            print(f"[{time.time() - start:7.1f} s] {line.rstrip()}", flush=True)
    reader = threading.Thread(target=show, daemon=True)  # a process that outlives the command would keep its output open
    reader.start()
    with open(sys.argv[1], "w", buffering=1) as fh:
        while child.poll() is None:
            found = memlog.processes() or {}
            each = {pid: round(p["rss"], 1) for pid, p in list(found.items())[1:]}  # without this script
            samples.append({"t": round(time.time() - start, 2), "rss": round(sum(each.values()), 1), "pss": round(sum(map(pss, each)), 1),
                            "processes": each, **{k: round(v, 1) for k, v in box.read().items() if v is not None}})
            fh.write(json.dumps(samples[-1]) + "\n")
            time.sleep(0.25)
    reader.join(timeout=5)
    top = max(samples, key=lambda s: s["rss"])
    print(f"exit {child.returncode} after {time.time() - start:.0f} s; all processes at most {top['rss']:.0f} MB resident at {top['t']:.0f} s "
          f"({max(s['pss'] for s in samples):.0f} MB with shared pages counted once), largest single process "
          f"{max(max(s['processes'].values(), default=0) for s in samples):.0f} MB; container: "
          + ", ".join(f"{k} at most {max(s.get(k, 0) for s in samples):.0f} MB" for k in ("used", "anon", "file", "shmem", "kernel", "swap")))
    for i in range(12):
        s = samples[i * (len(samples) - 1) // 11]
        print(f"  {s['t']:7.1f} s  rss {s['rss']:6.0f}  pss {s['pss']:6.0f}  container {s.get('used', 0):6.0f} MB  processes",
              sorted((round(v) for v in s["processes"].values()), reverse=True)[:9])
    return child.returncode


if __name__ == "__main__":
    sys.exit(main())
