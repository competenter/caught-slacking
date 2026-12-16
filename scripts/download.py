#!/usr/bin/env python
"""Resumable, parallel downloader for the training videos.

* HTTP Range resume of interrupted `.part` files, retries with exponential backoff.
* Size verified against the server (Content-Length / Content-Range) before a file is finalised.
* An append-only manifest (data/manifest.jsonl) records the outcome of every attempt, so a rerun
  skips finished files and retries only failures.
* `--verify` additionally opens every finished file with PyAV and compares its duration to the
  label duration, recording unreadable or suspicious files without deleting anything.

Usage:  python scripts/download.py --workers 8 [--limit N] [--verify]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
CHUNK = 1 << 20
log = logging.getLogger("download")


def video_path(out_dir: Path, rec: dict) -> Path:
    ext = Path(urlparse(rec["video_url"]).path).suffix.lower() or ".mp4"
    return out_dir / f"{rec['id']}{ext}"


class Manifest:
    """Thread-safe append-only JSONL log; the last entry per id wins."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.state: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.state[entry["id"]] = entry

    def add(self, entry: dict) -> None:
        with self.lock:
            self.state[entry["id"]] = entry
            with open(self.path, "a") as fh:
                fh.write(json.dumps(entry) + "\n")


def _total_from_headers(r: requests.Response, pos: int) -> int | None:
    cr = r.headers.get("Content-Range")
    if cr and "/" in cr and not cr.endswith("/*"):
        return int(cr.rsplit("/", 1)[1])
    cl = r.headers.get("Content-Length")
    if cl is not None and r.status_code == 200:
        return int(cl)
    if cl is not None and r.status_code == 206:
        return int(cl) + pos
    return None


def download_one(session: requests.Session, rec: dict, out_dir: Path, retries: int) -> dict:
    final = video_path(out_dir, rec)
    part = final.with_name(final.name + ".part")
    err = ""
    for attempt in range(1, retries + 1):
        try:
            pos = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={pos}-"} if pos else {}
            with session.get(rec["video_url"], stream=True, headers=headers, timeout=(15, 60)) as r:
                if r.status_code == 416:
                    total = _total_from_headers(r, pos)
                    if total is not None and total == pos:
                        os.replace(part, final)
                        return {"id": rec["id"], "status": "ok", "size": pos, "attempts": attempt}
                    part.unlink(missing_ok=True)
                    raise IOError("range not satisfiable; restarting from zero")
                r.raise_for_status()
                if r.status_code == 200:
                    pos = 0  # server ignored the Range header
                total = _total_from_headers(r, pos)
                with open(part, "ab" if pos else "wb") as fh:
                    for chunk in r.iter_content(CHUNK):
                        fh.write(chunk)
            size = part.stat().st_size
            if total is not None and size != total:
                raise IOError(f"size mismatch: got {size}, expected {total}")
            if size == 0:
                raise IOError("empty download")
            os.replace(part, final)
            return {"id": rec["id"], "status": "ok", "size": size, "attempts": attempt}
        except Exception as exc:  # noqa: BLE001 - every failure is retried and logged
            err = f"{type(exc).__name__}: {exc}"
            time.sleep(min(30, 2 ** attempt) + random.random())
    return {"id": rec["id"], "status": "failed", "error": err, "attempts": retries}


def verify_one(rec: dict, out_dir: Path) -> dict:
    import av  # imported lazily so plain downloads do not need PyAV

    path = video_path(out_dir, rec)
    try:
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            dur = float(c.duration / 1e6) if c.duration else None
            first = next(c.decode(s), None)
            if first is None:
                return {"id": rec["id"], "ok": False, "error": "no frames"}
        ok = dur is not None and abs(dur - rec["duration"]) <= 2.0
        return {"id": rec["id"], "ok": ok, "stream_duration": dur, "label_duration": rec["duration"],
                "codec": s.codec_context.name, "width": s.codec_context.width,
                "height": s.codec_context.height, "error": "" if ok else "duration mismatch"}
    except Exception as exc:  # noqa: BLE001
        return {"id": rec["id"], "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--train", type=Path, default=ROOT / "train.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "videos")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.jsonl")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos of a seeded shuffle")
    ap.add_argument("--verify", action="store_true", help="open finished files with PyAV and log the result")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)

    records = json.loads(args.train.read_text())
    random.Random(args.seed).shuffle(records)  # any prefix is a random sample of the dataset
    if args.limit:
        records = records[: args.limit]

    manifest = Manifest(args.manifest)
    todo = []
    for rec in records:
        done = manifest.state.get(rec["id"])
        path = video_path(args.out, rec)
        if done and done["status"] == "ok" and path.exists() and path.stat().st_size == done["size"]:
            continue
        todo.append(rec)
    log.info("%d videos selected, %d already complete, %d to download", len(records), len(records) - len(todo), len(todo))

    t0 = time.time()
    nbytes = 0
    failed = 0
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=args.workers, pool_maxsize=args.workers)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    with ThreadPoolExecutor(args.workers) as pool, tqdm(total=len(todo), unit="vid") as bar:
        futures = {pool.submit(download_one, session, rec, args.out, args.retries): rec for rec in todo}
        for fut in as_completed(futures):
            result = fut.result()
            result["t"] = round(time.time(), 1)
            manifest.add(result)
            if result["status"] == "ok":
                nbytes += result["size"]
            else:
                failed += 1
                log.error("FAILED %s: %s", result["id"], result.get("error"))
            bar.update(1)
            bar.set_postfix(MBps=round(nbytes / 1e6 / max(1e-6, time.time() - t0), 1), failed=failed)
    log.info("downloaded %.2f GB in %.0fs, %d failed", nbytes / 1e9, time.time() - t0, failed)

    if args.verify:
        bad = 0
        vpath = args.manifest.with_name("verify.jsonl")
        with open(vpath, "w") as fh:
            for rec in tqdm(records, desc="verify", unit="vid"):
                if video_path(args.out, rec).exists():
                    res = verify_one(rec, args.out)
                    bad += not res["ok"]
                    fh.write(json.dumps(res) + "\n")
        log.info("verification written to %s; %d problem files", vpath, bad)


if __name__ == "__main__":
    main()
