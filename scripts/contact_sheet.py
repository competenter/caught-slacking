#!/usr/bin/env python
"""Contact sheets: a video's cached thumbnails over time with ground truth and model probability.

Each tile is the 160x90 thumbnail of one 0.5 s step; tiles inside an unfocused interval get a red
frame; a bar under every tile shows the model's out-of-fold probability when --run is given.

Usage:
  python scripts/contact_sheet.py --id e702803b [--run 20261216_153200_s1_all] [--cols 8] [--tiles 48]
  python scripts/contact_sheet.py --sample 2     # 2 videos per host x resolution group -> docs/contact_sheets/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slacking.decode import load_cache  # noqa: E402
from slacking.labels import STEP, load_train, segments_to_coverage  # noqa: E402


def sheet(rec: dict, probs: np.ndarray | None, cols: int, tiles: int, cache_dir: Path) -> Image.Image:
    arrays, meta = load_cache(cache_dir / f"{rec['id']}.npz")
    gray = arrays["gray"]
    T = len(gray)
    cov = segments_to_coverage(rec["segments"], rec["duration"])
    idx = np.linspace(0, T - 1, min(tiles, T)).astype(int)
    rows = (len(idx) + cols - 1) // cols
    w, h, bar, pad = 160, 90, 10, 4
    img = Image.new("RGB", (cols * (w + pad), rows * (h + bar + pad + 12) + 22), (24, 24, 24))
    d = ImageDraw.Draw(img)
    d.text((4, 4), f"{rec['id']}  person {rec['person']}  {rec['duration']:.0f}s  {meta['width']}x{meta['height']}  "
                   f"{meta['avg_fps']:.0f}fps  {meta['codec']}  unfocused: {rec['segments']}"[:230], fill=(230, 230, 230))
    for n, i in enumerate(idx):
        x, y = (n % cols) * (w + pad), (n // cols) * (h + bar + pad + 12) + 22
        tile = Image.fromarray(gray[i]).convert("RGB")
        if cov[i] >= 0.5:
            d.rectangle([x - 2, y - 2, x + w + 1, y + h + 1], outline=(255, 40, 40), width=3)
        img.paste(tile, (x, y))
        if probs is not None:
            p = float(probs[i])
            d.rectangle([x, y + h + 1, x + w, y + h + bar], fill=(60, 60, 60))
            d.rectangle([x, y + h + 1, x + int(w * p), y + h + bar], fill=(255, 170, 0))
        d.text((x + 2, y + h + bar + 1), f"{i * STEP:.0f}s", fill=(200, 200, 200))
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--id")
    ap.add_argument("--run", default="")
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--tiles", type=int, default=48)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "sheets")
    args = ap.parse_args()
    cache_dir = ROOT / "data" / "cache" / "dec2"
    recs = load_train(ROOT / "train.json")
    by_id = {r["id"]: i for i, r in enumerate(recs)}
    offsets = np.load(ROOT / "data" / "features" / "fe1" / "offsets.npy")
    oof = np.load(ROOT / "runs" / args.run / "oof.npy") if args.run else None

    def probs_of(rec):
        if oof is None:
            return None
        i = by_id[rec["id"]]
        p = oof[offsets[i]:offsets[i + 1]]
        return None if np.isnan(p).any() else p

    args.out.mkdir(parents=True, exist_ok=True)
    if args.id:
        rec = recs[by_id[args.id]]
        path = args.out / f"{args.id}.png"
        sheet(rec, probs_of(rec), args.cols, args.tiles, cache_dir).save(path)
        print(path)
        return
    verify = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data" / "verify.jsonl").read_text().splitlines()}
    groups: dict[tuple, list] = {}
    for r in recs:
        v = verify[r["id"]]
        host = "lookout" if "lookout" in r["video_url"] else "lapse"
        groups.setdefault((host, r["video_url"].rsplit(".", 1)[-1], v["width"] >= 1920), []).append(r)
    rng = np.random.default_rng(0)
    for key, rs in sorted(groups.items()):
        pos = [r for r in rs if r["segments"]]
        for k, r in enumerate(rng.choice(pos, size=min(args.sample, len(pos)), replace=False)):
            path = args.out / f"{key[0]}_{key[1]}_{'hi' if key[2] else 'lo'}res_{k}_{r['id']}.png"
            sheet(r, probs_of(r), args.cols, args.tiles, cache_dir).save(path)
            print(path)


if __name__ == "__main__":
    main()
