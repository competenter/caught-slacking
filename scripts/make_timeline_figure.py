#!/usr/bin/env python
"""Draw prediction timelines from real model output (no video frames are shown).

For three held-out videos (a good, a typical and a poor one, chosen by their per-video F1) the figure
shows the out-of-fold stage-1 probability, the intervals the post-processing turns it into, and the
labelled unfocused intervals.  "Out-of-fold" means the model that scored a video never saw its participant.

  python scripts/make_timeline_figure.py [--run RUN_DIR] [--out docs/img/timeline_examples.png]

Needs the local feature matrix (data/features) and train.json, which are not in the repository.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slacking.dataset import load_data  # noqa: E402
from slacking.labels import STEP  # noqa: E402
from slacking.metric import overlap  # noqa: E402
from slacking.postprocess import PostCfg, probs_to_segments, smooth_probs  # noqa: E402

W, PANEL_H, PAD = 1400, 250, 24
BG, GRID, TEXT = (255, 255, 255), (225, 228, 232), (30, 34, 40)
PROB, ACTUAL, PRED = (40, 90, 200), (210, 70, 60), (30, 140, 90)


def font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def video_f1(actual, pred) -> float:
    total = sum(e - s for s, e in actual) + sum(e - s for s, e in pred)
    return 1.0 if total == 0 else 2 * overlap(actual, pred) / total


def choose(records, probs, folds, cfg):
    """Three held-out videos of useful length near the 85th, 50th and 15th percentile of per-video F1."""
    scored = []
    for i, (r, p) in enumerate(zip(records, probs)):
        if folds[i] == -1 or len(p) == 0 or not 120 <= r["duration"] <= 400:
            continue
        act = sum(e - s for s, e in r["segments"])
        if not 0.15 * r["duration"] <= act <= 0.6 * r["duration"]:
            continue
        pred = probs_to_segments(p, r["duration"], cfg, smooth_probs(p, cfg.smooth))
        scored.append((video_f1(r["segments"], pred), i))
    scored.sort()
    return [scored[int(q * (len(scored) - 1))] for q in (0.85, 0.50, 0.15)]


def draw_panel(d: ImageDraw.ImageDraw, y0: int, rec, p, cfg, f1: float) -> None:
    dur = rec["duration"]
    x0, x1 = 90, W - PAD
    sx = lambda t: x0 + (x1 - x0) * t / dur
    d.text((PAD, y0), f"video {rec['id']}   {dur:.0f} s   per-video F1 {f1:.2f}", fill=TEXT, font=font(18))
    top, ph = y0 + 34, 110  # probability plot area
    for frac in (0.0, 0.5, 1.0):
        y = top + ph * (1 - frac)
        d.line([(x0, y), (x1, y)], fill=GRID)
        d.text((PAD + 36, y - 8), f"{frac:.1f}", fill=TEXT, font=font(12))
    d.text((x1 - 90, y0 + 8), "P(unfocused)", fill=PROB, font=font(13))
    ty = top + ph * (1 - cfg.high)
    for xx in range(int(x0), int(x1), 12):
        d.line([(xx, ty), (xx + 6, ty)], fill=(150, 150, 150))
    pts = [(sx((i + 0.5) * STEP), top + ph * (1 - float(v))) for i, v in enumerate(p)]
    d.line(pts, fill=PROB, width=2)
    segs = probs_to_segments(p, dur, cfg, smooth_probs(p, cfg.smooth))
    for k, (label, rows, colour) in enumerate((("labelled", rec["segments"], ACTUAL), ("predicted", segs, PRED))):
        y = top + ph + 14 + k * 26
        d.text((PAD, y + 2), label, fill=TEXT, font=font(13))
        d.rectangle([x0, y, x1, y + 18], fill=(244, 245, 247))
        for s, e in rows:
            d.rectangle([sx(s), y, max(sx(e), sx(s) + 1), y + 18], fill=colour)
    for t in range(0, int(dur) + 1, 30):
        d.line([(sx(t), top + ph + 66), (sx(t), top + ph + 72)], fill=TEXT)
        d.text((sx(t) - 8, top + ph + 74), f"{t}", fill=TEXT, font=font(11))
    d.text((x1 - 40, top + ph + 74), "s", fill=TEXT, font=font(11))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(ROOT / "runs" / "20261216_154528_s1b_noapp"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "img" / "timeline_examples.png"))
    args = ap.parse_args()
    cfg = PostCfg(**json.loads((ROOT / "models" / "bundle.json").read_text())["post_cfg"])
    data = load_data("fe1")
    probs = data.split(np.nan_to_num(np.load(Path(args.run) / "oof.npy"), nan=0.0))
    folds = data.video_fold(0)
    picks = choose(data.records, probs, folds, cfg)
    img = Image.new("RGB", (W, 3 * PANEL_H + 70), BG)
    d = ImageDraw.Draw(img)
    d.text((PAD, 10), "Caught Slacking: out-of-fold predictions on three held-out videos "
           "(good, typical, poor)", fill=TEXT, font=font(20))
    legend_y = 40
    for k, (name, colour) in enumerate((("probability (mean of stage-1 models)", PROB),
                                        ("labelled unfocused", ACTUAL), ("predicted unfocused", PRED))):
        d.rectangle([PAD + k * 330, legend_y, PAD + k * 330 + 16, legend_y + 12], fill=colour)
        d.text((PAD + k * 330 + 22, legend_y - 2), name, fill=TEXT, font=font(13))
    for n, (f1, i) in enumerate(picks):
        draw_panel(d, 70 + n * PANEL_H, data.records[i], probs[i], cfg, f1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    print(f"wrote {out}  ({[round(f, 2) for f, _ in picks]} per-video F1)")


if __name__ == "__main__":
    main()
