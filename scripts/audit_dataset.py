#!/usr/bin/env python
"""Reproduce the dataset statistics quoted in the research plan from train.json (+ verify.jsonl).

Usage:  python scripts/audit_dataset.py
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slacking.labels import load_train, oracle_f1  # noqa: E402


def main() -> None:
    recs = load_train(ROOT / "train.json")
    dur = np.array([r["duration"] for r in recs])
    pos = np.array([sum(e - s for s, e in r["segments"]) for r in recs])
    seglens = np.array([e - s for r in recs for s, e in r["segments"]])
    people = collections.Counter(r["person"] for r in recs)
    print(f"videos {len(recs)}  participants {len(people)}  participants with one video "
          f"{sum(v == 1 for v in people.values())}")
    print(f"total video {dur.sum() / 3600:.1f} h  ({dur.sum():.0f} s)  unfocused {pos.sum():.0f} s "
          f"({100 * pos.sum() / dur.sum():.2f}%)")
    print(f"videos with >=1 unfocused interval {int((pos > 0).sum())}  segments {len(seglens)}")
    print("duration  median %.0f  p95 %.0f  p99 %.0f  max %.0f" % (
        np.median(dur), *np.percentile(dur, [95, 99]), dur.max()))
    print("segment   median %.2f  p90 %.2f" % (np.median(seglens), np.percentile(seglens, 90)))
    mostly = pos > 0.9 * dur
    print(f"videos >90% unfocused {int(mostly.sum())} holding {100 * pos[mostly].sum() / pos.sum():.1f}% of positive time")
    print(f"flag-everything F1 {2 * pos.sum() / (dur.sum() + pos.sum()):.4f}   "
          f"empty-prediction F1 {0.0 if pos.sum() else 1.0:.4f}   oracle(0.5 s grid) {oracle_f1(recs):.5f}")
    fmt = collections.Counter((urlparse(r["video_url"]).netloc, Path(urlparse(r["video_url"]).path).suffix) for r in recs)
    print("host/format:", dict(fmt))
    per_person_pos = collections.defaultdict(float)
    for r, p in zip(recs, pos):
        per_person_pos[r["person"]] += p
    share = sorted(per_person_pos.values(), reverse=True)
    print(f"participants with any unfocused time {sum(v > 0 for v in share)}; "
          f"top 10 participants hold {100 * sum(share[:10]) / sum(share):.1f}% of unfocused seconds")
    vf = ROOT / "data" / "verify.jsonl"
    if vf.exists():
        rows = [json.loads(line) for line in vf.read_text().splitlines()]
        res = collections.Counter(f"{x['width']}x{x['height']}" for x in rows if x.get("width"))
        print(f"verified {len(rows)} files, problems {sum(not x['ok'] for x in rows)}; codecs "
              f"{dict(collections.Counter(x.get('codec') for x in rows))}")
        print("most common resolutions:", res.most_common(6))


if __name__ == "__main__":
    main()
