#!/usr/bin/env python
"""Create the participant-level lockbox + CV fold assignment (data/folds.json).

Refuses to overwrite an existing file: the lockbox must never change once decisions were made
against it.  Usage:  python scripts/make_folds.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slacking.labels import load_train  # noqa: E402
from slacking.validation import check_grouped, fold_report, make_folds, save_folds  # noqa: E402


def main() -> None:
    out = ROOT / "data" / "folds.json"
    if out.exists():
        sys.exit(f"{out} already exists; refusing to overwrite the protected lockbox assignment")
    records = load_train(ROOT / "train.json")
    folds = make_folds(records)
    check_grouped(folds, records)
    save_folds(folds, out)
    print(f"wrote {out}: {len(folds['lockbox'])} lockbox participants")
    for seed in folds["cv"]:
        print(f"CV seed {seed}")
        for row in fold_report(folds, records, int(seed)):
            print("  ", row)


if __name__ == "__main__":
    main()
