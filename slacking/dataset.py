"""Loading the assembled feature matrix together with records, folds and row/video bookkeeping."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import FEATURE_VERSION
from .labels import load_train
from .validation import assignments, load_folds

ROOT = Path(__file__).resolve().parent.parent

# Features that exist in the matrix but cannot be assumed at inference time (the video URL / host is
# not guaranteed to be given to predict.py), so no model may use them.
NEVER_USE_PREFIXES = ("meta_host",)


@dataclass
class Data:
    X: np.ndarray            # [N, F] (memory-mapped)
    y: np.ndarray            # [N] label coverage
    w: np.ndarray            # [N] seconds per step
    offsets: np.ndarray      # [V+1]
    names: list[str]
    records: list[dict]
    folds: dict

    @property
    def n_videos(self) -> int:
        return len(self.records)

    @property
    def video_of_row(self) -> np.ndarray:
        return np.repeat(np.arange(self.n_videos), np.diff(self.offsets))

    @property
    def cached(self) -> np.ndarray:
        """Boolean per video: has rows in the matrix."""
        return np.diff(self.offsets) > 0

    def video_fold(self, cv_seed: int = 0) -> np.ndarray:
        return assignments(self.folds, self.records, cv_seed)

    def row_fold(self, cv_seed: int = 0) -> np.ndarray:
        return self.video_fold(cv_seed)[self.video_of_row]

    def person_index(self) -> np.ndarray:
        people = sorted({r["person"] for r in self.records})
        lookup = {p: i for i, p in enumerate(people)}
        return np.array([lookup[r["person"]] for r in self.records])

    def split(self, values: np.ndarray) -> list[np.ndarray]:
        return [values[self.offsets[i]:self.offsets[i + 1]] for i in range(self.n_videos)]

    def columns(self, only_prefix: tuple[str, ...] = (), drop_prefix: tuple[str, ...] = ()) -> np.ndarray:
        """Indices of usable feature columns (never includes NEVER_USE_PREFIXES)."""
        drop = tuple(drop_prefix) + NEVER_USE_PREFIXES
        keep = [i for i, n in enumerate(self.names)
                if (not only_prefix or n.startswith(only_prefix)) and not n.startswith(drop)]
        return np.array(keep)


def load_data(version: str = FEATURE_VERSION, train: Path | None = None, folds: Path | None = None) -> Data:
    fdir = ROOT / "data" / "features" / version
    return Data(
        X=np.load(fdir / "X.npy", mmap_mode="r"),
        y=np.load(fdir / "y.npy"),
        w=np.load(fdir / "w.npy"),
        offsets=np.load(fdir / "offsets.npy"),
        names=json.loads((fdir / "names.json").read_text()),
        records=load_train(train or ROOT / "train.json"),
        folds=load_folds(folds or ROOT / "data" / "folds.json"),
    )
