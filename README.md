# Caught Slacking: finding unfocused time in coding timelapses

Entry for the Hack Club Haggle "Caught Slacking" round. Given a screen timelapse of someone coding,
predict the time intervals in which they are not working on their project. The score is the pooled,
duration-weighted F1 of overlapping seconds across all videos, computed on people who are not in the
training data.

## Approach

A gradient-boosted-tree pipeline on a 0.5 second grid, built to generalise to unseen people:

1. **Decode once, cache features** (`slacking/decode.py`). Every video is decoded with PyAV into
   per-step thumbnails (160x90 gray, 64x36 colour) and frame-change statistics measured at the native
   frame rate, including fine 480x270 statistics so typing and cursor blinks are not rounded away.
2. **Features** (`slacking/features.py`). Stillness runs, change statistics, features relative to the
   same video's own content (per-video clustering, distance to the median frame) and multi-scale temporal
   context (past, future and centred windows from 1 s to 120 s). The raw appearance group is computed but
   left out of the final model.
3. **Stage 1 LightGBM** (`slacking/model_gbdt.py`), cross-entropy on the soft per-step label, weighted by
   seconds, trained with participant-grouped cross-validation.
4. **Post-processing** (`slacking/postprocess.py`): smoothing, hysteresis thresholds, gap merging and
   minimum lengths, tuned directly on the official metric.

See `docs/` for the dataset audit, validation strategy, decisions and measured results.

## Validation

All splits are by participant. A fixed lockbox of 15% of participants is never trained on or tuned
against, and the remaining participants are split into 5 folds with three independent seeds
(`data/folds.json`). Model choices use the nested out-of-fold F1 and participant-level paired
bootstrap. Details: `docs/VALIDATION_STRATEGY.md`.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On macOS without Homebrew, LightGBM needs `libomp`; see `docs/DECISION_LOG.md` (D2).

## Reproducing

```bash
python scripts/download.py --workers 8 --verify   # resumable, verified download of the 6,060 videos
python scripts/extract.py --workers 9             # resumable decode cache (about 16 GB)
python scripts/make_folds.py                      # participant lockbox and CV folds
python scripts/build_features.py                  # assemble the training matrix
python scripts/baselines.py                       # B0, B1, B2
python scripts/train_cv.py --exp s1 --rounds 400  # stage 1 with nested evaluation
python -m pytest                                  # unit tests
```

Training videos, `train.json` and the caches are never committed.

## Status

* Nested cross-validation F1 on unseen participants: 0.6245 (three CV seeds: 0.6245, 0.6128, 0.6210),
  against 0.5986 for a single stillness threshold. The 64-participant lockbox scored 0.4884, which is
  within the spread expected for that few people (see `docs/EXPERIMENT_RESULTS.md`).
* `models/` holds the final five-seed bundle trained on all labelled videos; `predict.py` runs it offline.
* The organisers have not published how `predict.py` is called or what it must return, so the interface in
  this repository is provisional.

```bash
python predict.py VIDEO.mp4                              # prints {"segments": [[start, end], ...]}
python predict.py --batch in.json out.json --workers 8   # in.json: list of paths or {"id", "path"}
```

Full results, decisions and limitations: `docs/EXPERIMENT_RESULTS.md`, `docs/DECISION_LOG.md`,
`docs/FINAL_READINESS_REPORT.md`.
