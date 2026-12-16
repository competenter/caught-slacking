# Caught Slacking

Finds the unfocused time in a coding timelapse. Given a screen recording of someone working, the model
predicts the intervals (pairs of video seconds) in which they are not working on their project. This is
an entry for the Hack Club Haggle "Caught Slacking" round, scored by the pooled, duration-weighted F1 of
overlapping seconds across all videos, on people who are not in the training data.

![Out-of-fold predictions on three held-out videos](docs/img/timeline_examples.png)

*Out-of-fold predictions on three held-out videos, chosen by per-video F1 (good, typical, poor): the
model's probability, the intervals post-processing makes from it, and the labelled intervals. No video
frames are shown. The poor example has several short breaks that the model
misses entirely; see Limitations. Regenerate with `python scripts/make_timeline_figure.py` (needs the local training data).*

## What it predicts

For every 0.5 s step of a video, the probability that the person is unfocused. Post-processing turns the
probability curve into sorted, clipped, non-overlapping `[start, end]` intervals in seconds. Predicting
nothing is allowed and is the right answer for a fully focused video.

## How it works

1. **Decode once** (`slacking/decode.py`). PyAV decodes each video into per-step thumbnails and
   frame-change statistics measured at the native frame rate, including fine 480x270 statistics so typing
   and cursor blinks are not rounded away. Frame times come from stream timestamps, so variable frame rate
   and dropped frames stay aligned; corrupt packets are skipped and counted.
2. **Features** (`slacking/features.py`). 317 numeric features per step: stillness runs, change
   statistics, features relative to the same video's own content, and multi-scale temporal context (past,
   future and centred windows from 1 s to 120 s). The champion uses 289: the raw appearance group and the
   video host are left out. Dropping appearance was a small gain (+0.004 nested F1, mean of three seeds),
   a weak decision rather than a strong one.
3. **Model** (`slacking/model_gbdt.py`). LightGBM with a cross-entropy objective on the soft per-step
   label, weighted by the seconds each step represents. The shipped model is the mean of five seeds,
   200 rounds each, trained on all labelled videos.
4. **Post-processing** (`slacking/postprocess.py`). Hysteresis thresholds (high 0.30, low 0.18), gaps of
   up to 4 s merged, runs under 3 s dropped; the settings were tuned on out-of-fold predictions against
   the official metric.

Details and the decisions behind them: `docs/MODEL_ARCHITECTURE.md`, `docs/DECISION_LOG.md`.

## Validation and results

All splits are by participant, so no person appears on both sides. A lockbox of 15% of participants is
never trained on or tuned against (it was scored twice, to check one rejected idea and the inference
  alignment, and nothing was tuned on it); the rest are split into 5 folds with three independent seeds
(`data/folds.json`). Post-processing is tuned inside the folds (nested), so the reported F1 is an honest
estimate.

| measure | pooled F1 |
|---|---|
| single stillness threshold baseline | 0.5986 |
| champion, nested cross-validation (three fold seeds) | 0.6245 / 0.6128 / 0.6210 |
| lockbox, 64 participants | 0.4884 |

The lockbox score is lower than cross-validation. With so few people the score swings widely (the 5th to
95th percentile of F1 over random 64-participant subsets of the CV predictions is 0.395 to 0.771), so the
two numbers are not in conflict, but the cross-validation figure should not be read as a promise for the
hidden set. Six further experiments in Stage 10 did not beat the champion and none was adopted
(`docs/STAGE10_EXPERIMENT_RESULTS.md`).

## Install

Python 3.12. The dependencies are pinned in `requirements.txt` because the model files are only
guaranteed to behave identically with the versions they were built with.

```bash
scripts/setup_env.sh        # creates .venv, installs the pins, checks the imports
```

On macOS without Homebrew's `libomp`, LightGBM cannot load; the script points the venv's copy of the
library at the OpenMP runtime bundled with scikit-learn (`docs/DECISION_LOG.md`, D2). Linux wheels need
no patch. Installing the pins into a new environment, running the tests and reproducing the model's
output on 24 real videos was verified on macOS arm64 / Python 3.12.

## Predict

```bash
python predict.py VIDEO.mp4                              # {"segments": [[start, end], ...]}
python predict.py --batch in.json out.json --workers 8   # in.json: paths, or {"id", "path"} objects
```

Everything runs offline. A video that cannot be processed gets `"segments": []` plus an `"error"` entry
(category and message) and does not stop the batch. Failures are counted and reported, and the exit code
says whether the run can be trusted: 0 success, 2 bad arguments or input, 3 more than half the videos
failed (`--max-failure-rate`), 4 the model files are missing or incompatible. `--video-timeout SECONDS`
limits one video.

**The interface is provisional.** The organisers have not published how `predict.py` is called, what it
receives, or the time and memory limits, so the command line above is this repository's own convention,
not the official contract. `predict.py` is a thin adapter around `slacking/inference.py` and is the only
file that should need to change.

## Performance

Measured on an 11-core Apple Silicon Mac with 24 videos (1,062 s of footage), `scripts/profile_inference.py`:

| workers | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| speed (x real time) | 14 | 25 | 36 | 41 |

Decoding is 98.6% of the time, feature extraction 1.3%, the model 0.1% and post-processing under 0.1%.
Peak memory is about 0.5 GB per worker. Speed stops improving beyond about 4 to 6 workers on this machine.

## Tests

```bash
pytest          # 131 tests, about 10 s, no competition data needed
```

They cover the official metric, decoding, feature alignment and ordering, bundle loading and
compatibility checks, hostile inputs (missing, empty, corrupt and videoless files, very short videos),
numeric guards, post-processing boundaries, reproducibility, offline operation, the command line and its
exit codes, and a checksum manifest that pins the shipped model files.

## Limitations

* Whole videos spent in non-coding applications are the biggest error; the features cannot recognise
  what the application is.
* Short unfocused periods are mostly missed (F1 0.02 for 3 s or less, 0.25 for 3 to 10 s).
* Some videos with unfocused time get no prediction at all: 639 labelled-positive videos in the
  out-of-fold analysis, which is where most missed seconds come from. The third example is one.
* Estimated F1 on unseen people is about 0.62 with a wide margin of error.
* The hidden test set's run-time and memory limits are unknown; the speeds above are for one machine.

## Repository layout

```text
predict.py          command-line adapter (provisional interface)
slacking/           decode, features, model, post-processing, inference, metric
models/             shipped five-seed bundle and MANIFEST.sha256 (checksums)
scripts/            training, evaluation, profiling, setup and figure scripts
tests/              unit and integration tests built on small synthetic videos
docs/               architecture, validation, experiment results, decisions, readiness reports
```

Training videos, `train.json` and the decode caches are never committed.
