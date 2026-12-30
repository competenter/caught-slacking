# Caught Slacking

Finds the unfocused time in a coding timelapse. Given a screen recording of someone working, the model
predicts the intervals (pairs of video seconds) in which they are not working on their project. This is
an entry for the Hack Club Haggle "Caught Slacking" round, scored by the pooled, duration-weighted F1 of
overlapping seconds across all videos, on people who are not in the training data.

## Submitted model: E220

`python predict.py`, with no arguments, runs **E220**. It reads `test/videos.csv`, `test/embeddings.npz` and
`test/frames/<id>/*.jpg` beside `predict.py` and writes `predictions.csv` (columns `id,start,end`, in seconds) there,
with a copy in the working directory. Exit 0 means complete, 2 unusable inputs or model files, 3 any other failure;
nothing is written unless it is 0.

```bash
python predict.py                        # E220
python predict.py --model x3             # X3, the fallback (write it with a space, not --model=x3)
python predict.py --box --workers 4      # E220 with fewer processes (--workers cannot be the first option)
```

E220 averages two members on X3's inputs, per second: LightGBM trees trained with per-person and per-video strictness
offsets (`bundle_mr/me.txt`) and a mixed-effects temporal network (`ri.pt`). Each is first given the value
distribution of a plain reference model (`reg1.txt`, `ema.pt`). Post-processing is X3's, unchanged. The code is
`mr.py`; everything else is `bt/box.py`. The bundle was trained on 359 participants (no lockbox participant); its
training script is not part of this repository.

**E220 is not shown to be better than X3.** On held-out people, F1 averaged over cut-offs 0.25 to 0.45 was 0.6355
against X3's 0.6303, and 0.6324 against 0.6300 on a second set of splits. Both 95% intervals of the difference
include zero.

* The run log prints `model x3` for E220 too: `bt/box.py` knows only the names x3, x5b and lgb, and E220 reuses its x3
  path with another bundle and prediction function. The line `candidate E220 (mr.py, bundle_mr)` identifies it.
* There is no automatic fallback. If an E220 file is missing, nothing is written; X3 runs only when asked for.
* 1,555 videos (96,085 frames) took 60 to 80 s on an 11-core Apple Silicon Mac, with about 1 GB resident in the main
  process. It has not been timed on the scoring box.
* With the pinned requirements and torch 2.16.0, a 20-video set gave identical output on macOS arm64 and Linux arm64.
  E220 has not been run on x86-64.

The sections from "What it predicts" to "Validation and results", and "Performance" and "Limitations", describe the
earlier video-file model in `models/`, not E220.

![Out-of-fold predictions on three held-out videos](docs/img/timeline_examples.png)

*Out-of-fold predictions on three held-out videos, chosen by per-video F1 (good, typical, poor): the
model's probability, the intervals post-processing makes from it, and the labelled intervals. No video
frames are shown. The poor example has several short breaks that the model
misses entirely; see Limitations. Regenerate with `python scripts/make_timeline_figure.py` (needs the local training data).*

## What it predicts

For every 0.5 s step of a video, the probability that the person is unfocused. Post-processing turns the
probability curve into sorted, clipped, non-overlapping `[start, end]` intervals in seconds. Predicting
nothing is allowed and is the right answer for a fully focused video.

## How the earlier video-file model works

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

LightGBM needs an OpenMP runtime that its wheel does not carry:

* **macOS** without Homebrew's `libomp`: the script points the venv's copy of the library at the OpenMP
  runtime bundled with scikit-learn (`docs/DECISION_LOG.md`, D2).
* **Linux**: install the system package first (`apt-get install libgomp1`, or `dnf install libgomp`). Minimal
  images such as `python:3.12-slim` do not have it and `import lightgbm` fails with
  `libgomp.so.1: cannot open shared object file`; the script stops with that instruction.

What has actually been run (Python 3.12, the pinned versions):

| platform | installs with `scripts/setup_env.sh` | tests | where |
|---|---|---|---|
| macOS arm64 (the development machine) | yes | all pass | local |
| Ubuntu x86-64 | yes | all pass | GitHub Actions on every push |
| macOS arm64 | yes | all pass | GitHub Actions; the hosted macOS runner is sometimes unavailable, and such a job shows as cancelled |
| Linux arm64, `python:3.12-slim` | yes, after `apt-get install libgomp1` | all pass (one test skips when run as root) | local Docker |

Predictions are not bit-identical across CPU architectures; see Limitations.

### Submission environment and PyTorch

What the haggle submit page says about the scoring box (read 2026-12-22): 8 CPUs, 16 GB, no GPU, no internet during
the run; "torch, open_clip, timm and their weights are installed"; anything else goes in `requirements.txt`
("installed with internet first, 5 minutes max"). It does **not** state the Python version, operating system, CPU
architecture or the torch version.

E220's networks (`bundle_mr/*.pt`) and X3's sequence component (`bundle_x3/seq_*.pt`) need torch for CPU inference. The box provides it, so
`torch` is deliberately **not** in `requirements.txt`: on Linux the PyPI wheel of torch 2.16.0 is about 0.5 GB
and depends on a CUDA 13 stack (several GB more), which is pointless without a GPU, unlikely to finish inside the
5-minute window, and could replace the box's own torch. The LightGBM component (`--model lgb`) does not import torch.

Tested here with torch 2.16.0 (CPU, macOS arm64, Python 3.12). To reproduce locally: `.venv/bin/pip install torch==2.16.0`
(on Linux add `--index-url https://download.pytorch.org/whl/cpu` for the CPU build). Not verified: that the box's
torch is 2.16.0 or any particular version. The checkpoints are plain state dicts loaded with
`torch.load(..., map_location="cpu")`.

`tests/test_bundle_integrity.py` fails if any file `bundle_x3/bundle.json` needs is missing, empty, truncated,
inconsistent with the manifest, untracked, ignored, or different from the committed copy.

## Predict

On the scoring box, `python predict.py` with no arguments runs **E220** (see "Submitted model" above);
`--model x3` runs X3. `python predict.py --model x5b` runs the experimental X5b six-model average that needs
torch, timm and the DINOv2 weights the box provides. X5b has not been shown to be better than X3, and its run time
on the box is unknown: read `docs/X5B_RELEASE.md`. The rest of this section describes the earlier video-file model
in `models/`, which the two commands below still run.

```bash
python predict.py VIDEO.mp4                              # {"segments": [[start, end], ...]}
python predict.py --batch in.json out.json --workers 8   # in.json: paths, or {"id", "path"} objects
```

Everything runs offline. A video that cannot be processed gets `"segments": []` plus an `"error"` entry
(category and message) and does not stop the batch. Failures are counted and reported, and the exit code
says whether the run can be trusted: 0 success, 2 bad arguments, input list or output location (checked
before any work starts), 3 more than half the videos failed (`--max-failure-rate`), 4 the model files are
missing or incompatible, 5 every video was processed but the output file could not be written,
130 interrupted with Ctrl-C and 143 terminated by SIGTERM (no output is written and the workers stop).
`--video-timeout SECONDS` limits one video. Runs may share an output path; the last to finish wins.

Example, copied from a real run of the shipped model on a synthetic 60 s clip (a frozen picture for 30 s, then
changing content; the clip is made by `tests/conftest.py`, not taken from the training data), with a second,
missing file in the batch to show an error record:

```text
$ python predict.py demo.mp4
{"segments": [[0.0, 31.5]]}

$ python predict.py --batch in.json out.json --workers 2 ; echo "exit $?"
video failed id=missing.mp4 category=input reason=missing.mp4: file not found
INFO predict: processed 2 videos in 1.6 s: 1 ok, 1 failed {'input': 1}
exit 0

$ cat out.json
[{"id": "demo.mp4", "segments": [[0.0, 31.5]]}, {"id": "missing.mp4", "segments": [], "error": {"category": "input", "message": "missing.mp4: file not found"}}]
```

**The interface is provisional.** The organisers have not published how `predict.py` is called, what it
receives, or the time and memory limits, so the command line above is this repository's own convention,
not the official contract. `predict.py` is a thin adapter around `slacking/inference.py` and is the only
file that should need to change.

## Performance

Measured on an 11-core Apple Silicon Mac with 24 videos (1,062 s of footage), `scripts/profile_inference.py`:

| workers | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| wall time (s) | 48.3 | 27.6 | 20.8 | 20.4 |
| speed (x real time) | 22 | 38 | 51 | 52 |

(Re-measured on 2026-12-17. The first measurements, 14, 25, 36 and 41 times real time, predate the decoder
change that reuses one scaler per output size, which is about 1.6 times faster with identical output.)

Decoding is 97.8% of the time, feature extraction 2.0%, the model 0.1% and post-processing under 0.1%.
Speed stops improving beyond about 4 workers on this machine.

**Memory depends on the length of the video**, because the whole video is held as thumbnails and features
while it is processed: about 230 MB for the loaded models plus roughly 1.1 MB per second of video. Typical
videos (median 43 s, mean 62 s) peak at 300 to 550 MB; the longest training video (1,420 s) peaks at about
1.8 GB (2.1 GB before the grey-level histogram was counted in blocks, which gives the same numbers). Eight
workers that each hold a video that long would need about 14 GB. Over 30 videos in a row the resident size
levelled off at 460 to 510 MB, so memory does not grow without bound. `inference.py` refuses videos longer
than two hours.

## Tests

```bash
pytest          # 285 tests, 2 to 3 minutes, no competition data needed
```

GitHub Actions installs no torch, so the tests that need it, including E220's and X3's full runs, are skipped there.
Tests also skip without `train.json`, timm or the training feature files, and one when run as root (it checks a
read-only folder).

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
* The hidden test set's run-time and memory limits are unknown; the speeds above are for one machine, and
  a very long video needs about 1.1 MB of memory per second (see Performance).
* Predictions are not bit-identical across CPU architectures. The decoder rounds some grey levels
  differently on x86-64 than on arm64 (4.8% of thumbnail pixels differ by one level on a synthetic clip,
  compared on the same lossless video; macOS and Linux on arm64 decode identically). The model was
  trained on arm64 features. Emulating that drift on 606 real videos changed the intervals of 3 of them
  (10.5 s of 1,405 predicted seconds, at most 4.5 s in one video) and moved F1 by about -0.003. This is an
  emulation: the model has not been run on real videos on an x86-64 machine.
* A still image (PNG, JPEG, GIF) is accepted as a one-frame video and gets an empty prediction without a
  warning.

## Repository layout

```text
predict.py          entry point: E220 by default, X3 with --model x3, video files as arguments
mr.py, bundle_mr/   E220's prediction step and model files
bt/, bundle_x3/     the scoring-box pipeline and X3 (bundle_x5b/: experimental X5b)
slacking/           decode, features, model, post-processing, inference, metric
models/             shipped five-seed bundle and MANIFEST.sha256 (checksums)
scripts/            training, evaluation, profiling, setup and figure scripts
tests/              unit and integration tests built on small synthetic videos
docs/               architecture, validation, experiment results, decisions, readiness reports
```

Training videos, `train.json` and the decode caches are never committed.
