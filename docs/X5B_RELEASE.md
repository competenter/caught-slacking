# X5b: an experimental ship

**2026-12-25: this release was shipped (Ship #3) and stopped for memory on the hidden videos. It has no score. See `docs/X5B_MEMORY.md`,
which also replaces the run-time estimate below.**

Prepared 2026-12-24 on top of `fbdeed6`, the commit that runs X3.

X5b averages six models with equal weight. Three are the shipped X3 models, unchanged. The other three also read features from
DINOv2-small, a pretrained image network the organisers install on the scoring box. X5b is an experiment. It may score below X3.

## What the evidence says

Participant-held-out F1 on the 360 cross-validation participants, mean of three fold seeds:

| model | F1 |
|---|---|
| X5b | 0.6363 |
| X6c, control with six models and no DINOv2 | 0.6339 |

* The difference is +0.0025, with a 95% interval of -0.0029 to +0.0088 (the first calculation of the same comparison gave -0.0027 to
  +0.0090). Both intervals include zero. **X5b has not been demonstrated to be a statistically reliable improvement over X6c.**
* X5b was picked after many experiments on the same participants, so its score is probably somewhat optimistic. Nothing here says it
  will beat X3 on the hidden videos.
* The models in `bundle_x5b/` were trained on all of those participants and have no held-out score of their own.

## Known risks

* **Run time on the scoring box is unknown, and the 60-minute limit is not verified.** The estimate is about 49 to 58 minutes. A slower box
  would time out, and the ship would fail. See "Run time" below.
* **On the scoring box X5b finished the public videos and used too much memory on the hidden ones** (Ship #3). It passed on a GitHub x86-64
  Linux machine (below). The box's operating system and processor are not published.
* **The box's versions of torch and timm are unknown.** X5b was tested with torch 2.16.0 and timm 1.0.32.
* **X5b does not fall back by itself.** If DINOv2 is missing or gives other values than in training, it exits with code 2 and writes no
  predictions. If a video cannot be processed, for lack of memory or any other reason, it exits with code 3 and writes none either.

## Run time

The hidden set has about 90,000 frames, and the box allows 60 minutes with 8 CPUs of an unknown type.

| machine | minutes for the hidden set | what kind of figure |
|---|---|---|
| scoring box, actual | **unknown** | never measured |
| scoring box, estimate | about 49 to 58 | scaled from a Docker run (ARM64 Linux, 8 CPUs, on a Mac), not measured |
| GitHub runner, 4 CPUs | 77 to 82 | scaled from the 151-second run below |
| hypothetical machine with 8 of the same CPUs | 39 to 41 | the line above halved, assuming approximately linear scaling |

To finish within 60 minutes, each of the scoring box's 8 CPUs must deliver approximately 70% of the effective throughput of one GitHub
runner CPU, again assuming linear scaling. At 70% the calculation gives 55 to 59 minutes, and at 65% it gives 60 to 63. The runner has a
recent server processor, so an older one could miss this. "CPU" here means what the operating system counts, not a physical core.

## The 00b98d98 precision difference

The training features were computed in half precision (float16) on a GPU. The box computes them in full precision on a processor. The
input images are identical; only the arithmetic differs.

In training video `00b98d98`, second 1 scores 0.25019 with the training features and 0.24793 when computed as on the box. The cut is
0.25, so the box version drops seconds 1 to 5 there. The threshold was not changed to hide this.

Over all 4,860 cross-validation videos, computing the features as on the box changed the predicted intervals of at most 8 videos per
fold seed. Held-out F1 stayed at 0.6363.

## Running it

```bash
python predict.py               # X5b, the default while bundle_x5b/ exists
python predict.py --model x3    # X3, as shipped before
```

To make X3 the default again, remove `bundle_x5b/`. `predict.py` and `bundle_x3/` are the same as in `fbdeed6`. In
`requirements.txt` only the pandas and scikit-learn pins differ (see "Library versions" below).

## Checks on this release

### On a Mac

Run on macOS ARM64 with Python 3.12 in a new environment, from a fresh clone, with the network blocked by the operating system.
These runs used pandas 3.1.2 and scikit-learn 1.10.0.

| check | result |
|---|---|
| default model, no arguments | X5b |
| members | all six load |
| DINOv2 | `vit_small_patch14_dinov2.lvd142m` from the local cache, 88,240,510 bytes, SHA-256 `04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081` |
| 71 real training videos, 5,234 frames | 77 s, none skipped, 3.9 GB of memory at peak, same rows as in the earlier tests |
| `--model x3` | byte for byte the output of `fbdeed6` on the same videos |
| `predictions.csv` | header `id,start,end`, known ids, finite times, start before end, inside each video, no overlaps, 197 bytes (limit 512 KB) |
| test suite | 264 passed, 3 skipped (they need training data); 23 more in `tests/tests_bt_*.py` passed |

The 71 videos are training videos, so this run checks that the code works. It says nothing about the score.

### Ubuntu Linux x86-64: PASS

Run on 2026-12-24 on a GitHub Actions runner (Ubuntu 24.04, 4 CPUs of an Intel Xeon 6975P-C, 16 GB, no GPU), with the network cut off
during prediction: https://github.com/competenter/caught-slacking/actions/runs/51563466150

This run used pandas 3.1.2 and scikit-learn 1.10.0.

| check | result |
|---|---|
| input | 42 synthetic videos, 2,721 frames |
| members | all six load and run on the CPU |
| DINOv2 | the permitted file with the SHA-256 above, loaded offline |
| two complete X5b runs | `predictions.csv` byte for byte the same, and valid |
| X5b on the same input on the Mac | the same `predictions.csv` |
| one complete X5b run, start to finish | 151 s |
| DINOv2 speed | about 21 frames/s while running, 19 with start-up |
| peak memory, all processes | 1.6 GB |
| `--model x3`, tested in a separate job | byte for byte the output of `fbdeed6` |
| `requirements.txt` | installed in 13 s (limit on the box: 5 minutes) |

The videos are drawings made up by the test. This establishes that X5b is compatible with x86-64 Linux. It does not measure how accurate
its predictions are on the hidden competition videos. Time and memory are those of the GitHub runner, not of the scoring box.

## Library versions

The review of `fbdeed6` reported pandas 3.1.1 and scikit-learn 1.9.1 on the evaluator, so `requirements.txt` and `pyproject.toml`
now pin those versions (previously 3.1.2 and 1.10.0).

No saved model depends on either library. The models are LightGBM text files, PyTorch state dicts, NumPy arrays and JSON; nothing
is a pickle or joblib file. The scoring-box code does not import pandas or scikit-learn. The video-file path in `slacking/` uses
scikit-learn's PCA and KMeans while it computes features, so its output was compared too.

Checked on macOS ARM64 (Python 3.12, torch 2.16.0, timm 1.0.32) in two separate new environments, one with the old pins and one
with the new:

| check | old pins compared with new pins |
|---|---|
| X3, X5b and LightGBM-only probabilities, 30 synthetic videos | identical |
| `predictions.csv` for each of the three | byte for byte the same |
| video-file model, 150 training videos: features and probabilities | identical |
| video-file model, 150 training videos: output file | byte for byte the same |
| test suite with the new pins | 271 passed, 2 skipped (they need training code or data); 23 more in `tests/tests_bt_*.py` passed |

No model was retrained.
