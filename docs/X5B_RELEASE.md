# X5b: an experimental ship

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

* **Run time on the scoring box is unverified.** The estimate for the hidden set is 49 to 58 of the allowed 60 minutes. It is scaled
  from a run in Docker (ARM64 Linux, 8 CPUs) to 90,000 frames. It is not a scoring-box measurement. A box more than about 1.25 times
  slower than that Docker run would time out, and the ship would fail.
* **Actual x86-64 compatibility is unverified.** X5b has run on macOS ARM64 and Linux ARM64 only. LightGBM itself works on x86-64: this
  project's tests pass on GitHub's Ubuntu machines. Those tests do not install torch, so they do not cover X5b.
* **The box's versions of torch and timm are unknown.** X5b was tested with torch 2.16.0 and timm 1.0.32.
* **X5b does not fall back by itself.** If DINOv2 is missing or gives other values than in training, it exits with code 2 and writes no
  predictions.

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

To make X3 the default again, remove `bundle_x5b/`. `predict.py`, `requirements.txt` and `bundle_x3/` are the same as in `fbdeed6`.

## Checks on this release

Run on macOS ARM64 with Python 3.12 in a new environment, from a fresh clone, with the network blocked by the operating system.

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
