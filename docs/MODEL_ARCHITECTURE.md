# Model architecture

## Data flow

```text
video file --PyAV--> per 0.5 s step: 160x90 gray + 64x36 RGB thumbnails + change statistics   (decode.py)
                     cache file data/cache/dec2/<id>.npz, ~21 KB per step
cache --features.py--> 317 numeric features per step                                         (features.py)
features --LightGBM, 5 participant-grouped folds--> stage-1 probability per step             (model_gbdt.py)
stage-1 OOF probabilities --> video-level model + auto-context stage 2                       (stacking.py)
probabilities --smoothing, hysteresis, gap merge, min length--> intervals                    (postprocess.py)
```

## Decoding (slacking/decode.py)

Step i covers [0.5 i, 0.5 (i+1)) seconds of video time, taken from frame timestamps. For each step the
cache keeps the thumbnails of the last frame shown, and statistics over all frames in the step
(native frame rate): mean absolute difference, fractions of pixels changed by more than 2, 8 and 24,
regional differences (centre, top, bottom, left, right), counts of duplicate and "major change" frames,
and fine statistics at 480x270 (fraction of pixels changed at all, fraction of changed 16x15 blocks,
exact-duplicate frame count). Corrupt packets are skipped and counted. The cache is versioned (`dec2`).

## Features (slacking/features.py), 317 columns

| group | count | content |
|---|---|---|
| stat_ | 24 | decoder statistics, frame-rate normalised duplicate fractions |
| chg_ | 10 | thumbnail differences at lags of 0.5, 1, 2 and 5 s backwards and 0.5, 1 and 2 s forwards |
| run_ | 13 | length, time-since-start and time-until-end of three stillness definitions; time since and until the last and next major change |
| app_ | 27 | brightness, dark and light fractions, entropy, gradients, edge densities, 3x3 luminance grid, colour means, saturation |
| rel_ | 18 | distance to the video's median and first frame, per-video appearance clusters, percentile ranks within the video |
| ctx_ | 195 | means, maxima and standard deviations over centred windows (1, 3, 10, 30, 120 s) and past-only and future-only windows |
| vid_ | 18 | whole-video aggregates |
| pos_, meta_ | 12 | position in the video, duration, fps, resolution, container |

No participant or video identifier is used. The video host is computed but excluded from every model
(`NEVER_USE_PREFIXES`) because it cannot be assumed at inference.

## Stage 1

LightGBM with a cross-entropy objective on the soft label (fraction of the step that is unfocused),
weighted by the seconds the step represents. Starting parameters from the plan: learning rate 0.03, 63
leaves, minimum 200 rows per leaf, feature fraction 0.5, bagging 0.7, L2 1.0. One model per fold; the
inference probability is the mean of the fold models.

## Stage 2

* Video-level model: predicts the unfocused fraction of a whole video from quantiles and fractions of
  the stage-1 probabilities plus video aggregates.
* Auto-context model: re-predicts every step from its stage-1 probability, rolling means and maxima of
  neighbouring probabilities, video summaries, the video-level estimate, probability run lengths and
  the 30 strongest stage-1 features.
* Both are trained only on out-of-fold stage-1 probabilities. `scripts/train_stack.py --lockbox` checks
  that probabilities from the fold ensemble look like the out-of-fold ones.

## Post-processing

Moving average, hysteresis (a run above `low` is kept only if it reaches `high`), gap filling, minimum
length, optional boundary shifts and an optional whole-video rule. The search grid follows the plan and
is run inside cross-validation (nested), then fit on all out-of-fold predictions for the final model.
