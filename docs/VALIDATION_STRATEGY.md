# Validation strategy

The hidden evaluation set is made of different people, so every split is made by participant.

## Splits (`data/folds.json`, created once by `scripts/make_folds.py`)

* A protected lockbox of 64 participants (15%, 1,196 videos, 65,807 s, 1,940 unfocused seconds).
  It is excluded from every training set and every CV fold. It is scored only with
  `train_cv.py --lockbox` at designated decision gates, and the script refuses to regenerate the
  assignment once the file exists.
* The remaining 360 participants are split into 5 folds. Three CV seeds (0, 1, 2) give three
  independent partitions; agreement between seeds is 20%, which is chance level. Each seed keeps
  the best-balanced of 400 random greedy packings, giving 59 to 64 thousand seconds and 2.7 to 2.9
  thousand unfocused seconds per fold.
* `slacking.validation.check_grouped` asserts that no participant can be on both sides of a split.
  It is run by `make_folds.py` and covered by unit tests, including a deliberate leak.

## Metric and estimates

* Primary metric: the official pooled, duration-weighted F1 (`slacking/metric.py`).
* Post-processing (smoothing, thresholds, gaps, minimum length) is tuned on the other folds' OOF
  predictions and scored on the held-out fold. The pooled result is the nested F1, the number used
  for decisions. The in-sample tuned F1 is also reported and is expected to be slightly higher.
* Diagnostics per run: precision, recall, time-weighted PR-AUC, predicted-to-true seconds, false
  positive and missed seconds, F1 by duration bucket, host, container and amount of unfocused time.

## Comparing models

`slacking.validation.paired_bootstrap` resamples participants (not videos) with replacement and
compares two runs on the same resample. Adoption thresholds from the plan: a normal change needs
delta F1 of at least +0.005 with P(improvement) of at least 0.85; a complex addition needs +0.01 and
0.90. When the difference is negligible the simpler model wins.

Because the top 10 participants hold 45% of the unfocused seconds (see DATASET_AUDIT.md), a gain
that disappears when those participants are resampled out is treated as noise.

## Stage 2 leakage rule

The second-stage model is trained only on out-of-fold stage-1 predictions. At inference the stage-1
input is the average of the fold models, which have never seen the test videos, so train and
inference inputs come from the same kind of model. This is verified in a dedicated test before
stage 2 is adopted.
