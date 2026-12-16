# Experiment results

Every number below comes from a run in `runs/` (config, metrics and importances are committed; the
ledger is `runs/ledger.jsonl`). All scores are the official pooled F1. "Nested" means the
post-processing settings were chosen on the other folds' out-of-fold predictions, so the number does not
benefit from tuning on its own test fold. Cross-validation (CV) uses 360 participants and 4,864 videos;
the lockbox is 64 participants and 1,196 videos.

## Baselines (CV seed 0)

| id | method | nested F1 |
|---|---|---|
| B0 | predict nothing | 0.0000 |
| B1 | flag everything | 0.0877 (CV videos) |
| B2 | stillness rule, best rule: still for at least 8 s (`run_still_a_len`) | 0.5986 |
| B3 | LightGBM on decoder statistics, thumbnail differences and stillness runs (47 features) | 0.5917 |

A single threshold on how long the screen has been unchanged already gets 0.60. That is the number any
model has to beat, and the gain from the full model is small compared with it.

## Stage 1 experiments (CV seed 0, 5 folds)

| run | change | nested F1 | tuned in sample |
|---|---|---|---|
| s1_all | 316 features, 300 rounds | 0.6181 | 0.6232 |
| r1_rounds120 | 120 rounds | 0.6161 | 0.6240 |
| r2_small_trees | 15 leaves, 1000 rows per leaf | 0.6125 | 0.6238 |
| r3_ff03 | feature fraction 0.3, L2 10 | 0.6170 | 0.6236 |
| g1_no_global | drop vid_, meta_, pos_ | 0.6166 | 0.6225 |
| g2_no_appearance | drop app_ | 0.6245 | 0.6290 |
| g3_behaviour_only | drop app_, vid_, meta_, pos_ | 0.6177 | 0.6238 |
| g4_no_rel | drop rel_ | 0.6223 | 0.6275 |

Paired participant bootstrap against s1_all: B3 to s1_all +0.0264 (P 0.985, adopted); dropping appearance
+0.0064 (P 0.89); dropping rel_ +0.0042 (P 0.87, not adopted); the regularisation changes are within
noise (all between -0.006 and -0.001).

The appearance decision was repeated on CV seeds 1 and 2: all features 0.6103 and 0.6183, without
appearance 0.6128 and 0.6210 (+0.0025, P 0.73; +0.0027, P 0.76). Across three seeds the mean is 0.6194
without appearance and 0.6156 with it. The gain is small and does not clear the strict threshold on two
of three seeds; it was kept because the simpler model is never worse and carries no content-specific inputs.

Selected stage 1 (`s1b_noapp`, 289 features, 200 rounds): nested F1 0.6245, per fold 0.708, 0.691,
0.545, 0.567, 0.604; precision 0.730, recall 0.553, time-weighted PR-AUC 0.630, predicted seconds are 76%
of true seconds.

## Stage 2 (video-level model plus auto-context), CV seed 0

| | nested F1 |
|---|---|
| stage 1 (s1b_noapp) | 0.6245 |
| stage 2 over its out-of-fold probabilities | 0.6169 |

Paired difference -0.0076, 95% interval [-0.0170, +0.0028], P(better) 0.06. **Rejected.** The video-level
model's out-of-fold correlation with the true unfocused fraction (0.583) was no better than the mean
stage-1 probability alone (0.594).

Alignment check on the lockbox (the plan's required leakage check): stage 2 fed by the average of the five
fold models scored 0.469, and by single fold models 0.449 to 0.480, so training on out-of-fold inputs and
applying to the fold ensemble does not shift the result beyond fold-to-fold noise. The lockbox probability
quantiles at 0.9 and above sit below the CV ones, because the lockbox has a lower unfocused share
(mean probability 0.022 against 0.038).

## Lockbox (used twice, both logged in DECISION_LOG)

Stage 1 `s1b_noapp`: 0.4884. Stage 2: 0.4686. The lockbox is below the CV estimate. Random 64-participant
subsets of the CV predictions give F1 with mean 0.591 and standard deviation 0.118 (5th to 95th percentile
0.395 to 0.771), and the lockbox contains 1,940 unfocused seconds, with five participants holding 65% of
them, so 0.488 is a plausible draw but on the low side. It is evidence that 0.62 should not be read as a
promise; the hidden set has 120 participants and will be just as noisy.

## Where the errors are (CV seed 0, `s1b_noapp`)

* True unfocused 14,184 s; found 7,782 s; missed 6,402 s; false positives 2,955 s.
* 639 positive videos get no prediction at all and account for 4,357 of the 6,402 missed seconds.
  Looking at the largest ones: whole-video sessions in a non-coding application (writing a document, CAD
  in Fusion), where the screen is active and only knowing what an editor looks like would separate them.
* Segment length: videos with under 3 s unfocused score F1 0.02, 3 to 10 s 0.25, 10 to 30 s 0.52, over
  30 s 0.74, over 90% of the video 0.86.
* Host: lapse-legacy F1 0.79, lookout 0.47. Lookout holds 3,898 of the 6,060 videos but only 3.5% unfocused time (lapse-legacy 6.0%); why the model does worse there was not established.
* Of the 2,955 false-positive seconds, 1,637 are in the 3,990 videos with no unfocused time.

## Final bundle

`models/`: five seeds of the `s1b_noapp` model trained on all 6,060 videos, post-processing from the
out-of-fold search (smoothing 1, high 0.3, low ratio 0.6, gap 4 s, minimum length 3 s). Inference
features reproduce the stored training features exactly (max difference 0.0 on six random videos).
`predict.py` on 60 random videos (3,312 s of video): 251 s with one process, 74 s with 8 workers,
identical output, no invalid or overlapping intervals. The F1 of this bundle on those videos is not
reported because it was trained on them.

## Stage 10 (all details in STAGE10_EXPERIMENT_RESULTS.md)

The saved results reproduce exactly (nested F1 0.6245, 0.6128, 0.6210; a retrain of seed 0 matches the original
out-of-fold probabilities to 0.0). Error analysis (STAGE10_ERROR_ANALYSIS.md): 36% of unfocused seconds occur
while the screen is changing and the model finds 4% of them; 639 positive videos get no prediction. Six
experiments on all three CV seeds, none adopted: post-processing with whole-video rule and boundary shifts
(+0.0003), 28 video-relative state features (-0.0017), 26 stillness-structure features (+0.0010), three training
weightings (+0.0016, -0.0031, -0.0036), ensembles with existing runs (best +0.0023), and a video-level classifier
diagnostic (correlation 0.529 against 0.594). The champion is unchanged.

## Stage 11: engineering, no model change

No model was trained or changed. The champion's probabilities and intervals on 24 real videos (seeded sample of
the training set) were recorded before any change and compared after each one, and again from a clean checkout
in a freshly installed environment: bit-identical every time, and the pre-change code reproduced itself exactly
on a second run. One-process profile of the same videos: decode 98.6%, features 1.3%, model 0.1%, post-processing
under 0.1%. Speed with 1, 2, 4, 6, 8 and 10 workers: 14.0, 25.1, 35.7, 39.2, 40.6 and 41.4 times real time.
Details and the defects fixed: STAGE11_SUBMISSION_READINESS.md.
