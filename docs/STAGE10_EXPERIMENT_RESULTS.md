# Stage 10 experiment results

All runs: participant-grouped CV, three CV seeds, nested post-processing, official pooled F1. Delta is
challenger minus champion on the same videos; the interval and P(improvement) come from 2,000 paired bootstrap
resamples of participants. Commands are in `scripts/stage10/`; runs are in `runs/` (E2, E3). Per-seed
interval half-widths are about 0.01, so a gain under about 0.01 cannot be told from noise on one seed; this is why
the rule asks for the same sign on all seeds and for the mean to clear 0.005.

## 10A audit: the reported champion performance reproduces

* Nested F1 recomputed from the saved out-of-fold arrays: 0.624502, 0.612787, 0.621045; identical to the ledger
  (difference 0.0).
* A fresh retrain of CV seed 0 (`--drop-prefix app_ --rounds 200`) gave nested F1 0.6245020859920684 and
  out-of-fold probabilities with maximum absolute difference 0.0 from the original run. The reported number is
  not random-seed variance. (That run directory was deleted afterwards because it was a duplicate.)
* Participants never appear on both sides of any fold or of the lockbox (checked for all three seeds); the
  lockbox is the same 1,196 videos for all seeds; `data/folds.json` equals the committed file.
* `models/bundle.json` lists the same 289 feature names as the run config and the same post-processing
  configuration; all five boosters load with 289 features and 200 trees; no `app_` or `meta_host` feature is used.
* Inference reproduces the training pipeline: on six random videos the probabilities from decoding the video and
  running `inference.step_probabilities` differ from the stored-feature predictions by at most 5.6e-9.
* The metric is `slacking/metric.py` (the pooled overlap F1 of the competition page, covered by its unit tests);
  the test suite passes.
* Causes of earlier differences: the 0.6245 headline is seed 0, the best of three CV seeds (0.6128, 0.6210); the
  post-processing is tuned inside CV (nested); the lockbox (0.488) is a different, 64-participant population in
  which five participants hold 65% of the unfocused time.
* Stored-training versus inference features: identical to numerical precision; the only inference-time input
  difference is the host (set to empty), which the model does not use.

## Results against the champion

| id | change | seed 0 | seed 1 | seed 2 | mean delta | seeds worse | decision |
|---|---|---|---|---|---|---|---|
| champion | s1b_noapp | 0.6245 | 0.6128 | 0.6210 | (0.6194) | | |
| E1 | whole-video rule and boundary shifts in the search | +0.0002 | +0.0004 | +0.0001 | +0.0003 | 0 | reject (negligible; simpler wins) |
| E2 | + 28 video-relative state features | -0.0037 | -0.0001 | -0.0013 | -0.0017 | 3 | reject |
| E3 | + 26 stillness-structure features | -0.0042 | -0.0002 | +0.0074 | +0.0010 | 2 | reject |
| E4a | positive videos x2 | +0.0017 | +0.0019 | +0.0013 | +0.0016 | 0 | reject (below +0.005) |
| E4b | positive steps x3 | -0.0063 | +0.0020 | -0.0049 | -0.0031 | 2 | reject |
| E4c | weight / sqrt(duration) | -0.0066 | -0.0001 | -0.0042 | -0.0036 | 3 | reject |
| E5a | champion + all-feature model | -0.0030 | +0.0045 | +0.0037 | +0.0017 | 1 | reject |
| E5b | champion + E2 | +0.0012 | -0.0029 | +0.0004 | -0.0004 | 1 | reject |
| E5c | champion + E3 | -0.0023 | +0.0009 | -0.0002 | -0.0005 | 2 | reject |
| E5d | champion + E2 + E3 | +0.0004 | +0.0010 | +0.0023 | +0.0013 | 0 | reject |
| E5e | champion + all + E2 + E3 | +0.0032 | +0.0006 | +0.0031 | +0.0023 | 0 | reject (complex, below +0.01) |

P(improvement) by seed: E1 0.85, 0.76, 0.56; E2 0.15, 0.49, 0.37; E3 0.17, 0.47, 0.98; E4a 0.67, 0.69, 0.64;
E5e 0.77, 0.58, 0.86. Predicted-to-true seconds stays at 0.72 to 0.79 everywhere (champion 0.76). No
experiment is adopted. The champion is unchanged.

## Why each failed

* **E1**: the nested search picks the same thresholds; whole-video prediction needs a mean probability the model
  never reaches in a whole-video case (mean probability 0.01 to 0.5), and boundary shifts move a few tenths of a
  second at segments whose median length is 2 s. Nothing to gain after thresholding.
* **E2**: error-category change, seconds summed over the three seeds (champion to E2): false positives in videos
  with no unfocused time fall from 4,975 to 4,314 (-661) and in all categories by -993 in total, but missed
  seconds rise by +536. The state features make the model more cautious (predicted/true 0.72) and the net effect
  is zero or slightly negative. They cannot help a video whose whole content is one non-coding application,
  which is what the biggest error category looks like (STAGE10_ERROR_ANALYSIS.md).
* **E3**: false positives in negative videos fall by 415 s, false positives in long, medium and small videos rise by
  +292 s, FN unchanged (+1 s). The only gain is seed 2 (+0.0074, P 0.98) and it does not repeat on seeds 0 and 1;
  seed 2 alone cannot justify adoption.
* **E4**: weighting changes where the model is confident, but the post-processing threshold absorbs most of it;
  the best variant (+0.0016) is within noise, the others lose. The blind spot (active screens) is not a weighting
  problem.
* **E5**: averaging existing models gives at most +0.0023 for a four-model ensemble that would cost four times the
  model size and the extra feature code at inference. The members make the same mistakes because they share the
  same stillness signal.
* **E6** (diagnostic): a video-level classifier on whole-video aggregates, participant-grouped, correlates 0.529 with
  the true unfocused fraction against 0.594 for the mean stage-1 probability, and averaging the two gives 0.584.
  AUC for videos over 90% unfocused: 0.851 against 0.816 for the mean stage-1 probability. It adds a little ranking
  signal for whole-video cases (37 CV videos) but not enough to improve the fraction estimate, so no video-level
  model was built (the condition set in the plan was not met).

## Conclusion

Within this feature family (decoder statistics, thumbnail differences, stillness, per-video layout clusters) the
champion sits at a plateau. Every change that uses only the video's own history is within noise. The remaining
error is content: active-screen segments in non-coding applications (36% of unfocused seconds, recall 0.04) whose
labels, as the contact sheets show, are not consistent even within one participant. An absolute content signal is
the only untested route and the recorded rules exclude pretrained weights; training a content model from the
6,060 videos' 160x90 thumbnails alone was the raw-appearance experiment of Stage 6 (`app_`, not helpful) and is
not repeated here.
