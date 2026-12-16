# Stage 10 experiment plan

Champion: `s1b_noapp`, 289 features, 200 rounds, five seeds in `models/`. Nested CV F1 0.6245, 0.6128, 0.6210
on CV seeds 0, 1, 2 (mean 0.6194). Every experiment below is run on all three CV seeds, uses the existing fold
assignments, is scored with the official pooled F1 with post-processing tuned on the other folds, and is compared
with the champion by a paired bootstrap over participants. The lockbox is not used.

Adoption rule (from VALIDATION_STRATEGY.md): a normal change needs a mean gain of at least +0.005 with
P(improvement) of at least 0.85 and no seed worse; a complex addition needs +0.01 and 0.90. If the difference is
negligible the simpler model stays.

The plan follows from `STAGE10_ERROR_ANALYSIS.md`: 36% of unfocused seconds happen while the screen is changing
and the model finds 4% of them; most FN are in videos with no prediction at all; FP sit in videos with long
pauses that the reviewer did not mark.

| id | hypothesis | change | comparison |
|---|---|---|---|
| E1 | The hysteresis search leaves value in the whole-video rule and boundary shifts, which it never explored. | Add `whole_thr` (0.4 to 0.9) and start/end shifts (-1 to +1 s) to the nested search. | Same OOF probabilities, different post-processing. |
| E2 | Features built from the video's own history (recurring layouts, time in the current layout, activity relative to the layout) separate a segment that differs from the rest of the video. | 28 `vst_` features (`slacking/features_vst.py`), feature set fe2 = fe1 + vst. | Same parameters, same rows, 317 against 289 features. |
| E3 | Better description of stillness (how the current run ranks among the video's runs, distance to long stillness, activity-burst length, 300 s windows) lets the model separate reading from idling. | 26 `idl_` features (`slacking/features_idle.py`), feature set fe3 = fe1 + idl. | As E2. |
| E4 | The loss is dominated by negative videos; emphasising positive videos or flattening long videos should raise recall where the model is blind. | Only the weight vector changes: positive videos x2; positive steps x3; weight / sqrt(duration). | Same features and parameters. |
| E5 | Models with different feature sets make different errors; averaging them lowers variance. | Mean of the champion's OOF with the OOF of existing runs (all features, E2, E3, combinations). | No new training. |
| E6 | A video-level classifier (aggregates only) may recognise whole-video cases that per-step features cannot. Run only as a diagnostic, not as a stage 2. | LightGBM on `vid_*` aggregates predicting the unfocused fraction. | Correlation with the true fraction against the mean stage-1 probability (0.594, the bar set by the rejected stage 2). |

Not done and why: pretrained image models (the rules recorded in COMPETITION_ANALYSIS.md say no pretrained
weights; nothing was downloaded), a new stage 2 (rejected in Stage 6 and E6 gives no reason to revisit it).
Calibration is covered by the nested threshold search; alternative temporal windows were tested as part of E3
(300 s windows).
