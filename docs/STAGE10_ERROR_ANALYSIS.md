# Stage 10 error analysis

Model analysed: champion `s1b_noapp` (289 features), CV seed 0, out-of-fold probabilities with the
post-processing configuration chosen on the other folds (nested). 4,864 CV videos from 360 participants;
the lockbox was not used. Pooled F1 0.6245. Unfocused 14,184 s, predicted 10,737 s, found 7,782 s,
false positive (FP) 2,955 s, missed (FN) 6,402 s. So 1 - F1 = 0.3755 and about 69% of the error is FN.

All numbers come from per-video statistics recomputed from `runs/20261216_154528_s1b_noapp/oof.npy`.
Pictures were inspected by pulling frames from the original videos (not the 160x90 cache) with the
timeline of truth (red) and probability (orange) above them.

## Where the error is

Videos are partitioned into mutually exclusive categories so the contributions add up. Two different
numbers are given and they must not be confused:

* **Counterfactual gain**: F1 gain if only that category were predicted perfectly. Perfecting a category
  also lowers the denominator (predicted seconds), so these gains overlap and sum to more than the total
  gap (0.401 against 0.3755).
* **Shapley share**: the same counterfactual averaged over all 720 orders in which the six categories can be
  fixed. It is additive and sums to exactly the gap 0.3755.

| exclusive category | videos | FP s | FN s | share of FP+FN | counterfactual gain | additive (Shapley) |
|---|---|---|---|---|---|---|
| positive video, no prediction at all (not > 90%) | 619 | 0 | 3,635 | 38.8% | +0.175 | 0.161 |
| negative video (no unfocused time) with FP | 133 | 1,637 | 0 | 17.5% | +0.044 | 0.050 |
| 30% to 90% of video unfocused | 86 | 356 | 1,068 | 15.2% | +0.066 | 0.059 |
| 10% to 30% unfocused | 90 | 515 | 628 | 12.2% | +0.047 | 0.044 |
| more than 90% of video unfocused | 37 | 47 | 854 | 9.6% | +0.047 | 0.040 |
| under 10% unfocused | 42 | 399 | 217 | 6.6% | +0.022 | 0.022 |
| every other video (correct or empty) | 3,857 | 0 | 0 | 0 | 0 | 0 |

Overlapping descriptive cuts (a video can be in several rows, so shares do not add up; "gain" is the
counterfactual for that row alone): positive video with no prediction 639 videos, 4,357 FN s, 46.6% of
error, gain +0.205; very still videos (stillness over 40% of the video) 1,023 videos, 43.7% of error, +0.164;
videos of 120 s or longer 618 videos, 47.6%, +0.186; host lookout 75.1% of error but it holds 65% of
videos; segments under 3 s 5.0% of error, +0.024; 3 to 10 s 16.5%, +0.075.

Whole-video cases are smaller than the earlier report suggested: only 37 CV videos exceed 90% unfocused
and their FN is 854 s (13% of FN). The 639 videos with no prediction are mostly mid-sized: 303 have under
3 s unfocused (420 s), 231 have 3 to 10 s (1,208 s), 81 have 10 to 30 s (1,377 s), 24 have over 30 s
(1,352 s). The mean predicted probability in them is 0.02 to 0.03.

## The model is a stillness detector

Seconds by length of the current stillness run (`run_still_a_len`):

| stillness run | share of all video time | unfocused s | recall | precision |
|---|---|---|---|---|
| screen active (no run) | 89% | 5,045 | 0.04 | 0.49 |
| up to 4 s | 6% | 1,025 | 0.13 | 0.43 |
| 4 to 16 s | 2% | 2,156 | 0.70 | 0.48 |
| 16 s and longer | 2% | 5,981 | 0.99 | 0.87 |

36% of unfocused seconds happen while the screen is changing, and the model finds 4% of them. These 4,830 s
are 75% of all FN. The remaining FN and most FP are around short stills (4 to 16 s, precision 0.48):
the model cannot tell a person reading code from a person idle. FP concentrate in 133 negative videos
(1,637 s): the person paused to read, think or wait for a build, and the reviewer did not mark it.

By video stillness: videos with under 5% still time hold 879 unfocused seconds and the model finds 1%;
5% to 15%: 1,814 s, recall 0.06; over 40%: 8,323 s, recall 0.75, precision 0.75.

## What the missed active-screen segments look like (frames inspected)

| video | content | label | model |
|---|---|---|---|
| 7ebeeb16 | Google Docs, writing a script, all 125 s | unfocused | nothing |
| 933cab9b | Autodesk Fusion CAD, all 117 s | unfocused | nothing |
| 00b98d98, 323da044, d05423ff | KiCad schematic/PCB; one has a crypto wallet page | unfocused | nothing |
| 78534a79 | a UI layout designer, short segments | unfocused | nothing |
| 5c7b8565 | browser: YouTube video, webcam footage, datasheets | first 172 s unfocused, rest focused | 9.5 s found |
| e6854168 | Onshape CAD gear model and Hack Club chat | 43 s, 85 s unfocused; 127 s focused | 28 s |
| 13336bb6 | Fusion CAD, photo viewer | 98 s, 106 s unfocused; 18 s, 147 s focused | nothing |
| d8a923c3 | phone camera clip, KiCad, KiCad dialog | all focused (FP 84 s) | 84 s FP |
| 963d1ecb | documentation page, Onshape | all focused (FP 69 s) | 69 s FP |

## Model weakness or annotation ambiguity

* **Real model weakness**: the model has no usable notion of what is on screen. Nothing in the features
  separates a code editor from a document or CAD window when the screen is active.
* **Annotation ambiguity that no model can remove**: the label is "not working on your project", and the
  project is hardware or design work for several participants. KiCad, Fusion and Onshape are focused for
  some (d8a923c3, 963d1ecb) and unfocused for others (00b98d98, 323da044, 933cab9b). Inside a single
  participant's videos (e6854168, 13336bb6) the same CAD window is labelled unfocused at one time and focused
  at another with no visible difference. Whole-video cases of this kind cannot be solved from the video alone.
* The top 10 participants hold 45.6% of the error seconds; the 30 most damaging videos hold 24.4% and come
  from 18 participants. Gains from a content signal will therefore be uneven across participants.

## Consequences for the experiments

1. Features built from the video's own history (E2) can help in mixed videos (a segment that differs from the
   dominant layout) but cannot help the whole-video cases, where nothing in the video differs.
2. Short segments and active-screen segments cannot be fixed with post-processing; E1 is a cheap check only.
3. An absolute app or content classifier is the only route to the whole-video cases, and the label noise above
   caps what it could achieve. Pretrained image weights are not allowed under the rules recorded in
   COMPETITION_ANALYSIS.md, so that route is not pursued here.
