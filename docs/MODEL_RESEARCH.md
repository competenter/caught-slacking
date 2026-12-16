# Model research notes

What was considered for this task and why the pipeline is built the way it is. These are design
arguments backed by the measurements in `EXPERIMENT_RESULTS.md`; no outside data or pretrained model
was used to produce them.

## What the signal looks like

The labels come from a reviewer marking time as not working on the project. Three kinds of unfocused time
are expected. The first is supported by the stillness baseline and the third by a handful of contact sheets; the second is inferred
from the feature importances and the label definition:

1. The screen stops changing (idle, away from the keyboard). A stillness-run feature alone, thresholded at
   8 s, scores 0.60 pooled F1.
2. The person switches to something else that is active (a browser, a video, another application). The
   screen changes, so motion statistics cannot separate it from coding. It needs a change in content
   relative to the rest of the same video, which is what the `rel_` features and the 120 s context
   windows try to supply.
3. The whole session is something other than coding (documents, CAD, drawing). These produce the biggest
   single misses and need knowledge of what an editor looks like.

## Why gradient-boosted trees on hand-built features

* 6,060 videos from 424 people, but only 230 people have any unfocused time, and the top ten hold 45% of
  it. A high-capacity model trained on pixels would learn individual people. Tree models on a few hundred
  summary features overfit less to a specific screen and train in under two minutes per cross-validation run, which is what
  allowed three CV seeds per decision.
* Decoding is the expensive part (16 GB of cache, about 90 minutes). Caching it once makes every later
  experiment cheap.
* The metric rewards getting the long segments right (53 videos that are more than 90% unfocused hold a
  quarter of the positive time) and the precision/recall balance, which post-processing tuned inside
  cross-validation handles directly.

## What was tried and what happened

| idea | result |
|---|---|
| per-step LightGBM on all features | 0.618 nested |
| remove raw appearance (brightness, colour, edge densities) | 0.6245; kept, small gain |
| remove video-relative features | 0.622; kept the features (not worse by the rule, simpler not clearly better) |
| remove whole-video aggregates and position | 0.617; kept |
| heavier regularisation | no gain |
| stage 2 stacking with a video-level model | -0.008, rejected |

## Ideas not pursued

* Pretrained image embeddings for each step (the plan's E5, E6 and E10). They are the most likely way to
  catch whole-video non-coding sessions. They need pretrained weights, which may not be permitted by the
  rules, so they were left out pending approval from the participant.
* A sequence neural network on the cached thumbnails. The cache supports it, but with 230 informative
  people the risk of learning individuals is high, and it was not needed to pass the stillness baseline
  by the margin seen.
* Different label grids. A 0.5 s grid loses 1.4% of attainable F1 at most.
