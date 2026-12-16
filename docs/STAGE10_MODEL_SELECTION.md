# Stage 10 model selection

Decision: keep the five-seed champion (`models/`, source run `20261216_154528_s1b_noapp`, 289 features,
200 rounds). It has not been changed, retrained or overwritten in Stage 10; `models_candidate/` was never
created because no challenger met the adoption rule.

| candidate | mean nested F1 (3 CV seeds) | mean delta | seeds worse | verdict |
|---|---|---|---|---|
| champion | 0.6194 (0.6245, 0.6128, 0.6210) | | | retained |
| best single challenger by mean (E4a, positive videos x2) | 0.6211 | +0.0016 | 0 | below +0.005 |
| best by one seed (E3, seed 2) | 0.6284 on seed 2 | +0.0074 on seed 2 only | 2 of 3 | not repeated on other seeds |
| best ensemble (E5e, four models) | 0.6217 | +0.0023 | 0 | complex, below +0.01 |

Evidence kinds, kept separate:

* Training performance: not used for any decision.
* Out-of-fold validation: all numbers in this table; participant-grouped, post-processing tuned on other folds.
* Protected lockbox: 0.4884 (before the final model was trained on all labelled data; consumed, not touched in
  Stage 10). The final bundle was trained on all 6,060 videos, so it has no independent score.
* Public leaderboard and the hidden 1,555 videos: not yet available.

Expected hidden-set score: about 0.62 from cross-validation. Random 64-participant subsets of the CV predictions
have a standard deviation of 0.12 (measured earlier); the hidden set has 120 participants and will be noisy too.
The 0.66 target is not met and no change here moves the estimate by more than noise.
