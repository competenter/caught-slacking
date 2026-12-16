# Implementation roadmap and status

| stage | scope | status | evidence |
|---|---|---|---|
| 0 | Environment, PyAV, LightGBM, git, benchmark | PASS | Python 3.12 venv, PyAV 19.1.0 decodes MP4 and WebM, LightGBM 4.7.0 fits |
| 1 | Download all videos | PASS | 6,060 of 6,060, 88 GB, resume tested, PyAV verification found 0 problem files |
| 2 | Metric, labels, oracle | PASS | official F1 reproduced, oracle 0.98567 at 0.5 s, 46 tests |
| 3 | Decode cache | PASS | 6,060 of 6,060, 16.1 GB, 0 failures, 0 decode errors, 47 of 750,986 steps without frames (9 videos) |
| 4 | Validation and baselines B0 to B3 | PASS | lockbox plus 3 grouped CV seeds; B2 0.5986, B3 0.5917 |
| 5 | Primary model | PASS WITH DOCUMENTED LIMITATIONS | nested F1 0.6245 (three-seed mean 0.6194), above the 0.60 parity target, below the 0.66 goal |
| 6 | Submission interface | NOT VERIFIED | organisers have not published the contract; `predict.py` is a provisional interface |
| 7 | First submission | BLOCKED | needs the published contract and submission opening |
| 8 | Optimisations | PARTIAL | E1 (post-processing tuning, in all runs), E2 (rel_ ablation), E3/E4 (regularisation, feature groups), E7 (stage 2, rejected); E8 and E9 not run; E5, E6, E10 not run (see below) |
| 9 | Final model | PASS WITH DOCUMENTED LIMITATIONS | seed ensemble trained on all data, bundle tested end to end |

Not done, and why:

* Pretrained visual embeddings (E5, E6, E10). They are the one lever that could address the largest error
  class (whole-video sessions in non-coding applications), but pretrained weights may not be allowed by the
  rules, and the plan says to ask before using any. No weights were downloaded or used.
* Finer 0.25 s grid (E9). The oracle only rises from 0.9857 to 0.9927, and the model's error is far larger
  than that headroom.
* Neural sequence models: out of scope for the primary plan and not needed to beat the stillness rule by
  the margin seen so far.
* Hackatime. The dashboard has to be checked by the participant; it cannot be verified from this
  repository.
