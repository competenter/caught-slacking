# Final readiness report

Written from measured results only. Gate vocabulary: PASS, PASS WITH DOCUMENTED LIMITATIONS, BLOCKED,
NOT IMPLEMENTED, NOT VERIFIED.

## Summary

| item | status | detail |
|---|---|---|
| Data and cache | PASS | 6,060 videos downloaded and decoded, 0 failures |
| Metric reproduction | PASS | official F1 and overlap reproduced; oracle 0.98567 at 0.5 s |
| Validation | PASS | participant-grouped lockbox plus 5 folds with 3 seeds; no participant appears on both sides |
| Model | PASS WITH DOCUMENTED LIMITATIONS | nested CV F1 0.6245 (seeds 0 to 2 mean 0.6194); stillness baseline 0.5986 |
| Parity target (nested OOF >= 0.60) | PASS | 0.6245, 0.6128, 0.6210 on the three seeds |
| Goal (>= 0.66) | NOT MET | best nested CV F1 is 0.6245 |
| Lockbox | PASS WITH DOCUMENTED LIMITATIONS | 0.4884, below CV; within the sampling spread of 64-participant subsets (5th to 95th percentile 0.395 to 0.771) |
| Stage 2 | NOT ADOPTED | measured worse (-0.0076, P 0.06) |
| Stage 10 audit | PASS | saved results and the champion bundle reproduce exactly; inference matches training features (STAGE10_EXPERIMENT_RESULTS.md) |
| Stage 10 experiments | NO CHANGE | six experiments, none beats the champion by the adoption rule; the model is unchanged |
| Final bundle | PASS | 5 seeds, trained on all data, features match training exactly, valid output on 60 videos |
| Runtime | PASS WITH DOCUMENTED LIMITATIONS | re-measured in Stage 12 after the decoder change: 22 times real time with 1 worker, 51 with 4, 52 with 8 on this Mac (24 videos), so a test set the size of the training set takes about 30 minutes at 8 workers; 97.8% of the time is video decoding; the official limit is unknown |
| Memory | PASS WITH DOCUMENTED LIMITATIONS | about 230 MB plus 1.1 MB per second of video per worker; 300 to 550 MB for typical videos, 1.8 GB for the longest training video (1,420 s); no growth over 30 videos in a row (STAGE12_REPORT.md) |
| Linux and other CPUs | PASS WITH DOCUMENTED LIMITATIONS | tests pass on Ubuntu x86-64 (GitHub Actions) and Linux arm64 (Docker); LightGBM needs `libgomp1` on minimal images; decoding differs slightly on x86-64, estimated effect 0.5% of videos and about -0.003 F1, not measured on real x86-64 videos (STAGE12_REPORT.md) |
| Submission interface | NOT VERIFIED | the organisers have not published it (checked again on 2026-12-16); `predict.py` is provisional |
| Submission | BLOCKED | needs the published contract and submission opening |
| Hackatime | PASS WITH LIMITATIONS | `wakatime-cli --today` rose from 1h 43m to 1h 59m during Stage 10 and from 2h 9m to 2h 22m in the first 35 minutes of Stage 11; per-project recognition not seen on the dashboard; much of the editing was automated pastes (STAGE10_SUBMISSION_READINESS.md); on 2026-12-17 `wakatime-cli --today` read 1h 23m, project and language attribution still not verified, Stage 12 editing was done by the editor extension's tools, not typed (EDITOR_LEDGER.md) |
| Repository hygiene | PASS | public repo owned by `competenter`, single contributor, no data, videos, caches or credentials in the tree; re-audited in Stage 11 across the whole history (see STAGE11_SUBMISSION_READINESS.md) |
| Stage 12 engineering | see STAGE12_REPORT.md | CI failure diagnosed and fixed, thread-count nondeterminism removed (all 6,060 videos give identical segments), output-path and concurrent-write handling, memory trimmed, Linux findings, README corrected; the champion files are unchanged |
| Stage 11 engineering | PASS WITH DOCUMENTED LIMITATIONS | inference and CLI hardened, 162 tests (46 before), clean-install reproduction, dependency audit, champion pinned by checksums and unchanged (STAGE11_SUBMISSION_READINESS.md) |

## What the score estimate means

The expected pooled F1 on unseen people is about 0.62 from cross-validation, with a wide margin: the F1 of
random 64-participant subsets of the CV predictions has a standard deviation of 0.12, and the hidden set
has 120 people. Against the small stillness-based LightGBM (B3) the final model gains +0.0328 (95% interval +0.0134 to
+0.0564, P 1.00 over participants); against the single stillness threshold (B2) the difference is
0.6245 against 0.5986 on seed 0, whose interval was not computed because B2 does not save per-video
statistics. Both are small next to the person-to-person spread. The biggest error is whole videos spent in non-coding applications, which the current features
cannot recognise.

## Known limitations

* Short unfocused periods under 10 s are mostly missed (F1 0.02 for 3 s or less, 0.25 for 3 to 10 s).
* 639 positive videos get no prediction (4,357 of 6,402 missed seconds).
* The lockbox score is much lower than CV, and two lockbox evaluations were made; the stage 2 check and
  the alignment check were the only reasons for them.
* The appearance-feature decision is weak (three-seed mean +0.0039).
* No pretrained weights were used; whether they are permitted is for the participant to confirm.

## Before submitting

1. Read the official contract and adapt `predict.py` (only the adapter; `slacking/inference.py` is separate).
2. Confirm that coding time is logged on the Hackatime dashboard.
3. Re-run `pytest` and a batch prediction on the target hardware.
4. Take the screenshot of the running project that the submission form asks for, and decide whether to disclose that the editing was automated.

## Stage 10 additions

* Measured decode share of inference time is 98%; the model and features take under 2%.
* The largest remaining error is active-screen time in non-coding applications, which is partly inconsistently
  labelled; none of the tested changes improved the model (STAGE10_EXPERIMENT_RESULTS.md).
* See STAGE10_MODEL_SELECTION.md and STAGE10_SUBMISSION_READINESS.md.

