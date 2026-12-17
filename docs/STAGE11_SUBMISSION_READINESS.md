# Stage 11 submission readiness

Engineering stage: no model changes. Measured on 2026-12-16 on an 11-core Apple Silicon Mac (18 GB).
Statuses: PASS, PASS WITH DOCUMENTED LIMITATIONS, BLOCKED, NOT VERIFIED.

> **Superseded in Stage 12 (2026-12-17), see STAGE12_REPORT.md:** the performance table below predates the
> decoder change (now 22, 38, 51 and 52 times real time at 1, 2, 4 and 8 workers); "about 515 MB per process" is
> only typical, memory is about 1.1 MB per video-second (1.8 GB for the longest video); "Linux not tried" and the
> unreviewed `features.py`, `stacking.py` and training scripts have since been done; the test count is 239.

## Summary

| item | status | evidence |
|---|---|---|
| Champion unchanged | PASS | `models/MANIFEST.sha256` (new) pins all six files and `git diff` shows no change under `models/`; probabilities and intervals on 24 real videos are bit-identical before and after every change, and after a clean install |
| Inference reliability | PASS | typed errors, bundle validation, numeric guards, tests for each (below) |
| Tests | PASS | 162 pass (46 before this stage); 130 pass and 1 skips (needs `train.json`) in a clean checkout and clean environment |
| Reproducible environment | PASS WITH DOCUMENTED LIMITATIONS | clean install of the pins, tests and 24-video parity verified on macOS arm64 / Python 3.12 only; Linux not tried |
| Dependency security | PASS WITH DOCUMENTED LIMITATIONS | `pip-audit` found no known vulnerabilities in the pins or the installed set; it checks known advisories only |
| Performance | PASS WITH DOCUMENTED LIMITATIONS | profiled; no parity-safe speed-up found; see below |
| Graceful shutdown | PASS | Ctrl-C during a 3-worker batch: exit 130 in 0.1 s, no workers left, no partial output (manual check) |
| Visuals | PASS WITH DOCUMENTED LIMITATIONS | figure from real out-of-fold output, no video frames; no screenshot of the running editor (see below) |
| README | PASS | rewritten from measured results only |
| Official contract | BLOCKED | submit page (read 2026-12-16): "Shipping opens soon", "Comes with shipping: what your code gets, the limits and the libraries" |
| `predict.py` interface | NOT VERIFIED | provisional; the adapter is separate from `slacking/inference.py` |
| Offline compatibility | PASS WITH DOCUMENTED LIMITATIONS | a test blocks sockets during inference; the official sandbox is unknown |
| Hackatime | PASS WITH DOCUMENTED LIMITATIONS | see below |
| Repository audit | PASS WITH DOCUMENTED LIMITATIONS | see below |

## Defects found and fixed

1. `predict.py` turned every exception into an empty prediction and exited 0, so a broken install would
   look like a run of fully focused videos. Failures now carry an error record, are counted, and the exit
   code reports an unreliable run (3) or an unusable bundle (4).
2. `inference.py` validated nothing about the bundle: a missing model file, a feature-version mismatch or an
   empty model list (which averages to NaN) went unnoticed. `load_bundle` now checks version, file count,
   per-model feature count, duplicate names, the post-processing config and stage-2 completeness.
3. NaN or out-of-range probabilities silently produced no intervals. They now raise `NumericError`.
4. Rounding to milliseconds could put an interval end beyond the video (for example 10.0006 s became
   10.001 s). Ends are now capped at the video length rounded down.
5. `smooth_probs` returned more values than it received when the series was shorter than the window
   (`np.convolve(mode="same")`). The champion uses `smooth=1`, which returns early, so its output is
   unaffected; 177 of 6,060 training videos are short enough (4 s or less) to hit this under wider windows.
   Results for normal lengths are bit-identical (checked on 472 cases). Earlier tuning runs that chose a
   wider window were not re-run.
6. Duration 0 was treated as "unknown" (`duration or probe_duration(...)`); a zero or negative duration is
   now an input error.
7. A bare `pytest` failed at collection (package not importable); `pythonpath` is now configured.
8. A clean install failed on macOS without Homebrew `libomp`; the workaround existed only inside the
   development venv. `scripts/setup_env.sh` now applies it (D2) and was tested from an empty directory.

## Tests added (116)

`tests/test_inference.py` (bundle loading and compatibility, hostile inputs, short videos, containers,
integration through decode, features, model and post-processing, reproducibility, offline operation,
numeric guards, interval construction), `tests/test_predict_cli.py` (ordering, failure isolation, exit codes,
atomic output, timeouts, multiprocessing parity), `tests/test_champion.py` (checksums, structure,
feature coverage and order), `tests/test_edges.py` (metric, label grid, post-processing boundaries,
randomized interval properties). Fixtures are small synthetic videos and a tiny bundle trained on the real
feature names; no competition data is needed. A mutation check (breaking eight guards one at a time in a
scratch copy) caught seven at first and exposed one weak test, which was fixed.

## Performance (`scripts/profile_inference.py`, 24 videos, 1,062 s of footage)

| workers | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|
| wall (s) | 76.0 | 42.4 | 29.7 | 27.1 | 26.1 | 25.6 |
| x real time | 14.0 | 25.1 | 35.7 | 39.2 | 40.6 | 41.4 |

* One process: decode 98.6%, features 1.3%, model 0.1%, post-processing under 0.1%; model load 16 ms.
* Peak memory about 515 MB per process (226 MB after loading the models).
* Decoding one 1280x720 H.264 video: 35% packet decoding, 60% the two swscale down-scalings per frame, 3% NumPy.
* Tried and rejected: one shared `VideoReformatter` instead of one per frame. Byte-identical but no faster
  (0.89 to 0.93 s against 0.91 to 0.94 s). Deriving the 160x90 frame from the 480x270 one would change values.
* Scaling stops around 4 to 6 workers on this 5 performance + 6 efficiency core machine. The longest video
  in the sample takes about 9 s alone, so scheduling longest-first would not help.
* The hidden set (1,555 videos averaging about 62 s) would take roughly 40 minutes at 8 workers on this
  machine. The official limit is unknown.

## Hackatime

* Extension `hackatime.hackatime-time-tracker` 30.2.2007 installed; `~/.wakatime.cfg` points at
  `https://hackatime.hackclub.com/api/hackatime/v1` (key not printed).
* `wakatime-cli --today` read 2h 9m at the start of the stage and 2h 22m after about 35 minutes. A heartbeat
  was logged within seconds of the first automated save, so VS Code does report these saves.
* The stage's editing is automation driving the editor (see EDITOR_LEDGER.md), not the participant typing.
  Project and language attribution was not checked on the dashboard. Whether automated activity counts for
  the competition is not stated on the submit page (a person reviews hours after the week closes), so the
  participant should decide whether to disclose it before claiming these hours.

## Visuals

`docs/img/timeline_examples.png` is generated by `scripts/make_timeline_figure.py` from out-of-fold
probabilities. It deliberately shows no video frames: the training videos show other people's screens and
the data may not be published. A screenshot of the editor and terminal running `predict.py`, which the
submission form asks for, was not taken because the VS Code window also holds other panels and file lists
that were not checked for private content. The participant should take it themselves.

## Outstanding

* The official contract (input, output, limits, libraries): BLOCKED until shipping opens. Then adapt only
  `predict.py` and rerun an end-to-end test on the real inputs.
* The submission form's screenshot, Hackatime project selection and Lapse links are for the participant.
* Not done: line-by-line review of `features.py`, `stacking.py` and the training scripts (behaviour checked
  through determinism and parity only), a Linux install, structured (JSON) logging.

## Repository audit (2026-12-16, after the first Stage 11 push)

* github.com/competenter/caught-slacking is public with a single branch (`main`); local and remote were at the same
  commit. One contributor (`competenter`, 11 commits); no co-author trailers in any commit
  message.
* No video, `train.json`, cache, array, pickle, key or credential file in the tree or anywhere in the history; the
  largest tracked file is a 1.4 MB model; a pattern scan for keys and tokens found nothing. The ignore rules cover
  the training data, caches, run arrays and the virtual environment.
* Limitation: `docs/EDITOR_LEDGER.md` records absolute local paths from Stage 10 (the local user name), and
  `docs/DECISION_LOG.md` names the commit author address, which git history already publishes. Stage 11 ledger entries
  use repository-relative paths. The older paths were left because rewriting records is the participant's call.
