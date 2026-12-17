# Stage 12 report

Written 2026-12-17 from measured results. Status vocabulary: PASS, PASS WITH DOCUMENTED LIMITATIONS, BLOCKED,
NOT VERIFIED. The champion (`models/`, five seeds, 289 features) is unchanged: the manifest verifies all six files
and `git diff` shows nothing under `models/`.

## Overall result: INCOMPLETE

The stage's acceptance rule asks for at least five hours of genuine engineering. About 2 h 30 min passed between the
start (18:42) and this report, and roughly two hours of that was active work; the rest was waiting for CI runners,
full-corpus runs, an image build and the owner's review of the diffs. The remaining workstream items do not
justify five hours, and no time was added artificially. Every engineering workstream was worked; the items below
marked BLOCKED or NOT VERIFIED need something that was not available in this session.

| workstream | status | one line |
|---|---|---|
| A CI and repository | PASS WITH DOCUMENTED LIMITATIONS | the "cancelled" macOS run was really 2 failed tests (a test race, fixed); Ubuntu and macOS both passed on 85ce64b; hosted macOS runners are sometimes unavailable, which shows as cancelled |
| B source audit | PASS WITH DOCUMENTED LIMITATIONS | every file listed in the brief read; 4 defects fixed, others documented |
| C adversarial and concurrency | PASS | 16 tests added; real-process cancellation, crashes, concurrent runs, odd inputs |
| D clean install and portability | PASS WITH DOCUMENTED LIMITATIONS | fresh clone installs and passes on macOS; Linux findings below; real x86-64 videos NOT VERIFIED |
| E performance and resources | PASS WITH DOCUMENTED LIMITATIONS | re-measured; the old README numbers were stale |
| F README and presentation | PASS WITH DOCUMENTED LIMITATIONS | corrected from measured numbers; the running-project screenshot is for the participant |
| G submission contract | BLOCKED | the page still says "Shipping opens soon" (read 2026-12-17) |
| H Hackatime and Lapse | NOT VERIFIED | extension and config present; attribution and Lapse need the dashboards |
| I final repository review | PASS WITH DOCUMENTED LIMITATIONS | public, one contributor, no data or secrets; assistant names remain in old history |

## A. CI

Run on dc8bbc5 (the commit the brief called "cancelled"): Ubuntu passed, macOS **failed 2 of 222**: the single-worker
cancel tests got exit -15 and 1 instead of 143 and 130. Cause: the test slept 3 s and then signalled, but start-up
(imports, model load) can take longer on a loaded machine, so the signal hit the default handler. Reproduced locally by
loading every core (old test: exit 1, expected 130, as on CI). The tests now wait for a marker the injected hang
writes (D29).

Later runs: 1b92a73 passed on Ubuntu (235 passed, 1 skipped, 59 s) and macOS (235 passed, 1 skipped, 130 s).
For b61d0c8 the macOS job was cancelled twice with "The job was not acquired by Runner of type hosted even after
multiple attempts" and a notice that macOS arm64 runners are capacity constrained (D35). No test ran. Both jobs then
passed on 85ce64b: Ubuntu 236 passed and 1 skipped in 66 s, macOS 236 passed and 1 skipped in 142 s. The commit that
adds this report and a test (22e29df) was pushed last; its run had not finished when this was written.

## B. Source audit

Read in full: `features.py`, `stacking.py`, `postprocess.py`, `inference.py`, `decode.py`, `predict.py`,
`metric.py`, `labels.py`, `validation.py`, `dataset.py`, `evaluate.py`, `model_gbdt.py`, `train_cv.py`,
`train_stack.py`, `train_final.py`, `make_folds.py`. Not read: `features_idle.py`, `features_vst.py`, the other scripts.

Fixed (each with tests that fail on the old code):

1. **Thread-count nondeterminism** (D30). PCA and KMeans summed in a thread-dependent order; the distances are divided
   by a scale of about 1e-6 for near-static videos, so `rel_cluster_dist_dom` changed by up to 1e6 and a cluster label
   could flip. Pinned to one thread behind a lock (measured cost 0.08 s). Evidence of no effect on the champion: the
   segments of all 6,060 cached videos are identical before and after, and 13 videos moved by at most 0.0009 in summed
   probability. The near-zero scale itself is not changed because that would alter trained features.
2. **Output path** (D31). A read-only folder or a directory at the output path was found only after the whole batch,
   with a traceback and every result lost. Now checked first (exit 2); a failed final write exits 5 and cleans up.
3. **Concurrent runs** sharing one output path: one of three failed (shared `.tmp` name). Per-process temporary files.
4. **`train_final.py`** deleted every `*.txt` in `--out` (default `models/`) before training. Now refuses a directory
   with a `MANIFEST.sha256` (D32).

Findings left alone, with reasons:

* `features.py`: `roll_std` loses precision for large-valued signals (not used on any); `rel_*_over_median` divides by
  `max(median, 1e-3)`, so a zero median amplifies noise (trained that way); `meta_host_lookout` is built from an empty
  host at inference, but the champion does not use it and `dataset.py` forbids `meta_host*` columns.
* `decode.py`: a demux error in the middle of a file discards the video as an input error; the existing tests cover
  corrupt middles and truncation and pass. `video_table` in `stacking.py` fails if every video has zero steps
  (training only).
* Leakage: splits are participant-grouped and the lockbox is excluded from CV and from post-processing tuning; stage-2
  inputs are out of fold. Minor optimism: the stage-2 top-k feature list comes from a stage-1 importance file computed
  on all CV folds (stage 2 is not shipped), and the 200 rounds were chosen among three settings on the same folds.
* Dead code: `fold_of`, `predict_segments`, `split_by_video`, `with_overrides`; `evaluate.video_stats` has a cache that
  never hits. Harmless; not removed.
* Training reproducibility: `num_threads` is the core count and `deterministic` is not set, so retraining elsewhere may
  not reproduce the shipped files bit for bit. The shipped files are pinned by checksum.

## C. Adversarial and concurrency tests

New tests (239 pass in total): output-path and write-failure cases, per-process temporary names, a deterministic
replay of the concurrent-write race, three real concurrent runs, single-video Ctrl-C and SIGTERM (exit 130 and 143,
nothing on stdout), thread-limit lock overlap, thread-count independence, histogram exactness, and the `train_final`
guard. Odd inputs checked by hand through the CLI, none misbehaved: PNG, JPEG, GIF, a text file named `.mp4`, a
symlink, a dangling symlink, an unreadable file, a unicode path with spaces, a FIFO, `/dev/null`. Found and left
documented: a still image is accepted as a one-frame video and gets an empty prediction without a warning.
No test was weakened or removed.

## D. Clean install and Linux

* Fresh clone of the public repository, `scripts/setup_env.sh`, 26 s: 235 passed, 1 skipped; manifest verifies;
  predictions on six real videos identical to the working tree (1 worker against 3 workers).
* **LightGBM needs `libgomp1` on minimal Linux.** `python:3.12-slim` fails at `import lightgbm`; the README had claimed
  Linux wheels bundle OpenMP. Corrected; the setup script now stops with the install command (D34).
* The tests needed `pgrep` and `ps`; five failed on a slim image. Helpers made portable. **Linux arm64 (Docker, slim,
  root): 236 passed, 1 skipped** (the permissions test cannot run as root). Ubuntu x86-64: GitHub Actions, passed.
* **Decoding depends on the CPU.** On a deterministic lossless synthetic clip (`scripts/platform_parity.py`, run in CI
  on both OSes) Linux arm64 equals macOS arm64 bit for bit, while x86-64 differs in 4.8% of grey thumbnail pixels (by
  one level) and 12 change statistics (relative 1e-4 to 3e-3). Probabilities on the clip differ by at most 0.008.
  The macOS CI runner decodes identically to the development Mac, yet the same 7 cluster-distance columns differ
  (probabilities by up to 0.006), so even two macOS machines are not bit-identical in those columns.
* Effect on real videos is **emulated, not measured**: on 606 videos, a different PCA algorithm changed no interval;
  x86-style drift changed the intervals of 3 videos (10.5 s of 1,405 predicted seconds, at most 4.5 s in one) and moved
  F1 by about -0.003. A first emulation with independent noise per frame gave -0.015 and was discarded because it broke
  the identity of duplicate frames, which a deterministic scaler never does.
* NOT VERIFIED: real videos on real x86-64. QEMU emulation of amd64 under Docker segfaults here; Rosetta is a Docker
  Desktop setting I did not change. Forcing bit-exact scaling or retraining on Linux features would change the
  champion's inputs and was not attempted.

## E. Performance and memory (11-core Apple Silicon, 24 videos, 1,062 s of footage)

| workers | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| wall (s) | 48.3 | 27.6 | 20.8 | 20.4 |
| x real time | 22 | 38 | 51 | 52 |

The README's 14, 25, 36 and 41 predate the decoder change (about 1.6 times). Decode is 97.8% of the time, features
2.0%, model 0.1%. CPU: one worker used 71 s user and 32 s system in 48 s of wall time (about 2 cores, spinning
OpenMP threads); with `OMP_NUM_THREADS=1` it uses 58 s and 5.5 s for the same wall time and byte-identical output, and
at 4 and 8 workers wall time moves by 1 to 2%. Not adopted in code (no throughput gain); it is a lever if a grader
charges CPU time.

Memory scales with video length: about 230 MB plus 1.1 MB per second. The longest training video (1,420 s) peaked at
2,075 MB; `build_features` held 1,425 MB of temporaries. Counting the grey histogram in blocks removed about 300 MB
(now 1,771 MB) with identical feature matrices for all 6,060 videos (SHA-256). Over 30 videos in a row resident memory
stays at 460 to 510 MB. Eight workers on videos that long would need about 14 GB (D33). The hidden set is expected to
resemble the training lengths (median 43 s, mean 62 s).

## F. README and screenshot

README corrected: install and platform table, exit codes (adds 2 for output location, 5, 130, 143), re-measured speed
and memory, 239 tests and timings, an x86-versus-arm64 limitation, a genuine example transcript, one stray indent.
**The screenshot of the project running was not taken**: the submission form requires one, and the VS Code window
also shows other panels and file lists that I cannot check for private content. The participant should capture it
(for example `python predict.py demo.mp4` in the terminal panel only).

## G. Submission contract

`https://haggle.hackclub.com/competitions/caught-slacking/submit/`, read 2026-12-17: "Shipping opens soon." What the
code receives, the limits and the libraries "come with shipping". The page does state that the submission is a public
repository with `predict.py` at the top, a description, a screenshot (PNG, JPEG or WebP) of the code running,
Hackatime projects, optional Lapse links, a limit of 5 ships a day, and a commit at least every 60 minutes of coding.
`predict.py` remains provisional and separate from `slacking/inference.py`; its interface tests are
`tests/test_predict_cli.py`. Nothing was invented.

## H. Hackatime and Lapse

Extension `hackatime.hackatime-time-tracker` 30.2.2007 installed; `~/.wakatime.cfg` points at
`hackatime.hackclub.com` (key present, not printed); `wakatime-cli --today` read 1h 23m. Project and language
attribution cannot be read through the CLI: NOT VERIFIED, check the dashboard. Lapse: not checked (needs the
participant's login). The Stage 12 edits were made by an editor extension's tools, not typed. Draft question for
the organisers: "Part of my editing was done by an AI coding assistant working inside VS Code, so Hackatime logged
time while it edited. Should that time be counted toward my hours, and if so, how do you want it disclosed?"
Until they answer, none of it should be claimed as personal typing.

## I. Repository review (2026-12-17)

Public; owner `competenter`; sole contributor (21 commits before this report); one branch; no co-author trailers; no
video, `train.json`, cache, array or key file in the tree, nothing over 2 MB anywhere in history; a pattern scan of
every revision found no keys or tokens; `.gitignore` covers data, caches, run arrays and the environment.
Open points for the participant:

* Earlier commits (1f4b066, c8003d1, 1b92a73) contain the assistant's product name in `docs/EDITOR_LEDGER.md`; the
  current tree does not. Removing it from history needs a force-push, which was not done.
* `docs/EDITOR_LEDGER.md` still records the local user name in absolute paths from Stage 10 (87 lines).
* The brief asked for each edit to be inspected in the VS Code diff view; my own review was `git diff` in a terminal.
  The owner approved the changes, subject to two review points that were then resolved, before the first commit that
  contained them; whether the owner's own VS Code diff review was finished by then is not known to me.

## Still blocked or open

1. Official contract, limits and the end-to-end submission test (G).
2. Real-video check on x86-64 (D); the estimated effect is small but it is an estimate.
3. Screenshot, Hackatime attribution, Lapse links (participant).
4. CI result for the final commit (22e29df), which was still running when this was written.
5. The five-hour requirement.
