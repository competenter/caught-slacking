# Decision log

Each entry records what was decided, the alternatives, and the measured evidence.

## D1. Plain venv instead of uv
Python 3.12.16 was already installed, so `python3.12 -m venv .venv` plus pinned `requirements.txt`
is enough. uv adds nothing here.

## D2. LightGBM on macOS without Homebrew
`lib_lightgbm.dylib` needs `libomp`, which is not installed. scikit-learn's macOS wheel bundles it,
so the venv copy of the LightGBM library gets an rpath to `sklearn/.dylibs` (`install_name_tool` plus
ad-hoc re-signing). Local development only; Linux wheels bundle their own OpenMP.

## D3. Decoding design
Timestamps come from the stream PTS, not frame counts, so variable frame rate and dropped frames stay
aligned. The grid length comes from the label duration, so features and labels always have the same
number of steps. Measured on six sample videos (MP4 and WebM, 640x480 to 3420x1964, 6 to 30 fps):
first and last frame times match the label duration, no decode errors. The interpolation method for
down-scaling makes no speed difference (decode dominates, about 228 fps single-thread at 2560x1600),
so area averaging is used.

## D4. Cache version dec2 adds 480x270 change statistics
Evidence: in a 1080p sample 484 frames were exact duplicates at 160x90 but only 173 at 480x270, so
the thumbnails hide real small changes (typing, cursor). The extra statistics are not stored as
images, so the cache stays about 16 GB (measured 21.4 KB per step, 16.0 GB total estimate). Cost:
about 30% slower extraction. dec1 had only 40 files extracted and was discarded.

## D5. Fold construction
The first version (sort by cost, greedy assignment) gave nearly identical folds for all three seeds
(random tie-breaking only) and uneven folds (48 to 72 thousand seconds). Replaced by best-of-400
random-order greedy packings per seed. Result: balanced folds (59 to 64 thousand seconds, 2.7 to 2.9
thousand unfocused seconds) and independent seeds (20% agreement). Nothing had been tuned against
the first assignment, so regenerating it was safe.

## D6. Label grid
The 0.5 s grid gives an oracle F1 of 0.98567 (plan 0.985). A 0.25 s grid would raise the ceiling to
0.99271 and a 1 s grid lowers it to 0.97168. The 0.5 s grid is kept; 0.25 s is experiment E9.

## D7. Training objective
Cross-entropy on the soft label (fraction of the step that is unfocused), weighted by the seconds each
step represents. This is a time-weighted likelihood, consistent with a duration-weighted metric, and
needs no class reweighting.

## D8. Post-processing is tuned inside CV
The nested F1 (post-processing configuration chosen on the other folds' predictions) is the number
used for model decisions, so the reported score does not benefit from tuning on its own test fold.

## D9. Process incident (editor automation)
Early in the build, a GUI rename was run without checking which application was in front, and part of
its keystrokes reached a browser window. The helper now verifies that VS Code is the frontmost
application before every single keystroke call and aborts otherwise. See EDITOR_LEDGER.md.

## D10. Git remote
The repository `competenter/caught-slacking` was created as a public repository after checking that the
authenticated account is `competenter` and that the name was free. The remote points to it, the only
contributor is `competenter`, there are no collaborators, and commits are authored as
`competenter <iamridhan@gmail.com>`. The GitHub-side email verification could not be confirmed from the
command line (the token lacks the `user` scope); the commits do link to the `competenter` account on
GitHub, so the address is attached to it. Training videos, `train.json`, caches and fold models are
excluded by `.gitignore`; `data/folds.json` is the only file under `data/` that is committed.
## D11. Features: drop raw appearance (app_)
Dropping the 27 raw appearance features raised nested F1 from 0.6181 to 0.6245 on seed 0 (+0.0064,
P 0.89, passes the +0.005 / 0.85 rule). On seeds 1 and 2 the gain was +0.0025 and +0.0027 (P 0.73 and
0.76), which does not pass the rule on its own. Kept because it is never worse, the model is simpler,
and the features carry content that differs between people. Recorded as a weak decision.
## D12. Regularisation and rounds
Fewer rounds (120), smaller trees (15 leaves) and stronger feature subsampling were all within noise of
the starting parameters (-0.001 to -0.006 nested F1). Starting parameters kept at 200 rounds.
## D13. Stage 2 rejected
Video-level model plus auto-context over out-of-fold stage-1 probabilities scored 0.6169 against 0.6245
(delta -0.0076, P 0.06). Not adopted; the final bundle is stage 1 only, and `inference.py` supports both.
## D14. Lockbox uses
1. Stage 1 `s1b_noapp` scored on the lockbox with fold models averaged: F1 0.4884.
2. Stage 2 `s2_stack`: 0.4686 with ensemble input, 0.449 to 0.480 with single-fold inputs (the required
   out-of-fold versus ensemble alignment check).
No design choice was made from the lockbox score. The only effect was that the stage-2 gate and the
alignment check were run. The lockbox is much lower than CV; the spread of 64-participant subsets of CV
(5th to 95th percentile 0.395 to 0.771) says this is within sampling noise, so nothing was changed.
## D15. No pretrained weights
Pretrained image embeddings were not used and nothing was downloaded. The rules were not clear enough
to assume weights are allowed, and the plan says to ask first.
## D16. Final model trained on all labelled data
The final bundle is five seeds of the selected stage-1 model trained on all 6,060 videos, lockbox
included, with the post-processing configuration tuned out-of-fold. It cannot be scored on held-out data
(everything is in training); its expected performance is the CV estimate.
## D17. Provisional predict.py
Because the submission contract is unpublished, `predict.py` takes a video (or a JSON batch) and prints
segments. It will need adapting to the official interface when it appears.
## D18. Stage 10 audit
Saved nested F1 recomputed exactly; a retrain of CV seed 0 reproduced the out-of-fold probabilities with
difference 0.0; bundle, folds and inference parity verified. No evidence of leakage or of a seed effect beyond
the stated differences between CV seeds.
## D19. Stage 10 experiments rejected
E1 post-processing (+0.0003), E2 video-relative state features (-0.0017), E3 stillness structure (+0.0010),
E4 training weights (+0.0016, -0.0031, -0.0036), E5 ensembles (best +0.0023). None meets +0.005 with
P of at least 0.85 and no seed worse. The champion stays. Feature groups `vst_` and `idl_` remain in the
repository (`slacking/features_vst.py`, `slacking/features_idle.py`, feature sets fe2 and fe3) but are not used.
## D20. No video-level model
The video-level classifier diagnostic correlated 0.529 with the unfocused fraction against 0.594 for the mean
stage-1 probability, so the plan's condition for building one was not met.
## D21. Pretrained weights still excluded
The recorded rule forbids them and no organiser reply exists; a question is drafted in
STAGE10_SUBMISSION_READINESS.md and was not sent.
## D22. Editing incident
A scratch copy of a module was copied into `slacking/` by a shell command during development and removed within
a minute (see EDITOR_LEDGER.md). Another application (a different desktop application, running an unrelated task) took
keyboard focus several times; the paste helper now checks that VS Code is frontmost and the right tab is active
inside the same call as every keystroke, and aborted instead of typing when it was not. Whether any earlier
keystroke reached the other application cannot be excluded; the participant should look at that application.
## D23. Failure policy for predict.py
A video that cannot be processed gets an empty list plus an error record and does not stop the batch, but failures
are counted and the exit code says whether the run is trustworthy: 3 when more than half failed (adjustable), 4 for an
unusable bundle (checked before any worker starts). An empty list is also a valid prediction, so swallowing errors
silently would let an infrastructure fault look like a perfect score on focused videos. The thresholds are a guess
until the organisers publish what a failing run costs.
## D24. The champion is pinned and parity is a gate
`models/MANIFEST.sha256` and `tests/test_champion.py` fail if any shipped file changes. Every inference change had to
reproduce the stored probabilities and intervals of 24 real videos exactly. Probabilities and the intervals derived
from them were identical before and after; the only intended output change is capping interval ends at the video length.
## D25. smooth_probs on series shorter than the window
`np.convolve(mode="same")` returned max(n, window) values. Fixed by slicing the full convolution, which is bit-identical
for n >= window (472 cases checked). The champion uses `smooth=1` and is unaffected; earlier tuning runs that picked a
wider window were not re-run, and at most 177 of 6,060 videos (4 s or less) could have been touched.
## D26. No speed-up adopted
Packet decoding (35%) and the two swscale down-scalings per frame (60%) dominate. A shared reformatter is byte-identical
but not faster; a cheaper scaling path would change the features and need retraining. Parallelism is the only lever and
it levels off at about 4 to 6 workers on this machine.
## D27. Environment setup is a script
The libomp workaround from D2 lived only in the development venv, so a clean install failed on macOS. `scripts/setup_env.sh`
applies it and was tested from an empty directory. Reproducibility is claimed only for macOS arm64 / Python 3.12.
## D28. Visuals contain no video frames
The training videos show other people's screens and the data may not be published, so the README figure is drawn from
model output only (out-of-fold probabilities, predicted and labelled intervals).
## D29. The macOS CI failure was a test race, fixed in the test (Stage 12)
The CI run on dc8bbc5 did not end "cancelled": macOS ran to completion and failed 2 of 222 tests, the single-worker
cancel cases (SIGTERM gave -15, SIGINT gave exit 1). The test sent the signal after a fixed 3 s sleep, but with one
worker there is no child process to wait for, and imports plus model load take about 1 s on an idle M-series laptop
and longer on a loaded runner, so the signal arrived before `predict.py` had installed its handlers. Reproduced
locally by loading all cores (old test: exit 1, expected 130, same as CI; new test: passes). The test now waits for
a marker file written by the injected hang. `predict.py` is unchanged: a signal during the first second of start-up
still ends the process by the default handler, which a shell reports as 130 or 143 anyway.
## D30. Feature extraction is pinned to one thread (Stage 12)
`_cluster_features` (PCA, then KMeans) gave different numbers for the same video depending on the thread count:
float32 sums are added in a different order. The distances are divided by the median distance to the cluster centre,
which is about 1e-6 for near-static videos, so `rel_cluster_dist_dom` differed by up to about 1e6 and, in one
synthetic case, a cluster label flipped. The champion uses these columns (and `ctx_dist_own_*`). Pinning the step to
one thread with `threadpoolctl` costs nothing measurable (0.08 s for the longest video at 1, 4 or 11 threads) and
gives the same features on any machine. Evidence that the champion is unaffected: all 6,060 cached videos were run
through the old code (default threads) and the new code; the final segments are identical for every video, and 13
videos had a summed-probability difference of at most 0.0009. The model files are unchanged and the manifest verifies.
The scoped limit is process-wide state, so it sits behind a lock: two Python threads could otherwise restore each
other's lowered limit and leave the process at one thread. `threadpoolctl==3.8.0` is now pinned (it was already
installed as a scikit-learn dependency). Not changed: the near-zero scale itself, since fixing it would change
feature values the champion was trained on.
## D31. The output location is checked first and temporary files are per process (Stage 12)
A read-only output folder or a directory at the output path was only discovered after the whole batch had run, with a
traceback and every result lost, and left `NAME.tmp` behind. Now `--batch` exits 2 before processing, a failed final
write exits 5 and removes its temporary file, and each run writes `NAME.<pid>.tmp` so that runs sharing one output
path no longer fail (last to finish wins; a SIGKILL'd run can leave its own temporary file). Alternatives rejected:
`mkstemp` (same stale-file behaviour, less readable name) and file locking (a new failure mode for no benefit).
## D32. train_final.py cannot silently destroy the champion (Stage 12)
The script deleted every `*.txt` in `--out` before training, and `--out` defaults to `models/`. It now refuses a
directory that has a MANIFEST.sha256 unless `--replace-pinned-models` is given.
## D33. Peak memory is about 1.1 MB per video-second; one temporary was trimmed (Stage 12)
Measured on the longest training video (1,420 s): 2,075 MB peak, of which `build_features` accounted for 1,425 MB of
temporaries (its output is 4 MB). The largest was the grey-level histogram, which built an int64 index array for the
whole video and then a second one when adding the per-step offset. Counting in blocks of 256 steps gives the same
integers: the SHA-256 of the full feature matrix is identical for all 6,060 cached videos before and after. The
longest video now peaks at 1,771 MB. Not done: the remaining temporaries (float32 copies of the grey and colour
arrays, int16 differences) could be trimmed too, but chunking float reductions risks changing bits, so they stay.
Memory does not grow across a run of videos (RSS levelled off at 460 to 510 MB over 30 videos). Eight workers on
1,400 s videos would need about 14 GB, which the README now states.
## D34. Linux compatibility: what was verified and what was not (Stage 12)
* `import lightgbm` fails on minimal Linux (`python:3.12-slim`) because the wheel does not bundle libgomp; the README
  said it did. The Ubuntu CI image happens to have it. The setup script now stops with the install command, and the
  README says so.
* The tests shelled out to `pgrep` and `ps`, which that image lacks (5 tests failed there). The helpers are portable now.
  Result: 236 passed, 1 skipped (a permissions test cannot run as root) on Linux arm64 in Docker.
* A deterministic lossless synthetic clip (`scripts/platform_parity.py`) shows decoding depends on the CPU, not the
  OS: Linux arm64 equals macOS arm64 bit for bit; the x86-64 CI runner differs in 4.8% of grey thumbnail pixels
  (by one level) and 12 change statistics (relative 1e-4 to 3e-3). Above decode, 7 cluster-distance columns still
  differ between Linux and macOS arm64 because they divide by a distance of about 1e-6 (D30). Probabilities on
  that clip differ by at most 0.007 (arm64) and 0.008 (x86-64).
* Effect on real videos, emulated on 606 of the 6,060 cached videos: a different PCA algorithm changes no interval;
  x86-style decode drift (the measured pixel and statistic differences, applied as a deterministic function of local
  content so that identical frames stay identical) changes the intervals of 3 videos, 10.5 s of 1,405 predicted
  seconds, F1 -0.0025 in sample. A first emulation with independent random noise per frame gave 14 videos and -0.015;
  it was wrong because it made identical frames differ, which a deterministic scaler never does, and is not used.
* Not verified: real videos on real x86-64 (QEMU emulation of amd64 under Docker crashes with a segmentation fault on
  this machine, and Rosetta is a Docker Desktop setting that was not changed), so the effect above is an estimate.
* Not changed: forcing bit-exact scaling, or retraining on Linux features. Either alters the champion's inputs.
## D35. A hosted macOS runner is not always available (Stage 12)
The run for b61d0c8 shows macOS as cancelled twice, with the annotation "The job was not acquired by Runner of type
hosted even after multiple attempts" and a notice that macOS arm64 runners are capacity constrained. No test ran,
so this is not a test result. macOS passed on the previous commit (1b92a73, 235 passed).
