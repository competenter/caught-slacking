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
No GitHub remote is configured. No repository is created or pushed to until the intended one is
confirmed.
