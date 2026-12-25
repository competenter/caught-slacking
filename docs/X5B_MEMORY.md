# X5b: the memory failure of Ship #3

Written 2026-12-25 on branch `x5b-memory-fix`, which starts at `5b04395`, the commit of Ship #3. That ship passed on the 20 public videos
(1,028 frames, DINOv2 about 54 s) and was stopped for memory on the hidden ones. It has no score.

## Short version

* **The cause is not established.** The failure could not be reproduced, and the ship's own log was not available for this work.
* The public run rules out everything that is the same in both runs: copies of the network, imports, threads and batch size. What failed
  grows with the number of videos, the number of frames, the length of a video or the time.
* Every stage was measured at or near the hidden size on ARM64 Linux, the network itself only on short runs. Nothing came near 16 GB.
* The remaining suspect inside this code is slow growth in the DINOv2 worker processes, which lived for the whole run. That is a
  hypothesis. The new version limits it, whatever its source.
* The predictions are byte for byte the same as before.
* **X5b is not ready for another ship.** Memory on the scoring box is unproven, and the run time probably does not fit (last section).

## What was measured

Linux means Docker on an M3 Pro (ARM64, 8 CPUs, torch 2.16.0, timm 1.0.32). "Stand-in" means that the network was replaced by fixed tokens
of the same shape, so that the rest of the code could run at full size in minutes. The videos are real training videos, lockbox excluded.

| what ran | code | size | peak, all processes |
|---|---|---|---|
| pixel features, Linux | old | 1,555 videos, 98,199 frames | 0.65 GB |
| DINOv2 stage, stand-in, Linux | old | 64,209 of 98,199 frames, then stopped | 2.2 GB, no growth |
| the four model parts one after the other, Linux | old | 1,555 videos, 98,199 frames | 1.2 GB |
| DINOv2 stage, real network, Linux | old | 15 videos, 1,005 frames | 2.3 GB |
| DINOv2 stage, real network, Linux | new | 15 videos, 1,005 frames | 2.3 GB |
| DINOv2 stage, real network, macOS (2026-12-24) | old | three runs of about 103,000 frames | 2.9 to 3.0 GB, no growth |
| 60 longest videos, stand-in, Linux | old | 19,302 frames | 1.38 GB |
| 60 longest videos, stand-in, Linux | new | 19,302 frames | 1.15 GB |
| DINOv2 stage, stand-in, Linux | new | about 65,500 of 98,199 frames, then stopped | 1.14 GB, no growth, workers replaced |
| whole `predict.py`, real network, Linux (2026-12-24) | old | 71 videos, 5,234 frames | 2.9 GB |
| whole `predict.py`, stand-in, Linux | old / new | 15 videos, 1,005 frames | 1.55 / 1.59 GB |
| whole `predict.py`, stand-in, Linux | old / new | 62 videos, 4,117 frames | 1.66 / 1.64 GB |
| whole `predict.py`, stand-in, Linux | old | 60 longest videos, 19,302 frames | 2.03 GB |

The runs marked "stopped" were ended because the Mac as a whole was short of memory, not because of the run itself. The 2.2 GB row ran
`predict.py`, whose worker processes also load LightGBM, scikit-learn and PyAV, about 150 MB each. The rows for the DINOv2 stage and the
longest videos called that stage alone, so a real run needs about 0.6 GB more than they show.

**Not completed:** the new code has not run the whole of `predict.py` on the 60 longest videos or on the full set. Three attempts on
2026-12-25 were stopped for the same reason. Its DINOv2 stage alone did finish the 60 longest videos.

For the old code the peak follows the longest videos, not the number of videos. The new code holds one batch, so in its stage neither
matters much; it depends on the number of workers and on the replacement limits.

By stage, for one DINOv2 worker of the stage alone on ARM64 Linux: about 150 MB after the imports, 360 MB with the network, 430 to 600 MB
while it works. One batch of 16 images is 2.8 MB. The old code also held every resized frame of its video, 0.18 MB per frame, 250 MB for
the longest (1,420).

x86-64, which the scoring box probably is, could only be emulated here, at 0.1 frames per second:

* One transformer block, 22 calls: no growth.
* The convolutions of the sequence models: about 0.2 MB more per video of a new length, because oneDNN keeps a routine for each. X3 does
  the same and finished on the box. It amounts to hundreds of MB, not 16 GB.
* The GitHub x86-64 run of 2026-12-24 peaked at 1.6 GB with two workers and 2,721 frames, but recorded no course over time. Growth of
  0.1 MB per frame would not have been noticed there. Over the hidden set it would add up to about 9 GB on top of the normal use.

## What could still explain the failure

| explanation | status |
|---|---|
| fixed cost of processes, network or batches | ruled out: the public run passed with the same ones |
| one very long video | ruled out for 16 GB: at 0.18 MB per frame it would need about 90,000 frames in one video |
| lists or arrays that grow with the number of videos | ruled out by the full-size runs |
| growth inside the workers, only on x86-64 or with the box's versions of torch and timm | open; the new version limits it |
| the box counts memory differently (file cache, files kept in memory) | open; not affected by this change |
| the run was killed for another reason, such as time, and reported as memory | open; the elapsed time of the hidden run would tell |

## What changed

* `bt/feats_dino.py`: frames are read, resized and dropped in batches of 16. The batches are the same as before.
* `bt/feats_dino.py`: a worker process is replaced after 6,000 frames, or after the video on which it passes 1,500 MB. With four workers
  this keeps the stage at about 6 GB plus what one video can add. A worker that is killed costs one retry in a new process. If it dies twice
  on the same video, the run stops with exit 2 and writes nothing, as for other DINOv2 errors.
* `bt/memlog.py`, `bt/box.py`: the log states the memory of the main process, of all processes and of the container after each stage, and
  the largest worker in every progress line. Another failure would explain itself, if its log can be read.
* `scripts/profile_memory.py`: records the memory of a whole run on Linux.

No weight, threshold, feature or batch size changed.

**Test with an artificial leak.** Both versions got the same added leak of 0.08 MB per frame, two workers and a 1.8 GB container. The old
version lost a worker and crashed after 50 s. The new one finished all 19,302 frames, at most 1.4 GB. This shows that the limit works. It
does not show that such a leak exists on the box.

**Test with killed workers.** Two real worker processes were killed with SIGKILL while they worked (31 videos, 2,017 frames, stand-in with
fixed noise, macOS). The run finished with the same bytes as an undisturbed one. When every new worker was killed, the run stopped with
"the worker process died twice" and left no process behind.

## Same predictions

| check, new against `5b04395` | result |
|---|---|
| tokens and features, 7 real videos, 544 frames, Linux | byte for byte the same |
| features with four workers, 15 real videos, 1,005 frames, Linux | byte for byte the same |
| X5b and X3 probabilities and intervals, 31 real videos, 2,017 frames, macOS | byte for byte the same, all finite |
| `predictions.csv` of X5b (twice), X3 and LightGBM only, 30 synthetic videos, macOS | byte for byte the same, valid |
| `--model x3` against `fbdeed6`, the commit of Ship #2 | byte for byte the same |
| repeated, unreadable and missing frames, against the old function | byte for byte the same (`tests/test_x5b_memory.py`) |

This is about equality only. Nothing here was scored, and no F1 changes.

## Run time: probably too long

DINOv2 took about 54 s for the 1,028 public frames, start-up included. How long start-up took on the box is not known.

| assumed start-up | speed after it | 90,000 frames, DINOv2 only |
|---|---|---|
| 9 s, as on the GitHub runner | 23 frames/s | 66 min |
| 15 s | 26 frames/s | 57 min |
| 20 s | 30 frames/s | 50 min |

Pixel features and models add about 3 minutes, and replacing workers up to about half a minute per worker. The limit is 60 minutes. This
replaces the earlier estimate of 49 to 58 minutes, which came from Docker on a Mac.

## Before X5b is shipped again

1. The elapsed time and the last log lines of the hidden run of Ship #3.
2. A full-size run with the real network on native x86-64 with 8 CPUs and 16 GB, recorded with `scripts/profile_memory.py`.
3. A measured run time with a clear margin under 60 minutes.
