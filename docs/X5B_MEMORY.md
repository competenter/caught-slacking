# X5b: the memory failure of Ship #3

Branch `x5b-memory-fix`, which starts at `5b04395`, the commit of Ship #3. Written 2026-12-25, revised the same evening.

## What is known

* **Confirmed by the competition:** "On the hidden projects: predict.py used more memory than the Ship tab allows." That is the whole message.
  There is no elapsed time, exit code or log. Ship #3 passed on the 20 public videos (1,028 frames, DINOv2 about 54 s) and has no score.
* **Not known:** which allocation used the memory. It could not be reproduced: no stage came near 16 GB here.
* **No evidence for anything else.** A timeout, or another failure reported as memory, is only a possibility. The run time is a separate
  risk (last section).

## What it cannot have been, on the systems measured

The public run used the same number of processes, copies of the network and batch size, so the cause grows with the number of videos, the
number of frames, the length of a video or the time. To get from 3 GB to 16 GB over 90,000 frames takes about 0.15 MB per frame.

| suspect | finding |
|---|---|
| one very long video | 0.18 MB per frame in the old code, 250 MB for 1,420 frames. Would need 90,000 frames in one video |
| lists and features in the main process | full-size runs: model stage at most 1.2 GB, pixel stage 0.65 GB |
| DINOv2 workers, macOS, real network | three runs of about 103,000 frames: rises by about 300 MB in the first minute, then flat, at most 2.9 GB |
| DINOv2 workers, x86-64, real network | GitHub run of 2,721 frames: peak 1.6 GB. Growth of 0.15 MB per frame would have added 400 MB; at most about 0.14 fits |
| sequence models, x86-64, real weights | emulated, four networks, 101 different video lengths: 313 to 320 MB, no growth |
| file cache counted as memory | X3 reads the same frames (about 1.6 GB) and passed the hidden run, so not by itself |

Still open: growth that needs the box's own versions of torch and timm or its processor type, and a limit that is counted in another way.

## What the new code does about it

**Memory is watched while the workers run** (`bt/memlog.py`). Once a second: resident memory of the main process and of each worker, their
number, their sum, swap, the container's current and peak memory with its parts, the count of processes killed for memory, the stage and the
frames done. It writes a line every 30 s, at once when memory jumps by 500 MB, and the maxima at the end of each stage. cgroup v2 and v1
are supported; on other systems the log says what is missing. It keeps only maxima, and it starts no thread while processes are forked.

**A worker is replaced for growing, not for being large** (`bt/feats_dino.py`): when it holds 500 MB more than after its first video. The
rule before (above 1,500 MB, or after 6,000 frames) had two faults: it restarted healthy workers on schedule, and it would have restarted a
healthy but large one after every video. Workers were measured at about 800 MB, but not on the box. Simulated with the lengths of 1,555 videos and four workers:

| a worker's normal size and leak | rule before: replacements, extra time | new rule |
|---|---|---|
| 750 MB, no leak | 13, 0.5 min | none |
| 1,400 MB or more, no leak | 1,551, **61 min** | none |
| 750 MB, 0.14 MB per frame | 17, largest 1.6 GB | about 20, largest 1.6 GB |
| 750 MB, 0.5 MB per frame | 66, largest 1.7 GB | about 71, largest 2.2 GB |

Extra time uses the 9.4 s that a worker needed to start on the GitHub runner. What one single video adds is not limited.

**Frames are read 16 at a time** instead of a whole video at once. The batches are the same as before.

**No video can be lost silently any more** (`bt/box.py`, `bt/feats_dino.py`, `bt/feats_pix.py`). Before, an allocation that failed inside a
worker left the video without predictions and the run ended with exit 0, in X3 as well.

* A video that fails for any reason, including a killed process, is tried once more in a new process. If that fails too, the run stops.
* Memory that runs out while a frame or an embedding is read is no longer taken for a damaged file.
* Every stage must return one complete result per video. A second result, a short one or a value that is not finite stops the run.
* predictions.csv is written under another name, read back, compared and then renamed. It exists complete or not at all.
* Exit codes: 0 complete, 2 unusable inputs or bundle, 3 any other failure. The log ends with how many videos were predicted.

**One gap is left, found on 2026-12-26:** a worker that is killed while it starts makes the run wait forever instead of trying again or
ending with exit 3. Its start data (178 KB) goes through a pipe that holds 64 KB, and it reads them only after its first imports: about one
second, in which it holds up to 200 MB. A worker killed after that, while it loads the network or works, is handled.

Unchanged: a defect in the input itself (embeddings of the wrong shape or with values that are not finite, a duration that is not a number)
gives that one video no rows, a warning and exit 0. Weights, thresholds, features and batch size are untouched.

## Memory while the workers run

All figures are for the new code, from its own log. RSS counts shared libraries once per process, so its sum is an upper bound. The
container counts each page once, plus the file cache. Linux means Docker on an M3 Pro (ARM64, torch 2.16.0). "Stand-in" means that the
network was replaced by fixed tokens of the same shape, so that all other code could run at full size in minutes. In these Linux runs the
sequence models ran without oneDNN, which is about 500 times slower for them on ARM64; with it they were measured on x86-64 (table above).

| run | DINOv2 workers | largest worker | sum of RSS | container, of which files |
|---|---|---|---|---|
| **complete, full size:** 1,555 videos, 98,199 frames, stand-in, all six models, container limited to 1.7 GB | 2 | 532 MB | 1,527 MB | 1,700, 1,014 MB |
| its pixel stage (4 processes) | | 356 MB | 1,812 MB | 1,700, 1,173 MB |
| its model stage | | | 1,396 MB | 1,595, 530 MB |
| **complete, real network, four workers as on the box:** 15 videos, 1,005 frames | 4 | 802 MB | 3,346 MB | 3,470, 753 MB |
| complete, real network, 7 videos, 544 frames | 1 | 815 MB | 1,034 MB | 893, 97 MB |

The full size with the real network was not run on Linux: it would take about an hour here. Expect about 3.5 GB plus file cache on a similar system.

* **Growth:** none over the full size. The two workers changed by less than 0.0002 MB per frame over about 49,000 frames each.
  With the real network and four workers on macOS (200 videos, 12,035 frames) all processes together held between 2,190 and 2,270 MB from
  the first minute to the end, without a lasting trend. No worker was replaced in any of these runs.
* **Container against processes:** with little file cache the container holds less than the sum of RSS (by 110 to 220 MB with one worker).
  It is higher only through the file cache. At the limit of 1.7 GB the kernel dropped cache and killed nothing.
* **In the pixel stage the sum of RSS is far above the real use** (1.8 GB against 0.7 GB), because forked processes share their memory.

## Same predictions

| check, new against `5b04395` | result |
|---|---|
| `predictions.csv` of X5b (twice), X3 and LightGBM only, 30 synthetic videos, macOS | byte for byte the same |
| `--model x3` against `fbdeed6`, the commit of Ship #2 | byte for byte the same |
| DINOv2 features, real network, four workers, 31 real videos, 2,017 frames, macOS, two runs each | byte for byte the same |
| repeated, unreadable and missing frames, against the old function | byte for byte the same (`tests/test_x5b_memory.py`) |
| X5b and X3 probabilities and intervals, 31 real videos, 2,017 frames, macOS | byte for byte the same, all finite |
| `predictions.csv` of X5b, 62 real videos, 4,117 frames, stand-in, Linux | byte for byte the same, 9 intervals |
| tokens and features, 7 real videos, 544 frames, real network, Linux, at `838329d` | byte for byte the same |

This is about equality only. Nothing here was scored, and no F1 changes.

## Run time

Real network, four workers, 31 videos, 2,017 frames, macOS, old and new in turn: old 54.9 and 50.5 frames per second, new 55.1 and 51.8. The
new code is as fast as the old one. It saves the three planned restarts per worker of `8db1d00`, about half a minute.

Two ways to go faster without changing a number were tried on ARM64 Linux, and neither helps, so neither is used. All outputs were the same.

| change | result |
|---|---|
| other settings of the memory allocator, huge pages | 5.6 to 6.2 frames per second with and without; the kernel's share is 1.5% of the time |
| one thread per process, twice as many processes | the same processor time per frame (two threads are exactly twice as fast), more memory |

The estimate for the hidden set stays. DINOv2 took about 54 s for the 1,028 public frames, start-up included, and the box's own
start-up time is not known:

| assumed start-up | speed after it | 90,000 frames, all stages |
|---|---|---|
| 9 s, as on the GitHub runner | 23 frames/s | 68 to 70 min |
| 15 s | 26 frames/s | 60 to 62 min |
| 20 s | 30 frames/s | 53 to 55 min |

The limit is 60 minutes.

## Before X5b is shipped again

1. A long run with the real network on native x86-64, with the memory log: growth per frame, and the speed.
2. A run time with a clear margin under 60 minutes.
