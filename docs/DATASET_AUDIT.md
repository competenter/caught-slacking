# Dataset audit

All numbers below are produced by `python scripts/audit_dataset.py` (train.json) and by the
download verifier (`data/verify.jsonl`). They reproduce the figures in the research plan.

| Quantity | Measured | Plan |
|---|---|---|
| Training timelapses | 6,060 | 6,060 |
| Participants | 424 (83 have a single video) | 424 / 83 |
| Video time | 104.2 h (374,955 s) | 104.2 h / 374,955 s |
| Unfocused time | 16,124 s (4.30%) | 16,124 s / 4.30% |
| Videos with at least one unfocused interval | 1,073 (2,249 intervals) | 1,073 |
| Duration median / p95 / p99 / max | 43 / 187 / 321 / 1,420 s | same |
| Interval length median / p90 | 2.15 s / 12.65 s | 2.16 / 12.6 |
| Videos more than 90% unfocused | 53, holding 24.8% of positive time | 53 / 24.8% |
| Flag-everything F1 | 0.0825 | about 0.0825 |
| Oracle F1 on the 0.5 s grid | 0.98567 | about 0.985 |

## Annotation sanity

* Intervals are sorted and never overlap inside a video.
* 17 intervals extend past the end of their video; labels clip them to the duration.
* No zero-length intervals; the shortest is 0.019 s.

## Formats (all 6,060 files downloaded, opened by PyAV, duration within 2 s of the label)

* lookout.hackclub.com mp4: 3,898; lapse-legacy.hackclub-assets.com mp4: 1,808 and webm: 354.
* Codecs: H.264 5,995, VP8 62, VP9 3. Frame rates seen in samples: 6, 24 and 30 fps.
* Most common resolutions: 1920x1080 (2,963), 1280x720 (1,733), 1920x1200, 1366x768, 2560x1440.
* Downloaded size 88 GB. Decode cost is about 150 to 500 frames per second per core.

## Findings that affect modelling

1. Positive time is concentrated in few people. Only 230 of 424 participants have any unfocused
   time, and the top 10 participants hold 45.4% of all unfocused seconds. Pooled F1 is therefore
   sensitive to a handful of people, and improvements must be confirmed with participant-level
   bootstrap, not just a point estimate.
2. 53 videos that are mostly unfocused carry a quarter of the positive time. Whole-video decisions
   matter for the score.
3. Encoders insert periodic keyframes that re-encode the whole picture. A change statistic computed
   at fine resolution shows a burst at each keyframe even when nothing moved. The 160x90 thumbnails
   hide most of this while the 480x270 statistics (nz, blk, dup_hi) expose it; models see both.
4. At 160x90 an exact-duplicate frame can still hide a tiny change: in one 1080p sample 484 frames
   were identical at 160x90 but only 173 at 480x270. This is why the decoder keeps both.
