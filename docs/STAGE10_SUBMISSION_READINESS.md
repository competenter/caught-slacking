# Stage 10 submission readiness

Measured on 2026-12-16. Statuses: PASS, PASS WITH LIMITATIONS, NOT VERIFIED, BLOCKED.

| item | status | detail |
|---|---|---|
| Model artifacts | PASS | five boosters, 289 features, bundle metadata equals the training run (STAGE10_EXPERIMENT_RESULTS.md) |
| Training/inference parity | PASS | max probability difference 5.6e-9 on six videos |
| Tests | PASS | `python -m pytest` passes |
| Official contract | BLOCKED | the competition and ship pages (fetched 2026-12-16) still say shipping opens soon and that the code's inputs, limits and libraries come with shipping |
| `predict.py` interface | NOT VERIFIED | provisional single-video and `--batch` modes; the model code (`slacking/inference.py`) is separate from the command-line adapter, so only `predict.py` has to change |
| Offline execution | PASS WITH LIMITATIONS | no network calls in the code; tested locally, not in the official sandbox |
| Runtime | PASS WITH LIMITATIONS | see below; the official limit is unknown |
| Submission page items | NOT DONE | the page asks for a public repo with `predict.py` at the top, a description, a screenshot of the running project, Hackatime projects and Lapse links; the repo and `predict.py` exist, the rest is for the participant |
| Hackatime | PASS WITH LIMITATIONS | see below |
| Pretrained weights | NOT USED | see below |

## Runtime profile (this Mac, 11 cores, 18 GB; 20 random videos, 1,442 s of video, one process)

* Decode 90.3 s (98%), probe 0.1 s, features 1.4 s, five-booster prediction 0.1 s, model load 0.01 s.
* One process runs at 15.7 times real time with a peak of about 700 MB; eight workers reached about 45 times real
  time earlier (60 videos in 74 s against 251 s). The hidden set (1,555 videos) is estimated at about 35 minutes
  if its average length matches training (about 62 s per video).
* The decoder takes a `threads` argument and the grid step is a constant; a cheaper configuration would change
  the features and require retraining, so none is switched on. A failed video returns an empty list and a warning
  rather than aborting the batch. There is no per-video time limit yet because no contract defines one.

## Hackatime check (the API key was never printed)

* The extension `hackatime.hackatime-time-tracker` 30.2.2007 is installed; `~/.wakatime.cfg` points at
  `hackatime.hackclub.com`.
* `wakatime-cli --today` reported 1h 43m at about 17:50 and 1h 59m at 18:31 (local time), so heartbeats are reaching
  the server. The CLI does not give a per-project or per-language breakdown, and the Chrome extension was not
  connected, so the dashboard could not be opened; project and language recognition are NOT VERIFIED.
* A large part of the editing in this session was text pasted through VS Code by an automation helper. Those
  heartbeats record automated editing, not the participant's own typing, and are not claimed as personal coding
  time. Reading code and planning in the editor may or may not have produced heartbeats; that cannot be told from
  the CLI. The participant should check the dashboard and Hack Club's rules on automated editing before counting
  these hours.

## Question for the organisers (not sent; no reply exists)

> The Caught Slacking rules say the model should be trained on the provided data. Is it allowed to use a frozen,
> publicly released pretrained image encoder (for example a small ImageNet- or CLIP-trained network, at most a few
> tens of MB) to turn each sampled screenshot of a timelapse into an embedding that a gradient-boosted classifier
> then uses? The encoder would not be fine-tuned and the weights would be included in the repository and run
> offline. If it is allowed, is there a size limit for the repository, and does the evaluation machine have a GPU?

Until a reply permits it, no pretrained weights are downloaded or used (the rule recorded in
COMPETITION_ANALYSIS.md). The error analysis suggests this is the only route to the whole-video, non-coding
cases, but the label inconsistency documented there limits the possible gain.

## Before shipping

1. Read the contract when shipping opens; adapt only `predict.py` and rerun an end-to-end test on its real inputs.
2. Run `python -m pytest`, then `python predict.py --batch` on a sample and check order and completeness.
3. Take a real screenshot of the running project, update the README, pick the Hackatime projects.
4. Check the dashboard for project and language recognition.
