# Implementation handoff

How to pick this project up from a clean checkout, and what to do next.

## Rebuild everything

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
# put train.json in the project root, then:
python scripts/download.py --workers 8 --verify    # 88 GB; the download ran at 110 to 140 MB/s here
python scripts/extract.py --workers 9              # about 90 minutes on 11 cores, 16 GB
python scripts/build_features.py --workers 9       # under 2 minutes
python scripts/baselines.py
python scripts/train_cv.py --exp s1b_noapp --rounds 200 --drop-prefix app_ --lockbox
python scripts/train_final.py --from-run <the run directory just created> --seeds 5
python predict.py --batch input.json output.json --workers 8
python -m pytest
```

`data/folds.json` is committed; `scripts/make_folds.py` refuses to overwrite it, because the lockbox must
not change once experiments have started.

## Where things are

| path | what |
|---|---|
| `slacking/` | metric, labels, decode, features, validation, post-processing, model, inference |
| `scripts/` | one script per stage (download, extract, folds, features, baselines, CV, stacking, final, comparison, contact sheets) |
| `runs/` | one directory per experiment with config, metrics, importances; `ledger.jsonl` lists them |
| `models/` | the final bundle that `predict.py` loads |
| `docs/` | analysis, audit, validation, architecture, decisions, results, readiness |

## Rules the code relies on

* Every split is by participant. Never score on videos of a participant that was in training.
* `meta_host*` features are never used; the host of a video is not available at inference.
* Cache and feature versions (`dec2`, `fe1`) must be bumped whenever the decoder or feature code changes.
* Lockbox: score it only through `--lockbox` at a decision gate and add a line to `DECISION_LOG.md`.
* Post-processing is always evaluated nested (`evaluate.nested_f1`).

## Next steps, in order of expected value

1. Read the official submission contract when it is published and adapt `predict.py` (input format,
   output format, entry point, time limit). Re-measure runtime on the real hardware.
2. Decide whether pretrained image embeddings are allowed. If yes, add per-video embedding features
   (E5/E6) and test them with the same paired bootstrap; this is the only idea with a visible path to the
   biggest error class.
3. Re-run the three-seed comparison before adopting anything new; a single seed moves F1 by about 0.01.
