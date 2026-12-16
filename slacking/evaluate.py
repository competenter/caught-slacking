"""Evaluation of out-of-fold probabilities: official pooled F1, nested tuning and diagnostics."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
from sklearn.metrics import average_precision_score

from .metric import overlap
from .postprocess import PostCfg, probs_to_segments, search, smooth_probs


def split_by_video(values: np.ndarray, offsets: np.ndarray) -> list[np.ndarray]:
    return [values[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)]


def video_stats(probs: list[np.ndarray], videos: list[dict], cfg: PostCfg) -> np.ndarray:
    """Per-video (found seconds, total seconds) for a configuration; the pooled F1 sums these."""
    out = np.zeros((len(videos), 2))
    cache: dict = {}
    for i, (p, v) in enumerate(zip(probs, videos)):
        if len(p) == 0:
            continue
        segs = probs_to_segments(p, v["duration"], cfg, cache.setdefault(cfg.smooth, None) or smooth_probs(p, cfg.smooth))
        act = sum(e - s for s, e in v["segments"])
        pred = sum(e - s for s, e in segs)
        out[i] = (overlap(v["segments"], segs) if segs else 0.0, act + pred)
    return out


def pooled(stats: np.ndarray) -> float:
    total = stats[:, 1].sum()
    return float(2 * stats[:, 0].sum() / total) if total else 1.0


def nested_f1(probs, videos, fold_of_video: np.ndarray, **search_kw) -> dict:
    """Tune the post-processing on the other folds' OOF predictions and score each held-out fold.

    Returns the pooled nested F1 (honest estimate), per-fold F1 and the per-fold chosen configs.
    """
    stats = np.zeros((len(videos), 2))
    chosen = {}
    per_fold = {}
    for k in sorted(set(fold_of_video.tolist()) - {-1}):
        tr = [i for i in range(len(videos)) if fold_of_video[i] not in (k, -1) and len(probs[i])]
        te = [i for i in range(len(videos)) if fold_of_video[i] == k and len(probs[i])]
        cfg, _, _ = search([probs[i] for i in tr], [videos[i] for i in tr], **search_kw)
        st = video_stats([probs[i] for i in te], [videos[i] for i in te], cfg)
        stats[te] = st
        chosen[int(k)] = asdict(cfg)
        per_fold[int(k)] = pooled(st)
    sel = fold_of_video != -1
    return {"nested_f1": pooled(stats[sel]), "per_fold_f1": per_fold, "chosen": chosen, "stats": stats}


def diagnostics(probs, videos, cfg: PostCfg, y: np.ndarray, w: np.ndarray, offsets: np.ndarray, sel: np.ndarray) -> dict:
    """Precision/recall, PR-AUC, ratio of predicted to true seconds and F1 breakdowns for `sel` videos."""
    idx = [i for i in range(len(videos)) if sel[i] and len(probs[i])]
    st = video_stats([probs[i] for i in idx], [videos[i] for i in idx], cfg)
    found = st[:, 0].sum()
    act = sum(e - s for i in idx for s, e in videos[i]["segments"])
    pred_total = st[:, 1].sum() - act
    rows = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in idx])
    p_all = np.concatenate([probs[i] for i in idx])
    ap = float(average_precision_score(y[rows] >= 0.5, p_all, sample_weight=w[rows])) if (y[rows] >= 0.5).any() else float("nan")

    def bucket(name, keyfn, edges=None):
        groups: dict = {}
        for j, i in enumerate(idx):
            groups.setdefault(keyfn(videos[i]), []).append(j)
        return {str(k): {"f1": pooled(st[js]), "videos": len(js), "unfocused_s": round(sum(
            e - s for j in js for s, e in videos[idx[j]]["segments"]))} for k, js in sorted(groups.items(), key=lambda t: str(t[0]))}

    def dur_bucket(v):
        d = v["duration"]
        return "a_<30s" if d < 30 else "b_30-60s" if d < 60 else "c_60-120s" if d < 120 else "d_120-300s" if d < 300 else "e_>300s"

    def seg_bucket(v):
        L = sum(e - s for s, e in v["segments"])
        return "none" if L == 0 else "a_<3s" if L < 3 else "b_3-10s" if L < 10 else "c_10-30s" if L < 30 else "d_>30s" if L < 0.9 * v["duration"] else "e_>=90%_of_video"

    return {
        "f1": pooled(st), "precision": float(found / pred_total) if pred_total else 1.0,
        "recall": float(found / act) if act else 1.0, "pr_auc_time_weighted": ap,
        "pred_to_true_seconds": float(pred_total / act) if act else float("nan"),
        "false_positive_seconds": float(pred_total - found), "missed_seconds": float(act - found),
        "by_duration": bucket("dur", dur_bucket),
        "by_host": bucket("host", lambda v: "lookout" if "lookout" in v["video_url"] else "lapse-legacy"),
        "by_ext": bucket("ext", lambda v: v["video_url"].rsplit(".", 1)[-1]),
        "by_unfocused_amount": bucket("seg", seg_bucket),
    }
