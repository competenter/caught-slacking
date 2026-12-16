"""Stage 10 harness: nested scoring of any OOF probability array and paired participant bootstrap against the champion.

The champion runs are the three CV seeds of s1b_noapp (see runs/ledger.jsonl).  Nothing here touches the lockbox."""
import json, sys, itertools
from pathlib import Path
import numpy as np
from dataclasses import asdict
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slacking.dataset import load_data
from slacking.evaluate import nested_f1, pooled, video_stats
from slacking.postprocess import PostCfg, search, score, SmoothCache, probs_to_segments
from slacking.validation import paired_bootstrap
CH = {0: "20261216_154528_s1b_noapp", 1: "20261216_155214_seed1_noapp", 2: "20261216_155340_seed2_noapp"}
ROOT = str(Path(__file__).resolve().parents[2])
_d = None
def data():
    global _d
    if _d is None: _d = load_data("fe1")
    return _d
def sel(seed):
    d = data(); vf = d.video_fold(seed); return [i for i in range(d.n_videos) if d.cached[i] and vf[i] != -1], vf
def champion_oof(seed): return np.load(f"{ROOT}/runs/{CH[seed]}/oof.npy")
def nested_stats(seed, oof, search_fn=search):
    d = data(); idx, vf = sel(seed); probs = d.split(np.nan_to_num(oof, nan=0.0))
    P = [probs[i] for i in idx]; V = [d.records[i] for i in idx]; fv = vf[idx]
    st = np.zeros((len(V), 2)); per = {}
    for k in range(5):
        tr = [j for j in range(len(V)) if fv[j] != k and len(P[j])]; te = [j for j in range(len(V)) if fv[j] == k and len(P[j])]
        cfg = search_fn([P[j] for j in tr], [V[j] for j in tr])[0]
        s = video_stats([P[j] for j in te], [V[j] for j in te], cfg); st[te] = s; per[k] = pooled(s)
    return st, per, idx
def compare(seed, st_b, st_a=None, idx=None):
    d = data(); idx, _ = sel(seed)
    if st_a is None: st_a = np.load(f"{ROOT}/runs/{CH[seed]}/nested_stats.npy")[idx]
    people = d.person_index()[idx]
    r = paired_bootstrap(st_a[:, 0], st_a[:, 1], st_b[:, 0], st_b[:, 1], people)
    act = sum(e - s for i in idx for s, e in d.records[i]["segments"]); pred = st_b[:, 1].sum() - act
    r["pred_to_true"] = float(pred / act); return r
def report(name, results):
    print(f"\n== {name} ==")
    for seed, r in results.items(): print(f" seed {seed}: champion {r['f1_a']:.4f} -> {r['f1_b']:.4f} delta {r['delta']:+.4f} CI [{r['delta_ci95'][0]:+.4f},{r['delta_ci95'][1]:+.4f}] P {r['p_improve']:.2f} pred/true {r['pred_to_true']:.2f}")
    print(f" mean: champion {np.mean([r['f1_a'] for r in results.values()]):.4f} -> {np.mean([r['f1_b'] for r in results.values()]):.4f} delta {np.mean([r['delta'] for r in results.values()]):+.4f}; seeds worse: {sum(r['delta']<0 for r in results.values())}")
