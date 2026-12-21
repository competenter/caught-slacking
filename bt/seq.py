"""Temporal sequence model over whole videos, trained from scratch on the per-second box inputs.

Input per second: the CLIP embedding (512) plus standardised engineered columns. Architecture: a
per-step MLP, a dilated residual temporal convolution stack (receptive field ~ +/-60 s), a bidirectional
GRU for whole-video context, and a per-step logit. Loss: binary cross-entropy on the soft per-second
label coverage, weighted by the seconds each row represents. Lockbox videos are never used.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import core


class TemporalNet(nn.Module):
    def __init__(self, d_in: int, d: int = 128, dilations=(1, 2, 4, 8, 16), k: int = 3, drop: float = 0.2,
                 gru: bool = True):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
        self.convs = nn.ModuleList([nn.Conv1d(d, d, k, padding=dil * (k - 1) // 2, dilation=dil) for dil in dilations])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in dilations])
        self.drop = nn.Dropout(drop)
        self.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True) if gru else None
        self.out = nn.Linear(d * (2 if gru else 1), 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.inp(x) * mask[..., None]
        for conv, norm in zip(self.convs, self.norms):
            r = conv(h.transpose(1, 2)).transpose(1, 2)
            h = norm(h + self.drop(F.gelu(r))) * mask[..., None]
        if self.gru is not None:
            lens = mask.sum(1).long().cpu()
            packed = nn.utils.rnn.pack_padded_sequence(h, lens.clamp(min=1), batch_first=True, enforce_sorted=False)
            g, _ = self.gru(packed)
            g, _ = nn.utils.rnn.pad_packed_sequence(g, batch_first=True, total_length=h.shape[1])
            h = torch.cat([h, g], -1)
        return self.out(h).squeeze(-1)


def _batches(vids: np.ndarray, lens: np.ndarray, max_steps: int, rng: np.random.Generator | None):
    """Groups of videos of similar length with at most `max_steps` padded steps per batch."""
    order = vids[np.argsort(lens[vids], kind="stable")]
    groups, cur, cur_max = [], [], 0
    for v in order:
        m = max(cur_max, lens[v])
        if cur and m * (len(cur) + 1) > max_steps:
            groups.append(cur)
            cur, m = [], lens[v]
        cur.append(v)
        cur_max = m
    if cur:
        groups.append(cur)
    if rng is not None:
        rng.shuffle(groups)
    return groups


def _tensor(F_rows: np.ndarray, y: np.ndarray, w: np.ndarray, off: np.ndarray, group, device):
    L = max(off[v + 1] - off[v] for v in group)
    B, D = len(group), F_rows.shape[1]
    x = np.zeros((B, L, D), np.float32)
    yy = np.zeros((B, L), np.float32)
    ww = np.zeros((B, L), np.float32)
    m = np.zeros((B, L), np.float32)
    for i, v in enumerate(group):
        a, b = off[v], off[v + 1]
        x[i, :b - a] = F_rows[a:b]
        yy[i, :b - a] = y[a:b]
        ww[i, :b - a] = w[a:b]
        m[i, :b - a] = 1
    t = lambda z: torch.from_numpy(z).to(device)  # noqa: E731
    return t(x), t(yy), t(ww), t(m)


def train_net(F_rows: np.ndarray, tr: np.ndarray, epochs: int = 10, lr: float = 2e-3, wd: float = 1e-2,
              d: int = 128, drop: float = 0.2, seed: int = 0, max_steps: int = 24000, device: str = "mps",
              gru: bool = True) -> tuple[TemporalNet, float]:
    """Train one TemporalNet on the videos `tr`; returns the network and the last epoch's mean loss."""
    y, w = core.labels()
    off = core.offsets()
    lens = core.lengths()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = TemporalNet(F_rows.shape[1], d=d, drop=drop, gru=gru).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    n_batches = len(_batches(tr, lens, max_steps, None))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * n_batches, pct_start=0.15)
    tot = 0.0
    for ep in range(epochs):
        net.train()
        tot = 0.0
        for g in _batches(tr, lens, max_steps, rng):
            x, yy, ww, m = _tensor(F_rows, y, w, off, g, device)
            logit = net(x, m)
            loss = (F.binary_cross_entropy_with_logits(logit, yy, reduction="none") * ww).sum() / ww.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
    return net, tot / max(n_batches, 1)


def predict_net(net: TemporalNet, F_rows: np.ndarray, vids: np.ndarray, p: np.ndarray, device: str = "mps",
                max_steps: int = 24000) -> None:
    y, w = core.labels()
    off = core.offsets()
    lens = core.lengths()
    net.eval()
    with torch.no_grad():
        for g in _batches(vids, lens, max_steps, None):
            x, _, _, m = _tensor(F_rows, y, w, off, g, device)
            pr = torch.sigmoid(net(x, m)).cpu().numpy()
            for i, v in enumerate(g):
                p[off[v]:off[v + 1]] = pr[i, :off[v + 1] - off[v]]


def oof_seq(F_rows: np.ndarray, cv_seed: int, epochs: int = 10, lr: float = 2e-3, wd: float = 1e-2,
            d: int = 128, drop: float = 0.2, seed: int = 0, max_steps: int = 24000, device: str = "mps",
            gru: bool = True, log=print) -> np.ndarray:
    y, _ = core.labels()
    lens = core.lengths()
    vf = core.video_fold(cv_seed)
    p = np.full(len(y), np.nan, np.float32)
    for k in range(5):
        tr = np.flatnonzero((vf != core.LOCKBOX) & (vf != k) & (lens > 0))
        te = np.flatnonzero((vf == k) & (lens > 0))
        t0 = time.perf_counter()
        net, loss = train_net(F_rows, tr, epochs, lr, wd, d, drop, seed * 100 + k, max_steps, device, gru)
        predict_net(net, F_rows, te, p, device, max_steps)
        log(f"  fold {k}: {time.perf_counter() - t0:.0f}s, last epoch loss {loss:.4f}")
    return p


def train_full(F_rows: np.ndarray, epochs: int = 10, seed: int = 0, device: str = "mps",
               exclude: tuple[int, int] | None = None, **kw) -> TemporalNet:
    """Train on every CV video (lockbox excluded) for the deployable bundle; returned on the CPU.
    `exclude=(fold, cv_seed)` also holds out one fold (for an honest end-to-end check of the bundle)."""
    vf = core.video_fold(0)
    keep = (vf != core.LOCKBOX) & (core.lengths() > 0)
    if exclude is not None:
        keep &= core.video_fold(exclude[1]) != exclude[0]
    tr = np.flatnonzero(keep)
    net, _ = train_net(F_rows, tr, epochs=epochs, seed=1000 + seed, device=device, **kw)
    return net.cpu()


def standardise(X: np.ndarray, rows_for_stats: np.ndarray | None = None) -> np.ndarray:
    S = X if rows_for_stats is None else X[rows_for_stats]
    mu = np.nanmean(S, 0)
    sd = np.nanstd(S, 0) + 1e-6
    return np.nan_to_num((X - mu) / sd).astype(np.float32)