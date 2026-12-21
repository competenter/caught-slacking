"""Semantic (what is on screen) features from the box's CLIP embeddings.

  zs_     cosine similarity of each frame to text prompts embedded with the box's CLIP text tower
          (ViT-B-32 laion2b_s34b_b79k); the prompt matrix is computed once and committed as
          bt/prompts.npy so inference needs no text tower
  zsr_    the same similarity minus the video's median (is this frame unusual for this video?)
  zsw_    15-second centred rolling mean of zs_ (activity context)
  pca_    projection on the top principal components of training embeddings (no labels used)
  nov_    novelty: distance from the video's dominant content (k-means medoid of the video), and the
          share of the video spent near the current frame's content
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROMPTS_FILE = HERE / "prompts.npy"
PCA_FILE = HERE / "pca64.npz"

# Activity descriptions only; no labels are involved. Grouped by what the person might be doing.
PROMPTS = [
    # work
    "a screenshot of a code editor", "a screenshot of Visual Studio Code with source code",
    "a terminal window with command line output", "a screenshot of programming documentation",
    "a screenshot of a GitHub repository page", "a screenshot of a web app being developed",
    "a screenshot of a game engine editor", "a screenshot of 3D CAD modelling software",
    "a screenshot of an electronics circuit design tool", "a screenshot of a design tool like Figma",
    "a screenshot of a spreadsheet", "a screenshot of a text document being written",
    "a screenshot of an AI chatbot conversation", "a screenshot of Stack Overflow",
    "a screenshot of a file explorer window", "a screenshot of a Jupyter notebook",
    # off task
    "a screenshot of a video game being played", "a screenshot of Minecraft", "a screenshot of Fortnite",
    "a screenshot of a first person shooter game", "a screenshot of YouTube", "a screenshot of a video player",
    "a screenshot of a movie or TV show", "a screenshot of TikTok or Instagram",
    "a screenshot of social media feed", "a screenshot of a chat app like Discord",
    "a screenshot of a messaging app", "a screenshot of an online shopping website",
    "a screenshot of a news website", "a screenshot of Reddit", "a screenshot of a music streaming app",
    "a screenshot of a video call", "a screenshot of an email inbox",
    # neutral / states
    "a black screen", "a desktop wallpaper with icons", "a screen saver", "a lock screen",
    "a blurry photo", "a mostly blank white page", "a loading screen",
]


def prompt_matrix() -> np.ndarray:
    if PROMPTS_FILE.exists():
        return np.load(PROMPTS_FILE)
    import open_clip
    import torch
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    tok = open_clip.get_tokenizer("ViT-B-32")
    with torch.no_grad():
        t = model.encode_text(tok(PROMPTS)).float()
    t = (t / t.norm(dim=-1, keepdim=True)).numpy().astype(np.float32)
    np.save(PROMPTS_FILE, t)
    return t


def _roll_mean(v: np.ndarray, k: int) -> np.ndarray:
    n = len(v)
    h = k // 2
    cs = np.concatenate([np.zeros((1, v.shape[1])), np.cumsum(v, 0)])
    idx = np.arange(n)
    lo, hi = np.maximum(idx - h, 0), np.minimum(idx + h + 1, n)
    return (cs[hi] - cs[lo]) / (hi - lo)[:, None]


def _novelty(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Similarity to the video's medoid, and the share of frames within cos 0.9 / 0.95 of this frame."""
    sims = x @ x.T if len(x) <= 3000 else None
    if sims is None:  # very long video: subsample reference frames
        ref = x[np.linspace(0, len(x) - 1, 3000).astype(int)]
        sims = x @ ref.T
        med = ref[np.argmax(sims.sum(0))]
    else:
        med = x[np.argmax(sims.sum(0))]
    return x @ med, (sims >= 0.9).mean(1), (sims >= 0.95).mean(1)


def video_features(x: np.ndarray, T: np.ndarray, pca: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    zs = x @ T.T
    zsr = zs - np.median(zs, 0, keepdims=True)
    zsw = _roll_mean(zs, 15)
    mean, comps = pca
    pc = (x - mean) @ comps.T
    nmed, share90, share95 = _novelty(x)
    cols = [zs, zsr, zsw, pc, nmed[:, None], share90[:, None], share95[:, None]]
    k = len(T)
    names = ([f"zs_{i}" for i in range(k)] + [f"zsr_{i}" for i in range(k)] + [f"zsw_{i}" for i in range(k)]
             + [f"pca_{i}" for i in range(comps.shape[0])] + ["nov_medoid", "nov_share90", "nov_share95"])
    return np.concatenate(cols, 1).astype(np.float32), names


def fit_pca(emb, ids, n: int = 64, max_rows: int = 200000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    xs = np.concatenate([emb[i].astype(np.float32) for i in ids if len(emb[i])])
    rng = np.random.default_rng(seed)
    if len(xs) > max_rows:
        xs = xs[rng.choice(len(xs), max_rows, replace=False)]
    mean = xs.mean(0)
    _, _, vt = np.linalg.svd(xs - mean, full_matrices=False)
    return mean.astype(np.float32), vt[:n].astype(np.float32)