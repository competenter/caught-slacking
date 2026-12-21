"""Feature extractors must return exactly one finite row per embedding row, whatever the frame folder holds."""

import numpy as np
from PIL import Image


def _frames(tmp_path, n, size=(448, 252), seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    for k in range(n):
        im = base.copy()
        if k % 3 == 0:
            im[20:40, 30:90] = 255  # a small "typing" change every third frame
        Image.fromarray(im).save(tmp_path / f"{k:06d}.jpg", quality=90)
    return tmp_path


def test_pix_rows_match_requested(tmp_path):
    from bt import feats_pix
    d = _frames(tmp_path, 12)
    for n in (12, 10, 15):  # equal, fewer rows than frames, more rows than frames
        X, names = feats_pix.video_features(d, n)
        assert X.shape == (n, len(names))
        assert np.isfinite(X).all()


def test_pix_empty_folder(tmp_path):
    from bt import feats_pix
    X, names = feats_pix.video_features(tmp_path, 5)
    assert X.shape == (5, len(names)) and np.isfinite(X).all()
    X, _ = feats_pix.video_features(tmp_path, 0)
    assert X.shape[0] == 0


def test_pix_detects_small_change(tmp_path):
    from bt import feats_pix
    d = _frames(tmp_path, 9)
    T = feats_pix.frame_table(d, 9)
    chg8 = T[:, len(feats_pix.STATIC_NAMES) + 1]
    # frames 3 and 6 differ from their predecessors, frames 4 and 7 revert; 1, 2, 5, 8 are unchanged
    assert chg8[3] > 0.001 and chg8[4] > 0.001
    assert chg8[2] < 0.001 and chg8[5] < 0.001


def test_clip_features_shape():
    from bt import feats_clip
    rng = np.random.default_rng(0)
    for n in (1, 2, 40):
        x = rng.normal(size=(n, 512)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        X, names = feats_clip.video_features(x)
        assert X.shape == (n, len(names)) and np.isfinite(X).all()


# ---- hardening: one undecodable frame must not abort a run, and valid folders must be unaffected -------------

def test_frames_iterator_is_identical_to_plain_loading_when_every_frame_decodes(tmp_path):
    from bt import feats_pix
    d = _frames(tmp_path, 7)
    files = sorted(d.glob("*.jpg"))
    got = list(feats_pix._frames(files))
    assert len(got) == len(files)
    for (r1, h1, n1), f in zip(got, files):
        r2, h2, n2 = feats_pix._load(f)
        assert np.array_equal(r1, r2) and np.array_equal(h1, h2) and n1 == n2


def test_one_corrupt_frame_is_replaced_by_its_neighbour(tmp_path):
    from bt import feats_pix
    d = _frames(tmp_path, 9)
    good = feats_pix.frame_table(d, 9)
    (d / "000004.jpg").write_bytes(b"not a jpeg")
    X = feats_pix.frame_table(d, 9)
    assert X.shape == good.shape and np.isfinite(X).all()
    ns = len(feats_pix.STATIC_NAMES)
    assert np.allclose(X[4, :ns], X[3, :ns])          # same picture as the previous frame
    assert X[4, ns + 1] == 0.0                         # and therefore no change signal
    assert np.array_equal(X[:4], good[:4])             # frames before the damage are untouched


def test_leading_and_trailing_corrupt_frames(tmp_path):
    from bt import feats_pix
    d = _frames(tmp_path, 6)
    (d / "000000.jpg").write_bytes(b"")
    (d / "000001.jpg").write_bytes(b"junk")
    (d / "000005.jpg").write_bytes(b"junk")
    X = feats_pix.frame_table(d, 6)
    assert X.shape[0] == 6 and np.isfinite(X).all()
    Xf, names = feats_pix.video_features(d, 6)
    assert Xf.shape == (6, len(names)) and np.isfinite(Xf).all()


def test_folder_with_no_decodable_frame_gives_zero_rows_not_a_crash(tmp_path):
    from bt import feats_pix
    for k in range(4):
        (tmp_path / f"{k:06d}.jpg").write_bytes(b"junk")
    X, names = feats_pix.video_features(tmp_path, 4)
    assert X.shape == (4, len(names)) and np.isfinite(X).all()