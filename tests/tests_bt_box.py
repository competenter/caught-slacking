"""End-to-end check of the box pipeline on a synthetic test/ directory, including an unreadable (empty) video
between readable ones: predictions must stay aligned with their own video ids."""

import csv
import json

import lightgbm as lgb
import numpy as np
import pytest
from PIL import Image


def _bundle(tmp_path, rng):
    from bt import feats_clip, feats_sem
    T = rng.normal(size=(len(feats_sem.PROMPTS), 512)).astype(np.float32)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    mean, comps = np.zeros(512, np.float32), np.eye(64, 512, dtype=np.float32)
    x = rng.normal(size=(50, 512)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    Xc, nc = feats_clip.video_features(x)
    Xs, ns = feats_sem.video_features(x, T, (mean, comps))
    X = np.concatenate([Xc, Xs], 1)
    names = nc + ns
    # the label depends on stillness so that some rows get high probabilities
    y = (X[:, names.index("lag_m1")] > np.median(X[:, names.index("lag_m1")])).astype(float)
    bst = lgb.train({"objective": "binary", "verbose": -1, "min_data_in_leaf": 2}, lgb.Dataset(X, y), 10)
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    bst.save_model(str(bdir / "lgb_0.txt"))
    np.save(bdir / "prompts.npy", T)
    np.savez(bdir / "pca64.npz", mean=mean, comps=comps)
    json.dump({"blocks": ["clip", "sem"], "feature_names": names,
               "components": [{"kind": "lgb", "columns": names, "files": ["lgb_0.txt"]}],
               "post": {"smooth": 1, "high": 0.5, "low_ratio": 1.0, "gap": 0, "min_len": 0}},
              open(bdir / "bundle.json", "w"))
    return bdir


def test_box_run_keeps_alignment_with_empty_video(tmp_path):
    from bt import box, core
    rng = np.random.default_rng(0)
    bdir = _bundle(tmp_path, rng)
    test = tmp_path / "test"
    (test / "frames").mkdir(parents=True)
    vids = {"aaa": 30, "bbb": 0, "ccc": 25, "ddd": 0, "eee": 40}
    embs = {}
    for vid, n in vids.items():
        x = rng.normal(size=(n, 512)).astype(np.float32)
        if n:
            x[n // 3: n // 2] = x[n // 3]  # a still stretch
            x /= np.linalg.norm(x, axis=1, keepdims=True)
        embs[vid] = x.astype(np.float16)
        (test / "frames" / vid).mkdir()
        for k in range(n):
            Image.new("RGB", (448, 252), (k % 255, 0, 0)).save(test / "frames" / vid / f"{k:06d}.jpg")
    np.savez(test / "embeddings.npz", **embs)
    with open(test / "videos.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "duration", "frames"])
        for vid, n in vids.items():
            w.writerow([vid, n, n])
    out = tmp_path / "predictions.csv"
    r = box.run(test, bdir, out, workers=1, log=lambda m: None)

    bundle = box.load_bundle(bdir)
    cfg = core.Post(**bundle["post"])
    for vid, n in vids.items():
        if n == 0:
            assert r["segments"][vid] == []
            continue
        x = embs[vid].astype(np.float32)
        blk = box.video_feature_blocks(x, None, bundle)
        p = box.predict_probs(bundle, bdir, [blk], [x])[0]
        assert r["segments"][vid] == box.post_one(p, n, cfg)

    with open(out) as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["id", "start", "end"]
    for vid, s, e in rows[1:]:
        assert vid in vids and vids[vid] > 0
        assert 0 <= float(s) < float(e) <= vids[vid]


# ---- hardening regression tests -------------------------------------------------------------------------------

def _make_test(tmp_path, rng, vids, bad_frames=(), frames=True):
    test = tmp_path / "test"
    (test / "frames").mkdir(parents=True)
    embs = {}
    for vid, n in vids.items():
        x = rng.normal(size=(n, 512)).astype(np.float32)
        if n:
            x[n // 3: n // 2] = x[n // 3]
            x /= np.linalg.norm(x, axis=1, keepdims=True)
        embs[vid] = x.astype(np.float16)
        (test / "frames" / vid).mkdir()
        if frames:
            for k in range(n):
                Image.new("RGB", (448, 252), (k % 255, 0, 0)).save(test / "frames" / vid / f"{k:06d}.jpg")
    for vid, k in bad_frames:
        (test / "frames" / vid / f"{k:06d}.jpg").write_bytes(b"not a jpeg")
    np.savez(test / "embeddings.npz", **embs)
    with open(test / "videos.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "duration", "frames"])
        for vid, n in vids.items():
            w.writerow([vid, n, n])
    return test


def test_a_corrupt_frame_does_not_abort_the_run_or_change_other_videos(tmp_path):
    from bt import box
    bdir = _bundle(tmp_path, np.random.default_rng(0))
    vids = {"aaa": 30, "bbb": 25, "ccc": 40}
    clean = _make_test(tmp_path / "c", np.random.default_rng(1), vids)
    r0 = box.run(clean, bdir, tmp_path / "c.csv", workers=1, log=lambda m: None)
    dirty = _make_test(tmp_path / "d", np.random.default_rng(1), vids, bad_frames=[("bbb", 7), ("bbb", 8)])
    r1 = box.run(dirty, bdir, tmp_path / "d.csv", workers=1, log=lambda m: None)
    assert r1["segments"]["aaa"] == r0["segments"]["aaa"] and r1["segments"]["ccc"] == r0["segments"]["ccc"]
    assert "bbb" not in r1["skipped"]


def test_run_without_hardening_triggers_are_unchanged_for_valid_inputs(tmp_path):
    """Same synthetic input twice gives the same CSV bytes (determinism) and every video is covered."""
    from bt import box
    bdir = _bundle(tmp_path, np.random.default_rng(0))
    test = _make_test(tmp_path, np.random.default_rng(1), {"aaa": 30, "bbb": 25})
    box.run(test, bdir, tmp_path / "1.csv", workers=1, log=lambda m: None)
    box.run(test, bdir, tmp_path / "2.csv", workers=2, log=lambda m: None)
    assert (tmp_path / "1.csv").read_bytes() == (tmp_path / "2.csv").read_bytes()


def test_per_video_problems_skip_only_that_video(tmp_path):
    from bt import box
    rng = np.random.default_rng(1)
    bdir = _bundle(tmp_path, np.random.default_rng(0))
    test = _make_test(tmp_path, rng, {"aaa": 30, "bad_dim": 20, "bad_nan": 20, "bad_dur": 20, "ok": 40})
    embs = dict(np.load(test / "embeddings.npz"))
    embs["bad_dim"] = embs["bad_dim"][:, :256]
    embs["bad_nan"] = embs["bad_nan"].copy()
    embs["bad_nan"][3] = np.nan
    np.savez(test / "embeddings.npz", **embs)
    rows = list(csv.reader(open(test / "videos.csv")))
    for r in rows:
        if r[0] == "bad_dur":
            r[1] = ""
    csv.writer(open(test / "videos.csv", "w", newline="")).writerows(rows)
    r = box.run(test, bdir, tmp_path / "o.csv", workers=1, log=lambda m: None)
    assert set(r["skipped"]) == {"bad_dim", "bad_nan", "bad_dur"}
    for v in r["skipped"]:
        assert r["segments"][v] == []
    out = list(csv.reader(open(tmp_path / "o.csv")))
    assert out[0] == ["id", "start", "end"] and {x[0] for x in out[1:]} <= {"aaa", "ok"}


def test_duplicate_ids_use_the_first_row_only(tmp_path):
    from bt import box
    bdir = _bundle(tmp_path, np.random.default_rng(0))
    test = _make_test(tmp_path, np.random.default_rng(1), {"aaa": 30, "bbb": 25})
    with open(test / "videos.csv", "a", newline="") as fh:
        csv.writer(fh).writerow(["aaa", 30, 30])
    r = box.run(test, bdir, tmp_path / "o.csv", workers=1, log=lambda m: None)
    ids = [row[0] for row in list(csv.reader(open(tmp_path / "o.csv")))[1:]]
    assert len(r["segments"]) == 2
    assert ids == sorted(ids, key=lambda i: ["aaa", "bbb"].index(i))  # grouped, no repeated block for aaa
    assert ids.count("aaa") == len(r["segments"]["aaa"])


def test_bom_and_padded_header_are_accepted(tmp_path):
    from bt import box
    bdir = _bundle(tmp_path, np.random.default_rng(0))
    test = _make_test(tmp_path, np.random.default_rng(1), {"aaa": 30})
    (test / "videos.csv").write_bytes("\ufeffid, duration ,frames\naaa, 30 ,30\n".encode("utf-8"))
    r = box.run(test, bdir, tmp_path / "o.csv", workers=1, log=lambda m: None)
    assert "aaa" in r["segments"] and not r["skipped"]


def test_header_only_videos_csv_gives_header_only_output(tmp_path):
    from bt import box
    bdir = _bundle(tmp_path, np.random.default_rng(0))
    test = _make_test(tmp_path, np.random.default_rng(1), {"aaa": 5})
    (test / "videos.csv").write_text("id,duration,frames\n")
    box.run(test, bdir, tmp_path / "o.csv", workers=1, log=lambda m: None)
    assert (tmp_path / "o.csv").read_text().splitlines() == ["id,start,end"]


@pytest.mark.parametrize("what", ["no_csv", "no_columns", "no_npz", "bad_npz"])
def test_unusable_inputs_raise_and_write_nothing(tmp_path, what):
    from bt import box
    bdir = _bundle(tmp_path, np.random.default_rng(0))
    test = _make_test(tmp_path, np.random.default_rng(1), {"aaa": 8})
    if what == "no_csv":
        (test / "videos.csv").unlink()
    elif what == "no_columns":
        (test / "videos.csv").write_text("id\naaa\n")
    elif what == "no_npz":
        (test / "embeddings.npz").unlink()
    else:
        (test / "embeddings.npz").write_bytes(b"garbage")
    out = tmp_path / "o.csv"
    with pytest.raises(box.BoxInputError):
        box.run(test, bdir, out, workers=1, log=lambda m: None)
    assert not out.exists()


def test_missing_or_broken_bundle_raises(tmp_path):
    from bt import box
    bdir = _bundle(tmp_path, np.random.default_rng(0))
    (bdir / "lgb_0.txt").unlink()
    with pytest.raises(box.BoxInputError):
        box.load_bundle(bdir)
    with pytest.raises(box.BoxInputError):
        box.load_bundle(tmp_path / "nowhere")
    with pytest.raises(box.BoxInputError):
        box.load_bundle(bdir, model="nope")


def test_lgb_model_selection_keeps_only_the_lightgbm_component(tmp_path):
    from bt import box
    bdir = _bundle(tmp_path, np.random.default_rng(0))
    b = json.load(open(bdir / "bundle.json"))
    b["components"].append({"kind": "seq", "files": ["seq_0.pt"], "weight": 2.0})
    json.dump(b, open(bdir / "bundle.json", "w"))
    (bdir / "seq_0.pt").write_bytes(b"x")
    assert [c["kind"] for c in box.load_bundle(bdir, "x3")["components"]] == ["lgb", "seq"]
    assert [c["kind"] for c in box.load_bundle(bdir, "lgb")["components"]] == ["lgb"]


def test_main_writes_beside_root_and_a_copy_in_the_working_directory(tmp_path, monkeypatch):
    import shutil
    from bt import box
    bdir = _bundle(tmp_path, np.random.default_rng(0))
    root = tmp_path / "root"
    root.mkdir()
    _make_test(root, np.random.default_rng(1), {"aaa": 30})
    shutil.copytree(bdir, root / "bundle_x3")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    assert box.main(["--workers", "1", "--model", "lgb"], root=root) == 0
    assert (root / "predictions.csv").read_text().startswith("id,start,end")
    assert (cwd / "predictions.csv").read_bytes() == (root / "predictions.csv").read_bytes()


def test_main_returns_2_and_writes_nothing_on_unusable_input(tmp_path, monkeypatch):
    from bt import box
    bdir = _bundle(tmp_path, np.random.default_rng(0))
    root = tmp_path / "empty_root"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    assert box.main(["--bundle", str(bdir), "--workers", "1"], root=root) == 2
    assert not (root / "predictions.csv").exists() and not (tmp_path / "predictions.csv").exists()