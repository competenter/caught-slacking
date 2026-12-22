"""Completeness and integrity of the committed X3 model bundle (bundle_x3/).

Why this exists: the first scoring-box submission failed with `FileNotFoundError: bundle_x3/pca64.npz` because four
runtime files were never committed, and `lgb_0.txt` had been committed truncated (5 of its 300 trees).  Both were
invisible locally, where the working tree held the complete files.

The checks are plain functions so that the real bundle is validated by `test_committed_bundle_is_complete_*` and the
same code is shown to catch each historical failure on deliberately broken copies (`test_detects_*`).

No torch is needed for the structural checks; the sequence-model load check runs only where torch is installed.
"""

import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

from bt import feats_sem

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "bundle_x3"
# Read by bt/box.py::load_bundle by name; bundle.json does not list them.
FIXED_FILES = ("bundle.json", "pca64.npz", "prompts.npy")
EMB_DIM = 512
TRUNCATED_LGB_BYTES = 48729  # size of the lgb_0.txt that was once committed (5 of 300 trees)

pytestmark = pytest.mark.skipif(not (BUNDLE / "bundle.json").exists(), reason="needs bundle_x3/")


def required_files(bdir: Path) -> list[str]:
    """Every file the scoring path opens: the fixed ones plus each component's `files`."""
    names = list(FIXED_FILES)
    for comp in json.loads((bdir / "bundle.json").read_text())["components"]:
        names += [f for f in comp["files"] if f not in names]
    return names


def _lgb_problems(path: Path, comp: dict, feature_names: list[str]) -> list[str]:
    out, name = [], path.name
    text = path.read_text()
    head = text.split("\nTree=0", 1)[0]
    field = lambda key: (re.search(rf"^{key}=(.*)$", head, re.M) or [None, None])[1]  # noqa: E731
    per_iter = int(field("num_tree_per_iteration") or 1)
    want_trees = int(comp["rounds"]) * per_iter
    n_trees = len(re.findall(r"^Tree=\d+$", text, re.M))
    if n_trees != want_trees:
        out.append(f"{name}: {n_trees} trees, bundle.json says rounds={comp['rounds']} ({want_trees} expected)")
    sizes = (field("tree_sizes") or "").split()
    if len(sizes) != n_trees:
        out.append(f"{name}: tree_sizes lists {len(sizes)} trees but the file holds {n_trees}")
    for marker in ("end of trees", "end of parameters", "pandas_categorical"):
        if marker not in text:
            out.append(f"{name}: missing '{marker}' (file is cut off)")
    n_cols = len(comp["columns"])
    max_idx = field("max_feature_idx")
    if max_idx is None or int(max_idx) + 1 != n_cols:
        out.append(f"{name}: max_feature_idx={max_idx} but the component uses {n_cols} columns")
    names = (field("feature_names") or "").split()
    if len(names) != n_cols:
        out.append(f"{name}: {len(names)} feature names in the file, {n_cols} columns in bundle.json")
    unknown = [c for c in comp["columns"] if c not in feature_names]
    if unknown:
        out.append(f"{name}: columns not in bundle feature_names: {unknown[:3]}")
    if out:
        return out
    try:
        import lightgbm as lgb
        booster = lgb.Booster(model_file=str(path))
        if booster.num_trees() != want_trees or booster.num_feature() != n_cols:
            out.append(f"{name}: LightGBM loads {booster.num_trees()} trees / {booster.num_feature()} features")
    except Exception as exc:  # noqa: BLE001
        out.append(f"{name}: LightGBM cannot load it: {type(exc).__name__}: {exc}")
    return out


def _seq_problems(bdir: Path, comp: dict, feature_names: list[str]) -> list[str]:
    out, entry_sets = [], {}
    n_in = len(comp["mu"])
    if len(comp["sd"]) != n_in:
        out.append(f"seq component: mu has {n_in} values, sd has {len(comp['sd'])}")
    if n_in != len(feature_names):
        out.append(f"seq component: mu has {n_in} values for {len(feature_names)} features")
    if comp["d_in"] != n_in + (EMB_DIM if comp.get("emb") else 0):
        out.append(f"seq component: d_in={comp['d_in']} does not match {n_in} features (+{EMB_DIM} if emb)")
    for f in comp["files"]:
        try:
            with zipfile.ZipFile(bdir / f) as zf:  # torch checkpoints are zip archives
                bad = zf.testzip()
                names = zf.namelist()
        except (zipfile.BadZipFile, OSError) as exc:
            out.append(f"{f}: not a readable torch checkpoint ({exc})")
            continue
        if bad:
            out.append(f"{f}: corrupt archive member {bad}")
        stem = f.rsplit(".", 1)[0]
        if f"{stem}/data.pkl" not in names:
            out.append(f"{f}: no {stem}/data.pkl (not a torch state dict)")
        entry_sets[f] = {n.split("/", 1)[1] for n in names if "/" in n}
    if len({frozenset(s) for s in entry_sets.values()}) > 1:
        out.append("seq files differ in their set of stored tensors: " + ", ".join(entry_sets))
    return out


def structural_problems(bdir: Path) -> list[str]:
    """Everything that can be wrong with the bundle files themselves (existence, size, structure, consistency)."""
    bdir = Path(bdir)
    try:
        bundle = json.loads((bdir / "bundle.json").read_text())
        names = required_files(bdir)
    except Exception as exc:  # noqa: BLE001
        return [f"bundle.json unreadable: {type(exc).__name__}: {exc}"]
    out = []
    for n in names:
        p = bdir / n
        if not p.is_file():
            out.append(f"{n}: missing")
        elif p.stat().st_size == 0:
            out.append(f"{n}: empty")
    if out:
        return out
    feats = bundle["feature_names"]
    if len(set(feats)) != len(feats):
        out.append("bundle.json: duplicate feature names")
    try:
        z = np.load(bdir / "pca64.npz")
        mean, comps = z["mean"], z["comps"]
        if mean.shape != (EMB_DIM,) or comps.shape != (64, EMB_DIM):
            out.append(f"pca64.npz: mean {mean.shape}, comps {comps.shape}; expected ({EMB_DIM},) and (64, {EMB_DIM})")
        if not (np.isfinite(mean).all() and np.isfinite(comps).all()):
            out.append("pca64.npz: non-finite values")
        prompts = np.load(bdir / "prompts.npy")
        if prompts.shape != (len(feats_sem.PROMPTS), EMB_DIM):
            out.append(f"prompts.npy: shape {prompts.shape}, expected ({len(feats_sem.PROMPTS)}, {EMB_DIM}) "
                       "(one row per prompt in bt/feats_sem.py)")
        elif not np.isfinite(prompts).all() or not np.allclose(np.linalg.norm(prompts, axis=1), 1, atol=1e-3):
            out.append("prompts.npy: rows are not finite unit vectors")
    except Exception as exc:  # noqa: BLE001
        out.append(f"pca64.npz / prompts.npy unreadable: {type(exc).__name__}: {exc}")
    for comp in bundle["components"]:
        if comp["kind"] == "lgb":
            for f in comp["files"]:
                out += _lgb_problems(bdir / f, comp, feats)
        elif comp["kind"] == "seq":
            out += _seq_problems(bdir, comp, feats)
        else:
            out.append(f"unknown component kind {comp['kind']!r}")
    return out


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def git_problems(bdir: Path) -> list[str] | None:
    """Required files that a fresh clone would not have exactly as they are here.

    Returns None when this is not a git checkout (nothing to compare with)."""
    bdir = Path(bdir).resolve()
    try:
        if _git(bdir, "rev-parse", "--is-inside-work-tree").stdout.strip() != "true" \
                or _git(bdir, "rev-parse", "--verify", "HEAD").returncode != 0:
            return None
    except FileNotFoundError:  # no git executable
        return None
    top = Path(_git(bdir, "rev-parse", "--show-toplevel").stdout.strip()).resolve()
    names = required_files(bdir)
    rels = {n: (bdir / n).relative_to(top).as_posix() for n in names}
    out = []
    for n in names:
        committed = _git(top, "rev-parse", "--verify", f"HEAD:{rels[n]}")
        if committed.returncode != 0:
            out.append(f"{n}: not committed (a fresh clone will not have it)")
        elif _git(top, "hash-object", "--", rels[n]).stdout.strip() != committed.stdout.strip():
            out.append(f"{n}: differs from the committed version (a fresh clone gets the committed one)")
    ignored = set(_git(top, "check-ignore", "--", *rels.values()).stdout.split())
    out += [f"{n}: ignored by .gitignore" for n in names if rels[n] in ignored]
    return out


# --- the real bundle ---------------------------------------------------------------------------------------------

def test_committed_bundle_is_complete_and_structurally_valid():
    assert structural_problems(BUNDLE) == []


def test_every_required_bundle_file_is_committed_unmodified_and_not_ignored():
    problems = git_problems(BUNDLE)
    if problems is None:
        pytest.skip("not a git checkout with a HEAD commit")
    assert problems == []


def test_bt_box_accepts_the_bundle():
    from bt import box
    for model in ("x3", "lgb"):
        assert box.load_bundle(BUNDLE, model)["components"]


def test_sequence_weights_load_into_temporalnet():
    torch = pytest.importorskip("torch")
    from bt.seq import TemporalNet
    bundle = json.loads((BUNDLE / "bundle.json").read_text())
    for comp in (c for c in bundle["components"] if c["kind"] == "seq"):
        for f in comp["files"]:
            net = TemporalNet(comp["d_in"], d=comp["d"], gru=comp["gru"])
            net.load_state_dict(torch.load(BUNDLE / f, map_location="cpu"))  # strict: every tensor, every shape


# --- the checks must catch what actually went wrong ---------------------------------------------------------------

@pytest.fixture
def broken(tmp_path):
    dst = tmp_path / "bundle_x3"
    shutil.copytree(BUNDLE, dst)
    assert structural_problems(dst) == []
    return dst


@pytest.mark.parametrize("name", ["pca64.npz", "prompts.npy", "seq_0.pt", "seq_1.pt", "lgb_0.txt", "bundle.json"])
def test_detects_a_missing_file(broken, name):
    (broken / name).unlink()
    problems = structural_problems(broken)
    assert problems and any(name in p for p in problems), problems


def test_detects_the_truncated_lightgbm_booster(broken):
    """The committed lgb_0.txt once held 48,729 bytes: the first 5 of 300 trees."""
    path = broken / "lgb_0.txt"
    path.write_bytes(path.read_bytes()[:TRUNCATED_LGB_BYTES])
    problems = structural_problems(broken)
    assert any("trees, bundle.json says rounds=300" in p for p in problems), problems
    assert any("cut off" in p for p in problems), problems


def test_detects_a_booster_cut_off_after_the_last_tree(broken):
    path = broken / "lgb_0.txt"
    text = path.read_text()
    path.write_text(text[: text.index("end of trees")])
    assert any("cut off" in p for p in structural_problems(broken))


def test_detects_a_booster_with_the_wrong_number_of_features(broken):
    path = broken / "lgb_0.txt"
    path.write_text(path.read_text().replace("max_feature_idx=296", "max_feature_idx=288", 1))
    assert any("max_feature_idx" in p for p in structural_problems(broken))


def test_detects_empty_and_garbage_files(broken):
    (broken / "seq_1.pt").write_bytes(b"")
    (broken / "pca64.npz").write_bytes(b"not an npz")
    problems = structural_problems(broken)
    assert any("seq_1.pt: empty" in p for p in problems), problems
    (broken / "seq_1.pt").write_bytes(b"not a checkpoint")
    problems = structural_problems(broken)
    assert any("seq_1.pt" in p for p in problems) and any("pca64.npz" in p for p in problems), problems


def test_detects_a_cut_off_checkpoint(broken):
    path = broken / "seq_0.pt"
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    assert any("seq_0.pt" in p for p in structural_problems(broken))


def test_detects_wrongly_shaped_pca_and_prompts(broken):
    np.savez(broken / "pca64.npz", mean=np.zeros(512, np.float32), comps=np.zeros((32, 512), np.float32))
    np.save(broken / "prompts.npy", np.ones((39, 512), np.float32))
    problems = structural_problems(broken)
    assert any(p.startswith("pca64.npz") for p in problems) and any(p.startswith("prompts.npy") for p in problems)


def test_detects_a_manifest_that_disagrees_with_the_booster(broken):
    meta = json.loads((broken / "bundle.json").read_text())
    meta["components"][0]["rounds"] = 301
    (broken / "bundle.json").write_text(json.dumps(meta))
    assert any("301" in p for p in structural_problems(broken))


def _commit_all_but(tmp_path, skip=(), replace=None):
    """A throwaway repo holding a copy of the bundle, as it would look after `git add` of only some files."""
    repo = tmp_path / "repo"
    shutil.copytree(BUNDLE, repo / "bundle_x3")
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    _git(repo, "init", "-q")
    for name, data in (replace or {}).items():
        (repo / "bundle_x3" / name).write_bytes(data)
    keep = [f"bundle_x3/{n}" for n in required_files(BUNDLE) if n not in skip]
    assert _git(repo, "add", "--", *keep).returncode == 0
    assert _git(repo, *ident, "commit", "-q", "-m", "x").returncode == 0
    return repo


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_detects_files_that_were_never_committed(tmp_path):
    """The first failure: pca64.npz, prompts.npy and the seq files existed locally but were not in the repository."""
    repo = _commit_all_but(tmp_path, skip=("pca64.npz", "prompts.npy", "seq_0.pt", "seq_1.pt"))
    assert structural_problems(repo / "bundle_x3") == []          # complete on disk, so only git can tell
    problems = git_problems(repo / "bundle_x3")
    assert {p.split(":")[0] for p in problems} == {"pca64.npz", "prompts.npy", "seq_0.pt", "seq_1.pt"}, problems


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_detects_a_committed_file_that_differs_from_the_working_copy(tmp_path):
    """The second failure: the repository held a truncated lgb_0.txt while the working tree held the full one."""
    full = (BUNDLE / "lgb_0.txt").read_bytes()
    repo = _commit_all_but(tmp_path, replace={"lgb_0.txt": full[:TRUNCATED_LGB_BYTES]})
    (repo / "bundle_x3" / "lgb_0.txt").write_bytes(full)
    problems = git_problems(repo / "bundle_x3")
    assert problems and problems[0].startswith("lgb_0.txt: differs from the committed version"), problems


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_correctly_committed_bundle_passes_both_checks(tmp_path):
    repo = _commit_all_but(tmp_path)
    assert structural_problems(repo / "bundle_x3") == []
    assert git_problems(repo / "bundle_x3") == []
