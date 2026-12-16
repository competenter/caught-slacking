#!/usr/bin/env bash
# Create a virtual environment with the pinned requirements and check that it can run inference.
#
#   scripts/setup_env.sh                 # creates ./.venv
#   VENV=/path/to/venv PYTHON=python3.12 scripts/setup_env.sh
#
# On macOS the LightGBM wheel needs an OpenMP runtime (libomp).  If Homebrew's is installed nothing more
# is needed.  Otherwise this script points the venv's copy of lib_lightgbm.dylib at the libomp that the
# scikit-learn wheel already bundles (docs/DECISION_LOG.md, D2).  Only the venv is modified.  Linux wheels
# bundle their own OpenMP and need no patch.
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3.12}"
VENV="${VENV:-.venv}"

[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
"$VENV/bin/pip" install --disable-pip-version-check -r requirements.txt

if [ "$(uname)" = "Darwin" ] && ! "$VENV/bin/python" -c "import lightgbm" 2>/dev/null; then
  site="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  lib="$site/lightgbm/lib/lib_lightgbm.dylib"
  omp="$site/sklearn/.dylibs"
  [ -f "$omp/libomp.dylib" ] || { echo "no libomp found; run: brew install libomp" >&2; exit 1; }
  echo "pointing LightGBM at $omp"
  install_name_tool -add_rpath "$omp" "$lib"
  codesign --force --sign - "$lib"
fi

"$VENV/bin/python" - <<'PY'
import av, lightgbm, numpy, scipy, sklearn
print("environment OK: python", __import__("sys").version.split()[0], "| av", av.__version__,
      "| lightgbm", lightgbm.__version__, "| numpy", numpy.__version__)
PY
