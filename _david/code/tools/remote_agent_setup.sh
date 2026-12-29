#!/usr/bin/env bash
# Self-contained environment bootstrap for Antigravity Remote Agents (4 vCPUs, 15.6 GiB RAM).
# Installs CPU-only PyTorch + RDKit + CDPKit (CONFORGE) + DrugEx into .venv_remote and
# fetches + SHA-256 verifies the official Papyrus05.5 pretrained SMILES-RNN weights from Zenodo.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="$REPO_ROOT/.venv_remote"
WEIGHTS_DIR="$REPO_ROOT/tutorial/data/models/pretrained/smiles-rnn/Papyrus05.5_smiles_rnn_PT"
PKG_FILE="$WEIGHTS_DIR/Papyrus05.5_smiles_rnn_PT.pkg"
VOCAB_FILE="$WEIGHTS_DIR/Papyrus05.5_smiles_rnn_PT.vocab"
PKG_SHA256="34dbc312454635e374dee6ce61897fc4889b2598cddaf292fd243f41c2369f7f"
VOCAB_SHA256="5da364a8b64662462c5b7a7b29c3cbe3c4aad4aaf982ec1ba339ffa6735154ce"
ZENODO_URL="https://zenodo.org/records/7378923/files/DrugEx_v2_PT_Papyrus05.5.zip?download=1"

echo "=== [1/4] Host resources ==="
echo "CPUs: $(nproc)"
free -h || true

echo "=== [2/4] Python venv ($VENV_DIR) ==="
if [ ! -x "$VENV_DIR/bin/python" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 "$VENV_DIR" || uv venv "$VENV_DIR"
  else
    python3 -m venv "$VENV_DIR"
  fi
fi

if command -v uv >/dev/null 2>&1; then
  # CPU-only PyTorch wheel (~200 MB vs ~2.5 GB CUDA) for fast cloud bootstrap
  uv pip install --python "$VENV_DIR/bin/python" \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    torch
  uv pip install --python "$VENV_DIR/bin/python" \
    "rdkit>=2026.09" cdpkit scipy pandas numpy scikit-learn tqdm matplotlib gitpython networkx requests ruff setuptools setuptools-scm wheel
  uv pip install --python "$VENV_DIR/bin/python" --no-build-isolation --no-deps -e "$REPO_ROOT"
else
  "$VENV_DIR/bin/python" -m pip install --upgrade pip setuptools setuptools-scm wheel
  "$VENV_DIR/bin/python" -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    torch
  "$VENV_DIR/bin/python" -m pip install \
    "rdkit>=2026.09" cdpkit scipy pandas numpy scikit-learn tqdm matplotlib gitpython networkx requests ruff
  "$VENV_DIR/bin/python" -m pip install --no-deps --no-build-isolation -e "$REPO_ROOT"
fi

echo "=== [3/4] Official Papyrus05.5 pretrained weights (Zenodo) ==="
if [ ! -f "$PKG_FILE" ] || [ ! -f "$VOCAB_FILE" ]; then
  mkdir -p "$WEIGHTS_DIR"
  TMP_ZIP="$(mktemp /tmp/drugex_pt_XXXXXX.zip)"
  trap 'rm -f "$TMP_ZIP"' EXIT
  curl -fSL --retry 3 --retry-delay 3 -o "$TMP_ZIP" "$ZENODO_URL"
  "$VENV_DIR/bin/python" -c "
import zipfile, sys
with zipfile.ZipFile(sys.argv[1]) as zf:
    zf.extractall(sys.argv[2])
" "$TMP_ZIP" "$WEIGHTS_DIR"
  rm -f "$TMP_ZIP"
  trap - EXIT
fi

echo "$PKG_SHA256  $PKG_FILE" | sha256sum -c -
echo "$VOCAB_SHA256  $VOCAB_FILE" | sha256sum -c -

echo "=== [4/4] Verification check ==="
PYTHONPATH="$REPO_ROOT" "$VENV_DIR/bin/python" - <<'PY'
import torch, rdkit, CDPL.ConfGen as ConfGen
from rdkit.Chem import rdShapeAlign
from _david.code.rl.config import Config
cfg = Config(conformer_engine="CONFORGE")
pkg, vocab = cfg.pretrained()
print(f"OK torch={torch.__version__} rdkit={rdkit.__version__} cdpkit=ready "
      f"sel={cfg.resolved_reference_selection()} weights={pkg.name}")
PY

echo "=== Setup complete: use $VENV_DIR/bin/python ==="
