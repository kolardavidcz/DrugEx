#!/usr/bin/env bash
# PBS launcher: validates env set by submit.py and execs job.py from the staged release.
#PBS -N drugex_v2
#PBS -l select=1:ncpus=16:mem=32gb:scratch_local=15gb:spec=8.0
#PBS -l walltime=24:00:00
#PBS -j oe

set -euo pipefail
: "${STORAGE_DIR:?set by submit.py}"
: "${RUN_SPEC:?set by submit.py}"
: "${RELEASE_DIR:?set by submit.py}"

PYTHON="$STORAGE_DIR/.venv/bin/python"
[ -x "$PYTHON" ] || { echo "missing validated environment: $PYTHON" >&2; exit 1; }

exec "$PYTHON" "$RELEASE_DIR/_david/code/tools/metacentrum/job.py" --release "$RELEASE_DIR"
