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
JOB_PY="$RELEASE_DIR/_david/code/tools/metacentrum/job.py"

# Retry briefly on worker boot in case MetaCentrum NFSv4/autofs mount is still warming up.
for _attempt in $(seq 1 12); do
    ls "$STORAGE_DIR" >/dev/null 2>&1 || true
    ls "$RELEASE_DIR" >/dev/null 2>&1 || true
    if [ -x "$PYTHON" ] && [ -f "$JOB_PY" ] && [ -f "$RUN_SPEC" ]; then
        break
    fi
    sleep 5
done

[ -x "$PYTHON" ] || { echo "missing validated environment after 60s wait: $PYTHON" >&2; exit 1; }
[ -f "$JOB_PY" ] || { echo "missing staged job runner after 60s wait: $JOB_PY" >&2; exit 1; }
[ -f "$RUN_SPEC" ] || { echo "missing run spec after 60s wait: $RUN_SPEC" >&2; exit 1; }

exec "$PYTHON" "$JOB_PY" --release "$RELEASE_DIR"
