# MetaCentrum Operator Guide (`_david.code.tools.metacentrum`)

All commands run locally in WSL (`~/DrugEx`) using `$HOME/.local/share/venvs/global/bin/python`:

```bash
PY=$HOME/.local/share/venvs/global/bin/python
SUB="$PY -m _david.code.tools.metacentrum.submit"

$SUB check                                         # verify SSH, venv, HEAD stage, queue
$SUB submit --name p_m1e10r4c20q1_s43 seed=43      # implicitly stages HEAD if needed, queues q_1d
$SUB status                                        # compact live epoch table across running jobs
$SUB status -w 60                                  # live watch every 60s
$SUB status --queues                               # q_4h / q_1d / q_2d queue depths
$SUB logs p_m1e10r4c20q1_s43 -n 80                 # tail PBS stdout
$SUB cancel p_m1e10r4c20q1_s43                     # qdel by name or job id
$SUB pull                                          # pull new runs -> _david/output/new_runs/
$SUB pull --name p_m1e10r4c20q1_s43                # pull one tag only
$SUB rebuild --all --dry-run                       # plan stop-arm rebuilds for killed runs
```

## Implicit Guarantees
- **Immutable releases:** `submit` checks whether `$STORAGE/releases/<HEAD>` already exists and skips re-uploading when it does (use `--force-sync` only to overwrite). Uncommitted tracked edits are rejected loudly.
- **Clean pulls:** `pull` always passes `--prune-empty-dirs` to `rsync` and prunes local empty directories in `_david/output/new_runs/`. Already-organized complete runs under `_david/output/`, archived studies under `_david/studies/`, and run IDs in `_david/output/.pull_ignore` are skipped automatically.
- **Resources & routing:** Default is `16 CPUs / 32 GB / 24 h` (`default` router → `q_1d`). Never pass `-q q_1d` directly (frontends cannot submit to execution queues). Chunked ROCS scoring (`SCORE_CHUNK=500`) keeps peak RAM ~3 GB so all allocated CPUs run as scoring workers.
- **Partial-result preservation:** `job.py` copies scratch results back to `$STORAGE/_david/output/` on success, failure, `SIGTERM`, and `SIGINT`. Run post-hoc figures locally after `pull` via `python -m _david.code.analysis <run_dir>`.
