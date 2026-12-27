> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# MetaCentrum Operator Guide (`_david.code.tools.metacentrum`)

All commands run locally in WSL (`~/DrugEx`) using `$HOME/.local/share/venvs/global/bin/python` against `ssh meta` (`tarkil.metacentrum.cz`, user `kolardavidcz`):

```bash
PY=$HOME/.local/share/venvs/global/bin/python
SUB="$PY -m _david.code.tools.metacentrum.submit"

$SUB check                                         # verify SSH, venv, HEAD stage, queue
$SUB submit --name p_etkdg_e10_s43 seed=43         # implicitly stages HEAD if needed, queues q_1d
$SUB status                                        # compact live epoch table across running jobs
$SUB status -w 60                                  # live watch every 60s
$SUB status --queues                               # q_4h / q_1d / q_2d queue depths
$SUB logs p_etkdg_e10_s43 -n 80                    # tail PBS stdout
$SUB cancel p_etkdg_e10_s43                        # qdel by name or job id
$SUB pull                                          # pull finished runs -> _david/output/new_runs/
$SUB pull --name p_etkdg_e10_s43                   # pull one tag only
$SUB rebuild --all --dry-run                       # plan stop-arm rebuilds for killed runs
$SUB rebuild --runs <run_id_1> ...                 # runs _david.code.tools.score_arms (no Config deltas)
```

## 1. Ask Gates & Submission Rules

Ask the user before submitting only when a request changes a **scientific default** (`scheme`, `color_ff`, `include_qed`, `epochs`, `epsilon`, `dissim_*`, reference ligand), exceeds **24 h**, or needs an interactive local Kerberos ticket (`meta-auth`, or `kinit -f -l 24h -r 7d kolardavidcz@META`).

Four submission rules:
1. **Clean tracked tree:** `git status --porcelain --untracked-files=no` must be empty (`submit` runs `git archive HEAD`; uncommitted tracked edits are rejected loudly).
2. **Immutable implicit releases:** `submit` checks whether `$STORAGE/releases/<HEAD>` exists and skips re-uploading when present (use `--force-sync` only to overwrite), copies pretrained weights, and syncs `_david/prior_cache/`.
3. **Bare `NAME=VALUE` overrides only:** Deltas map to `_david/code/rl/config.py::Config` (`output_root` and `n_jobs` are owned by the launcher and rejected).
4. **Unique `--name`:** `[A-Za-z][A-Za-z0-9_-]{0,63}`; becomes the PBS job name and run tag (`YYYYmmdd_HHMM_<name>`).

## 2. Queue Routing & Guarantees

- **Never pass `--queue` for an execution queue.** Frontends reject direct execution queues (`Access from host not allowed` / `Access to queue is denied`). Leave `--queue` unset so PBS's `default` router maps `--walltime` (`2h->q_2h`, `4h->q_4h`, `24h->q_1d`, `48h->q_2d`, `96h->q_4d`, `168h->q_1w`, `336h->q_2w`). Default is `16 CPUs / 32 GB / 24 h` (`q_1d`).
- **Walltime is a compute budget, not a queue knob.** Trimming walltime to chase a shorter queue only kills the run.
- **No cluster dry run:** Rehearse 1-epoch smoke runs locally in WSL (`_david/code/AGENTS.md`), never on MetaCentrum.
- **Memory & scoring chunks:** Fused in-memory ETKDGv3 + ROCS scoring (`SCORE_CHUNK=10000`) embeds and scores each stereoisomer inside the worker (~65 MB parent RAM even at `n_samples=10000`, `C=40`, zero disk SDF I/O, 1 barrier per epoch) so all allocated CPUs run as scoring workers. Never request GPUs for CPU-bound ROCS runs.
- **Partial results & checkpoints:** `job.py` copies scratch results back to `$STORAGE/_david/output/` on success, failure, `SIGTERM`, and `SIGINT`. Clean completion writes `models/desired_ratio_at_stop.pkg`; `SIGTERM`/exception writes `models/interrupted.pkg`.

## 3. Verify Once, Pull & Post-Run Audit

Verify health **once** after start (`$SUB status --job <name>`; use native `schedule` tool if waiting autonomously — never `sleep` loops).

After completion:

```bash
$SUB pull                                   # sync finished runs -> _david/output/new_runs/
$PY -m _david.code.analysis.health          # verify models, TSVs, figures, report.md
$PY -m _david.code.analysis <run_dir>       # render figures + report.md (add --with-3d for Fig 08)
$PY -m _david.code.analysis.collapse
$PY -m _david.code.analysis.atlas_v2
$PY -m _david.code.analysis.scorecard --preset all
```

`pull` always passes `--prune-empty-dirs` to `rsync`, prunes local empty directories in `_david/output/new_runs/`, and skips already-organized complete runs under `_david/output/`, studies under `_david/results/studies/`, and run IDs listed in `_david/output/.pull_ignore`.

## 4. Storage Non-Negotiables

- `$STORAGE = /storage/brno2/brno2/kolardavidcz/DrugEx` (`releases/<sha>`, `current`, `jobs/<name>/spec.json`, `_david/output/`, `_david/prior_cache/`, `$STORAGE/.venv` ~5.7 GB — **never delete `.venv`, `prior_cache/`, `current`, or active `releases/<sha>`**).
- `$HOME` (`/storage/praha1/...`) holds only PBS `.o<id>` logs.
- Only delete `$STORAGE/_david/output/<run_id>` after verifying locally with `analysis.health`.
- Never edit `releases/` or `current` on storage; a cluster traceback is a code bug to fix locally, test, commit, and resubmit.

## 5. Failure Triage

Classify in order: **infrastructure** → **request** → **environment** → **code** → **time**.

```bash
$SUB status --raw
ssh meta 'qstat -x -f <id> | grep -E "job_state|Exit_status|resources_used|comment"'
$SUB logs <name> -n 120
```

| Symptom | Origin | Next Action |
| :--- | :--- | :--- |
| Never left `Q`, or `H` with comment | Infrastructure / Request | Check `qstat -f <id>` (`comment`, `Resource_List.select`); lower `--ncpus`/`--mem` if unsatisfiable; never pass `--queue` |
| `ssh`/`qsub` refused (Kerberos/2FA) | Infrastructure | Ask user to run `meta-auth` (or `kinit -f -l 24h -r 7d kolardavidcz@META`; auto-renewed every 3h up to 7d via `meta-krb5-renew.timer`); probe with `ssh -o BatchMode=yes meta true` |
| Died in seconds, no `DrugEx v2 job` header | Environment / Request | Read `$SUB logs <name> -n 60`; if `Release is incomplete` / missing `.pkg`, resubmit with `--force-sync`; if `Missing validated environment`, ask before touching `$STORAGE/.venv` |
| Python traceback in `run.log` / `.o<id>` | Code | Reproduce locally in WSL (`_david/code/AGENTS.md` 1-epoch smoke cmd), fix, test, commit, resubmit |
| Stalled before epoch 1 (`0%` CPU on node) | Code / Pool | Inspect scratch `run.log` on node; if `forkserver` hung, `$SUB cancel <name>` and fix |
| Killed mid-run (`Exit_status != 0`) | Time / Memory / Scratch | Check signal table below |
| `Exit_status = 0` but no output dir | Transfer | Recover scratch manually (below) |

### Killed Mid-Run (`Exit_status`)

| `Exit_status` | Signal | What Survives & Action |
| :--- | :--- | :--- |
| `-15` / `143` / `271` | `SIGTERM` (walltime or `qdel`) | `rl/run.py` writes `models/interrupted.pkg`; `job.py` copies scratch back. If `desired_ratio_at_stop.pkg` already exists, run `$SUB rebuild --runs <run_id>`; otherwise resubmit with larger `--walltime`. |
| `-9` / `137` | `SIGKILL` (OOM or hard kill) | Check `resources_used.mem`; raise `--mem 64` or lower `--ncpus`. |
| `-11` / `139` | `SIGSEGV` (RDKit/OpenMP) | Resubmit with smaller `max_conformers=10` or fewer `--ncpus`. |

If `run.log` shows `No space left on device`, raise `--scratch 30`.

### Scratch Recovery (Failed Transfer)

`job.py` preserves scratch on failed transfer (`Result transfer FAILED; scratch kept at ...`):

```bash
ssh meta 'ssh <node> "du -sh /scratch*/job_<id>*"'
ssh meta 'rsync -a "<node>:/scratch…/job_<id>/output/<run-id>/" /storage/brno2/brno2/kolardavidcz/DrugEx/_david/output/<run-id>/'
$SUB pull --name <tag>
$PY -m _david.code.analysis.health
```
