# vasp-core-benchmarking

Benchmark [VASP](https://www.vasp.at/) across SLURM parallel layouts to find the
most efficient way to split a given system's work across a given number of cores.

VASP shares out the bands between MPI ranks, and VASP 5 and VASP 6 differ in how
they share out the work on each band. `setup` builds the runs to match the version
you use (see [`vasp-version`](#vasp-version-optional)), and VASP 5 and VASP 6 runs
are never mixed:

| | VASP 6 (MPI + OpenMP) | VASP 5 (MPI only) |
| --- | --- | --- |
| Work on one band shared by | the OpenMP threads of one MPI rank (`--cpus-per-task`) | `NCORE` MPI ranks (an INCAR tag) |
| What `setup` varies | every `ntasks × cpus-per-task` split of each core count | `NCORE`, with `--ntasks` = cores and `--cpus-per-task` = 1 |
| `NCORE` in each run's INCAR | not used (removed if your INCAR sets it) | the value being tested |

**Terminology** — throughout the tool and its plots:

- **MPI ranks = `--ntasks`**.
- **OpenMP threads = `--cpus-per-task`** (exported as `OMP_NUM_THREADS`).
- **Total cores = ntasks × cpus-per-task**.
- **NCORE** = the number of MPI ranks that work together on one band (VASP 5).

## Install

Install the latest version straight from GitHub with `pip`:

```bash
pip install git+https://github.com/geoffreyweal/vasp-core-benchmarking.git
```

Check it installed with:

```bash
vasp-core-benchmarking --version
```

## Workflow

The tool runs in three parts, plus status/reset helpers and an optional cleanup step.

| Subcommand | Purpose |
| --- | --- |
| `setup`  | Generate a benchmark directory per layout: `ntasks × cpus-per-task` (VASP 6) or `NCORE` value (VASP 5). |
| `submit` | `sbatch` the configs that need running (pending + failed). |
| `report` | Collect utilisation and electronic-step efficiency into CSV + HTML. |
| `status` | Re-scan folders and refresh `folder_index.html` with each config's run state. |
| `reset`  | Reset errored configs back to their inputs so `submit` will relaunch them. |
| `clean`  | Delete bulky VASP outputs once you're done. |

### Part 1 — `setup`: create the benchmarking files

Provide three things in the directory you run from:

1. A `VASP_Files/` directory of inputs (or point at it with `--vasp-files`).
2. A `vasp_core_benchmarking_submit_include.txt` (or pass `--include`).
3. An `options.txt` describing the layouts to benchmark (or pass `--options`).

#### `VASP_Files`

The following files are needed in the `VASP_Files` folder:

```text
VASP_Files/
├── INCAR      # required
├── POSCAR     # required
├── POTCAR     # required
├── KPOINTS    # required
└── ...        # any extras (ML_FF, WAVECAR, CHGCAR, …) are copied too
```

The four required files must be present. Every file in `VASP_Files/` (the inputs
plus any extras) is copied into each benchmark directory **unchanged**, apart from
two INCAR tags. For VASP 5, `NCORE` is set to the value each run tests, and `NPAR`
is removed, since it would override `NCORE`. For VASP 6, which does not use
`NCORE`, any `NCORE` or `NPAR` line is removed. The rest of the parallel layout is
set in the generated `submit.sl` (`--ntasks`, `--cpus-per-task` and
`OMP_NUM_THREADS`).

If your INCAR sets `KPAR`, layouts whose MPI rank count `KPAR` does not divide are
left out, since VASP cannot split those ranks into `KPAR` k-point groups. For
VASP 5, `NCORE` must also divide the ranks in each k-point group.

#### `vasp_core_benchmarking_submit_include.txt`

The `vasp_core_benchmarking_submit_include.txt` file holds what you would like to
include in the `submit.sl` files created when setting up your VASP benchmarking
environment.

An example of what this looks like is shown below:

```bash
#SBATCH --account=nesi12345
#SBATCH --partition=genoa
#SBATCH --time=00:15:00
#SBATCH --mem-per-cpu=2000
#SBATCH --extra-node-info=1:*:1     # Use 1 socket, 1 thread/core (disables hyperthreading).
#SBATCH --distribution=*:block:*    # Bind tasks to one socket, fill it before the next.
#SBATCH --mem-bind=local
#SBATCH --profile=task

module purge 2> /dev/null
module load VASP/6.4.3-foss-2023a

# Print the per-rank CPU binding before launching VASP - handy for confirming
# that ntasks x cpus-per-task mapped onto cores the way you intended.
srun --job-name=print_binding_stats bash -c "echo -e \"Task #\${SLURM_PROCID} is running on node \$(hostname). \n\$(hostname) has the following NUMA configuration:\n\$(lscpu | grep -i --color=none numa)\nTask #\${SLURM_PROCID} has \$(nproc) CPUs, their core IDs are \$(taskset -c -p \$\$ | awk '{print \$NF}')\""
echo -e "\n====== Launching VASP ======\n"

# Run VASP. -K1 makes srun kill the whole step if any task fails.
srun -K1 vasp_std
```

> **Directives the tool sets itself.** `--job-name`, `--ntasks`, `--cpus-per-task`,
> `--output` and `--error` are dropped from your include (in both their long and
> short forms, e.g. `-o`) and set per configuration, so the layout being benchmarked
> is always authoritative. `--mem` / `--mem-per-cpu` and `--time` are dropped too
> when `mem`/`mem-per-cpu` or `time-policy` is set in `options.txt`. `setup` prints
> which of your directives it ignored.
>
> Before your include's commands, each `submit.sl` exports `OMP_NUM_THREADS`
> (= cpus-per-task, so 1 for VASP 5), `OMP_STACKSIZE=512m`, and
> `OMP_PROC_BIND=true` with `OMP_PLACES=cores`, which pin each OpenMP thread to its
> own core as in the
> [NeSI VASP example scripts](https://docs.nesi.org.nz/Software/Available_Applications/VASP/).
> Your include can override any of them.
>
> Each job's log is fixed at **`vasp-<jobid>.out`** (stderr merged in, since no
> `--error` is set). The job id is read back out of that filename — it is how
> `report` finds a run in `sacct` and how `status` tells a running job from a failed
> one — so a custom `--output` (e.g. `Job-%j.out`) would leave every run looking
> unlaunched. Everything else in the include is passed through untouched.
>
> `vasp-<jobid>.out` is the **only** log name recognised. For a tree generated
> before this behaviour existed, re-run `setup` to rewrite its `submit.sl` files
> (the inputs are re-copied; existing results are left alone) — runs already logged
> under another name, SLURM's own `slurm-<jobid>.out` included, have no recoverable
> job id.

#### `options.txt`

The `options.txt` file describes the set of parallel layouts you want to benchmark.
Write one `key = value` per line, using the option names described below. A typical 
`options.txt` looks like:

```text
# options.txt — VASP core-benchmarking setup
vasp-version = 6
cores        = 1,2,4,8,16-128:8
mem          = 32G
mem-per-cpu  = 2G
time-policy  = 30:00,15:00@32
```

##### `cores` (required)

A comma-separated list of single values and inclusive `start-end` ranges. A range
may take a `:step` stride (SLURM array increment syntax, where `:` means
"increment by"), so `cores = 1,2,4,8,16-128:8` expands to `1, 2, 4, 8, 16, 24, 32, …, 128`.

For each total core count, `setup` generates (see `vasp-version`, next):

- **VASP 6:** **every** `ntasks × cpus-per-task` factorisation, e.g. `16` →
  `16×1, 8×2, 4×4, 2×8, 1×16`.
- **VASP 5:** one run per `NCORE` value that divides the core count, all with
  `--ntasks` = the core count and `--cpus-per-task = 1`, e.g. `16` → `NCORE = 1, 2,
  4, 8, 16`.

##### `vasp-version` (optional)

`5` or `6`: the VASP version the jobs run, which decides what `setup` varies. Use
`vasp-version = 5` only for VASP 5 and `vasp-version = 6` only for VASP 6: the two
parallelise differently, so they are never mixed.

- **`vasp-version = 6`** (MPI + OpenMP): every `ntasks × cpus-per-task` split. The
  OpenMP threads share the work on each band, and VASP 6 does not use `NCORE`, so
  any `NCORE` or `NPAR` line is removed from each run's INCAR.
- **`vasp-version = 5`** (MPI only): every run uses one CPU per MPI rank, and
  `NCORE`, the number of MPI ranks that work together on one band, is varied
  instead. `setup` tries every value VASP accepts, the divisors of the MPI ranks
  (of the ranks per k-point group if the INCAR sets `KPAR`). For example,
  `cores = 120` gives 16 runs, `NCORE = 1, 2, 3, …, 60, 120`.

Leave it out and `setup` reads the version from the `module load VASP/...` line in
your include: `VASP/5.4.4-intel-2020a` gives 5 and `VASP/6.4.3-foss-2023a` gives 6.
If you do set it, it must match that module. `setup` stops with an error, before
writing anything, if:

- `vasp-version` and the include's VASP module are different versions;
- the include loads both a VASP 5 and a VASP 6 module;
- the include loads no VASP module and `vasp-version` is not set;
- the root folder already holds folders for the other VASP version (found from
  their `OUTCAR`, or the VASP module in their `submit.sl`).

A VASP 6 build without OpenMP (a module with `NOOMP` in its name, such as
`VASP/6.2.1-intel-2022a-NOOMP`) is still VASP 6. `setup` warns that its runs with
more than one CPU per task will leave cores idle; `allowed-cpus-per-task = 1`
limits the sweep to one CPU per rank.

##### `max-cpus-per-task` / `allowed-cpus-per-task` (optional, VASP 6)

`max-cpus-per-task` drops any layout whose OpenMP thread count exceeds the given 
value. `allowed-cpus-per-task` restricts OpenMP threads to a fixed set, 
e.g. `allowed-cpus-per-task = 1,2,4,8`.

##### `max-ncore` / `allowed-ncore` (optional, VASP 5)

The VASP 5 counterparts of the two options above. `max-ncore` drops `NCORE` values
above the given value, and `allowed-ncore` restricts `NCORE` to a fixed set, e.g.
`allowed-ncore = 1,2,4,8,16`. A value that does not divide a run's MPI ranks is
skipped for that run. Large `NCORE` values make many ranks, possibly on different
nodes, share each band, which is rarely fast, so a `max-ncore` such as the number
of cores in one node keeps the sweep smaller.

##### `jobname-prefix` (optional)

Sets the SLURM job-name prefix (default `vasp_bench`). Each job is named
`<prefix>_<total>cores_<ntasks>MPI_<cpt>OMP` (e.g. `vasp_bench_16cores_8MPI_2OMP`),
or `<prefix>_<total>cores_<ncore>NCORE` for VASP 5
(e.g. `vasp_bench_16cores_4NCORE`).

##### `mem` / `mem-per-cpu` (optional)

Make memory scale with core count instead of using a fixed value from the include:

- `mem` is a flat total-memory floor (e.g. `mem = 32G`).
- `mem-per-cpu` scales with cores (e.g. `mem-per-cpu = 2G`).

With both set, each job gets whichever yields more — the floor at low core counts,
switching to per-cpu once `total_cores × mem_per_cpu` exceeds it. Giving only one
applies it flat to every job.

##### `time-policy` (optional)

Make walltime depend on core count, in the form `T1,T2,...@C1,C2,...` (N+1
walltimes for N ascending thresholds): `total_cores ≤ C1` gets `T1`, `≤ C2` gets
`T2`, …, anything larger gets the last. For example, `time-policy = 30:00,15:00,10:00@16,64`
gives 30:00 up to 16 cores, 15:00 up to 64, and 10:00 beyond.

#### Running `vasp-core-benchmarking setup`

Once you have set up the `VASP_Files` folder, `vasp_core_benchmarking_submit_include.txt`
and `options.txt`, run `setup` to create your benchmarking environments. If an
`options.txt` is present in the directory you run from, `setup` picks it up
automatically; point at a differently named file with `--options path/to/file`:

```bash
vasp-core-benchmarking setup                    # auto-loads ./options.txt
vasp-core-benchmarking setup --options my.txt   # use a differently named file
```

This writes `VASP_Benchmarking/<total>cores_<ntasks>tasks_<cpt>cpt/`, each holding
copies of the inputs and a `submit.sl`. A VASP 5 run always has one MPI rank per
core and one CPU per rank, so its folder is named by the core count and `NCORE`
only: `VASP_Benchmarking/<total>cores_<ncore>ncore/`, e.g.
`VASP_Benchmarking/120cores_20ncore/`.

> An unknown key, a missing value or a duplicated key is reported with its line number, 
> so typos are caught before any files are written.

A root folder holds runs for one VASP version only: `setup` refuses to add VASP 5
folders to a root that holds VASP 6 folders, or the other way round. Set `root` to
a new folder in `options.txt` instead, and pass the same `--root` to `submit`,
`status` and `report`.

Folders for the same version but from an older kind of sweep, such as the
`ntasks × cpus-per-task` folders earlier versions of this tool made for VASP 5, may
stay: `setup` notes them, `report` plots only the new `NCORE` runs, and `submit`
launches every folder that has not run yet, old ones included. A new root keeps
them apart.

VASP 5 folders made before 2026-12-13 have longer names, such as
`120cores_120tasks_1cpt_20ncore`. `status`, `report`, `submit` and `reset` still
read them, but `setup` stops rather than add short-named copies of the same runs
beside them. To set up again in that root, first rename the old folders to the
short form, e.g. from inside the root folder:

```bash
for d in *cores_*tasks_1cpt_*ncore; do mv "$d" "${d%%_*}_${d##*_}"; done
```

### Part 2 — `submit`: send the jobs to SLURM

```bash
vasp-core-benchmarking submit            # prompts for confirmation
vasp-core-benchmarking submit --dry-run  # list what would be submitted
vasp-core-benchmarking submit --yes      # no prompt
```

Every config is classified first (the same run-state rules `status` uses) and only
the ones that need running are submitted, in ascending core order, pausing briefly
every 10 submissions to avoid scheduler rate limits:

- **pending** (never launched — only inputs present) → submitted;
- **failed** (launched, but produced no usable timing data — see below) → **reset to
  its inputs first**, then submitted;
- **run**, **running** and **errored** configs are skipped.

A config counts as having *run* once its `OUTCAR` logged **more than `--skip-steps`
electronic (`LOOP:`) steps** (default 5) — enough that at least one usable step
remains after the warm-up steps are dropped. This is the same usable-result test the
report applies, so a job that hit the walltime but still logged enough steps is a
successful benchmark and is left alone. Pass `--skip-steps` to match the value you
report with.

`submit` prints the exact plan (which folders, and why) before the confirmation
prompt, so you always see what will launch.

Resetting a failed config restores the directory to just `INCAR`, `KPOINTS`,
`POTCAR`, `POSCAR` and `submit.sl` (deleting the old OUTCAR, job logs and other
leftovers) before resubmitting.

> The reset keeps only those five files. If your system needs extra inputs (e.g.
> `ML_FF`), re-run `setup` to repopulate them before retrying, or copy them back in.

Errored configs — those that produced no usable result **and** ended with an
identifiable failure (a VASP abort message in the `OUTCAR`, an abnormal SLURM
terminal state such as `TIMEOUT` or `OUT_OF_MEMORY`, or an error line in
`vasp-<id>.out`) — are **never** resubmitted automatically, because they usually
need attention first (more memory, a longer walltime, a fixed input). Fix the cause,
then clear them with `reset` (below).

### Part 3 — `report`: measure utilisation and efficiency

```bash
vasp-core-benchmarking report                 # reads VASP_Benchmarking/
vasp-core-benchmarking report --no-sacct      # skip SLURM accounting queries
vasp-core-benchmarking report --skip-steps 10 # drop the first 10 warm-up steps (default 5)
```

For each completed run this collects:

- **Electronic-step time** — mean & std-dev of the per-step `LOOP: … real time`
  from `OUTCAR`. The first few steps carry setup/warm-up overhead and are dropped;
  the count is set by `--skip-steps` (default 5). A run is skipped entirely if it
  has no more steps than that.
- **Speedup** — t<sub>1</sub> / t<sub>N</sub>: the **1 MPI × 1 OMP** step time over
  this run's step time (>1 means faster than single-core). Only computed when a
  1 MPI × 1 OMP run produced a result (include `1` in `cores` to get one; for VASP 5
  it is `1cores_1ncore`); otherwise the cell is left blank. Use
  `--baseline` to choose a different t<sub>1</sub> run (below).
- **Electronic steps per core-hour** — `3600 / (step time × total cores)`
  (`steps_per_core_hour`): how many electronic steps each core-hour buys. Every run
  does the same calculation, so the highest value is the layout that uses the
  allocation most efficiently (often a smaller job than the fastest one). Unlike
  speedup, it needs no single-core baseline.
- **Layout** — MPI ranks, cpus-per-task, total cores and nodes, plus the VASP
  major version (`vasp_version`) and, for VASP 5 runs, the `NCORE` VASP reports
  using (`ncore`). VASP 5 changes an INCAR `NCORE` that does not divide the MPI
  ranks, so `ncore` is what each run actually used. It is blank for VASP 6 runs,
  since VASP 6 does not use `NCORE`.
- **SLURM utilisation** — elapsed time, CPU utilisation
  `TotalCPU / (Elapsed × cores)`, and **Max Memory utilisation** via `sacct --json`
  (the `tres.requested.total` mem entry). These are left blank with `--no-sacct`.

Outputs go to `report/` (change with `--out`): `results.csv` (all metrics),
`skipped.txt` (unusable runs), and a self-contained `vasp_benchmark_results.html`.

`report` stops with an error if the root holds both VASP 5 and VASP 6 runs (read
from each `OUTCAR`), or if a `--baseline` run used the other VASP version: the two
parallelise differently, so they are never mixed in one report.

The HTML shows five metrics — **CPU utilisation**, **Max Memory utilisation**,
**Time / electronic step**, **Speedup (t<sub>1</sub> / t<sub>N</sub>)** and
**Electronic steps / core-hour** — in a grid (two rows of two, with steps per
core-hour centred underneath), with one radio toggle and one shared slider driving
every cell:

- **3D** — MPI ranks vs OpenMP threads vs the metric.
- **2D** — MPI ranks vs the metric at the slider's OpenMP-thread count, with fixed
  axes for like-for-like comparison. The time/step cell carries std-dev error bars,
  and the speedup cell adds a dotted 1:1 perfect-scaling line.

For a VASP 5 sweep (folders named `…_<n>ncore`), `NCORE` takes the place of the
OpenMP threads in both views and on the slider. If the root also holds older
`ntasks × cpus-per-task` VASP 5 runs, those stay in `results.csv` but are left out
of the plots.

#### Choosing the speedup baseline (`--baseline`)

By default t<sub>1</sub> is the 1 MPI × 1 OMP run inside `--root`. Use `--baseline`
to anchor speedup elsewhere — e.g. a **non-hyperthreaded** single-core run when the
rest of the benchmark runs are hyperthreaded:

```bash
vasp-core-benchmarking report --baseline 1cores_1tasks_1cpt              # config name in --root
vasp-core-benchmarking report --baseline /path/to/no_hyperthreading/run # external directory
```

Speedup becomes `t_baseline / t_N`, and the ideal line scales by the baseline's
core count (`total_cores / baseline_cores`). An unknown config name, or a path
whose OUTCAR has no usable result, is reported as a clear error.

#### VASP 5 and VASP 6 output

`report` reads OUTCARs from VASP 6 and from VASP 5 (checked with VASP 5.4.4). Both
write the electronic-step `LOOP:` timings the same way, but the header line that
gives the parallel layout differs:

| VASP | OUTCAR header | What it gives |
| --- | --- | --- |
| 6 | `running 10 mpi-ranks, with 12 threads/rank, on 1 nodes` | MPI ranks, OpenMP threads, nodes |
| 6, built without OpenMP | `running 10 mpi-ranks, on 1 nodes` | MPI ranks, nodes |
| 5 | `running on 10 total cores` | MPI ranks only, despite the wording |

When the header does not give the threads per rank, `report` takes cpus-per-task
from the `--cpus-per-task` line in the folder's `submit.sl`, then from the folder
name (`…_12cpt`), and uses 1 (SLURM's default) if neither gives it. VASP 5 does not
report the node count, so the `nodes` column of `results.csv` is blank for VASP 5
runs.

Standard VASP 5 builds are MPI-only (official hybrid MPI + OpenMP support came with
VASP 6), which is why `setup` builds VASP 5 sweeps from `NCORE` values rather than
cpus-per-task (see [`vasp-version`](#vasp-version-optional)). Folders from an
`ntasks × cpus-per-task` sweep run with VASP 5, as earlier versions of this tool
made, are still reported, with cpus-per-task on the "OpenMP threads" axis: VASP
itself runs no threads on the extra cores, though a threaded maths library may. Check
their `ncore` column too, since VASP 5 changes an `NCORE` that does not divide the
MPI ranks.

VASP 5 often prints its abort messages (e.g. `LAPACK: Routine ZPOTRF failed`) only
to standard output, so `status` looks for them in `vasp-<jobid>.out` as well as in
the `OUTCAR`.

### `status`: see the state of every config

```bash
vasp-core-benchmarking status               # re-scan + refresh folder_index.html
vasp-core-benchmarking status --no-sacct    # classify from local files only
vasp-core-benchmarking status --skip-steps 10  # match the report's warm-up count
```

Re-scans every layout folder under `--root`, classifies each run, prints a summary,
and (re)writes a self-contained `folder_index.html` in the root — a snapshot table
of every config's layout (total cores, MPI ranks, OpenMP threads, and `NCORE` for a
VASP 5 sweep), its electronic-step
count, and current state, with a status filter. Open it in a browser and re-run
`status` (or `report`) to refresh it.

Each config is classified as one of:

| State | Meaning |
| --- | --- |
| **run** | Finished (no longer active) with a usable result — **more than `--skip-steps` electronic (`LOOP:`) steps** (default 5). Counts even if SLURM later killed the job (e.g. at the walltime): the timing data is usable. |
| **running** | Launched, not yet a usable result, and its SLURM job is still active (via `sacct`; without it, its output files were written to within the last 30 minutes). |
| **error** | Finished with no usable result **and** an identifiable failure — a VASP abort in the `OUTCAR`, an abnormal SLURM state (`TIMEOUT`, `OUT_OF_MEMORY`, …), or an error line in `vasp-<id>.out`. |
| **failed** | Finished with no usable result and not still running, but no specific error could be identified (e.g. killed without a message, or it ran no more than `--skip-steps` steps). |
| **pending** | No sign the run has been launched yet (only input files). |

Because "run" is defined by the step count, `--skip-steps` sets the same threshold
`report` uses; pass the value you intend to report with so the two agree.

With `--no-sacct` the scheduler is not queried: "running" is inferred from recent
output-file activity instead, so the classification still works from the folder
contents alone.

### `reset`: clear configs with no usable result

```bash
vasp-core-benchmarking reset --dry-run       # list what would be reset, and why
vasp-core-benchmarking reset                 # prompts for confirmation
vasp-core-benchmarking reset --yes           # no prompt
vasp-core-benchmarking reset --skip-steps 10 # match the report's warm-up count
```

Resets every finished config that produced **no usable result** — the **error** and
**failed** states, i.e. those that logged no more than `--skip-steps` electronic
steps — back to its inputs (`INCAR`, `KPOINTS`, `POTCAR`, `POSCAR`, `submit.sl`),
deleting the failed run's artefacts and returning it to **pending** so the next
`submit` relaunches it.

Runs that already logged more than `--skip-steps` steps are **never** reset, even if
SLURM killed them afterwards — their timing data is usable, so it is kept. Running and
pending configs are left untouched too.

Fix the cause of any error first (e.g. raise the memory or walltime in your include
and re-run `setup` for any brand-new layouts), then `reset` and `submit`.

### Optional — `clean`: reclaim disk space

Benchmark runs leave large outputs behind (WAVECAR, CHGCAR, vaspout.h5, vasprun.xml,
ML_FF, …). After `report`, delete everything non-essential:

```bash
vasp-core-benchmarking clean --dry-run   # list what would go + total size
vasp-core-benchmarking clean             # prompts for confirmation
vasp-core-benchmarking clean --yes       # no prompt
```

In every directory under `--root` this keeps `INCAR`, `KPOINTS`, `POTCAR`,
`POSCAR`, `OUTCAR`, `OSZICAR`, scripts (`*.sh`, `*.sl`) and the job logs
(`vasp-<jobid>.out`), deletes the rest, and reports space freed. The job logs are
kept because a run's job id is read from that filename.
