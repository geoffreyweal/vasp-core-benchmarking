"""Part 1: generate the VASP benchmarking directory tree.

Creates one directory per parallel layout, copies the VASP input files into each,
and writes a ``submit.sl`` SLURM script. VASP 5 and VASP 6 parallelise the work
on each band differently, so the layouts depend on the version, which must match
the VASP the jobs run (the two are never mixed):

* VASP 6 (MPI + OpenMP): one directory per ``(ntasks, cpus_per_task)`` split of
  each core count; the OpenMP threads (``OMP_NUM_THREADS`` = cpus-per-task) share
  the work on each band. VASP 6 does not use NCORE, so any NCORE or NPAR line is
  removed from the INCAR.
* VASP 5 (MPI only): ``cpus_per_task = 1`` and one directory per NCORE value, the
  number of MPI ranks that share each band, set in that directory's INCAR (any
  NPAR line, which would override it, is removed).

Apart from those tags the INCAR and other inputs are copied unchanged.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from .core_ranges import build_layouts, build_ncore_layouts, parse_core_ranges
from .incar import get_kpar, remove_tags, set_tag
from .job_logs import LOG_PATTERN
from .outcar import parse_vasp_version
from .status import is_long_ncore_name, layout_ncore, parse_layout

# Input files VASP expects. Any other files found in the VASP_Files directory are
# also copied (e.g. ML_FF, WAVECAR, CHGCAR), but these four are required.
REQUIRED_INPUTS = ["INCAR", "POSCAR", "POTCAR", "KPOINTS"]

DEFAULT_INCLUDE = "vasp_core_benchmarking_submit_include.txt"


def time_to_seconds(time_str: str) -> int:
    """Convert a SLURM time string to seconds.

    Accepts ``HH:MM:SS``, ``MM:SS``, ``D-HH:MM:SS`` and ``D-HH:MM``.
    """
    days = 0
    rest = time_str.strip()
    if "-" in rest:
        day_str, rest = rest.split("-", 1)
        days = int(day_str)

    parts = [int(p) for p in rest.split(":")]
    if len(parts) == 3:
        h, m, s = parts
    elif len(parts) == 2:
        h, m, s = 0, parts[0], parts[1]
    elif len(parts) == 1:
        h, m, s = parts[0], 0, 0
    else:
        raise ValueError(f"unrecognised time format: {time_str!r}")

    return days * 86400 + h * 3600 + m * 60 + s


def seconds_to_dhms(seconds: int) -> str:
    """Human-readable ``Dd HH:MM:SS`` form for a total-walltime summary."""
    days, rem = divmod(int(seconds), 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    if days:
        return f"{days}d {h:02d}:{m:02d}:{s:02d}"
    return f"{h:02d}:{m:02d}:{s:02d}"


def config_dirname(
    total: int, ntasks: int, cpus_per_task: int, ncore: int | None = None
) -> str:
    """``8cores_4tasks_2cpt`` (VASP 6), or ``120cores_20ncore`` for a VASP 5 sweep.

    A VASP 5 run always has one MPI rank per core and cpus-per-task = 1, so its
    name gives only the core count and NCORE.
    """
    if ncore is not None:
        if ntasks != total or cpus_per_task != 1:
            raise ValueError(
                f"a VASP 5 layout must have ntasks = cores and cpus-per-task = 1, "
                f"got {total} cores, {ntasks} tasks, {cpus_per_task} cpus-per-task"
            )
        return f"{total}cores_{ncore}ncore"
    return f"{total}cores_{ntasks}tasks_{cpus_per_task}cpt"


# ---- VASP version ---------------------------------------------------------

VASP_VERSIONS = (5, 6)

# A VASP module in the include, e.g. "VASP/5.4.4-intel-2020a" or
# "VASP/6.2.1-intel-2022a-NOOMP".
_VASP_MODULE_RE = re.compile(r"\bVASP/(\d+)\.\S*")


def parse_vasp_version_option(value: str | int) -> int:
    """The ``vasp-version`` option as 5 or 6 (``5``, ``6``, ``5.4.4``, ... accepted)."""
    major = str(value).strip().split(".", 1)[0]
    if major.isdigit() and int(major) in VASP_VERSIONS:
        return int(major)
    raise ValueError(f"vasp-version must be 5 or 6, got {value!r}")


def vasp_modules(include_body: str) -> list[str]:
    """The VASP modules an include loads (``module``/``ml`` lines, comments ignored)."""
    modules: list[str] = []
    for line in include_body.splitlines():
        code = line.split("#", 1)[0].strip()
        words = code.split()
        if not words or words[0] not in ("module", "ml"):
            continue
        modules += [m.group(0) for m in _VASP_MODULE_RE.finditer(code)]
    return modules


def module_major(module: str) -> int | None:
    """The major version of a VASP module name (``VASP/5.4.4-intel-2020a`` -> 5)."""
    match = _VASP_MODULE_RE.match(module)
    return int(match.group(1)) if match else None


# VASP 5 and VASP 6 parallelise differently, so a sweep set up for one must only
# ever run, and be reported, with that version.
_NO_MIXING = "VASP 5 and VASP 6 parallelise differently and must not be mixed"


def resolve_vasp_version(
    requested: str | int | None, include_body: str, include_path: Path
) -> int:
    """Decide whether the runs are for VASP 5 (MPI only) or VASP 6 (MPI + OpenMP).

    The version must be the VASP the jobs run. ``requested`` (the
    ``vasp-version`` option) must therefore match the VASP module the include
    loads, if it loads one; without ``requested`` the module decides. Raises
    ``ValueError`` if they disagree, if the include loads both versions or an
    unsupported one, or if nothing says which version it is.
    """
    modules = vasp_modules(include_body)
    majors = {major for major in map(module_major, modules) if major is not None}
    unsupported = sorted(majors - set(VASP_VERSIONS))
    if unsupported:
        raise ValueError(
            f"{include_path} loads {', '.join(modules)}: only VASP 5 and VASP 6 "
            "are supported."
        )
    if len(majors) > 1:
        raise ValueError(
            f"{include_path} loads both VASP 5 and VASP 6 ({', '.join(modules)}). "
            f"Load only the VASP you are benchmarking: {_NO_MIXING}."
        )
    loaded = majors.pop() if majors else None

    if requested is not None:
        version = parse_vasp_version_option(requested)
        if loaded is not None and loaded != version:
            raise ValueError(
                f"vasp-version = {version}, but {include_path} loads {modules[0]} "
                f"(VASP {loaded}). Set vasp-version to the VASP the jobs run: "
                f"{_NO_MIXING}."
            )
        source = "from vasp-version"
        if loaded is not None:
            source += f", matching 'module load {modules[0]}' in {include_path}"
    elif loaded is not None:
        version = loaded
        source = f"from 'module load {modules[0]}' in {include_path}"
    else:
        raise ValueError(
            f"cannot tell which VASP version the jobs run: {include_path} has no "
            "'module load VASP/...' line. Add 'vasp-version = 5' or "
            "'vasp-version = 6' to your options file (or pass --vasp-version)."
        )
    print(f"VASP version: {version} ({source}).")

    no_openmp = [m for m in modules if "NOOMP" in m.upper()]
    if version == 6 and no_openmp:
        print(
            f"Note: {', '.join(no_openmp)} is built without OpenMP, so runs with "
            "more than one CPU per task will leave cores idle. "
            "'allowed-cpus-per-task = 1' limits the sweep to one CPU per MPI rank."
        )
    return version


def folder_vasp_version(run_dir: Path) -> int | None:
    """The VASP major version a benchmark folder ran, or was set up, with.

    Taken from its OUTCAR's first line if it has run, else from the VASP module
    its ``submit.sl`` loads. None if neither says.
    """
    outcar = run_dir / "OUTCAR"
    if outcar.is_file():
        version = parse_vasp_version(outcar)
        if version is not None:
            return version
    script = run_dir / "submit.sl"
    if script.is_file():
        majors = {
            major
            for major in map(module_major, vasp_modules(script.read_text(errors="replace")))
            if major is not None
        }
        if len(majors) == 1:
            return majors.pop()
    return None


# Directives the tool sets itself, per benchmark configuration. If the user puts
# any of these in the include file they are dropped, so the layout being
# benchmarked is always authoritative. --output/--error are managed too: the job
# id is recovered from the log filename (see job_logs), so a run whose log the
# user renamed would be invisible to sacct, the status classifier and the report.
# Only --output is re-added; with no --error, SLURM merges stderr into it.
MANAGED_DIRECTIVES = (
    "--job-name",
    "--ntasks",
    "--cpus-per-task",
    "--output",
    "--error",
)

# Short spellings of the options above, so "#SBATCH -o Job-%j.out" is recognised
# (and dropped) just like "#SBATCH --output=Job-%j.out".
SHORT_DIRECTIVES = {
    "-J": "--job-name",
    "-n": "--ntasks",
    "-c": "--cpus-per-task",
    "-o": "--output",
    "-e": "--error",
    "-t": "--time",
}


def managed_directives(*, per_config_mem: bool, per_config_time: bool) -> set[str]:
    """The ``#SBATCH`` options the tool writes itself, so the include's are dropped.

    ``per_config_mem``/``per_config_time`` add ``--mem``/``--mem-per-cpu`` and
    ``--time`` respectively, which are only managed when the run is given its own
    memory/walltime (see :func:`memory_directive` and :func:`time_directive`).
    """
    managed = set(MANAGED_DIRECTIVES)
    if per_config_mem:
        managed |= {"--mem", "--mem-per-cpu"}
    if per_config_time:
        managed |= {"--time"}
    return managed


def parse_mem_to_mb(mem_str: str) -> float:
    """Convert a memory string (``8G``, ``8GB``, ``4000M``, ``4000``) to MB.

    A bare number is treated as MB, matching SLURM's default unit.
    """
    s = mem_str.strip().upper()
    try:
        if s.endswith("GB"):
            return float(s[:-2]) * 1024
        if s.endswith("G"):
            return float(s[:-1]) * 1024
        if s.endswith("MB"):
            return float(s[:-2])
        if s.endswith("M"):
            return float(s[:-1])
        return float(s)  # bare number = MB
    except ValueError:
        raise ValueError(
            f"unrecognised memory value {mem_str!r}; use e.g. 8G, 8GB, 4000M or 4000"
        ) from None


def memory_directive(
    total_cores: int,
    mem: str | None = None,
    mem_per_cpu: str | None = None,
) -> str | None:
    """Return the ``#SBATCH`` memory line for a job, or None to leave it alone.

    Mirrors the cp2k-benchmarking policy: ``--mem`` is a flat total-memory floor
    and ``--mem-per-cpu`` scales with core count. When both are given, each job
    gets whichever yields more memory - the per-cpu value once
    ``total_cores * mem_per_cpu`` exceeds the floor, otherwise the flat total.
    If only one is given it is used as-is; if neither, returns None.
    """
    if mem is not None and mem_per_cpu is not None:
        if total_cores * parse_mem_to_mb(mem_per_cpu) > parse_mem_to_mb(mem):
            return f"#SBATCH --mem-per-cpu={mem_per_cpu}"
        return f"#SBATCH --mem={mem}"
    if mem_per_cpu is not None:
        return f"#SBATCH --mem-per-cpu={mem_per_cpu}"
    if mem is not None:
        return f"#SBATCH --mem={mem}"
    return None


def parse_time_policy(policy: str) -> tuple[list[str], list[int]]:
    """Parse a time-policy string into (times, thresholds).

    Format ``"T1,T2,...@C1,C2,..."`` - N+1 walltimes for N ascending core
    thresholds, e.g. ``"30:00,15:00,10:00@16,64"`` means: <=16 cores -> 30:00,
    <=64 cores -> 15:00, otherwise -> 10:00. Mirrors cp2k-benchmarking.
    """
    if "@" not in policy:
        raise ValueError(
            "invalid --time-policy: expected 'T1,T2,...@C1,C2,...' "
            "(e.g. '30:00,15:00,10:00@16,64')"
        )
    times_part, thresholds_part = policy.split("@", 1)
    times = [t.strip() for t in times_part.split(",") if t.strip()]
    thresholds = [int(x.strip()) for x in thresholds_part.split(",") if x.strip()]
    if len(times) != len(thresholds) + 1:
        raise ValueError(
            "--time-policy must have one more time than thresholds "
            f"(got {len(times)} times, {len(thresholds)} thresholds)"
        )
    # Validate each time is a recognised SLURM walltime.
    for t in times:
        time_to_seconds(t)
    return times, thresholds


def select_time(total_cores: int, times: list[str], thresholds: list[int]) -> str:
    """Pick the walltime for ``total_cores`` from a parsed time policy."""
    for time_str, max_cores in zip(times, thresholds):
        if total_cores <= max_cores:
            return time_str
    return times[-1]


def time_directive(total_cores: int, time_policy: str | None = None) -> str | None:
    """Return the ``#SBATCH --time`` line for a job, or None to leave it alone."""
    if time_policy is None:
        return None
    times, thresholds = parse_time_policy(time_policy)
    return f"#SBATCH --time={select_time(total_cores, times, thresholds)}"


def directive_name(sbatch_line: str) -> str:
    """Return the option name of a ``#SBATCH`` line, e.g. ``--ntasks``.

    Short spellings are normalised to their long form (``-o`` -> ``--output``,
    including the attached-value ``-o file`` / ``-ofile`` styles), so a directive
    the tool manages is recognised however the user wrote it.
    """
    rest = sbatch_line.split("#SBATCH", 1)[1].strip()
    if not rest:
        return ""
    name = rest.split()[0].split("=", 1)[0]
    if name.startswith("-") and not name.startswith("--") and len(name) > 2:
        name = name[:2]  # getopt-style "-n4"
    return SHORT_DIRECTIVES.get(name, name)


def directive_value(sbatch_line: str) -> str | None:
    """Return the value of a ``#SBATCH`` line, handling ``=`` or space form.

    Trailing comments are ignored, so ``#SBATCH --time=00:15:00  # foo`` yields
    ``00:15:00``.
    """
    rest = sbatch_line.split("#SBATCH", 1)[1].strip()
    tokens = rest.split()
    if not tokens:
        return None
    first = tokens[0]
    if "=" in first:
        return first.split("=", 1)[1]
    return tokens[1] if len(tokens) > 1 else None


def split_include(include_content: str) -> tuple[list[str], str]:
    """Separate an include file into hoisted ``#SBATCH`` lines and the body.

    SLURM only honours ``#SBATCH`` directives that appear before the first
    executable line, so any ``#SBATCH`` lines the user writes in the include are
    lifted out and placed in the header. Everything else (module loads, srun
    commands, ordinary comments) is kept, in order, as the body.
    """
    sbatch_lines: list[str] = []
    body_lines: list[str] = []
    for line in include_content.splitlines():
        if line.lstrip().startswith("#SBATCH"):
            sbatch_lines.append(line.strip())
        else:
            body_lines.append(line)
    return sbatch_lines, "\n".join(body_lines).strip("\n")


def build_submit_script(
    *,
    job_name: str,
    ntasks: int,
    cpus_per_task: int,
    include_content: str,
    mem_line: str | None = None,
    time_line: str | None = None,
) -> str:
    """Assemble a submit.sl: SBATCH header + OMP export + include body.

    Most cluster/job directives (account, partition, time, node binding, ...)
    come from the include file's ``#SBATCH`` lines. The tool sets ``--job-name``,
    ``--ntasks`` and ``--cpus-per-task`` (and the matching ``OMP_NUM_THREADS``),
    plus ``--output``, which must stay :data:`job_logs.LOG_PATTERN` for the job
    id to be recoverable afterwards. If ``mem_line``/``time_line`` are given
    (per-config memory/walltime), they are injected too and the matching
    ``--mem``/``--mem-per-cpu``/``--time`` from the include is dropped.
    """
    include_sbatch, include_body = split_include(include_content)
    # Drop any user copies of the directives we manage so they cannot conflict.
    managed = managed_directives(
        per_config_mem=mem_line is not None, per_config_time=time_line is not None
    )
    include_sbatch = [
        ln for ln in include_sbatch if directive_name(ln) not in managed
    ]

    lines = [
        "#!/bin/bash -e",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --ntasks={ntasks}",
        f"#SBATCH --cpus-per-task={cpus_per_task}",
        # Fixed by the tool: the job id is read back out of this filename. No
        # --error, so SLURM writes stderr into the same file.
        f"#SBATCH --output={LOG_PATTERN}",
    ]
    if mem_line is not None:
        lines.append(mem_line)
    if time_line is not None:
        lines.append(time_line)
    # Everything else (account, partition, time, node binding, ...).
    lines += include_sbatch

    lines += [
        "",
        # OpenMP threads = cpus-per-task; read it from SLURM so the export always
        # matches the --cpus-per-task above (1 for VASP 5, which keeps a threaded
        # maths library single-threaded too). OMP_STACKSIZE is set large because
        # VASP's OpenMP regions otherwise segfault on the default per-thread stack.
        # OMP_PROC_BIND/OMP_PLACES pin each thread to its own physical core, as
        # the NeSI VASP documentation's example scripts do.
        "export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}",
        "export OMP_STACKSIZE=512m",
        "export OMP_PROC_BIND=true",
        "export OMP_PLACES=cores",
        "",
        include_body,
        "",
    ]
    return "\n".join(lines)


_SEPARATE_ROOT = (
    "set 'root' to a new folder in your options file (and pass the same --root "
    "to submit, status and report)"
)


def _check_root(root_dir: Path, version: int) -> None:
    """Refuse to mix VASP versions in ``root_dir``; note other sweeps of this one.

    Folders that ran, or were set up for, the other VASP version are an error:
    VASP 5 and VASP 6 runs must not share a root. Folders for the same version
    but from the other kind of sweep (a VASP 5 sweep's folder names carry NCORE,
    ``…_20ncore``; older ``ntasks x cpus-per-task`` folders do not) may stay, but
    ``report`` then plots only the NCORE runs and ``submit`` launches every
    folder that has not run yet, so say so.
    """
    if not root_dir.is_dir():
        return
    folders = sorted(
        p for p in root_dir.iterdir() if p.is_dir() and parse_layout(p.name) is not None
    )
    other_version = [
        (p.name, found)
        for p in folders
        if (found := folder_vasp_version(p)) not in (None, version)
    ]
    if other_version:
        name, found = other_version[0]
        raise ValueError(
            f"{root_dir}/ already holds {len(other_version)} folder(s) for VASP "
            f"{found} (e.g. {name}), and {_NO_MIXING}. To set up a VASP {version} "
            f"sweep, {_SEPARATE_ROOT}."
        )
    long_names = [p.name for p in folders if is_long_ncore_name(p.name)]
    if version == 5 and long_names:
        example = long_names[0]
        raise ValueError(
            f"{root_dir}/ already holds {len(long_names)} VASP 5 folder(s) with the "
            f"older long names (e.g. {example}). New folders are named like "
            f"{config_dirname(*parse_layout(example), layout_ncore(example))}, so "
            "setting up here would make a second copy of each run. Rename the old "
            "folders to the short form (drop the '_<N>tasks_1cpt' part), or "
            f"{_SEPARATE_ROOT}."
        )
    other_style = [p.name for p in folders if (layout_ncore(p.name) is None) == (version == 5)]
    if not other_style:
        return
    if version == 5:
        what = f"{len(other_style)} folder(s) from an ntasks x cpus-per-task sweep"
        effect = (
            "'report' will plot only the new NCORE runs, and 'submit' will also "
            "launch any of the older folders that never ran"
        )
    else:
        what = f"{len(other_style)} NCORE folder(s)"
        effect = "'report' will plot only those NCORE runs while they are there"
    print(
        f"Note: {root_dir}/ already holds {what}. The new folders go beside them, so "
        f"{effect}. To keep the sweeps apart, {_SEPARATE_ROOT}."
    )


def setup(
    *,
    cores: str,
    jobname_prefix: str = "vasp_bench",
    vasp_files: str = "VASP_Files",
    include: str | None = None,
    root: str = "VASP_Benchmarking",
    max_cpus_per_task: int | None = None,
    allowed_cpus_per_task: list[int] | None = None,
    mem: str | None = None,
    mem_per_cpu: str | None = None,
    time_policy: str | None = None,
    vasp_version: str | int | None = None,
    max_ncore: int | None = None,
    allowed_ncore: list[int] | None = None,
) -> list[Path]:
    """Generate the benchmarking tree. Returns the list of created directories.

    Most SLURM job settings (account, partition, node binding, ...) are taken
    from the include file; this function varies the parallel layout (job-name,
    ntasks, cpus-per-task, and NCORE in the INCAR) and fixes the job log's name
    (:data:`job_logs.LOG_PATTERN`). How the layout varies depends on the VASP
    version the jobs run - ``vasp_version``, which must match the VASP module the
    include loads, or that module alone (see :func:`resolve_vasp_version`):

    * VASP 6 (MPI + OpenMP): every ``ntasks x cpus-per-task`` split of each core
      count, optionally limited by ``max_cpus_per_task``/``allowed_cpus_per_task``.
      The OpenMP threads share the work on each band, and VASP 6 does not use
      NCORE, so any NCORE or NPAR line is removed from each INCAR.
    * VASP 5 (MPI only): ``ntasks`` = total cores and ``cpus-per-task = 1``, one
      run per NCORE value (MPI ranks per band), optionally limited by
      ``max_ncore``/``allowed_ncore``. Any NPAR line is removed, since it would
      override NCORE.

    Layouts whose MPI rank count the INCAR's KPAR does not divide are left out:
    VASP cannot split them into KPAR k-point groups. A root already holding
    folders for the other VASP version is refused (see :func:`_check_root`).

    If ``mem``/``mem_per_cpu`` are given the memory directive is set per config
    (see :func:`memory_directive`); if ``time_policy`` is given the ``--time``
    directive is set per config (see :func:`time_directive`). Either overrides
    the matching line in the include.
    """
    # Validate memory/time strings up front so a bad value fails before any files
    # are written.
    if mem is not None:
        parse_mem_to_mb(mem)
    if mem_per_cpu is not None:
        parse_mem_to_mb(mem_per_cpu)
    if time_policy is not None:
        parse_time_policy(time_policy)
    if vasp_version is not None:
        parse_vasp_version_option(vasp_version)

    vasp_files_dir = Path(vasp_files)
    if not vasp_files_dir.is_dir():
        raise FileNotFoundError(f"VASP input directory not found: {vasp_files_dir}")

    missing = [f for f in REQUIRED_INPUTS if not (vasp_files_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(
            f"missing required VASP input(s) in {vasp_files_dir}: {', '.join(missing)}"
        )

    # The submit-include file is required - there is no built-in default.
    include_path = Path(include) if include else Path(DEFAULT_INCLUDE)
    if not include_path.is_file():
        raise FileNotFoundError(
            f"submit-include file not found: {include_path}\n"
            f"A '{DEFAULT_INCLUDE}' is required to run setup. Create one (see the "
            f"README for an example) or point at it with --include."
        )
    include_body = include_path.read_text()

    version = resolve_vasp_version(vasp_version, include_body, include_path)
    if version == 5 and (max_cpus_per_task is not None or allowed_cpus_per_task):
        raise ValueError(
            "max-cpus-per-task and allowed-cpus-per-task only apply to VASP 6: VASP 5 "
            "runs one CPU per MPI rank. Use max-ncore or allowed-ncore to limit the "
            "NCORE values instead."
        )
    if version == 6 and (max_ncore is not None or allowed_ncore):
        raise ValueError(
            "max-ncore and allowed-ncore only apply to VASP 5. In VASP 6 the OpenMP "
            "threads share the work on each band instead: use max-cpus-per-task or "
            "allowed-cpus-per-task."
        )

    incar_path = vasp_files_dir / "INCAR"
    incar_text = incar_path.read_text(errors="replace")
    kpar = get_kpar(incar_text)

    # Say which of the include's directives are being overruled, so a user whose
    # --output was ignored is not left wondering where their setting went.
    managed = managed_directives(
        per_config_mem=mem is not None or mem_per_cpu is not None,
        per_config_time=time_policy is not None,
    )
    ignored = sorted(
        {
            name
            for ln in split_include(include_body)[0]
            if (name := directive_name(ln)) in managed
        }
    )
    if ignored:
        note = (
            f" Job logs stay {LOG_PATTERN} so each run's job id can be read back."
            if {"--output", "--error"} & set(ignored)
            else ""
        )
        them = "it" if len(ignored) == 1 else "them"
        print(
            f"Ignoring {', '.join(ignored)} from {include_path}: the tool sets "
            f"{them} per configuration.{note}"
        )

    # (total, ntasks, cpus_per_task, ncore) per run. ncore is None for VASP 6,
    # which does not use NCORE.
    layouts: list[tuple[int, int, int, int | None]]
    if version == 5:
        print(
            "Setting up for VASP 5 (MPI only): every run uses one CPU per MPI rank "
            "(cpus-per-task = 1) and varies NCORE, the number of ranks that share "
            "each band."
        )
        layouts = list(build_ncore_layouts(cores, kpar, max_ncore, allowed_ncore))
        left_out = [t for t in parse_core_ranges(cores) if t % kpar != 0]
        if left_out:
            print(
                f"Leaving out core count(s) {left_out}: KPAR = {kpar} in the INCAR "
                "does not divide them."
            )
    else:
        print(
            "Setting up for VASP 6 (MPI + OpenMP): runs vary ntasks x cpus-per-task, "
            "and the OpenMP threads share the work on each band (VASP 6 does not "
            "use NCORE)."
        )
        every = build_layouts(cores, max_cpus_per_task, allowed_cpus_per_task)
        layouts = [(t, n, c, None) for t, n, c in every if n % kpar == 0]
        if len(layouts) < len(every):
            print(
                f"Leaving out {len(every) - len(layouts)} layout(s) whose MPI rank "
                f"count KPAR = {kpar} in the INCAR does not divide."
            )
    if not layouts:
        raise ValueError("no valid layouts generated")

    _, replaced = remove_tags(incar_text, ("NCORE", "NPAR"))
    if replaced and version == 5:
        print(
            f"Each run's INCAR gets its own NCORE in place of "
            f"{', '.join(repr(s) for s in replaced)} from {incar_path}."
        )
    elif replaced:
        print(
            f"Removing {', '.join(repr(s) for s in replaced)} from each run's copy of "
            f"{incar_path}: VASP 6 does not use NCORE or NPAR."
        )

    root_dir = Path(root)
    _check_root(root_dir, version)

    # Everything in VASP_Files to copy into each run: inputs plus any extras,
    # including subdirectories (copied recursively) in case they are needed.
    input_items = sorted(vasp_files_dir.iterdir())

    root_dir.mkdir(parents=True, exist_ok=True)

    created: list[Path] = []
    for total, ntasks, cpus_per_task, ncore in layouts:
        run_dir = root_dir / config_dirname(total, ntasks, cpus_per_task, ncore)
        run_dir.mkdir(parents=True, exist_ok=True)

        for src in input_items:
            dest = run_dir / src.name
            if src.is_dir():
                shutil.copytree(src, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dest)

        if ncore is not None:
            # VASP 5: this run's NCORE (NPAR would override it).
            run_incar, _ = set_tag(
                incar_text,
                "NCORE",
                ncore,
                remove=("NPAR",),
                comment="set by vasp-core-benchmarking",
            )
            (run_dir / "INCAR").write_text(run_incar)
        elif replaced:
            # VASP 6 does not use NCORE (or NPAR): leave them out.
            (run_dir / "INCAR").write_text(remove_tags(incar_text, ("NCORE", "NPAR"))[0])

        if ncore is None:
            job_name = f"{jobname_prefix}_{total}cores_{ntasks}MPI_{cpus_per_task}OMP"
        else:
            job_name = f"{jobname_prefix}_{total}cores_{ncore}NCORE"
        script = build_submit_script(
            job_name=job_name,
            ntasks=ntasks,
            cpus_per_task=cpus_per_task,
            include_content=include_body,
            mem_line=memory_directive(total, mem, mem_per_cpu),
            time_line=time_directive(total, time_policy),
        )
        (run_dir / "submit.sl").write_text(script)
        created.append(run_dir)

    print(f"Created {len(created)} benchmark configurations under {root_dir}/")
    print(f"Core counts: {sorted({layout[0] for layout in layouts})}")
    if version == 5:
        ncores_by_total: dict[int, list[int]] = {}
        for total, _ntasks, _cpt, ncore in layouts:
            ncores_by_total.setdefault(total, []).append(ncore)  # type: ignore[arg-type]
        for total, values in ncores_by_total.items():
            print(f"  {total} cores: NCORE = {', '.join(str(v) for v in values)}")

    # Summarise total requested walltime.
    if time_policy is not None:
        total_seconds = sum(
            time_to_seconds(select_time(layout[0], *parse_time_policy(time_policy)))
            for layout in layouts
        )
        print(
            f"Walltime from --time-policy; total across all jobs: "
            f"{seconds_to_dhms(total_seconds)}"
        )
    else:
        include_sbatch, _ = split_include(include_body)
        time_value = next(
            (directive_value(ln) for ln in include_sbatch if directive_name(ln) == "--time"),
            None,
        )
        if time_value:
            total_seconds = time_to_seconds(time_value) * len(created)
            print(
                f"Walltime per job (from include --time): {time_value}  |  "
                f"total across all jobs: {seconds_to_dhms(total_seconds)}"
            )
    return created
