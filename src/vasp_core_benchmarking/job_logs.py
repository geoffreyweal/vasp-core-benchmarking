"""Where a job's SLURM log is written, and how its job id is read back out.

The tool sets ``--output`` itself in every generated ``submit.sl``, so a run's
log is always ``vasp-<jobid>.out``. Everything downstream - the ``sacct``
queries, the error detection behind the ``error`` status, ``clean``'s keep-list -
recovers a run's job id by reading it out of that filename, so the name cannot
be left to the include file: a job whose output went to ``Job-1234.out`` has no
recoverable job id and looks like it was never launched. Any ``--output`` /
``--error`` in the include is therefore dropped (see
:data:`generate.MANAGED_DIRECTIVES`).

This is the only log name recognised. A directory whose logs were written under
any other name (SLURM's own ``slurm-<jobid>.out`` default included) has no job
id as far as this tool is concerned; re-run ``setup`` to regenerate its
``submit.sl``.
"""

from __future__ import annotations

import re
from pathlib import Path

# The --output value written into every submit.sl; SLURM expands %j to the job
# id. No --error is set, so stderr is merged into this same file (that is where
# SLURM/MPI failure messages appear, and the error detection reads them here).
LOG_PATTERN = "vasp-%j.out"

_LOG_RE = re.compile(r"^vasp-(\d+)\.out$")


def is_job_log(name: str) -> bool:
    """Whether ``name`` is the SLURM log left behind by a benchmark run."""
    return bool(_LOG_RE.match(name))


def _job_id(path: Path) -> int | None:
    match = _LOG_RE.match(path.name)
    return int(match.group(1)) if match else None


def job_log_files(run_dir: str | Path) -> list[Path]:
    """Every job log in ``run_dir``, oldest job id first (a rerun leaves several)."""
    logs = [(jid, p) for p in Path(run_dir).iterdir() if (jid := _job_id(p)) is not None]
    return [p for _, p in sorted(logs, key=lambda item: item[0])]


def find_job_id(run_dir: str | Path) -> int | None:
    """Return the largest (most recent) job id logged in ``run_dir``.

    None when the directory holds no ``vasp-<jobid>.out`` - either the run was
    never launched, or its log was written somewhere this tool cannot read an id
    from.
    """
    log = latest_job_log(run_dir)
    return _job_id(log) if log is not None else None


def latest_job_log(run_dir: str | Path) -> Path | None:
    """The log of the most recent job in ``run_dir``, or None if there is none."""
    logs = job_log_files(run_dir)
    return logs[-1] if logs else None
