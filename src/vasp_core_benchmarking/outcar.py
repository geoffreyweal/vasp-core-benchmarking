"""Parsing of VASP OUTCAR files for benchmarking.

Works with the OUTCARs of VASP 6 and VASP 5 (checked against 5.4.4). Four kinds
of information are extracted:

  * the parallel layout, from the header line - VASP 6 writes
    ``running N mpi-ranks, with M threads/rank, on K nodes``, VASP 5 writes
    ``running on N total cores`` (see :func:`parse_outcar_header`);
  * the VASP major version and the NCORE VASP used (see
    :func:`parse_vasp_version` and :func:`parse_ncore`);
  * per-electronic-step wall times, from lines
    ``LOOP:  cpu time X: real time Y`` (the ``LOOP+`` ionic-step lines are
    deliberately ignored) - both the timing metric and, via their count, the
    "did the benchmark run?" signal used by ``status``/``reset``. VASP 5 and 6
    write these lines identically;
  * an identifiable VASP abort message near the end of the file, used to label
    a run with no usable result as an ``error`` rather than a bare ``failed``.
"""

from __future__ import annotations

import re
from pathlib import Path

# VASP 6: "running    8 mpi-ranks, with    4 threads/rank, on    1 nodes".
# A VASP 6 build without OpenMP leaves out the threads part:
#         "running    8 mpi-ranks, on    1 nodes".
_HEADER_V6_RE = re.compile(
    r"running\s+(\d+)\s+mpi-ranks,(?:\s+with\s+(\d+)\s+threads/rank,)?\s+on\s+(\d+)\s+nodes"
)

# VASP 5 (5.4.4): "running on  120 total cores". Despite the wording, the number
# is the count of MPI ranks: a 10-rank x 12-CPU job prints "running on 10 total
# cores". VASP 5 reports neither the threads per rank nor the node count.
_HEADER_V5_RE = re.compile(r"running on\s+(\d+)\s+total cores")

# "      LOOP:  cpu time     10.7003: real time     10.7910"
# Anchored on "LOOP:" so the "LOOP+:" ionic lines do not match.
_LOOP_RE = re.compile(
    r"^\s*LOOP:\s+cpu time\s+([\d.]+)\s*:\s*real time\s+([\d.]+)", re.MULTILINE
)


def parse_outcar_header(path: str | Path) -> tuple[int, int | None, int | None] | None:
    """Return ``(ntasks, cpus_per_task, nodes)`` from the OUTCAR header.

    ``ntasks`` is the number of MPI ranks VASP ran with. ``cpus_per_task`` (the
    OpenMP threads per rank) and ``nodes`` are None when the OUTCAR does not
    report them: VASP 5 reports neither, and a VASP 6 build without OpenMP
    leaves out the threads. The caller fills in a missing ``cpus_per_task``
    from the job's layout.

    Returns ``None`` if the header line is absent (e.g. a truncated/empty file).
    """
    text = Path(path).read_text(errors="replace")
    match = _HEADER_V6_RE.search(text)
    if match:
        ntasks, threads, nodes = match.groups()
        return int(ntasks), int(threads) if threads else None, int(nodes)
    match = _HEADER_V5_RE.search(text)
    if match:
        return int(match.group(1)), None, None
    return None


def parse_loop_times(path: str | Path) -> list[float]:
    """Return the per-electronic-step ``real time`` values (seconds)."""
    text = Path(path).read_text(errors="replace")
    return [float(m.group(2)) for m in _LOOP_RE.finditer(text)]


# First line of every OUTCAR: " vasp.5.4.4.18Apr17-6-g9f103f2a35 (build ...)" or
# " vasp.6.4.2 20Jul23 (build ...)".
_VERSION_RE = re.compile(r"\bvasp\.(\d+)\.")

# The NCORE VASP actually used: the number of MPI ranks that share one band.
#   VASP 5.4.4:     " distr:  one band on NCORES_PER_BAND=  20 cores,    6 groups"
#   VASP 6:         " distr:  one band on NCORE=   4 cores,    4 groups"
#   older VASP 5:   " distr:  one band on    4 cores,    4 groups"
# VASP 6 prints NCORE = 1 when each rank runs more than one OpenMP thread.
_NCORE_RE = re.compile(
    r"one band on\s+(?:NCORES_PER_BAND\s*=|NCORE\s*=)?\s*(\d+)\s+cores"
)

# Both lines sit in the first few lines of the OUTCAR, beside the layout header.
_HEAD_BYTES = 256_000


def _head(path: str | Path) -> str:
    """The first ``_HEAD_BYTES`` of a file as text."""
    with open(path, "rb") as fh:
        return fh.read(_HEAD_BYTES).decode(errors="replace")


def parse_vasp_version(path: str | Path) -> int | None:
    """The VASP major version (5 or 6) that wrote this OUTCAR, or None."""
    match = _VERSION_RE.search(_head(path))
    return int(match.group(1)) if match else None


def parse_ncore(path: str | Path) -> int | None:
    """The NCORE VASP used (MPI ranks per band), or None if not reported."""
    match = _NCORE_RE.search(_head(path))
    return int(match.group(1)) if match else None


# Error signatures VASP prints into the OUTCAR / stdout when it aborts.
_VASP_ERROR_SIGNATURES = (
    "VERY BAD NEWS",
    "I REFUSE TO CONTINUE",
    "ZBRENT: fatal",
    "Error EDDDAV",
    "EDWAV: internal error",
    "LAPACK: Routine ZPOTRF failed",
    "forrtl: severe",
)

# How much of the end of the file to inspect: the abort messages sit at the end,
# and OUTCARs can be hundreds of MB.
_TAIL_BYTES = 200_000


def _tail(path: str | Path) -> str | None:
    """The last ``_TAIL_BYTES`` of a file as text, or None if it is missing."""
    p = Path(path)
    if not p.is_file():
        return None
    with open(p, "rb") as fh:
        fh.seek(max(0, p.stat().st_size - _TAIL_BYTES))
        return fh.read().decode(errors="replace")


def error_signature(path: str | Path) -> str | None:
    """A VASP abort message found near the end of ``path``, or None.

    ``path`` is an OUTCAR or a job log. VASP prints its abort messages to
    stdout, which ends up in the job log, and VASP 5 often prints them only
    there, so ``status`` checks both files.
    """
    tail = _tail(path)
    if tail is None:
        return None
    for sig in _VASP_ERROR_SIGNATURES:
        if sig in tail:
            return sig
    return None
