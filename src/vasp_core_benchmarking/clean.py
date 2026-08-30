"""Optional cleanup: delete files not needed to keep/analyse a VASP benchmark.

After a benchmark sweep the run directories hold large output files (WAVECAR,
CHGCAR, vaspout.h5, vasprun.xml, ML_FF, ...) that are not needed once the timing
data has been recorded. This removes everything except the inputs, the OUTCAR /
OSZICAR, and the slurm logs.
"""

from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from .job_logs import is_job_log

# Files kept in each benchmark directory; everything else is deleted.
KEEP_NAMES = {"INCAR", "KPOINTS", "POTCAR", "POSCAR", "OUTCAR", "OSZICAR"}
# Extensions kept regardless of name (scripts: submit.sl, *.sh helpers).
KEEP_SUFFIXES = {".sh", ".sl"}


def is_kept(name: str) -> bool:
    """True if a file with this basename should be preserved.

    Job logs (``vasp-7072949.out``) are kept: the run's job id is read from that
    filename, so deleting one would make the run look as though it had never
    been launched.
    """
    return (
        name in KEEP_NAMES
        or Path(name).suffix in KEEP_SUFFIXES
        or is_job_log(name)
    )


def human_size(num_bytes: float) -> str:
    """Format a byte count as a short human-readable string."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def find_deletable(root: str) -> list[Path]:
    """Return every file under ``root`` that is not on the keep-list."""
    root_dir = Path(root)
    if not root_dir.is_dir():
        raise FileNotFoundError(f"benchmark root not found: {root_dir}")
    return sorted(
        p for p in root_dir.rglob("*") if p.is_file() and not is_kept(p.name)
    )


def clean(
    root: str = "VASP_Benchmarking",
    dry_run: bool = False,
    yes: bool = False,
) -> int:
    """Delete unnecessary files under ``root``. Returns the number deleted.

    Keeps INCAR, KPOINTS, POTCAR, POSCAR, OUTCAR, OSZICAR and the job logs
    (vasp-<jobid>.out) in every directory; deletes everything else.
    """
    files = find_deletable(root)
    if not files:
        print(f"Nothing to clean under {root}/ - only kept files are present.")
        return 0

    total = sum(f.stat().st_size for f in files)
    print(f"Found {len(files)} files to delete under {root}/ ({human_size(total)}).")
    print(
        "Keeping per directory: INCAR, KPOINTS, POTCAR, POSCAR, OUTCAR, OSZICAR, "
        "*.sh, *.sl, vasp-*.out"
    )

    if dry_run:
        for f in files:
            print(f"[dry-run] rm {f}  ({human_size(f.stat().st_size)})")
        print(f"[dry-run] would free ~{human_size(total)}.")
        return 0

    if not yes:
        reply = (
            input(f"Delete these {len(files)} files ({human_size(total)})? [y/N] ")
            .strip()
            .lower()
        )
        if reply not in ("y", "yes"):
            print("Aborted.")
            return 0

    deleted = 0
    freed = 0
    progress = tqdm(files, desc="Deleting", unit="file")
    for f in progress:
        progress.set_postfix_str(str(f))
        try:
            size = f.stat().st_size
            f.unlink()
            deleted += 1
            freed += size
        except OSError as exc:
            progress.write(f"FAILED to delete {f}: {exc}")
    progress.close()

    print(f"Deleted {deleted}/{len(files)} files, freed ~{human_size(freed)}.")
    return deleted
