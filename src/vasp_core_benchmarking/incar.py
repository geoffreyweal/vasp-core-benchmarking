"""Read and set tags in a VASP INCAR.

An INCAR line holds ``TAG = value`` statements. Several can share a line,
separated by ``;``, and ``!`` or ``#`` starts a comment that runs to the end of
the line. Tag names are not case-sensitive.
"""

from __future__ import annotations


def _split_comment(line: str) -> tuple[str, str]:
    """Split a line into its statements and its comment (from ``!`` or ``#``)."""
    cut = len(line)
    for char in "!#":
        index = line.find(char)
        if index != -1:
            cut = min(cut, index)
    return line[:cut], line[cut:]


def _tag_of(statement: str) -> str | None:
    """The upper-case tag a ``TAG = value`` statement sets, or None."""
    if "=" not in statement:
        return None
    return statement.split("=", 1)[0].strip().upper()


def get_tag(text: str, tag: str) -> str | None:
    """The value given for ``tag`` (first occurrence), or None if it is not set."""
    tag = tag.upper()
    for line in text.splitlines():
        code, _comment = _split_comment(line)
        for statement in code.split(";"):
            if _tag_of(statement) == tag:
                return statement.split("=", 1)[1].strip()
    return None


def get_kpar(text: str) -> int:
    """The INCAR's KPAR (k-point groups); VASP's default of 1 when it is not set."""
    raw = get_tag(text, "KPAR")
    if raw is None or not raw:
        return 1
    try:
        value = int(raw.split()[0])
    except ValueError:
        raise ValueError(f"INCAR: KPAR = {raw!r} is not a whole number") from None
    if value < 1:
        raise ValueError(f"INCAR: KPAR must be at least 1, got {value}")
    return value


def remove_tags(text: str, tags: tuple[str, ...]) -> tuple[str, list[str]]:
    """Delete every statement that sets one of ``tags``.

    A line left with no statements is dropped along with its comment; other
    lines are kept as they are. Returns the new text and the statements that were
    deleted (e.g. ``["NCORE = 20", "NPAR = 4"]``). With nothing deleted, the
    text is returned unchanged.
    """
    drop = {t.upper() for t in tags}
    kept_lines: list[str] = []
    deleted: list[str] = []
    for line in text.splitlines():
        code, line_comment = _split_comment(line)
        statements = code.split(";")
        keep = [s for s in statements if _tag_of(s) not in drop]
        if len(keep) == len(statements):
            kept_lines.append(line)
            continue
        deleted += [s.strip() for s in statements if _tag_of(s) in drop]
        rest = ";".join(keep).strip()
        if rest.strip(" ;"):
            kept_lines.append(f"{rest} {line_comment}".rstrip())
    if not deleted:
        return text, []
    return "\n".join(kept_lines) + "\n", deleted


def set_tag(
    text: str,
    tag: str,
    value: int | str,
    *,
    remove: tuple[str, ...] = (),
    comment: str | None = None,
) -> tuple[str, list[str]]:
    """Set ``tag = value``, first deleting every existing ``tag`` and ``remove`` tag.

    The new statement goes on its own line at the end of the file (see
    :func:`remove_tags` for how the old ones are deleted). Returns the new text
    and the statements that were deleted.
    """
    text, deleted = remove_tags(text, (tag, *remove))
    new_line = f"{tag.upper()} = {value}"
    if comment:
        new_line += f"   ! {comment}"
    body = text.rstrip("\n")
    return (body + "\n" if body else "") + new_line + "\n", deleted
