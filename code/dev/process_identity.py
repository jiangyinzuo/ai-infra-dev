"""Linux process identity shared by service and controller state files."""

from pathlib import Path


def process_identity(pid: int, *, include_zombies: bool = False) -> str | None:
    """Return start time in clock ticks for a live PID, optionally including zombies."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return None
    # comm may contain whitespace, closing parentheses, and non-UTF-8 bytes.
    # After its final delimiter the fields start at state (3). Start time is field 22.
    fields = stat.rsplit(b")", 1)[1].split()
    if fields[0] == b"Z" and not include_zombies:
        return None
    return fields[19].decode("ascii")
