"""Start the Admin Center's embedded Postgres on this laptop and print its address.

    python -m home_guard_project.cloud.local_db <data folder>

After an unclean shutdown Postgres leaves ``postmaster.pid`` behind. pgserver only checks that *some* process has the
number in it, and Windows reuses numbers: it then reports a dead database as running, and every connection times out.
"""

import sys
from pathlib import Path

import psutil


def _process_name(pid: int) -> str | None:
    """The program's name, "" when there is no such process, None when it cannot be read."""
    try:
        return psutil.Process(pid).name().lower()
    except psutil.NoSuchProcess:
        return ""
    except psutil.AccessDenied:
        return None


def discard_stale_lock(pgdata: Path) -> bool:
    """Set the lock file aside when the process it names is not Postgres. True when it did."""
    lock = Path(pgdata) / "postmaster.pid"
    try:
        pid = int(lock.read_text().splitlines()[0])
    except (FileNotFoundError, IndexError, ValueError):
        return False
    name = _process_name(pid)
    if name is None or name.startswith("postgres"):
        return False
    lock.replace(lock.with_name("postmaster.pid.stale"))
    return True


def main() -> None:
    import pgserver

    pgdata = Path(sys.argv[1])
    if discard_stale_lock(pgdata):
        print("the database was not shut down cleanly; removed its old lock file", file=sys.stderr)
    print(pgserver.get_server(str(pgdata), cleanup_mode=None).get_uri())


if __name__ == "__main__":
    main()
