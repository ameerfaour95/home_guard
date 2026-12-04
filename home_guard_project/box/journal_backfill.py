"""Put the events of ``events.jsonl`` that the searchable memory dropped back into ``events_archive.jsonl``.

The memory kept 30 days until 2026-12-04, while ``events.jsonl`` holds every closed event since the box started. Run once
after the retention is longer, with the box's service stopped (both write the file):

    python -m home_guard_project.box.journal_backfill <events folder> [--rename OLD_SITE=NEW_SITE]

The old file is kept beside it (``events_archive.jsonl.bak``). Their pictures are gone; the words are back.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from typing import Any, Callable, Dict, List, Optional, Sequence

from .event_memory import build_record


def _rows(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                out.append(row)
    return out


def backfill(directory: str, rename: Optional[Dict[str, str]] = None,
             place: Callable[[str], str] = lambda camera: "") -> int:
    """How many events came back."""
    archive = os.path.join(directory, "events_archive.jsonl")
    kept = _rows(archive) if os.path.isfile(archive) else []
    have = {r.get("event_id") for r in kept}
    previous: Dict[str, Dict[str, Any]] = {}
    added = []
    for s in sorted(_rows(os.path.join(directory, "events.jsonl")), key=lambda x: float(x.get("opened") or 0)):
        if not s.get("id") or s["id"] in have or not s.get("observations"):
            continue
        camera = str(s.get("camera") or "")
        for old, new in (rename or {}).items():
            if camera.startswith(old + "_"):
                camera = new + camera[len(old):]
        record = build_record(dict(s, camera=camera), previous.get(camera), directory, place(camera))
        previous[camera] = record
        added.append(record)
        have.add(s["id"])
    if not added:
        return 0
    if os.path.isfile(archive):
        shutil.copy2(archive, archive + ".bak")
    tmp = archive + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in sorted(kept + added, key=lambda r: float(r.get("start") or 0)):
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, archive)
    return len(added)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("directory")
    p.add_argument("--rename", action="append", default=[], metavar="OLD=NEW")
    args = p.parse_args(argv)
    print(f"{backfill(args.directory, dict(x.split('=', 1) for x in args.rename))} event(s) put back")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
