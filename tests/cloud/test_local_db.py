"""The embedded database's lock file can outlive it (power cut, forced restart); Windows then reuses its process id."""

import os

from home_guard_project.cloud import local_db


def _lock(pgdata, pid):
    path = pgdata / "postmaster.pid"
    path.write_text(f"{pid}\n{pgdata}\n1791315824\n58516\n\n127.0.0.1\n\nready\n")
    return path


def test_lock_whose_pid_now_belongs_to_another_program_is_set_aside(tmp_path):
    lock = _lock(tmp_path, os.getpid())  # alive, but it is this Python, not Postgres
    assert local_db.discard_stale_lock(tmp_path) is True
    assert not lock.exists()
    assert (tmp_path / "postmaster.pid.stale").exists()


def test_lock_of_a_running_postgres_is_kept(tmp_path, monkeypatch):
    lock = _lock(tmp_path, os.getpid())
    monkeypatch.setattr(local_db, "_process_name", lambda pid: "postgres.exe")
    assert local_db.discard_stale_lock(tmp_path) is False
    assert lock.exists()


def test_lock_is_kept_when_the_process_cannot_be_read(tmp_path, monkeypatch):
    lock = _lock(tmp_path, os.getpid())

    def denied(pid):
        raise local_db.psutil.AccessDenied(pid)

    monkeypatch.setattr(local_db.psutil, "Process", denied)
    assert local_db.discard_stale_lock(tmp_path) is False
    assert lock.exists()


def test_no_lock_file_is_fine(tmp_path):
    assert local_db.discard_stale_lock(tmp_path) is False
