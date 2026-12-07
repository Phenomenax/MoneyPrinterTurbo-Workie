"""Local-disk, cross-process Wan3 admission control (no paid-submit retries).

Owner locks are ephemeral; slot records survive crashes. Only a confirmed remote
terminal state or a request known not to have been sent/rejected frees a slot.
"""

from __future__ import annotations

import errno
import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from app import paths

CAPACITY = 5
SUBMIT_INTERVAL = 0.25
TERMINAL_STATES = frozenset({"SUCCEEDED", "FAILED", "CANCELED", "CANCELLED"})
_REPLACE_RETRY_ATTEMPTS = 8
_REPLACE_RETRY_STEP = 0.02
_WINDOWS_TRANSIENT_REPLACE_ERRORS = frozenset({5, 32, 33})


class CoordinationError(RuntimeError):
    """An unresolved record needs verification before capacity can be reused."""


class SubmissionStopped(RuntimeError):
    """A sibling failed before this worker submitted a paid request."""


def check_stopped(stop_event):
    pause_file = os.environ.get("MPT_BATCH_PAUSE_FILE")
    if pause_file and Path(pause_file).exists():
        raise SubmissionStopped("local video batch was stopped by the user")
    if stop_event is not None and stop_event.is_set():
        raise SubmissionStopped("Wan3 submission stopped after another clip failed")


def atomic_json(target: Path, data) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent,
            prefix=f".{target.stem}-", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(_REPLACE_RETRY_ATTEMPTS + 1):
            try:
                os.replace(temporary, target)
                temporary = None
                break
            except OSError as exc:
                if (
                    os.name != "nt"
                    or attempt >= _REPLACE_RETRY_ATTEMPTS
                    or not (
                        isinstance(exc, PermissionError)
                        or getattr(exc, "winerror", None)
                        in _WINDOWS_TRANSIENT_REPLACE_ERRORS
                    )
                ):
                    raise
                time.sleep(_REPLACE_RETRY_STEP * (attempt + 1))
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


class FileLock:
    """Separate open handles lock threads as well as processes on local disks."""

    def __init__(self, target: Path):
        self.handle = target.open("a+b")
        # msvcrt locks a byte range, including on a freshly created file.
        if os.name == "nt" and target.stat().st_size == 0:
            self.handle.write(b"\0")
            self.handle.flush()

    def acquire(self) -> bool:
        try:
            if os.name == "nt":
                import msvcrt
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise
            return False
        return True

    def close(self):
        # Closing the handle also releases the OS lock, including on Windows.
        self.handle.close()


@contextmanager
def file_lock(target: Path, stop_event=None):
    lock = FileLock(target)
    try:
        while not lock.acquire():
            check_stopped(stop_event)
            time.sleep(0.05)
        check_stopped(stop_event)
        yield
    finally:
        lock.close()


class Slot:
    def __init__(self, root: Path, index: int, owner: FileLock):
        self.root = root
        self.target = root / f"slot-{index}.json"
        self.owner = owner
        self.record = {}

    def save(self, phase: str, **fields):
        previous = dict(self.record)
        self.record.update(phase=phase, **fields)
        try:
            atomic_json(self.target, self.record)
        except Exception:
            self.record = previous
            raise

    def complete(self):
        atomic_json(self.target, None)
        self.record = {}

    def close(self):
        self.owner.close()

    @contextmanager
    def submission(self, stop_event=None, before_submit=None):
        """Hold the shared lock only through POST, never during remote polling."""
        with file_lock(self.root / "submit.lock", stop_event):
            target = self.root / "submit.json"
            try:
                last = float(json.loads(target.read_text())) if target.exists() else 0.0
            except (ValueError, TypeError, OSError):
                last = 0.0
            delay = max(0.0, SUBMIT_INTERVAL - (time.time() - last))
            if stop_event is None:
                time.sleep(delay)
            elif stop_event.wait(delay):
                check_stopped(stop_event)
            check_stopped(stop_event)
            if before_submit is not None:
                before_submit()
            # Persist uncertainty BEFORE entering requests.post. A killed process
            # cannot turn a possibly accepted request into an empty slot.
            self.save("submitting")
            atomic_json(target, time.time())
            if stop_event is not None and stop_event.is_set():
                self.complete()  # Known not to have entered POST yet.
                check_stopped(stop_event)
            # Space the next start from this POST's return too: filesystem and
            # connection scheduling must not shorten the gateway's observed gap.
            # Failure of this advisory write must not hide an accepted task ID.
            yield
            try:
                atomic_json(target, time.time())
            except OSError:
                pass


def _read_record(target, label="Wan3"):
    try:
        record = json.loads(target.read_text()) if target.exists() else None
        if record is not None and (
            not isinstance(record, dict)
            or record.get("phase") not in {"reserved", "submitting", "submitted"}
            or not isinstance(record.get("task_id"), str)
            or not isinstance(record.get("base_url"), str)
            or not isinstance(record.get("identity", ""), str)
        ):
            raise ValueError("invalid slot record")
        return record
    except (ValueError, OSError) as exc:
        raise CoordinationError(f"{label} record requires verification: {target}") from exc


def acquire_slot(*, base_url: str, probe, stop_event: threading.Event | None = None,
                 namespace: str = "wan3", identity: str | None = None,
                 label: str = "Wan3") -> Slot:
    """Reserve one of the shared slots under ``namespace``.

    With ``identity`` (an internal credential fingerprint), a record is only
    probed when it was written by the same provider, endpoint and key; any other
    record stays reserved. Records without identity keep the Wan3 base-URL rule.
    """
    root = paths.runtime_root() / ".agent-logs" / namespace
    root.mkdir(parents=True, exist_ok=True)
    while True:
        check_stopped(stop_event)
        unresolved = []
        busy_active = 0
        for index in range(CAPACITY):
            owner = FileLock(root / f"slot-{index}.lock")
            slot = Slot(root, index, owner)
            keep = False
            try:
                if not owner.acquire():
                    busy_active += 1
                    continue
                record = _read_record(slot.target, label)
                if record and record.get("phase") != "reserved":
                    remote_id = record.get("task_id")
                    recorded_identity = record.get("identity")
                    if (not remote_id or record.get("base_url") != base_url
                            or (identity is not None and recorded_identity != identity)):
                        unresolved.append(f"{slot.target}: submission requires verification")
                        continue
                    try:
                        terminal = probe(remote_id)
                    except Exception as exc:
                        unresolved.append(f"{slot.target}: status requires verification ({type(exc).__name__})")
                        continue
                    if not terminal:
                        busy_active += 1
                        continue
                check_stopped(stop_event)
                fields = {"identity": identity} if identity is not None else {}
                slot.save("reserved", base_url=base_url, pid=os.getpid(), task_id="", **fields)
                keep = True
                return slot
            finally:
                if not keep:
                    slot.close()
        if unresolved and busy_active == 0:
            raise CoordinationError(f"{label} capacity cannot be safely reclaimed; " + "; ".join(unresolved))
        if stop_event is None:
            time.sleep(0.5)
        else:
            stop_event.wait(0.5)
