"""Optional CLI progress snapshots; never participates in generation decisions."""

import json
import logging
import math
import os
import re
import threading
import time
from datetime import datetime, timezone
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

ACTIVITY_PHASES = frozenset({
    "extracting_reference", "submitting", "remote_queued", "generating",
    "checking", "generated", "downloading", "verifying",
})
PIPELINES = frozenset({"native", "native_subtitled", "tts"})
_IDENTIFIER = re.compile(r"^[\w.:-]{1,200}$")


def public_activity(activity):
    """Whitelist display fields; drop URLs, provider text and malformed values."""
    if (not isinstance(activity, dict) or not isinstance(activity.get("phase"), str)
            or activity["phase"] not in ACTIVITY_PHASES):
        return None
    result = {"phase": activity["phase"]}
    for key in ("provider", "remote_id"):
        value = activity.get(key)
        if isinstance(value, str) and _IDENTIFIER.fullmatch(value):
            result[key] = value
    confirmed = activity.get("confirmed_at")
    if type(confirmed) in (int, float) and math.isfinite(confirmed) and confirmed >= 0:
        result["confirmed_at"] = confirmed
    if isinstance(activity.get("retrying"), bool):
        result["retrying"] = activity["retrying"]
    for key in ("downloaded_bytes", "total_bytes"):
        value = activity.get(key)
        if type(value) is int and value >= 0:
            result[key] = value
    return result


def _format_phase_started_at(value):
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()
    if isinstance(value, str) and value.strip():
        try:
            datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        return value.strip()
    return None


class TaskProgress:
    def __init__(self, path, task_id, state, interval=1.0):
        self.path = Path(path)
        self.task_id = task_id
        self.state = state
        self.interval = interval
        self._stop = threading.Event()
        self._warned = False
        self._last_phase_key = None
        self._last_activity_phase_started = None
        self._phase_started_at = None
        self._last_written_snapshot = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def finish(self, succeeded):
        self._succeeded = succeeded
        self._stop.set()
        # State backends (including Redis) may block. Advisory progress must not
        # hold up the CLI result, and only this worker may write snapshots.
        self._thread.join(timeout=1.0)
        if self._thread.is_alive():
            logging.getLogger(__name__).warning("Progress export is busy; returning the CLI result")

    def _run(self):
        while not self._stop.is_set():
            self._write()
            self._stop.wait(self.interval)
        self._write("generated" if self._succeeded else "failed")

    def _resolve_phase_started_at(self, stage, clips_completed, raw_activity, activity, now_iso):
        raw_phase = (
            raw_activity.get("phase")
            if isinstance(raw_activity, dict) and isinstance(raw_activity.get("phase"), str)
            else None
        )
        raw_phase_started = (
            _format_phase_started_at(raw_activity.get("phase_started_at"))
            if isinstance(raw_activity, dict)
            else None
        )
        phase_key = (stage, clips_completed, activity["phase"] if activity else raw_phase)
        same_stage = self._last_phase_key is not None and self._last_phase_key[0] == stage
        if raw_phase_started is not None and (
            raw_phase_started != self._last_activity_phase_started
            or self._last_phase_key is None
            or same_stage
        ):
            self._phase_started_at = raw_phase_started
            self._last_activity_phase_started = raw_phase_started
        elif phase_key != self._last_phase_key or self._phase_started_at is None:
            self._phase_started_at = now_iso
        self._last_phase_key = phase_key
        return self._phase_started_at

    def _write(self, status=None):
        temp = None
        try:
            task = self.state.get_task(self.task_id) or {}
            reused = task.get("clips_reused")
            clips_reused = reused if type(reused) is int and reused >= 0 else None
            pipeline = task.get("pipeline")
            stage = task.get("stage", "script")
            clips_completed = task.get("clips_completed")
            raw_activity = task.get("generation_activity")
            activity = public_activity(raw_activity)
            now_iso = datetime.now(timezone.utc).isoformat()
            phase_started_at = self._resolve_phase_started_at(
                stage, clips_completed, raw_activity, activity, now_iso
            )
            snapshot = {
                "version": 1,
                "task_id": self.task_id,
                "status": status or ("failed" if task.get("state") == -1 else "running"),
                "stage": stage,
                "percent": max(0, min(100, int(task.get("progress", 0)))),
                "clips_completed": clips_completed,
                "clips_total": task.get("clips_total"),
                "clips_reused": clips_reused,
                "pipeline": pipeline if pipeline in PIPELINES else None,
                "generation_activity": activity,
                "phase_started_at": phase_started_at,
            }
            if status is None and snapshot == self._last_written_snapshot:
                return
            payload = {**snapshot, "updated_at": now_iso}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_name(f".{self.path.name}.{os.getpid()}.{uuid4().hex}.tmp")
            temp.write_text(json.dumps(payload), encoding="utf-8")
            for attempt in range(5):
                try:
                    temp.replace(self.path)
                    self._last_written_snapshot = snapshot
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.02)
        except Exception as exc:
            if not self._warned:
                logging.getLogger(__name__).warning("Progress export unavailable: %s", type(exc).__name__)
                self._warned = True
        finally:
            if temp is not None:
                with suppress(OSError):
                    temp.unlink(missing_ok=True)
