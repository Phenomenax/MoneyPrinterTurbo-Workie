"""验证长任务可观测性、跨线程隔离和 HTTP 轮询边界。"""

import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest

from app.config import config
from app.models.schema import MaterialInfo
from app.services import generation_progress as progress
from app.services import state as sm
from app.utils import utils


@pytest.fixture
def isolated_jobs(monkeypatch):
    store = sm.MemoryState()
    monkeypatch.setattr(sm, "state", store)
    return store


@pytest.mark.parametrize("provider", ["wan3", "volcengine_seedance"])
def test_remote_status_keeps_identity_and_last_confirmation_during_retry(isolated_jobs, provider):
    isolated_jobs.update_task("job")
    with progress.task_scope("job"):
        progress.submitting(provider)
        progress.remote(provider, "paid-123", "running")
        before = isolated_jobs.get_task("job")["generation_activity"]
        progress.remote(provider, "paid-123", retrying=True)
        retry = isolated_jobs.get_task("job")["generation_activity"]
        assert retry["phase"] == "checking"
        assert retry["remote_status"] == "running"
        assert retry["confirmed_at"] == before["confirmed_at"]
        assert retry["remote_id"] == "paid-123"
        assert retry["provider"] == provider
        progress.remote(provider, "paid-123", "completed")
        progress.downloading(1024, 2048)
        progress.verifying()
    final = isolated_jobs.get_task("job")["generation_activity"]
    assert final["remote_id"] == "paid-123"
    assert final["phase"] == "verifying"
    assert final["remote_status"] == "succeeded"


def test_two_task_threads_do_not_mix_progress(isolated_jobs):
    gate = threading.Barrier(2)

    def run(task_id):
        isolated_jobs.update_task(task_id)
        with progress.task_scope(task_id):
            progress.submitting("wan3")
            gate.wait(timeout=5)
            progress.remote("wan3", task_id + "-remote", "running")

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run, ["first", "second"]))
    for task_id in ("first", "second"):
        assert isolated_jobs.get_task(task_id)["generation_activity"]["remote_id"] == task_id + "-remote"
    progress.submitting("outside-task")
    assert len(isolated_jobs.list_task_ids()) == 2


def test_progress_failure_cannot_abort_paid_work_or_recreate_deleted_task(isolated_jobs):
    with progress.task_scope("missing"):
        progress.remote("wan3", "paid-123", "running")
    assert isolated_jobs.get_task("missing") is None
    with patch.object(isolated_jobs, "patch_task", side_effect=OSError("unavailable")):
        with progress.task_scope("missing"):
            progress.remote("wan3", "paid-123", "running")


def test_progress_never_publishes_url_or_arbitrary_remote_status(isolated_jobs):
    isolated_jobs.update_task("job")
    with progress.task_scope("job"):
        progress.remote("wan3", "https://example.test/?key=secret", "secret response")
    activity = isolated_jobs.get_task("job")["generation_activity"]
    assert activity["remote_id"] == ""
    assert activity["remote_status"] == "unknown"
    assert "secret" not in str(activity)


def test_seedance_poller_publishes_real_http_retry_and_completion(isolated_jobs, monkeypatch):
    """真实本地 HTTP 查询验证 Seedance 轮询协议接入。"""
    from app.services import volcengine_seedance

    states = ["queued", "running", None, "running", "succeeded"]
    requests_seen, activities = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status = states[len(requests_seen)]
            requests_seen.append(self.path)
            self.send_response(503 if status is None else 200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": status}).encode())

        def log_message(self, *_args):
            pass

    publish = isolated_jobs.patch_task

    def record(task_id, **fields):
        activities.append(dict(fields["generation_activity"]))
        return publish(task_id, **fields)

    monkeypatch.setattr(isolated_jobs, "patch_task", record)
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f"http://127.0.0.1:{server.server_port}"
    isolated_jobs.update_task("job")
    try:
        with progress.task_scope("job"):
            progress.submitting("volcengine_seedance")
            volcengine_seedance._wait_for_task(
                tasks_url=base, task_id="paid-123", headers={}, api_key="test-key"
            )
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
    assert len(requests_seen) == 5
    assert all("paid-123" in path for path in requests_seen)
    phases = [a["phase"] for a in activities]
    assert "remote_queued" in phases
    assert "generating" in phases
    assert phases.count("checking") >= 2
    assert phases[-1] == "generated"
    assert activities[-1]["provider"] == "volcengine_seedance"


def test_parallel_real_downloads_publish_activity_from_worker_threads(isolated_jobs, monkeypatch, tmp_path):
    """并发素材下载要携带任务上下文，验证真实 HTTP 下载和 PyAV 校验。"""
    from app.services import material

    source = tmp_path / "source.mp4"
    subprocess.run(
        [
            utils.get_ffmpeg_binary(), "-y", "-v", "error", "-f", "lavfi",
            "-i", "color=c=blue:s=160x90:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source),
        ],
        check=True,
    )
    payload = source.read_bytes()
    activities = []
    publish = isolated_jobs.patch_task

    def record(task_id, **fields):
        activities.append((task_id, dict(fields["generation_activity"])))
        return publish(task_id, **fields)

    monkeypatch.setattr(isolated_jobs, "patch_task", record)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f"http://127.0.0.1:{server.server_port}"
    isolated_jobs.update_task("parallel")
    try:
        with patch.dict(config.app, {"material_concurrency": 2}):
            with progress.task_scope("parallel"):
                progress.stage("materials")
                result = material._download_materials_in_parallel(
                    [("", MaterialInfo(url=f"{base}/a.mp4")), ("", MaterialInfo(url=f"{base}/b.mp4"))],
                    str(tmp_path / "downloads"),
                )
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
    assert len(result) == 2
    assert any(a["phase"] == "downloading" for _, a in activities)
    assert any(a["phase"] == "verifying" for _, a in activities)
    assert {task_id for task_id, _ in activities} == {"parallel"}
