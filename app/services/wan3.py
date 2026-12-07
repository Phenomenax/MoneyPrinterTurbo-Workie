"""Bailian Wan3 asynchronous video generation, without paid-submit retries."""

from __future__ import annotations

import math
import os
import threading
import time
import uuid
from time import perf_counter as _perf_counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus, urlsplit

import requests
from loguru import logger

from app.config import config
from app.models.schema import MaterialInfo, VideoAspect
from app.services import generation_progress
from app.services import wan3_coordinator as coordinator
from app.services.video_run_config import DEFAULT_CONCURRENCY, MAX_CONCURRENCY, WAN3
from app.utils.request_logging import trace_http_call

_REAL_REQUESTS_GET = requests.get
_REAL_REQUESTS_POST = requests.post
_HTTP_LOCAL = threading.local()


def _http_session() -> requests.Session:
    session = getattr(_HTTP_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        _HTTP_LOCAL.session = session
    return session


def _http_get():
    return _http_session().get if requests.get is _REAL_REQUESTS_GET else requests.get


def _http_post():
    return _http_session().post if requests.post is _REAL_REQUESTS_POST else requests.post


DEFAULT_MODEL_NAME = "wan3.0-video"
MIN_CLIP_SECONDS = 2
MAX_CLIP_SECONDS = 30
DEFAULT_POLL_INTERVAL_SECONDS = 5.0
DEFAULT_RUN_TIMEOUT_SECONDS = 1800.0
MAX_POLL_RETRIES = 5
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class Wan3Error(RuntimeError):
    """A Wan3 configuration, rejected request, or completed-task failure."""

    def __init__(self, message: str, task_id: str = ""):
        super().__init__(message)
        self.task_id = task_id


class Wan3UnconfirmedTaskError(Wan3Error):
    """A paid job may exist remotely and must not be submitted again."""


class Wan3DownloadError(Wan3Error):
    """A paid output could not be downloaded or validated locally."""


def get_concurrency(run_config=None) -> int:
    if run_config is not None:
        return run_config.concurrency
    default = DEFAULT_CONCURRENCY[WAN3]
    value = config.app.get("wan3_concurrency", default)
    if isinstance(value, bool):
        return default
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError, OverflowError):
        return default
    return min(parsed, MAX_CONCURRENCY) if parsed >= 1 else default


def get_api_key(settings: Mapping[str, Any] | None = None) -> str:
    settings = config.app if settings is None else settings
    return (
        os.getenv("MPT_WAN3_API_KEY", "").strip()
        or os.getenv("DASHSCOPE_API_KEY", "").strip()
        or str(settings.get("wan3_api_key", "") or "").strip()
    )


def _setting(name: str, default: str = "", settings: Mapping[str, Any] | None = None) -> str:
    settings = config.app if settings is None else settings
    return (
        os.getenv(f"MPT_{name.upper()}", "").strip()
        or str(settings.get(name, "") or "").strip()
        or default
    )


def _base_url(settings: Mapping[str, Any] | None = None) -> str:
    value = _setting("wan3_base_url", settings=settings).rstrip("/")
    try:
        parts = urlsplit(value)
        valid = (
            parts.scheme in {"http", "https"}
            and parts.hostname
            and parts.username is None
            and parts.password is None
            and not parts.query
            and not parts.fragment
        )
    except ValueError:
        valid = False
    if not valid:
        raise Wan3Error(
            "Wan3 requires wan3_base_url (or MPT_WAN3_BASE_URL) as the "
            "absolute HTTP(S) base URL for your Bailian workspace and region"
        )
    prefix = parts.path.rstrip("/")
    if prefix.endswith("/compatible-mode/v1"):
        raise Wan3Error(
            "wan3_base_url must use the native DashScope video API, not "
            "/compatible-mode/v1; use the same regional host or its /api/v1 base"
        )
    if prefix.endswith("/api/v1"):
        prefix = prefix[:-len("/api/v1")]
    return value[:len(value) - len(parts.path)] + prefix if parts.path else value


def validate_config(settings: Mapping[str, Any] | None = None) -> None:
    if not get_api_key(settings):
        raise Wan3Error(
            "Wan3 requires MPT_WAN3_API_KEY, DASHSCOPE_API_KEY, or wan3_api_key"
        )
    _base_url(settings)
    _resolution(settings)


def _resolution(settings: Mapping[str, Any] | None = None) -> str:
    value = _setting("wan3_resolution", "1080P", settings).upper()
    if value not in {"480P", "720P", "1080P"}:
        raise Wan3Error("wan3_resolution must be 480P, 720P, or 1080P")
    return value


def _tls_verify(run_config=None) -> bool:
    if run_config is not None:
        return True if run_config.tls_verify is None else run_config.tls_verify
    value = config.app.get("tls_verify", True)
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off", ""}
    return bool(value)


def _proxies(run_config=None):
    return config.proxy if run_config is None else run_config.proxy_map() or {}


def _bounded_float(name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(config.app.get(name, default))
    except (TypeError, ValueError, OverflowError):
        return default
    return min(max(value, minimum), maximum) if math.isfinite(value) else default


def _redact(value: Any, api_key: str, run_config=None) -> str:
    text = str(value or "")
    for secret in [api_key, *_proxies(run_config).values()]:
        if secret:
            text = text.replace(str(secret), "***")
            text = text.replace(quote_plus(str(secret)), "***")
    return text[:500]


def _status_code(response: Any) -> int:
    try:
        return int(response.status_code)
    except (TypeError, ValueError, AttributeError):
        return 0


def _response_error(body: Any, api_key: str, run_config=None) -> str:
    if not isinstance(body, dict):
        return "unreadable provider response"
    output = body.get("output")
    output = output if isinstance(output, dict) else {}
    return _redact(
        ": ".join(str(value) for value in (
            output.get("code") or body.get("code"),
            output.get("message") or body.get("message"),
        ) if value), api_key, run_config,
    ) or "provider did not return error details"


def generate_videos(
    search_term: str,
    minimum_duration: int = 5,
    video_aspect: VideoAspect = VideoAspect.portrait,
    *,
    on_task_created: Callable[[str], None] | None = None,
    before_submit: Callable[[], None] | None = None,
    stop_event=None,
    run_config=None,
    reference_media: Sequence[Mapping[str, str]] | None = None,
) -> list[MaterialInfo]:
    """Submit one clip (silent by default), save its ID, then poll the same task.

    ``run_config`` is the task's frozen environment selection; when present,
    neither environment variables nor ``config.app`` are read again.
    """
    if run_config is None:
        validate_config()
    term = str(search_term or "").strip()
    if not term:
        raise Wan3Error("Wan3 visual prompt must not be empty")
    try:
        aspect = VideoAspect(video_aspect)
    except (TypeError, ValueError) as exc:
        raise Wan3Error("Wan3 video aspect is invalid") from exc
    if (
        isinstance(minimum_duration, bool)
        or not isinstance(minimum_duration, int)
        or not MIN_CLIP_SECONDS <= minimum_duration <= MAX_CLIP_SECONDS
    ):
        raise Wan3Error("Wan3 clip duration must be an integer from 2 to 30 seconds")

    if run_config is None:
        api_key, base_url = get_api_key(), _base_url()
        model, resolution = _setting("wan3_model_name", DEFAULT_MODEL_NAME), _resolution()
    else:
        api_key, base_url = run_config.api_key, run_config.endpoint
        model, resolution = run_config.model, run_config.resolution
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-DashScope-Async": "enable",
    }
    media_items = [dict(item) for item in (reference_media or ())]
    if any(str(item.get("url") or "").startswith("oss://") for item in media_items):
        headers["X-DashScope-OssResourceResolve"] = "enable"
    payload = video_payload(model, resolution, aspect, term, minimum_duration,
                            bool(run_config is not None and run_config.generate_audio),
                            media=media_items or None)
    slot_started = _perf_counter()
    try:
        slot = coordinator.acquire_slot(
            base_url=base_url,
            probe=lambda remote_id: _probe_terminal(remote_id, base_url, headers, run_config),
            stop_event=stop_event,
        )
    except coordinator.CoordinationError as exc:
        logger.warning(
            "pipeline timing: stage=slot_wait, provider=wan3, result=failed, elapsed_s={:.3f}",
            _perf_counter() - slot_started,
        )
        raise Wan3UnconfirmedTaskError(str(exc)) from exc
    logger.info(
        "pipeline timing: stage=slot_wait, provider=wan3, result=ok, elapsed_s={:.3f}",
        _perf_counter() - slot_started,
    )
    try:
        return _submit_and_wait(slot, payload, base_url, headers, api_key,
                                minimum_duration, term, on_task_created, stop_event,
                                run_config,
                                **({
                                    "before_submit": before_submit
                                } if before_submit is not None else {}))
    finally:
        # Uncertainty and known running IDs stay on disk after the owner exits.
        try:
            if slot.record.get("phase") == "reserved":
                slot.complete()
        finally:
            slot.close()


def video_payload(model, resolution, aspect, prompt, seconds, audio, *, media=None):
    input_payload: dict[str, Any] = {"prompt": prompt}
    if media:
        input_payload["media"] = [dict(item) for item in media]
    return {"model": model, "input": input_payload,
            "parameters": {"resolution": resolution, "ratio": aspect.value,
                           "duration": seconds, "audio": audio}}


def upload_temporary_file(
    file_path: str | Path,
    *,
    run_config=None,
) -> str:
    """Upload a local media file to Bailian temporary OSS storage and return its oss:// URL."""
    target = Path(file_path)
    if not target.is_file():
        raise Wan3Error(f"Wan3 temporary upload file does not exist: {target.name}")
    if run_config is None:
        validate_config()
        api_key, base_url = get_api_key(), _base_url()
        model = _setting("wan3_model_name", DEFAULT_MODEL_NAME)
    else:
        api_key, base_url = run_config.api_key, run_config.endpoint
        model = run_config.model

    policy_headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        policy_response = trace_http_call(
            "GET",
            _http_get(),
            f"{base_url}/api/v1/uploads",
            headers=policy_headers,
            params={"action": "getPolicy", "model": model},
            proxies=_proxies(run_config),
            verify=_tls_verify(run_config),
            timeout=(30, 60),
            allow_redirects=False,
        )
    except Exception as exc:
        raise Wan3Error(
            f"Wan3 upload policy request failed: error={type(exc).__name__}, "
            f"detail={_redact(exc, api_key, run_config)}"
        ) from exc

    policy_status = _status_code(policy_response)
    if not 200 <= policy_status < 300:
        try:
            error_body = policy_response.json()
        except Exception:
            error_body = {}
        raise Wan3Error(
            f"Wan3 upload policy rejected: HTTP {policy_status}, "
            f"{_response_error(error_body, api_key, run_config)}"
        )
    try:
        policy_data = (policy_response.json() or {}).get("data")
    except Exception as exc:
        raise Wan3Error("Wan3 upload policy returned unreadable JSON") from exc
    if not isinstance(policy_data, dict):
        raise Wan3Error("Wan3 upload policy response is missing data")

    required_fields = (
        "upload_host",
        "upload_dir",
        "oss_access_key_id",
        "signature",
        "policy",
        "x_oss_object_acl",
        "x_oss_forbid_overwrite",
    )
    missing = [field for field in required_fields if not str(policy_data.get(field) or "").strip()]
    if missing:
        raise Wan3Error(f"Wan3 upload policy is missing fields: {', '.join(missing)}")

    upload_host = str(policy_data["upload_host"]).strip()
    try:
        parsed_host = urlsplit(upload_host)
        valid_host = (
            parsed_host.scheme in {"http", "https"}
            and bool(parsed_host.hostname)
            and parsed_host.username is None
            and parsed_host.password is None
        )
    except ValueError:
        valid_host = False
    if not valid_host:
        raise Wan3Error("Wan3 upload policy returned an invalid upload host")

    file_name = target.name
    upload_dir = str(policy_data["upload_dir"]).strip().strip("/")
    object_key = f"{upload_dir}/{uuid.uuid4().hex[:8]}-{file_name}"
    try:
        with target.open("rb") as stream:
            files = {
                "OSSAccessKeyId": (None, str(policy_data["oss_access_key_id"])),
                "Signature": (None, str(policy_data["signature"])),
                "policy": (None, str(policy_data["policy"])),
                "x-oss-object-acl": (None, str(policy_data["x_oss_object_acl"])),
                "x-oss-forbid-overwrite": (None, str(policy_data["x_oss_forbid_overwrite"])),
                "key": (None, object_key),
                "success_action_status": (None, "200"),
                "file": (file_name, stream),
            }
            upload_response = trace_http_call(
                "POST",
                _http_post(),
                upload_host,
                files=files,
                proxies=_proxies(run_config),
                verify=_tls_verify(run_config),
                timeout=(30, 120),
                allow_redirects=False,
            )
    except Exception as exc:
        raise Wan3Error(
            f"Wan3 temporary file upload failed: error={type(exc).__name__}, "
            f"detail={_redact(exc, api_key, run_config)}"
        ) from exc

    upload_status = _status_code(upload_response)
    if not 200 <= upload_status < 300:
        raise Wan3Error(f"Wan3 temporary file upload rejected: HTTP {upload_status}")
    return f"oss://{object_key}"


def _submit_and_wait(slot, payload, base_url, headers, api_key,
                     minimum_duration, term, on_task_created, stop_event,
                     run_config=None, before_submit=None):
    generation_progress.submitting("wan3")
    submit_started = _perf_counter()
    with slot.submission(stop_event, before_submit=before_submit):
        try:
            response = trace_http_call(
                "POST", _http_post(),
                f"{base_url}/api/v1/services/aigc/video-generation/video-synthesis",
                headers=headers, json=payload, proxies=_proxies(run_config),
                verify=_tls_verify(run_config), timeout=(30, 60), allow_redirects=False,
            )
        except Exception as exc:
            logger.warning(
                "pipeline timing: stage=submit, provider=wan3, result=failed, elapsed_s={:.3f}",
                _perf_counter() - submit_started,
            )
            raise Wan3UnconfirmedTaskError(
                "Wan3 submission returned no response; a paid task may exist remotely: "
                f"error={type(exc).__name__}, detail={_redact(exc, api_key, run_config)}"
            ) from exc
    submit_elapsed = _perf_counter() - submit_started

    status = _status_code(response)
    if 300 <= status < 400 or status >= 500 or status == 0:
        raise Wan3UnconfirmedTaskError(
            f"Wan3 submission returned HTTP {status}; a paid task may exist remotely"
        )
    try:
        body = response.json()
    except Exception as exc:
        error_type = Wan3UnconfirmedTaskError if 200 <= status < 300 else Wan3Error
        if error_type is Wan3Error:
            slot.complete()
        raise error_type(f"Wan3 submission returned unreadable JSON: HTTP {status}") from exc
    if not 200 <= status < 300:
        slot.complete()
        raise Wan3Error(
            f"Wan3 submission rejected: HTTP {status}, {_response_error(body, api_key, run_config)}"
        )
    output = body.get("output") if isinstance(body, dict) else None
    task_id = str(output.get("task_id") or "").strip() if isinstance(output, dict) else ""
    if not task_id:
        raise Wan3UnconfirmedTaskError(
            "Wan3 accepted the submission without returning a task ID"
        )
    try:
        slot.save("submitted", task_id=task_id)
    except Exception as exc:
        raise Wan3UnconfirmedTaskError(
            f"Wan3 coordination record could not be saved: id={task_id}", task_id=task_id,
        ) from exc
    logger.info(f"Wan3 video task created: id={task_id}")
    logger.info(
        "pipeline timing: stage=submit, provider=wan3, remote_id={}, result=ok, elapsed_s={:.3f}",
        task_id,
        submit_elapsed,
    )
    if on_task_created is not None:
        try:
            on_task_created(task_id)
        except Exception as exc:
            raise Wan3UnconfirmedTaskError(
                f"Wan3 task was submitted but its recovery record could not be saved: id={task_id}",
                task_id=task_id,
            ) from exc

    task = _wait_for_task(task_id=task_id, base_url=base_url, headers=headers,
                          api_key=api_key, on_terminal=slot.complete, run_config=run_config)
    video_url = task["output"].get("video_url")
    try:
        parsed = urlsplit(video_url) if isinstance(video_url, str) else None
        valid_url = parsed and parsed.scheme in {"http", "https"} and parsed.hostname and parsed.username is None and parsed.password is None
    except ValueError:
        valid_url = False
    if not valid_url:
        raise Wan3Error(f"Wan3 completed without a downloadable video: id={task_id}", task_id=task_id)
    usage = task.get("usage")
    duration = usage.get("output_video_duration") if isinstance(usage, dict) else None
    try:
        measured_duration = float(duration)
        if not math.isfinite(measured_duration) or measured_duration <= 0:
            raise ValueError("invalid duration")
    except (TypeError, ValueError, OverflowError):
        measured_duration = float(minimum_duration)
    return [MaterialInfo(
        provider="wan3", url=video_url, duration=math.ceil(measured_duration),
        source_info={
            "provider": "wan3", "search_term": term, "asset_id": task_id,
            "rendition": {"id": task_id},
        },
    )]


def recover_video(task_id, prompt, seconds, run_config):
    """Query the original paid task; this function never submits a POST."""
    headers = {"Authorization": f"Bearer {run_config.api_key}", "Content-Type": "application/json"}
    task = _wait_for_task(task_id=task_id, base_url=run_config.endpoint, headers=headers,
                          api_key=run_config.api_key, run_config=run_config)
    url = task["output"].get("video_url")
    if not isinstance(url, str) or urlsplit(url).scheme not in {"http", "https"}:
        raise Wan3DownloadError("original task has no downloadable result", task_id=task_id)
    return MaterialInfo(provider="wan3", url=url, duration=seconds,
                        source_info={"provider": "wan3", "search_term": prompt, "asset_id": task_id})


def _probe_terminal(task_id, base_url, headers, run_config=None):
    """Read-only recovery of an orphan; never resubmit or assume a timeout ended it."""
    response = trace_http_call(
        "GET", _http_get(), f"{base_url}/api/v1/tasks/{quote(task_id, safe='')}",
        headers=headers, proxies=_proxies(run_config), verify=_tls_verify(run_config),
        timeout=(10, 10), allow_redirects=False,
    )
    if not 200 <= _status_code(response) < 300:
        raise Wan3UnconfirmedTaskError(f"Wan3 recovery status unknown: id={task_id}", task_id=task_id)
    body = response.json()
    output = body.get("output") if isinstance(body, dict) else None
    status = str(output.get("task_status") or "").strip().upper() if isinstance(output, dict) else ""
    if status in coordinator.TERMINAL_STATES:
        return True
    if status in {"PENDING", "RUNNING"}:
        return False
    raise Wan3UnconfirmedTaskError(
        f"Wan3 recovery returned an unknown task status: id={task_id}", task_id=task_id,
    )


def _wait_for_task(*, task_id: str, base_url: str, headers: dict[str, str], api_key: str,
                   on_terminal=None, run_config=None) -> dict[str, Any]:
    if run_config is not None:
        run_timeout = run_config.run_timeout if run_config.run_timeout is not None else DEFAULT_RUN_TIMEOUT_SECONDS
    else:
        run_timeout = _bounded_float("wan3_run_timeout", DEFAULT_RUN_TIMEOUT_SECONDS, 1.0, 7200.0)
    if run_config is not None:
        interval = run_config.poll_interval if run_config.poll_interval is not None else DEFAULT_POLL_INTERVAL_SECONDS
    else:
        interval = _bounded_float("wan3_poll_interval", DEFAULT_POLL_INTERVAL_SECONDS, 0.5, 60.0)
    wait_started = time.monotonic()
    deadline = wait_started + run_timeout
    task_url = f"{base_url}/api/v1/tasks/{quote(task_id, safe='')}"
    failures = 0
    observed_state: str | None = None
    perf_started = _perf_counter()
    state_started = perf_started
    queue_elapsed = 0.0
    generate_elapsed = 0.0

    def _record_state_transition(next_state: str | None) -> None:
        nonlocal observed_state, state_started, queue_elapsed, generate_elapsed
        now = _perf_counter()
        if observed_state == "PENDING":
            queue_elapsed += now - state_started
        elif observed_state == "RUNNING":
            generate_elapsed += now - state_started
        observed_state = next_state
        state_started = now

    generation_progress.remote("wan3", task_id)
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _record_state_transition(None)
            logger.warning(
                "pipeline timing: stage=cloud_wait, provider=wan3, remote_id={}, result=timeout, "
                "queue_s={:.3f}, generate_s={:.3f}, elapsed_s={:.3f}",
                task_id,
                queue_elapsed,
                generate_elapsed,
                _perf_counter() - perf_started,
            )
            raise Wan3UnconfirmedTaskError(f"Wan3 local wait timed out; remote task may still be running: id={task_id}", task_id=task_id)
        phase_timeout = max(min(remaining / 2.0, 30.0), 0.001)
        try:
            response = trace_http_call(
                "GET", _http_get(), task_url, headers=headers,
                proxies=_proxies(run_config), verify=_tls_verify(run_config),
                timeout=(phase_timeout, phase_timeout), allow_redirects=False,
            )
            status_code = _status_code(response)
            if status_code in RETRYABLE_STATUS_CODES:
                raise requests.exceptions.HTTPError(f"HTTP {status_code}", response=response)
            if not 200 <= status_code < 300:
                raise Wan3UnconfirmedTaskError(f"Wan3 task status is unknown: id={task_id}, HTTP {status_code}", task_id=task_id)
            body = response.json()
            output = body.get("output") if isinstance(body, dict) else None
            if not isinstance(output, dict):
                raise Wan3UnconfirmedTaskError(f"Wan3 task status response is malformed: id={task_id}", task_id=task_id)
        except Wan3UnconfirmedTaskError:
            raise
        except Exception as exc:
            retryable = isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.Timeout, requests.exceptions.ChunkedEncodingError))
            response = getattr(exc, "response", None)
            retryable = retryable or (response is not None and _status_code(response) in RETRYABLE_STATUS_CODES)
            failures += 1
            remaining = deadline - time.monotonic()
            if not retryable or failures > MAX_POLL_RETRIES or remaining <= 0:
                raise Wan3UnconfirmedTaskError(
                    f"Wan3 polling failed; remote task may still be running: id={task_id}, error={type(exc).__name__}, detail={_redact(exc, api_key, run_config)}",
                    task_id=task_id,
                ) from exc
            generation_progress.remote("wan3", task_id, retrying=True)
            time.sleep(min(float(failures), remaining))
            continue
        failures = 0
        status = str(output.get("task_status") or "").strip().upper()
        if status != observed_state:
            _record_state_transition(status if status in {"PENDING", "RUNNING"} else None)
        generation_progress.remote("wan3", task_id, status)
        if status in coordinator.TERMINAL_STATES and on_terminal is not None:
            on_terminal()
        if status == "SUCCEEDED":
            logger.info(
                "pipeline timing: stage=cloud_wait, provider=wan3, remote_id={}, result=succeeded, "
                "queue_s={:.3f}, generate_s={:.3f}, elapsed_s={:.3f}",
                task_id,
                queue_elapsed,
                generate_elapsed,
                _perf_counter() - perf_started,
            )
            return body
        if status in {"FAILED", "CANCELED", "CANCELLED"}:
            logger.warning(
                "pipeline timing: stage=cloud_wait, provider=wan3, remote_id={}, result={}, "
                "queue_s={:.3f}, generate_s={:.3f}, elapsed_s={:.3f}",
                task_id,
                status.lower(),
                queue_elapsed,
                generate_elapsed,
                _perf_counter() - perf_started,
            )
            raise Wan3Error(f"Wan3 task failed: id={task_id}, status={status}, {_response_error(body, api_key, run_config)}", task_id=task_id)
        if status not in {"PENDING", "RUNNING"}:
            raise Wan3UnconfirmedTaskError(f"Wan3 returned an unknown task status: id={task_id}, status={status!r}", task_id=task_id)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise Wan3UnconfirmedTaskError(f"Wan3 local wait timed out; remote task may still be running: id={task_id}", task_id=task_id)
        time.sleep(min(interval, remaining))
