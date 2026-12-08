"""Video material acquisition, pluggable video provider registry, and ordered storyboard scheduling."""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from contextvars import copy_context
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Literal
from urllib.parse import quote_plus, urlsplit, urlunsplit

import requests
from loguru import logger

from app.config import config
from app.models.schema import ImageMotion, MaterialInfo, VideoAspect, VideoConcatMode
from app.services import (
    generation_progress,
    task_artifacts,
    volcengine_seedance,
    wan3,
    wan3_coordinator,
)
from app.utils import logging_utils, utils
from app.utils.request_logging import trace_http_call

# Thread-local HTTP connection pooling that transparently respects monkeypatched requests.get in tests.
_REAL_REQUESTS_GET = requests.get
_HTTP_LOCAL = threading.local()


def _http_get():
    if requests.get is not _REAL_REQUESTS_GET:
        return requests.get
    session = getattr(_HTTP_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        _HTTP_LOCAL.session = session
    return session.get


_wan3_task_ids_lock = threading.Lock()
MAX_VIDEO_DOWNLOAD_BYTES = 512 * 1024 * 1024
_DOWNLOAD_MAX_RETRIES = 2
_DOWNLOAD_RETRY_BASE_SECONDS = 1.0
_DOWNLOAD_HEARTBEAT_SECONDS = 15.0
_BYTES_PER_MEGABYTE = 1024 * 1024
_STORYBOARD_FRAME_SECONDS = 1.0 / 30.0
SEEDANCE_LEDGER_NAME = "seedance-tasks.json"

VideoGenerationMode = Literal["t2v", "i2v", "v2v"]


@dataclass(frozen=True)
class VideoProviderSpec:
    """Declarative registration entry for a pluggable video provider (T2V / I2V / V2V)."""

    name: str
    display_name: str
    modes: frozenset[VideoGenerationMode]
    download_on_demand: Callable[..., List[str]] | None = None
    download_storyboard: Callable[..., List[str]] | None = None
    storyboard_options: Callable[[Any], dict[str, Any]] | None = None


_VIDEO_PROVIDER_REGISTRY: dict[str, VideoProviderSpec] = {}
_VIDEO_PROVIDER_REGISTRY_LOCK = threading.RLock()


def register_video_provider(
    spec: VideoProviderSpec, *, replace: bool = True
) -> VideoProviderSpec:
    """Register a video generation provider (supporting t2v, i2v, and/or v2v)."""
    key = str(spec.name or "").strip().lower()
    if not key:
        raise ValueError("video provider name must not be empty")
    with _VIDEO_PROVIDER_REGISTRY_LOCK:
        if not replace and key in _VIDEO_PROVIDER_REGISTRY:
            raise ValueError(f"video provider already registered: {key!r}")
        _VIDEO_PROVIDER_REGISTRY[key] = spec
    return spec


def unregister_video_provider(name: str) -> VideoProviderSpec | None:
    key = str(name or "").strip().lower()
    with _VIDEO_PROVIDER_REGISTRY_LOCK:
        return _VIDEO_PROVIDER_REGISTRY.pop(key, None)


def get_video_provider(name: str) -> VideoProviderSpec | None:
    key = str(name or "").strip().lower()
    with _VIDEO_PROVIDER_REGISTRY_LOCK:
        return _VIDEO_PROVIDER_REGISTRY.get(key)


def list_video_providers(
    *, mode: VideoGenerationMode | None = None
) -> tuple[VideoProviderSpec, ...]:
    with _VIDEO_PROVIDER_REGISTRY_LOCK:
        specs = tuple(_VIDEO_PROVIDER_REGISTRY.values())
    if mode is None:
        return specs
    return tuple(spec for spec in specs if mode in spec.modes)


def _safe_public_url(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = urlsplit(value.strip())
    except ValueError:
        return None
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        return None
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _creator_info(value: Any) -> dict[str, str] | None:
    if isinstance(value, str) and value.strip():
        return {"name": value.strip()}
    if not isinstance(value, dict):
        return None
    creator: dict[str, str] = {}
    name = value.get("name")
    url = _safe_public_url(value.get("url"))
    if isinstance(name, str) and name.strip():
        creator["name"] = name.strip()
    if url:
        creator["url"] = url
    return creator or None


def _material_source_record(item: MaterialInfo, local_path: str) -> dict[str, Any]:
    source = item.source_info if isinstance(item.source_info, dict) else {}
    record: dict[str, Any] = {
        "provider": str(item.provider or source.get("provider") or ""),
        "local_file": Path(local_path).name,
        "duration": int(item.duration),
    }
    search_term = source.get("search_term")
    asset_id = source.get("asset_id")
    source_page = _safe_public_url(source.get("source_page"))
    if isinstance(search_term, str) and search_term.strip():
        record["search_term"] = search_term.strip()
    if asset_id not in (None, ""):
        record["asset_id"] = str(asset_id)
    if source_page:
        record["source_page"] = source_page
    creator = _creator_info(source.get("creator"))
    if creator:
        record["creator"] = creator
    raw_rendition = source.get("rendition")
    if isinstance(raw_rendition, dict):
        rendition = {}
        for field in ("id", "width", "height"):
            value = raw_rendition.get(field)
            if value not in (None, ""):
                rendition[field] = str(value) if field == "id" else value
        if rendition:
            record["rendition"] = rendition
    return record


def _persist_material_sources(
    task_id: str,
    material_sources: list[dict[str, Any]],
) -> None:
    try:
        saved = task_artifacts.patch_script_data(
            task_id,
            material_sources=material_sources,
        )
        if saved:
            logger.info(
                f"saved material source records: task_id={task_id}, count={len(material_sources)}"
            )
    except Exception as exc:
        logger.warning(
            "failed to persist material source records: "
            f"task_id={task_id}, error={type(exc).__name__}, detail={exc}"
        )


def _get_tls_verify() -> bool:
    tls_verify = config.app.get("tls_verify", True)
    if isinstance(tls_verify, str):
        tls_verify = tls_verify.strip().lower() not in ("0", "false", "no", "off")
    if not tls_verify:
        logger.warning(
            "TLS certificate verification is disabled by config.app.tls_verify=false. "
            "Only use this in trusted proxy environments."
        )
    return bool(tls_verify)


def _redact_secret(message: str, secret: str) -> str:
    safe_message = str(message)
    if not secret:
        return safe_message
    safe_message = safe_message.replace(secret, "***")
    encoded_secret = quote_plus(secret)
    if encoded_secret != secret:
        safe_message = safe_message.replace(encoded_secret, "***")
    return safe_message


def _redact_request_error(error: Exception, *secrets: str, proxies=None) -> str:
    safe_message = str(error)
    for secret in secrets:
        safe_message = _redact_secret(safe_message, str(secret or ""))
    for proxy_url in (config.proxy if proxies is None else proxies).values():
        safe_message = _redact_secret(safe_message, str(proxy_url))
    return safe_message


def _describe_download_progress(
    downloaded_bytes: int, declared_size: int, elapsed_seconds: float
) -> str:
    downloaded_mb = downloaded_bytes / _BYTES_PER_MEGABYTE
    speed = downloaded_mb / elapsed_seconds if elapsed_seconds > 0 else 0.0
    if declared_size > 0:
        percent = min(100, round(downloaded_bytes * 100 / declared_size))
        return (
            f"{downloaded_mb:.1f} of {declared_size / _BYTES_PER_MEGABYTE:.1f} MB "
            f"({percent}%), {speed:.2f} MB/s"
        )
    return f"{downloaded_mb:.1f} MB, {speed:.2f} MB/s"


def _probe_video_with_pyav(video_path: str, *, require_decodable_frame: bool = False) -> tuple[float, int, int, float]:
    """Fast in-process PyAV metadata probe (~50x faster than MoviePy VideoFileClip)."""
    import av

    with av.open(str(video_path), options={"err_detect": "explode"}) as container:
        if not container.streams.video:
            raise ValueError(f"no video stream in {video_path}")
        stream = container.streams.video[0]
        width = int(stream.width or 0)
        height = int(stream.height or 0)
        fps = float(stream.average_rate or stream.guessed_rate or 0)

        duration = 0.0
        if stream.duration and stream.time_base:
            val = float(stream.duration * stream.time_base)
            if math.isfinite(val) and val > 0:
                duration = val
        if duration <= 0 and container.duration:
            val = float(container.duration / av.time_base)
            if math.isfinite(val) and val > 0:
                duration = val

        if require_decodable_frame or duration <= 0 or width <= 0 or height <= 0:
            decoded_any = False
            max_end = 0.0
            min_start: float | None = None
            pkt_count = 0
            stream_tb = float(stream.time_base or 0)
            for packet in container.demux(stream):
                if getattr(packet, "is_corrupt", False):
                    raise ValueError(f"corrupt video packet in {video_path}")
                if not decoded_any:
                    for frame in packet.decode():
                        if getattr(frame, "is_corrupt", False):
                            raise ValueError(f"corrupt video frame in {video_path}")
                        if frame.width > 0 and frame.height > 0:
                            width, height = frame.width, frame.height
                        decoded_any = True
                        break
                if duration > 0 and decoded_any and width > 0 and height > 0:
                    break
                if packet.size > 0:
                    pkt_count += 1
                    tb = float(packet.time_base or 0) or stream_tb
                    if packet.pts is not None and tb > 0:
                        start = float(packet.pts) * tb
                        length = float(packet.duration) * tb if packet.duration else (1.0 / (fps or 30.0))
                        if min_start is None or start < min_start:
                            min_start = start
                        if start + length > max_end:
                            max_end = start + length
            if not decoded_any:
                for frame in stream.codec_context.decode(None):
                    if frame.width > 0 and frame.height > 0:
                        width, height = frame.width, frame.height
                    decoded_any = True
                    break
            if require_decodable_frame and not decoded_any:
                raise ValueError(f"video contains no decodable frames: {video_path}")
            if duration <= 0:
                if min_start is not None and max_end > min_start:
                    duration = max_end - min_start
                elif pkt_count > 0 and fps > 0:
                    duration = pkt_count / fps

    if not math.isfinite(duration) or duration <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"generated video has no usable duration or size: {video_path}")
    return duration, width, height, fps


def _is_valid_video_file(video_path: str) -> bool:
    try:
        duration, width, height, fps = _probe_video_with_pyav(
            video_path, require_decodable_frame=True
        )
        return bool(duration > 0 and width > 0 and height > 0 and fps >= 0)
    except Exception as exc:
        logger.warning(f"invalid video file: {video_path} => {exc}")
        return False


def _measure_generated_video(video_path: str, *, audio: bool = True) -> tuple[float, int, int]:
    _ = audio  # Kept for API/test signature compatibility.
    duration, width, height, _fps = _probe_video_with_pyav(video_path)
    return duration, width, height


def _get_downloaded_video_duration(video_path: str, *, audio: bool = True) -> float:
    try:
        duration, _w, _h = _measure_generated_video(video_path, audio=audio)
    except Exception as exc:
        raise ValueError(
            f"downloaded video duration could not be measured: {video_path}"
        ) from exc
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(
            f"downloaded video duration is not positive and finite: {video_path}"
        )
    return duration


def save_video(video_url: str, save_dir: str = "", *, proxies=None, tls_verify=None) -> str:
    generation_progress.downloading()
    if not save_dir:
        save_dir = utils.storage_dir("cache_videos")
    os.makedirs(save_dir, exist_ok=True)

    url_hash = utils.md5(video_url.split("#", 1)[0])
    video_id = f"vid-{url_hash}"
    video_path = f"{save_dir}/{video_id}.mp4"

    try:
        cached_stat = os.stat(video_path)
    except FileNotFoundError:
        cached_stat = None
    if cached_stat is not None and cached_stat.st_size > 0:
        generation_progress.verifying()
        if _is_valid_video_file(video_path):
            logger.info(f"video already exists: {video_path}")
            return video_path
        logger.warning(f"discarding invalid cached video: {video_path}")
        try:
            current_stat = os.stat(video_path)
            if (
                cached_stat.st_dev,
                cached_stat.st_ino,
                cached_stat.st_size,
                cached_stat.st_mtime_ns,
            ) == (
                current_stat.st_dev,
                current_stat.st_ino,
                current_stat.st_size,
                current_stat.st_mtime_ns,
            ):
                os.remove(video_path)
        except FileNotFoundError:
            pass

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"
    }
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{video_id}-",
            suffix=".mp4",
            dir=save_dir,
            delete=False,
        ) as temp_file:
            temp_path = temp_file.name
            with trace_http_call(
                "GET",
                _http_get(),
                video_url,
                headers=headers,
                proxies=config.proxy if proxies is None else proxies,
                verify=_get_tls_verify() if tls_verify is None else tls_verify,
                timeout=(60, 240),
                stream=True,
            ) as response:
                response.raise_for_status()
                resp_headers = getattr(response, "headers", {}) or {}
                try:
                    declared_size = int(resp_headers.get("Content-Length", ""))
                except (TypeError, ValueError):
                    declared_size = 0
                if declared_size > MAX_VIDEO_DOWNLOAD_BYTES:
                    raise ValueError("video download exceeds 512 MB limit")

                downloaded_bytes = 0
                started_at = time.monotonic()
                last_report_at = started_at
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        downloaded_bytes += len(chunk)
                        if downloaded_bytes > MAX_VIDEO_DOWNLOAD_BYTES:
                            raise ValueError("video download exceeds 512 MB limit")
                        temp_file.write(chunk)
                        now = time.monotonic()
                        if now - last_report_at >= _DOWNLOAD_HEARTBEAT_SECONDS:
                            last_report_at = now
                            generation_progress.downloading(downloaded_bytes, declared_size)
                            logger.info(
                                f"downloading video {video_id}.mp4: "
                                + _describe_download_progress(
                                    downloaded_bytes, declared_size, now - started_at
                                )
                            )

        if os.path.getsize(temp_path) == 0:
            return ""
        generation_progress.verifying()
        if not _is_valid_video_file(temp_path):
            return ""
        os.replace(temp_path, video_path)
        temp_path = ""
        return video_path
    finally:
        if temp_path:
            try:
                os.remove(temp_path)
            except OSError:
                pass


def _save_generated_video_with_retry(
    video_url: str, save_dir: str, provider: str, *, network_options=None
) -> str:
    failure_detail = "empty result"
    for attempt in range(_DOWNLOAD_MAX_RETRIES + 1):
        try:
            saved_video_path = save_video(
                video_url=video_url, save_dir=save_dir, **(network_options or {})
            )
            if saved_video_path:
                return saved_video_path
            failure_detail = "empty result"
        except Exception as exc:
            proxies = None if network_options is None else network_options.get("proxies") or {}
            failure_detail = (
                f"error={type(exc).__name__}, "
                f"detail={_redact_request_error(exc, video_url, proxies=proxies)}"
            )
        if attempt >= _DOWNLOAD_MAX_RETRIES:
            break
        delay = _DOWNLOAD_RETRY_BASE_SECONDS * (attempt + 1)
        logger.warning(
            "failed to download generated video, retry the same url: "
            f"provider={provider}, attempt={attempt + 1}/{_DOWNLOAD_MAX_RETRIES}, "
            f"{failure_detail}, retry_in={delay:.1f}s"
        )
        time.sleep(delay)
    logger.error(
        f"failed to download generated video after {_DOWNLOAD_MAX_RETRIES + 1} attempts: "
        f"provider={provider}, {failure_detail}"
    )
    return ""


def _save_wan3_task_id(local_task_id: str, remote_task_id: str) -> None:
    with _wan3_task_ids_lock:
        _save_wan3_task_id_locked(local_task_id, remote_task_id)


def _save_wan3_task_id_locked(local_task_id: str, remote_task_id: str) -> None:
    target = Path(utils.task_dir(local_task_id)) / "wan3-tasks.json"
    task_ids: list[str] = []
    if target.exists():
        data = json.loads(target.read_text(encoding="utf-8"))
        task_ids = data["task_ids"]
        if not isinstance(task_ids, list):
            raise ValueError("Wan3 recovery record task_ids must be a list")
    task_ids = list(dict.fromkeys([*task_ids, remote_task_id]))
    wan3_coordinator.atomic_json(
        target, {"local_task_id": local_task_id, "provider": "wan3", "task_ids": task_ids}
    )


def _generate_wan3_materials(
    *,
    task_id: str,
    prompt: str,
    request_seconds: int,
    video_aspect: VideoAspect,
    material_directory: str,
    on_task_created: Callable[[str], None] | None,
    before_submit: Callable[[], None] | None = None,
    stop_event=None,
    run_config=None,
    reference_media=None,
) -> Iterator[tuple[str, float, dict[str, Any], str]]:
    def record_task(remote_task_id: str) -> None:
        if on_task_created is not None:
            on_task_created(remote_task_id)
        else:
            _save_wan3_task_id(task_id, remote_task_id)

    items = wan3.generate_videos(
        search_term=prompt,
        minimum_duration=request_seconds,
        video_aspect=video_aspect,
        on_task_created=record_task,
        **({"before_submit": before_submit} if before_submit is not None else {}),
        stop_event=stop_event,
        **({"run_config": run_config} if run_config is not None else {}),
        **({"reference_media": reference_media} if reference_media else {}),
    )
    if not items:
        raise wan3.Wan3Error("Wan3 returned no material for a visual prompt")
    for item in items:
        info = item.source_info if isinstance(item.source_info, dict) else {}
        remote_task_id = str(info.get("asset_id") or "").strip()
        download_started = time.monotonic()
        saved_path = _save_generated_video_with_retry(
            item.url,
            material_directory,
            "wan3",
            **(
                {
                    "network_options": {
                        "proxies": run_config.proxy_map() or {},
                        "tls_verify": True
                        if run_config.tls_verify is None
                        else run_config.tls_verify,
                    }
                }
                if run_config is not None
                else {}
            ),
        )
        download_elapsed = time.monotonic() - download_started
        if not saved_path:
            logger.warning(
                "pipeline timing: stage=download, provider=wan3, remote_id={}, result=failed, elapsed_s={:.3f}",
                remote_task_id or "unknown",
                download_elapsed,
            )
            raise wan3.Wan3DownloadError(
                f"Wan3 generated a paid video but download failed: id={remote_task_id or 'unknown'}",
                task_id=remote_task_id,
            )
        logger.info(
            "pipeline timing: stage=download, provider=wan3, remote_id={}, result=ok, elapsed_s={:.3f}",
            remote_task_id or "unknown",
            download_elapsed,
        )
        verify_started = time.monotonic()
        try:
            duration = _get_downloaded_video_duration(
                saved_path,
                **({"audio": False} if getattr(run_config, "generate_audio", False) else {}),
            )
        except Exception as exc:
            logger.warning(
                "pipeline timing: stage=verify, provider=wan3, remote_id={}, result=failed, elapsed_s={:.3f}",
                remote_task_id or "unknown",
                time.monotonic() - verify_started,
            )
            raise wan3.Wan3DownloadError(
                f"Wan3 paid output duration could not be measured: id={remote_task_id or 'unknown'}",
                task_id=remote_task_id,
            ) from exc
        logger.info(
            "pipeline timing: stage=verify, provider=wan3, remote_id={}, duration_s={:.3f}, result=ok, elapsed_s={:.3f}",
            remote_task_id or "unknown",
            duration,
            time.monotonic() - verify_started,
        )
        record = _material_source_record(item, saved_path)
        record["duration"] = duration
        yield saved_path, duration, record, remote_task_id


def _report_wan3_count(callback, completed: int, total: int, label: str = "Wan3") -> None:
    if callback is not None:
        try:
            callback(completed, total)
        except Exception as exc:
            logger.warning(f"{label} count callback failed: error={type(exc).__name__}")


def _annotate_shot_error(exc: Exception, shot_index: int, provider_error) -> Exception:
    prefix = f"storyboard shot {shot_index}: "
    if str(exc).startswith(prefix):
        return exc
    if isinstance(exc, provider_error):
        wrapped = type(exc)(f"{prefix}{exc}", task_id=exc.task_id)
        wrapped.__cause__ = exc.__cause__
        return wrapped
    try:
        wrapped = type(exc)(f"{prefix}{exc}")
    except TypeError:
        wrapped = RuntimeError(f"{prefix}{exc}")
    wrapped.__cause__ = exc
    return wrapped


def _schedule_generated_clips(
    *,
    task_id,
    requests,
    generate,
    provider_error,
    provider_label,
    concurrency,
    thread_name_prefix,
    progress_callback,
    on_clip_completed,
    required_duration=0,
    max_clip_duration=0,
    checkpoint_config=None,
    material_directory="",
    serial_references=False,
    on_clips_reused=None,
):
    """Bounded sliding window for paid per-clip providers; results keep input order."""
    from app.services import checkpoint_materials, storyboard_reference

    cached = checkpoint_materials.prepare(requests, checkpoint_config, material_directory)
    reused_count = len(cached)
    if on_clips_reused is not None:
        try:
            on_clips_reused(reused_count)
        except Exception as exc:
            logger.warning(
                f"{provider_label} reuse count callback failed: error={type(exc).__name__}"
            )
    use_serial = bool(
        serial_references
        and storyboard_reference.should_use_serial_references(checkpoint_config, len(requests))
    )
    should_prewarm_vad = bool(
        use_serial
        and storyboard_reference.should_prewarm_vad(checkpoint_config, len(requests))
    )
    has_user_media = any(getattr(req[2], "user_media", ()) for req in requests)
    needs_serial_order = use_serial or any(
        idx > 0
        and any(m.role == "last_frame" for m in getattr(req[2], "user_media", ()))
        and not any(m.role == "first_frame" for m in getattr(req[2], "user_media", ()))
        for idx, req in enumerate(requests)
    )
    use_references = use_serial or has_user_media
    ref_session = None
    if use_references:
        ref_root = (
            Path(utils.task_dir(task_id)) / "reference-media"
            if task_id
            else Path(material_directory or utils.storage_dir("cache_videos")) / ".reference-media"
        )
        ref_session = storyboard_reference.ReferenceSession(ref_root)
    stop = threading.Event()
    error_lock = threading.Lock()
    errors: list[Exception] = []
    results: list[Any] = [None] * len(requests)

    def fail(exc: Exception) -> None:
        with error_lock:
            if not errors:
                errors.append(exc)
            stop.set()

    def run(index: int):
        prompt, seconds, plan = requests[index]
        try:
            wan3_coordinator.check_stopped(stop)
            if index in cached:
                items = cached[index]
            elif use_references and ref_session is not None:
                completed_clips = (
                    [
                        (prior, results[prior][0][0], requests[prior][2])
                        for prior in range(index)
                        if results[prior]
                    ]
                    if needs_serial_order
                    else []
                )
                if (use_serial and index > 0 and completed_clips) or getattr(plan, "user_media", ()):
                    generation_progress.extracting_reference(
                        getattr(checkpoint_config, "source", "") or ""
                    )
                refs = ref_session.build_for_shot(
                    index,
                    completed_clips,
                    run_config=checkpoint_config,
                    current_plan=plan,
                    serial_enabled=use_serial,
                )
                after_submit = None
                if should_prewarm_vad and any(
                    later not in cached for later in range(index + 1, len(requests))
                ):
                    def after_submit():
                        try:
                            storyboard_reference.prewarm_vad_async(stop_event=stop)
                        except Exception as exc:
                            logger.warning(f"VAD prewarm could not be started: {type(exc).__name__}")
                items = list(
                    generate(
                        prompt,
                        seconds,
                        plan,
                        stop,
                        refs,
                        ref_session,
                        on_submitted=after_submit,
                    )
                )
            else:
                items = list(generate(prompt, seconds, plan, stop))
            if not items:
                raise provider_error(f"{provider_label} returned no material for a visual prompt")
            if plan is not None:
                items = items[:1]
                _, duration, record, remote_id = items[0]
                required = float(getattr(plan, "required_source_seconds", 0) or 0)
                playback = float(getattr(plan, "target_playback_seconds", 0) or 0)
                shortfall = _STORYBOARD_FRAME_SECONDS * (required / playback if playback > 0 else 1.0)
                if duration + shortfall + 1e-4 < required:
                    raise provider_error(
                        f"shot {plan.index} {provider_label} material is too short: "
                        f"available={duration:.3f}s, required={required:.3f}s. "
                        "No additional paid generation was submitted.",
                        task_id=remote_id,
                    )
                record["storyboard_shot"] = plan.index
            checkpoint_materials.completed(plan, items)
            return items
        except wan3_coordinator.SubmissionStopped:
            from app.services.storyboard_checkpoint import CURRENT

            checkpoint = CURRENT.get()
            if (
                checkpoint is not None
                and plan is not None
                and not checkpoint.clip(plan.index).get("remote_id")
            ):
                checkpoint.clip(plan.index, status="pending")
            raise
        except Exception as exc:
            checkpoint_materials.failed(plan, exc)
            if plan is not None:
                exc = _annotate_shot_error(exc, plan.index, provider_error)
            fail(exc)
            raise exc

    completed, total_duration, next_index = reused_count, 0.0, 0
    _report_wan3_count(on_clip_completed, completed, len(requests), provider_label)
    workers = 1 if needs_serial_order else min(concurrency, len(requests))
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix=thread_name_prefix
    ) as executor:
        pending: dict[Any, int] = {}

        def fill_window():
            nonlocal next_index
            while not stop.is_set() and next_index < len(requests) and len(pending) < workers:
                idx = next_index
                next_index += 1
                pending[
                    executor.submit(copy_context().run, logging_utils.bind_log_scope(run), idx)
                ] = idx

        fill_window()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                idx = pending.pop(future)
                plan = requests[idx][2]
                try:
                    items = future.result()
                except wan3_coordinator.SubmissionStopped:
                    continue
                except Exception as exc:
                    if plan is not None and isinstance(exc, provider_error):
                        plan.remote_task_id = exc.task_id or None
                    continue
                results[idx] = items
                if plan is not None:
                    saved_path, duration, _, remote_id = items[0]
                    plan.remote_task_id = remote_id or None
                    plan.material_seconds, plan.material_path = duration, saved_path
                try:
                    _persist_material_sources(
                        task_id, [item[2] for result in results if result for item in result]
                    )
                except Exception as exc:
                    fail(exc)
                if idx not in cached:
                    completed += 1
                total_duration += (
                    sum(min(max_clip_duration, item[1]) for item in items)
                    if required_duration
                    else 0
                )
                fraction = (
                    min(total_duration / required_duration, 1.0)
                    if required_duration
                    else completed / len(requests)
                )
                if progress_callback is not None:
                    try:
                        progress_callback(fraction)
                    except Exception as exc:
                        logger.warning(
                            f"{provider_label} progress callback failed: error={type(exc).__name__}"
                        )
                _report_wan3_count(on_clip_completed, completed, len(requests), provider_label)
            fill_window()
    if errors:
        raise errors[0]
    if required_duration and total_duration + 0.001 < required_duration:
        raise provider_error(
            f"{provider_label} ordered materials do not cover the narration after "
            "actual-duration validation: "
            f"available={total_duration:.2f}s, required={required_duration:.2f}s; "
            "no additional paid task was submitted"
        )
    paths = [item[0] for result in results if result for item in result]
    mode = "ordered" if required_duration else "storyboard"
    logger.success(f"generated and downloaded {len(paths)} {mode} {provider_label} videos")
    return paths


def _schedule_wan3(
    *,
    task_id,
    requests,
    video_aspect,
    material_directory,
    on_task_created,
    progress_callback,
    on_clip_completed,
    required_duration=0,
    max_clip_duration=0,
    run_config=None,
    serial_references=False,
    on_clips_reused=None,
):
    if run_config is None:
        wan3.validate_config()
    try:
        VideoAspect(video_aspect)
    except (TypeError, ValueError) as exc:
        raise wan3.Wan3Error("Wan3 video aspect is invalid") from exc
    callback_lock = threading.Lock()

    def record_task(remote_id):
        with callback_lock:
            if on_task_created is not None:
                on_task_created(remote_id)
            else:
                _save_wan3_task_id(task_id, remote_id)

    def _resolve_wan3_media_url(media_path, ref_session, *, required: bool = False, kind: str = "audio"):
        cache_key = (
            media_path,
            getattr(run_config, "model", ""),
            getattr(run_config, "endpoint", ""),
        )
        if cache_key in ref_session.wan3_oss_cache:
            cached_url = ref_session.wan3_oss_cache[cache_key]
            if cached_url or not required:
                return cached_url
        upload_started = time.monotonic()
        stage_name = "ref_image_upload" if kind == "image" else "ref_audio_upload"
        try:
            oss_url = wan3.upload_temporary_file(media_path, run_config=run_config)
            logger.info(
                "pipeline timing: stage={}, provider=wan3, result=ok, elapsed_s={:.3f}",
                stage_name,
                time.monotonic() - upload_started,
            )
        except Exception as exc:
            logger.warning(
                "pipeline timing: stage={}, provider=wan3, result=failed, error={}, elapsed_s={:.3f}",
                stage_name,
                type(exc).__name__,
                time.monotonic() - upload_started,
            )
            if required:
                raise
            logger.warning(
                f"Wan3 reference {kind} upload failed; continuing with visual references only: "
                f"{type(exc).__name__}: {exc}"
            )
            oss_url = None
        ref_session.wan3_oss_cache[cache_key] = oss_url
        return oss_url

    def generate(prompt, seconds, _plan, stop, refs=None, ref_session=None, on_submitted=None):
        from app.services import storyboard_checkpoint, storyboard_reference
        from app.services.checkpoint_materials import begin, submitted

        def mark_submitting():
            begin(_plan)

        def created(remote_id):
            submitted(_plan, remote_id)
            record_task(remote_id)
            if on_submitted is not None:
                on_submitted()

        effective_prompt = prompt
        media = []
        if refs is not None and refs.has_media:
            if refs.first_frame_uri or refs.first_frame_path:
                first_url = refs.first_frame_uri or _resolve_wan3_media_url(
                    refs.first_frame_path, ref_session, required=True, kind="image"
                )
                media.append({"type": "first_frame", "url": first_url})
            if refs.last_frame_uri or refs.last_frame_path:
                last_url = refs.last_frame_uri or _resolve_wan3_media_url(
                    refs.last_frame_path, ref_session, required=True, kind="image"
                )
                media.append({"type": "last_frame", "url": last_url})
            image_paths = refs.image_paths or (None,) * len(refs.image_data_uris)
            for image_uri, image_path in zip(refs.image_data_uris, image_paths):
                resolved_image = image_uri
                if not resolved_image and image_path and ref_session is not None:
                    resolved_image = _resolve_wan3_media_url(
                        image_path, ref_session, required=True, kind="image"
                    )
                if resolved_image:
                    media.append({"type": "reference_image", "url": resolved_image})
            audio_url = None
            if refs.audio_path and ref_session is not None:
                audio_url = _resolve_wan3_media_url(
                    refs.audio_path, ref_session, required=False, kind="audio"
                )
            if audio_url:
                media.append({"type": "reference_audio", "url": audio_url})
            effective_prompt = storyboard_reference.augment_prompt_with_references(
                prompt, refs, provider="wan3", include_audio=bool(audio_url)
            )

        active_checkpoint = storyboard_checkpoint.CURRENT.get() is not None
        return _generate_wan3_materials(
            task_id=task_id,
            prompt=effective_prompt,
            request_seconds=seconds,
            video_aspect=video_aspect,
            material_directory=material_directory,
            on_task_created=created,
            before_submit=mark_submitting if (_plan is not None and active_checkpoint) else None,
            stop_event=stop,
            run_config=run_config,
            **({"reference_media": media} if media else {}),
        )

    return _schedule_generated_clips(
        task_id=task_id,
        requests=requests,
        generate=generate,
        provider_error=wan3.Wan3Error,
        provider_label="Wan3",
        concurrency=wan3.get_concurrency(run_config),
        thread_name_prefix="wan3-material",
        progress_callback=progress_callback,
        on_clip_completed=on_clip_completed,
        required_duration=required_duration,
        max_clip_duration=max_clip_duration,
        checkpoint_config=run_config,
        material_directory=material_directory,
        serial_references=serial_references,
        on_clips_reused=on_clips_reused,
    )


def _validate_storyboard_plans(plans, *, minimum, maximum, label, error) -> None:
    for plan in plans:
        request = getattr(plan, "request_seconds", None)
        prompt = str(getattr(plan, "prompt", "") or "").strip()
        shot_index = getattr(plan, "index", "?")
        if (
            isinstance(request, bool)
            or not isinstance(request, int)
            or not minimum <= request <= maximum
        ):
            raise error(
                f"shot {shot_index} {label} request must be an integer from "
                f"{minimum} to {maximum} seconds"
            )
        if not prompt:
            raise error(f"shot {shot_index} is missing a visual prompt")
        try:
            timing = [
                float(getattr(plan, field, 0) or 0)
                for field in ("required_source_seconds", "target_playback_seconds")
            ]
            if any(not math.isfinite(value) or value < 0 for value in timing):
                raise ValueError("invalid timing")
        except (TypeError, ValueError, OverflowError) as exc:
            raise error(f"shot {shot_index} has invalid material timing") from exc


def _update_seedance_ledger(local_task_id: str, shot_index: int, **fields) -> None:
    target = Path(utils.task_dir(local_task_id)) / SEEDANCE_LEDGER_NAME
    with wan3_coordinator.file_lock(target.with_suffix(".lock")):
        data = {
            "local_task_id": local_task_id,
            "provider": "volcengine_seedance",
            "shots": {},
            "task_ids": [],
        }
        if target.exists():
            data = json.loads(target.read_text(encoding="utf-8"))
            if (
                not isinstance(data, dict)
                or not isinstance(data.get("shots"), dict)
                or not isinstance(data.get("task_ids"), list)
            ):
                raise ValueError("Seedance task ledger is malformed")
        key = str(shot_index)
        entry = dict(data["shots"].get(key) or {})
        entry.update(fields)
        data["shots"][key] = entry
        remote_id = entry.get("remote_id")
        if remote_id:
            data["task_ids"] = list(dict.fromkeys([*data["task_ids"], remote_id]))
        wan3_coordinator.atomic_json(target, data)


def _download_storyboard_seedance(
    *,
    task_id: str,
    shot_plan: list,
    video_aspect: VideoAspect,
    material_directory: str,
    on_task_created: Callable[[str], None] | None = None,
    progress_callback: Callable[[float], None] | None = None,
    on_clip_completed: Callable[[int, int], None] | None = None,
    on_clips_reused: Callable[[int], None] | None = None,
    video_run_config=None,
) -> List[str]:
    error = volcengine_seedance.VolcEngineSeedanceError
    run_config = video_run_config
    if run_config is None or run_config.source != "volcengine_seedance":
        raise error("storyboard Seedance requires the task's environment video configuration")
    plans = list(shot_plan)
    if not plans:
        raise error("storyboard Seedance shot plan is empty")
    _validate_storyboard_plans(
        plans,
        minimum=run_config.min_duration,
        maximum=run_config.max_duration,
        label="Seedance",
        error=error,
    )
    try:
        aspect = VideoAspect(video_aspect)
    except (TypeError, ValueError) as exc:
        raise error("Seedance video aspect is invalid") from exc
    endpoint = volcengine_seedance.endpoint_from_run_config(run_config)
    identity = run_config.credential_fingerprint()

    def generate(prompt, seconds, plan, stop, refs=None, _ref_session=None, on_submitted=None):
        from app.services import storyboard_checkpoint, storyboard_reference
        from app.services.checkpoint_materials import begin, submitted

        shot = plan.index

        def mark_submitting():
            begin(plan)

        def record_task(remote_id):
            submitted(plan, remote_id)
            _update_seedance_ledger(
                task_id,
                shot,
                shot=shot,
                endpoint=endpoint.tasks_url,
                model=endpoint.model,
                request_seconds=seconds,
                remote_id=remote_id,
                status="submitted",
            )
            if on_task_created is not None:
                try:
                    on_task_created(remote_id)
                except Exception as exc:
                    logger.warning(f"could not update Seedance task state: {type(exc).__name__}")
            if on_submitted is not None:
                on_submitted()

        effective_prompt = prompt
        first_frame = None
        last_frame = None
        ref_images = ()
        ref_audios = ()
        if refs is not None and refs.has_media:
            first_frame = refs.first_frame_uri
            last_frame = refs.last_frame_uri
            ref_images = tuple(uri for uri in refs.image_data_uris if uri)
            ref_audios = (refs.audio_data_uri,) if refs.audio_data_uri else ()
            effective_prompt = storyboard_reference.augment_prompt_with_references(
                prompt,
                refs,
                provider="volcengine_seedance",
                include_audio=bool(ref_audios),
            )

        active_checkpoint = storyboard_checkpoint.CURRENT.get() is not None
        item = volcengine_seedance.generate_coordinated_clip(
            effective_prompt,
            seconds,
            aspect,
            endpoint=endpoint,
            identity=identity,
            on_task_created=record_task,
            **({"before_submit": mark_submitting} if active_checkpoint else {}),
            stop_event=stop,
            **({"first_frame": first_frame} if first_frame else {}),
            **({"last_frame": last_frame} if last_frame else {}),
            **({"reference_images": ref_images} if ref_images else {}),
            **({"reference_audios": ref_audios} if ref_audios else {}),
        )
        remote_id = str((item.source_info or {}).get("asset_id") or "").strip()
        download_started = time.monotonic()
        saved_path = _save_generated_video_with_retry(
            item.url,
            material_directory,
            endpoint.provider_id,
            network_options={"proxies": endpoint.proxies, "tls_verify": endpoint.tls_verify},
        )
        download_elapsed = time.monotonic() - download_started
        if not saved_path:
            logger.warning(
                "pipeline timing: stage=download, shot={}, provider={}, remote_id={}, result=failed, elapsed_s={:.3f}",
                shot,
                endpoint.provider_id,
                remote_id or "unknown",
                download_elapsed,
            )
            raise volcengine_seedance.VolcEngineSeedanceDownloadError(
                f"Seedance generated a paid video but download failed: id={remote_id or 'unknown'}",
                task_id=remote_id,
            )
        logger.info(
            "pipeline timing: stage=download, shot={}, provider={}, remote_id={}, result=ok, elapsed_s={:.3f}",
            shot,
            endpoint.provider_id,
            remote_id or "unknown",
            download_elapsed,
        )
        verify_started = time.monotonic()
        try:
            duration, width, height = _measure_generated_video(
                saved_path, **({"audio": False} if run_config.generate_audio else {})
            )
        except Exception as exc:
            logger.warning(
                "pipeline timing: stage=verify, shot={}, provider={}, remote_id={}, result=failed, elapsed_s={:.3f}",
                shot,
                endpoint.provider_id,
                remote_id or "unknown",
                time.monotonic() - verify_started,
            )
            raise volcengine_seedance.VolcEngineSeedanceDownloadError(
                f"Seedance paid output could not be measured: id={remote_id or 'unknown'}",
                task_id=remote_id,
            ) from exc
        logger.info(
            "pipeline timing: stage=verify, shot={}, provider={}, remote_id={}, duration_s={:.3f}, result=ok, elapsed_s={:.3f}",
            shot,
            endpoint.provider_id,
            remote_id or "unknown",
            duration,
            time.monotonic() - verify_started,
        )
        item.duration = duration
        item.source_info = {
            **(item.source_info or {}),
            "rendition": {"id": remote_id, "width": width, "height": height},
        }
        try:
            _update_seedance_ledger(
                task_id,
                shot,
                status="downloaded",
                actual_seconds=duration,
                width=width,
                height=height,
                local_file=saved_path,
            )
        except Exception as exc:
            raise error(
                f"Seedance task ledger could not be updated after download: id={remote_id}",
                task_id=remote_id,
            ) from exc
        record = _material_source_record(item, saved_path)
        record["duration"] = duration
        return [(saved_path, duration, record, remote_id)]

    return _schedule_generated_clips(
        task_id=task_id,
        requests=[(str(plan.prompt).strip(), plan.request_seconds, plan) for plan in plans],
        generate=generate,
        provider_error=error,
        provider_label="Seedance",
        concurrency=run_config.concurrency,
        thread_name_prefix="seedance-material",
        progress_callback=progress_callback,
        on_clip_completed=on_clip_completed,
        checkpoint_config=run_config,
        material_directory=material_directory,
        serial_references=True,
        on_clips_reused=on_clips_reused,
    )


def _download_storyboard_wan3(
    *,
    task_id: str,
    shot_plan: list,
    video_aspect: VideoAspect,
    material_directory: str,
    on_task_created: Callable[[str], None] | None = None,
    progress_callback: Callable[[float], None] | None = None,
    on_clip_completed: Callable[[int, int], None] | None = None,
    on_clips_reused: Callable[[int], None] | None = None,
    video_run_config=None,
) -> List[str]:
    plans = list(shot_plan)
    if not plans:
        raise wan3.Wan3Error("storyboard Wan3 shot plan is empty")
    minimum = wan3.MIN_CLIP_SECONDS if video_run_config is None else video_run_config.min_duration
    maximum = wan3.MAX_CLIP_SECONDS if video_run_config is None else video_run_config.max_duration
    _validate_storyboard_plans(
        plans, minimum=minimum, maximum=maximum, label="Wan3", error=wan3.Wan3Error
    )
    return _schedule_wan3(
        task_id=task_id,
        requests=[(str(plan.prompt).strip(), plan.request_seconds, plan) for plan in plans],
        video_aspect=video_aspect,
        material_directory=material_directory,
        on_task_created=on_task_created,
        progress_callback=progress_callback,
        on_clip_completed=on_clip_completed,
        run_config=video_run_config,
        serial_references=True,
        on_clips_reused=on_clips_reused,
    )


def _download_videos_wan3_on_demand(
    *,
    task_id: str,
    search_terms: List[str],
    video_aspect: VideoAspect,
    audio_duration: float,
    max_clip_duration: int,
    material_directory: str,
    on_task_created: Callable[[str], None] | None = None,
    progress_callback: Callable[[float], None] | None = None,
    on_clip_completed: Callable[[int, int], None] | None = None,
    video_run_config=None,
) -> List[str]:
    try:
        required_duration = float(audio_duration)
    except (TypeError, ValueError, OverflowError) as exc:
        raise wan3.Wan3Error("Wan3 audio duration must be a finite number") from exc
    if not math.isfinite(required_duration):
        raise wan3.Wan3Error("Wan3 audio duration must be a finite number")
    if required_duration <= 0:
        return []
    if (
        isinstance(max_clip_duration, bool)
        or not isinstance(max_clip_duration, int)
        or not wan3.MIN_CLIP_SECONDS <= max_clip_duration <= wan3.MAX_CLIP_SECONDS
    ):
        raise wan3.Wan3Error("Wan3 clip duration must be an integer from 2 to 30 seconds")
    if not search_terms or any(not isinstance(term, str) or not term.strip() for term in search_terms):
        raise wan3.Wan3Error("Wan3 requires nonempty ordered visual prompts")
    if len(search_terms) * max_clip_duration + 0.001 < required_duration:
        raise wan3.Wan3Error(
            "Wan3 visual prompts cannot cover the narration at the configured clip duration: "
            f"prompts={len(search_terms)}, clip={max_clip_duration}s, required={required_duration:.2f}s"
        )
    return _schedule_wan3(
        task_id=task_id,
        requests=[(term, max_clip_duration, None) for term in search_terms],
        video_aspect=video_aspect,
        material_directory=material_directory,
        on_task_created=on_task_created,
        progress_callback=progress_callback,
        on_clip_completed=on_clip_completed,
        required_duration=required_duration,
        max_clip_duration=max_clip_duration,
        run_config=video_run_config,
    )


def _download_videos_seedance_on_demand(
    *,
    task_id: str,
    search_terms: List[str],
    video_aspect: VideoAspect,
    audio_duration: float,
    max_clip_duration: int,
    material_directory: str,
    source: str = "volcengine_seedance",
    endpoint_snapshot: volcengine_seedance.SeedanceEndpoint | None = None,
    video_run_config=None,
    **_extra,
) -> List[str]:
    if endpoint_snapshot is None and video_run_config is not None:
        endpoint_snapshot = volcengine_seedance.endpoint_from_run_config(video_run_config)
    generation_options = {} if endpoint_snapshot is None else {"endpoint": endpoint_snapshot}
    video_paths: List[str] = []
    material_sources: list[dict[str, Any]] = []

    try:
        required_duration = float(audio_duration)
    except (TypeError, ValueError) as exc:
        raise volcengine_seedance.VolcEngineSeedanceError(
            "Seedance audio duration must be a finite number"
        ) from exc
    if not math.isfinite(required_duration):
        raise volcengine_seedance.VolcEngineSeedanceError(
            "Seedance audio duration must be a finite number"
        )
    if required_duration <= 0:
        _persist_material_sources(task_id, material_sources)
        return video_paths

    try:
        clip_duration = int(max_clip_duration)
    except (TypeError, ValueError, OverflowError) as exc:
        raise volcengine_seedance.VolcEngineSeedanceError(
            "Seedance clip duration must be a positive integer"
        ) from exc
    if clip_duration <= 0:
        raise volcengine_seedance.VolcEngineSeedanceError(
            "Seedance clip duration must be a positive integer"
        )

    total_duration = 0.0
    for search_term in search_terms:
        try:
            video_items = volcengine_seedance.generate_videos(
                search_term=search_term,
                minimum_duration=clip_duration,
                video_aspect=video_aspect,
                **generation_options,
            )
        except volcengine_seedance.VolcEngineSeedanceUnconfirmedTaskError as exc:
            logger.error(
                "stop submitting new Seedance tasks because the last paid task "
                f"is unconfirmed: task_id={exc.task_id or 'unknown'}, detail={exc}"
            )
            _persist_material_sources(task_id, material_sources)
            raise
        except volcengine_seedance.VolcEngineSeedanceError as exc:
            logger.error(f"Seedance generation failed before completion: {exc}")
            _persist_material_sources(task_id, material_sources)
            raise

        for item in video_items:
            saved_video_path = _save_generated_video_with_retry(
                item.url,
                material_directory,
                source,
                **(
                    {
                        "network_options": {
                            "proxies": endpoint_snapshot.proxies,
                            "tls_verify": endpoint_snapshot.tls_verify,
                        }
                    }
                    if endpoint_snapshot is not None
                    else {}
                ),
            )
            if not saved_video_path:
                source_info = item.source_info if isinstance(item.source_info, dict) else {}
                remote_task_id = str(source_info.get("asset_id") or "").strip()
                _persist_material_sources(task_id, material_sources)
                raise volcengine_seedance.VolcEngineSeedanceDownloadError(
                    "Seedance generated a paid video but the result could not be "
                    f"downloaded: id={remote_task_id or 'unknown'}",
                    task_id=remote_task_id,
                )
            video_paths.append(saved_video_path)
            try:
                material_sources.append(_material_source_record(item, saved_video_path))
            except Exception as source_error:
                logger.warning(
                    "failed to prepare generated material source record: "
                    f"provider={source}, error={type(source_error).__name__}, detail={source_error}"
                )
            total_duration += min(clip_duration, item.duration)
            if total_duration >= required_duration:
                break
        if total_duration >= required_duration:
            break

    logger.success(f"generated and downloaded {len(video_paths)} {source} videos")
    _persist_material_sources(task_id, material_sources)
    return video_paths


def _wan3_storyboard_options(_run_config=None) -> dict[str, Any]:
    return {
        "minimum_clip_seconds": wan3.MIN_CLIP_SECONDS,
        "maximum_clip_seconds": wan3.MAX_CLIP_SECONDS,
        "provider_name": "Wan3",
    }


def _seedance_storyboard_options(run_config=None) -> dict[str, Any]:
    if run_config is None or getattr(run_config, "source", None) != "volcengine_seedance":
        raise ValueError(
            "video source 'volcengine_seedance' has no per-shot storyboard material adapter "
            "without the environment video configuration (--video-config-from-env); "
            "the storyboard cannot use the whole-narration material path"
        )
    return {
        "minimum_clip_seconds": run_config.min_duration,
        "maximum_clip_seconds": run_config.max_duration,
        "provider_name": run_config.display_name,
    }


register_video_provider(
    VideoProviderSpec(
        name="wan3",
        display_name="Wan3",
        modes=frozenset({"t2v", "i2v"}),
        download_on_demand=_download_videos_wan3_on_demand,
        download_storyboard=_download_storyboard_wan3,
        storyboard_options=_wan3_storyboard_options,
    )
)
register_video_provider(
    VideoProviderSpec(
        name="volcengine_seedance",
        display_name="Seedance兼容网关",
        modes=frozenset({"t2v", "i2v"}),
        download_on_demand=_download_videos_seedance_on_demand,
        download_storyboard=_download_storyboard_seedance,
        storyboard_options=_seedance_storyboard_options,
    )
)


def _storyboard_adapter(source: str, video_run_config=None):
    spec = get_video_provider(source)
    if spec is None or spec.download_storyboard is None or spec.storyboard_options is None:
        raise ValueError(
            f"video source {source!r} has no per-shot storyboard material adapter; "
            "the storyboard cannot use the whole-narration material path"
        )
    # Resolve via module globals for wan3/seedance so monkeypatching works transparently.
    if spec.name == "wan3":
        downloader = _download_storyboard_wan3
    elif spec.name == "volcengine_seedance":
        downloader = _download_storyboard_seedance
    else:
        downloader = spec.download_storyboard
    return downloader, spec.storyboard_options(video_run_config)


def storyboard_generation_options(source: str, video_run_config=None) -> dict:
    """Resolve source limits before narration or paid video generation starts."""
    return _storyboard_adapter(source, video_run_config)[1]


def download_videos(
    task_id: str,
    search_terms: List[str],
    source: str = "wan3",
    video_aspect: VideoAspect = VideoAspect.portrait,
    video_concat_mode: VideoConcatMode = VideoConcatMode.random,
    audio_duration: float = 0.0,
    max_clip_duration: int = 5,
    match_script_order: bool = False,
    progress_callback: Callable[[float], None] | None = None,
    image_motion: ImageMotion = ImageMotion.zoom,
    on_task_created: Callable[[str], None] | None = None,
    shot_plan: list | None = None,
    on_clip_completed: Callable[[int, int], None] | None = None,
    on_clips_reused: Callable[[int], None] | None = None,
    video_run_config=None,
) -> List[str]:
    """Generate or fetch video materials via the extensible video provider registry."""
    _ = (video_concat_mode, match_script_order, image_motion)
    source = (source or "wan3").strip().lower()
    material_directory = config.app.get("material_directory", "").strip()
    if material_directory == "task":
        material_directory = utils.task_dir(task_id)
    elif material_directory and not os.path.isdir(material_directory):
        material_directory = ""

    run_options = {"video_run_config": video_run_config} if video_run_config is not None else {}
    if shot_plan is not None:
        download, _options = _storyboard_adapter(source, video_run_config)
        return download(
            task_id=task_id,
            shot_plan=shot_plan,
            video_aspect=video_aspect,
            material_directory=material_directory,
            on_task_created=on_task_created,
            progress_callback=progress_callback,
            on_clip_completed=on_clip_completed,
            on_clips_reused=on_clips_reused,
            **run_options,
        )

    spec = get_video_provider(source)
    if spec is None or spec.download_on_demand is None:
        raise ValueError(f"unsupported video source: {source!r}")
    if spec.name == "wan3":
        return _download_videos_wan3_on_demand(
            task_id=task_id,
            search_terms=search_terms,
            video_aspect=video_aspect,
            audio_duration=audio_duration,
            max_clip_duration=max_clip_duration,
            material_directory=material_directory,
            on_task_created=on_task_created,
            progress_callback=progress_callback,
            on_clip_completed=on_clip_completed,
            **run_options,
        )
    if spec.name == "volcengine_seedance":
        return _download_videos_seedance_on_demand(
            task_id=task_id,
            search_terms=search_terms,
            video_aspect=video_aspect,
            audio_duration=audio_duration,
            max_clip_duration=max_clip_duration,
            material_directory=material_directory,
            source=source,
            endpoint_snapshot=(
                volcengine_seedance.endpoint_from_run_config(video_run_config)
                if video_run_config is not None
                else None
            ),
        )
    return spec.download_on_demand(
        task_id=task_id,
        search_terms=search_terms,
        video_aspect=video_aspect,
        audio_duration=audio_duration,
        max_clip_duration=max_clip_duration,
        material_directory=material_directory,
        on_task_created=on_task_created,
        progress_callback=progress_callback,
        on_clip_completed=on_clip_completed,
        **run_options,
    )


def _download_materials_in_parallel(
    materials: Sequence[tuple[str, MaterialInfo]],
    material_directory: str,
    *,
    on_downloaded: Callable[[MaterialInfo, str], None] | None = None,
) -> list[tuple[str, MaterialInfo, str]]:
    import contextvars

    items = list(materials)
    if not items:
        return []
    concurrency = max(1, min(int(config.app.get("material_concurrency", 2) or 1), len(items), 8))

    def _download_one(term: str, item: MaterialInfo) -> tuple[str, MaterialInfo, str]:
        saved = save_video(video_url=item.url, save_dir=material_directory)
        if saved and on_downloaded is not None:
            on_downloaded(item, saved)
        return term, item, saved

    if concurrency == 1:
        return [_download_one(term, item) for term, item in items]

    results: list[tuple[str, MaterialInfo, str] | None] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(contextvars.copy_context().run, _download_one, term, item): idx
            for idx, (term, item) in enumerate(items)
        }
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    return [entry for entry in results if entry is not None]
