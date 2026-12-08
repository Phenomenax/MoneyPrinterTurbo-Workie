"""Serial visual and audio reference continuity across multi-shot storyboards."""

from __future__ import annotations

import base64
import io
import math
import mimetypes
import os
import re
import subprocess
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from app.utils import utils

if TYPE_CHECKING:
    import numpy as np

SERIAL_REFERENCE_ENV = "MPT_STORYBOARD_SERIAL_REFERENCE"
DEFAULT_AUDIO_REFERENCE_MAX_SECONDS = 10.0
MAX_AUDIO_REFERENCE_BYTES = 14 * 1024 * 1024
WAN3_INLINE_IMAGE_MAX_BYTES = 4 * 1024 * 1024
VAD_SAMPLE_RATE = 16000
VOICE_PRE_ROLL_SECONDS = 0.2
MUSIC_SPEECH_MARGIN_SECONDS = 0.3
AUDIO_SILENCE_RMS_THRESHOLD = 0.005
AUDIO_FRAME_SECONDS = 0.1
TAIL_DARK_SEARCH_WINDOW_SECONDS = 2.0
ANCHOR_DARK_SEARCH_WINDOW_SECONDS = 1.0
DARK_FRAME_MEAN_THRESHOLD = 18.0
DARK_FRAME_P95_THRESHOLD = 40.0
_SILENT_NARRATION_MARKERS = frozenset({"", "-", "—", "–", "--", "——"})
PROVIDER_MIN_AUDIO_SECONDS = {
    "wan3": 1.0,
    "volcengine_seedance": 2.0,
}
SEEDANCE_REFERENCE_FAMILIES = frozenset({
    "seedance-2.0",
    "seedance-2.0-fast",
    "seedance-2.0-mini",
    "seedance-2.5",
})
SEEDANCE_NO_REFERENCE_FAMILIES = frozenset({
    "seedance-1.0-pro",
    "seedance-1.0-pro-fast",
})


@dataclass(frozen=True)
class ShotReferences:
    image_data_uris: tuple[str, ...] = ()
    image_roles: tuple[str, ...] = ()
    audio_path: str | None = None
    audio_data_uri: str | None = None
    audio_duration: float = 0.0
    audio_source_shot: int | None = None
    audio_role: str = ""
    anchor_source_shot: int | None = None
    tail_source_shot: int | None = None
    first_frame_uri: str | None = None
    first_frame_path: str | None = None
    first_frame_ref_id: str | None = None
    last_frame_uri: str | None = None
    last_frame_path: str | None = None
    last_frame_ref_id: str | None = None
    image_paths: tuple[str | None, ...] = ()
    image_ref_ids: tuple[str | None, ...] = ()
    video_paths: tuple[str | None, ...] = ()
    video_data_uris: tuple[str, ...] = ()
    video_roles: tuple[str, ...] = ()
    video_ref_ids: tuple[str | None, ...] = ()

    @property
    def has_media(self) -> bool:
        return bool(
            self.first_frame_uri
            or self.first_frame_path
            or self.last_frame_uri
            or self.last_frame_path
            or self.image_data_uris
            or self.image_paths
            or self.video_paths
            or self.video_data_uris
            or self.audio_path
            or self.audio_data_uri
        )


def image_file_to_data_uri(image_path: str | Path, media_type: str = "") -> str:
    path = Path(image_path)
    mime = (media_type or "").strip() or mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _has_spoken_narration(plan: Any) -> bool:
    text = str(getattr(plan, "narration", "") or "").strip()
    return text not in _SILENT_NARRATION_MARKERS


def should_use_serial_references(run_config, total_shots: int) -> bool:
    """Enable serial multi-shot references for native Wan3 / Seedance 2.x storyboards."""
    if total_shots <= 1 or run_config is None:
        return False
    setting = os.getenv(SERIAL_REFERENCE_ENV, "").strip().lower()
    if setting in {"0", "false", "no", "off"}:
        return False
    source = getattr(run_config, "source", "")
    family = str(getattr(run_config, "model_family", "") or "").strip().lower()
    if source == "wan3":
        supported = True
    elif source == "volcengine_seedance":
        supported = family in SEEDANCE_REFERENCE_FAMILIES or (
            bool(getattr(run_config, "generate_audio", False))
            and family not in SEEDANCE_NO_REFERENCE_FAMILIES
        )
    else:
        supported = False
    if not supported:
        return False
    if setting == "all":
        return True
    return bool(getattr(run_config, "generate_audio", False))


def _probe_video_duration_seconds(container, stream) -> float:
    if stream.duration and stream.time_base:
        value = float(stream.duration * stream.time_base)
        if math.isfinite(value) and value > 0:
            return value
    if container.duration:
        import av

        value = float(container.duration / av.time_base)
        if math.isfinite(value) and value > 0:
            return value
    return 0.0


def _target_timestamp(duration: float, mode: str) -> float:
    if duration <= 0:
        return 0.0
    if mode == "anchor":
        if duration >= 1.0:
            return min(max(duration * 0.30, 0.5), max(0.0, duration - 0.5))
        return duration * 0.35
    if duration >= 0.6:
        return max(0.0, duration - 0.3)
    return duration * 0.75


def _frame_search_window(duration: float, target: float, mode: str) -> tuple[float, float]:
    if mode == "tail":
        return max(0.0, target - TAIL_DARK_SEARCH_WINDOW_SECONDS), target
    return (
        max(0.0, target - ANCHOR_DARK_SEARCH_WINDOW_SECONDS),
        min(duration, target + ANCHOR_DARK_SEARCH_WINDOW_SECONDS),
    )


def _is_dark_frame(frame: Any) -> bool:
    import numpy as np

    fmt_name = getattr(getattr(frame, "format", None), "name", "")
    planes = getattr(frame, "planes", None)
    if planes and fmt_name and fmt_name.startswith(("yuv", "nv12", "nv21", "gray")):
        plane = planes[0]
        height = int(frame.height)
        width = int(frame.width)
        stride = int(plane.line_size)
        if height <= 0 or width <= 0 or stride < width:
            return True
        y_2d = np.frombuffer(plane, dtype=np.uint8).reshape(height, stride)[:, :width]
        step_y = max(1, height // 64)
        step_x = max(1, width // 64)
        gray = y_2d[::step_y, ::step_x]
        if fmt_name.startswith(("yuv", "nv12", "nv21")) and not fmt_name.startswith("yuvj"):
            if getattr(frame, "color_range", 0) != 2:
                gray = np.clip((gray.astype(np.int16) - 16) * 255 // 219, 0, 255).astype(np.uint8)
    elif hasattr(frame, "reformat"):
        gray = frame.reformat(width=64, height=64, format="gray").to_ndarray()
    else:
        gray = np.asarray(frame.convert("L").resize((64, 64)), dtype=np.uint8)
    if gray.size == 0:
        return True
    mean_luma = float(gray.mean())
    if mean_luma >= DARK_FRAME_MEAN_THRESHOLD:
        return False
    p95_luma = float(np.percentile(gray, 95))
    return p95_luma < DARK_FRAME_P95_THRESHOLD


def _frame_to_rgb_image(frame: Any):
    image = frame.to_image()
    return image if image.mode == "RGB" else image.convert("RGB")


def _select_frame_from_stream(
    frame_iter,
    *,
    target: float,
    window_start: float,
    window_end: float,
    mode: str,
    rate: float,
    sample_stride: int = 1,
):
    fallback_frame = None
    fallback_distance = float("inf")
    best_non_dark = None
    best_non_dark_score = float("-inf")
    stop_after = max(window_end, target) + 0.05
    in_window_seen = 0

    for frame_index, frame in enumerate(frame_iter):
        timestamp = float(frame.time) if frame.time is not None else frame_index / rate
        distance = abs(timestamp - target)
        if distance <= fallback_distance:
            fallback_distance = distance
            fallback_frame = frame
        if window_start - 1e-3 <= timestamp <= window_end + 1e-3:
            check_now = (
                sample_stride <= 1
                or (in_window_seen % sample_stride == 0)
                or distance <= (1.5 / max(rate, 1.0))
            )
            in_window_seen += 1
            if check_now and not _is_dark_frame(frame):
                score = timestamp if mode == "tail" else -distance
                if score >= best_non_dark_score:
                    best_non_dark_score = score
                    best_non_dark = frame
        if timestamp > stop_after and fallback_frame is not None:
            break
    return best_non_dark if best_non_dark is not None else fallback_frame


def _seek_and_grab_target(container, stream, target: float, rate: float):
    """Fast path: seek to nearest keyframe <= target, decode to target frame only."""
    if not stream.time_base:
        return None
    if target > 0.05:
        container.seek(
            int(target / float(stream.time_base)),
            stream=stream,
            backward=True,
        )
    else:
        container.seek(0)
    best = None
    best_distance = float("inf")
    tolerance = 0.5 / max(rate, 1.0)
    for frame in container.decode(video=0):
        if frame.time is None:
            continue
        ts = float(frame.time)
        distance = abs(ts - target)
        if distance <= best_distance:
            best_distance = distance
            best = frame
        if ts >= target - tolerance:
            break
    return best


def _pick_frame_near_timestamp(video_path: Path, mode: str):
    import av

    with av.open(str(video_path)) as container:
        if not container.streams.video:
            return None
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        rate = float(stream.average_rate or 30.0)
        duration = _probe_video_duration_seconds(container, stream)
        if duration <= 0:
            frames = []
            for frame_index, frame in enumerate(container.decode(video=0)):
                timestamp = float(frame.time) if frame.time is not None else frame_index / rate
                frames.append((timestamp, frame))
            if not frames:
                return None
            inferred_duration = max(frames[-1][0] + 1.0 / rate, len(frames) / rate)
            target = _target_timestamp(inferred_duration, mode)
            window_start, window_end = _frame_search_window(inferred_duration, target, mode)
            fallback_frame = min(frames, key=lambda item: abs(item[0] - target))[1]
            in_window = [
                (ts, frame)
                for ts, frame in frames
                if window_start - 1e-3 <= ts <= window_end + 1e-3 and not _is_dark_frame(frame)
            ]
            if in_window:
                chosen = (
                    max(in_window, key=lambda item: item[0])[1]
                    if mode == "tail"
                    else min(in_window, key=lambda item: abs(item[0] - target))[1]
                )
                return _frame_to_rgb_image(chosen)
            return _frame_to_rgb_image(fallback_frame)

        target = _target_timestamp(duration, mode)
        window_start, window_end = _frame_search_window(duration, target, mode)

        # Fast path: grab the frame at target first; if non-dark, it is already optimal
        # for both anchor (min distance = 0) and tail (max timestamp = target).
        try:
            direct = _seek_and_grab_target(container, stream, target, rate)
            if direct is not None and not _is_dark_frame(direct):
                return _frame_to_rgb_image(direct)
        except Exception:
            pass

        sample_stride = max(1, int(round(rate * 0.1)))
        chosen = None
        if window_start > 0.5 and stream.time_base:
            try:
                container.seek(
                    int(window_start / float(stream.time_base)),
                    stream=stream,
                    backward=True,
                )
                chosen = _select_frame_from_stream(
                    (f for f in container.decode(video=0) if f.time is not None),
                    target=target,
                    window_start=window_start,
                    window_end=window_end,
                    mode=mode,
                    rate=rate,
                    sample_stride=sample_stride,
                )
            except Exception:
                chosen = None

        if chosen is None:
            container.seek(0)
            chosen = _select_frame_from_stream(
                container.decode(video=0),
                target=target,
                window_start=window_start,
                window_end=window_end,
                mode=mode,
                rate=rate,
                sample_stride=sample_stride,
            )
        return _frame_to_rgb_image(chosen) if chosen is not None else None


VAD_PREWARM_WAIT_SECONDS = 5.0
_vad_state_lock = threading.Lock()
_vad_model_lock = threading.Lock()
_vad_warmed = False
_vad_warmup_thread: threading.Thread | None = None
_vad_warmup_done = threading.Event()
_vad_warmup_done.set()


def _is_prewarm_stopped(stop_event: threading.Event | None = None) -> bool:
    pause_file = os.environ.get("MPT_BATCH_PAUSE_FILE")
    if pause_file and Path(pause_file).exists():
        return True
    return bool(stop_event is not None and stop_event.is_set())


def _load_vad_model():
    from faster_whisper.vad import get_vad_model

    return get_vad_model()


def should_prewarm_vad(run_config, total_shots: int) -> bool:
    """Only prewarm Silero VAD for multi-shot tasks using serial audio references."""
    return bool(
        should_use_serial_references(run_config, total_shots)
        and getattr(run_config, "generate_audio", False)
    )


def prewarm_vad_async(*, stop_event: threading.Event | None = None) -> threading.Thread | None:
    """Warm Silero VAD once per process in a daemon thread.

    Callers should trigger this only after a paid submission returns its remote
    task ID (during cloud polling), because importing ``onnxruntime`` on Windows
    can hold the Python GIL while loading native DLLs.
    """
    global _vad_warmup_thread

    if _is_prewarm_stopped(stop_event):
        return None
    with _vad_state_lock:
        if _vad_warmed:
            return None
        if _vad_warmup_thread is not None and _vad_warmup_thread.is_alive():
            return _vad_warmup_thread
        _vad_warmup_done.clear()

        def worker() -> None:
            global _vad_warmed
            started = time.monotonic()
            try:
                if _is_prewarm_stopped(stop_event):
                    logger.info(
                        "pipeline timing: stage=vad_prewarm, result=paused, elapsed_s={:.3f}",
                        time.monotonic() - started,
                    )
                    return
                with _vad_model_lock:
                    if _vad_warmed:
                        return
                    if _is_prewarm_stopped(stop_event):
                        logger.info(
                            "pipeline timing: stage=vad_prewarm, result=paused, elapsed_s={:.3f}",
                            time.monotonic() - started,
                        )
                        return
                    _load_vad_model()
                    _vad_warmed = True
                logger.info(
                    "pipeline timing: stage=vad_prewarm, result=ok, elapsed_s={:.3f}",
                    time.monotonic() - started,
                )
            except Exception as exc:
                logger.warning(
                    "pipeline timing: stage=vad_prewarm, result=failed, error={}, elapsed_s={:.3f}",
                    type(exc).__name__,
                    time.monotonic() - started,
                )
            finally:
                _vad_warmup_done.set()

        thread = threading.Thread(
            target=worker,
            name="storyboard-vad-prewarm",
            daemon=True,
        )
        _vad_warmup_thread = thread
        thread.start()
        return thread


def extract_frame_data_uri(video_path: str | Path, *, mode: str) -> str | None:
    """Extract an anchor or near-tail RGB JPEG frame as a base64 data URI."""
    started = time.monotonic()
    path = Path(video_path)
    if not path.is_file():
        return None
    try:
        image = _pick_frame_near_timestamp(path, mode)
        if image is None:
            logger.info(
                "pipeline timing: stage=ref_frame, mode={}, result=empty, elapsed_s={:.3f}",
                mode,
                time.monotonic() - started,
            )
            return None
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        logger.info(
            "pipeline timing: stage=ref_frame, mode={}, result=ok, elapsed_s={:.3f}",
            mode,
            time.monotonic() - started,
        )
        return f"data:image/jpeg;base64,{encoded}"
    except Exception as exc:
        logger.warning(
            "pipeline timing: stage=ref_frame, mode={}, result=failed, error={}, elapsed_s={:.3f}",
            mode,
            type(exc).__name__,
            time.monotonic() - started,
        )
        logger.warning(
            f"could not extract {mode} reference frame from {path.name}: {type(exc).__name__}"
        )
        return None


def _probe_audio_duration_seconds(video_path: Path) -> float:
    import av

    with av.open(str(video_path)) as container:
        if not container.streams.audio:
            return 0.0
        stream = container.streams.audio[0]
        if stream.duration and stream.time_base:
            value = float(stream.duration * stream.time_base)
            if math.isfinite(value) and value > 0:
                return value
        if container.duration:
            value = float(container.duration / av.time_base)
            if math.isfinite(value) and value > 0:
                return value
        total = 0.0
        for frame in container.decode(audio=0):
            if frame.samples and frame.sample_rate:
                total += frame.samples / frame.sample_rate
        return total


def _decode_audio_mono_16k(media_path: Path) -> tuple[np.ndarray, float] | None:
    import av
    import numpy as np

    with av.open(str(media_path)) as container:
        if not container.streams.audio:
            return None
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=VAD_SAMPLE_RATE)
        chunks: list[np.ndarray] = []
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                if arr.ndim > 1:
                    arr = arr[0]
                if arr.size:
                    chunks.append(np.asarray(arr, dtype=np.float32))
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            if arr.ndim > 1:
                arr = arr[0]
            if arr.size:
                chunks.append(np.asarray(arr, dtype=np.float32))
    if not chunks:
        return None
    samples = np.concatenate(chunks).astype(np.float32, copy=False)
    if samples.size == 0:
        return None
    return samples, float(samples.size) / VAD_SAMPLE_RATE


def _audio_rms(samples: np.ndarray) -> float:
    import numpy as np

    if samples.size == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return rms if math.isfinite(rms) else 0.0


def _is_audio_non_silent(samples: np.ndarray) -> bool:
    return _audio_rms(samples) >= AUDIO_SILENCE_RMS_THRESHOLD


def _detect_speech_segments(
    samples: np.ndarray,
    *,
    prewarm_wait_seconds: float = VAD_PREWARM_WAIT_SECONDS,
) -> list[tuple[float, float]] | None:
    global _vad_warmed
    started = time.monotonic()
    with _vad_state_lock:
        warmup_thread = _vad_warmup_thread
        was_warmed = _vad_warmed
    if warmup_thread is not None and warmup_thread.is_alive() and not was_warmed:
        if not _vad_warmup_done.wait(timeout=max(0.0, float(prewarm_wait_seconds))):
            logger.warning(
                "pipeline timing: stage=ref_audio_vad, prewarmed=False, result=prewarm_timeout, elapsed_s={:.3f}",
                time.monotonic() - started,
            )
            return None
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except Exception as exc:
        logger.warning(
            "pipeline timing: stage=ref_audio_vad, prewarmed={}, result=unavailable, error={}, elapsed_s={:.3f}",
            _vad_warmed,
            type(exc).__name__,
            time.monotonic() - started,
        )
        logger.warning(
            f"Silero VAD unavailable for storyboard audio reference: {type(exc).__name__}"
        )
        return None
    try:
        if not _vad_warmed:
            with _vad_model_lock:
                if not _vad_warmed:
                    _load_vad_model()
                    _vad_warmed = True
        options = VadOptions(
            min_silence_duration_ms=500,
            speech_pad_ms=100,
        )
        raw = get_speech_timestamps(
            samples,
            vad_options=options,
            sampling_rate=VAD_SAMPLE_RATE,
        )
    except Exception as exc:
        logger.warning(
            "pipeline timing: stage=ref_audio_vad, prewarmed={}, result=failed, error={}, elapsed_s={:.3f}",
            _vad_warmed,
            type(exc).__name__,
            time.monotonic() - started,
        )
        logger.warning(
            f"Silero VAD failed on storyboard audio reference: {type(exc).__name__}"
        )
        return None

    duration = float(samples.size) / VAD_SAMPLE_RATE
    segments: list[tuple[float, float]] = []
    for item in raw or ():
        start = max(0.0, float(item["start"]) / VAD_SAMPLE_RATE)
        end = min(duration, float(item["end"]) / VAD_SAMPLE_RATE)
        if end > start:
            segments.append((start, end))
    segments.sort()
    merged: list[tuple[float, float]] = []
    for start, end in segments:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    logger.info(
        "pipeline timing: stage=ref_audio_vad, prewarmed={}, segments={}, result=ok, elapsed_s={:.3f}",
        was_warmed,
        len(merged),
        time.monotonic() - started,
    )
    return merged


def _speech_reference_window(
    duration: float,
    speech_segments: Sequence[tuple[float, float]],
    *,
    min_seconds: float,
    max_seconds: float,
) -> tuple[float, float] | None:
    if not speech_segments or duration + 1e-3 < min_seconds:
        return None
    start = max(0.0, speech_segments[0][0] - VOICE_PRE_ROLL_SECONDS)
    remaining = duration - start
    if remaining + 1e-3 < min_seconds:
        start = max(0.0, duration - min_seconds)
        clip_seconds = min(max_seconds, duration - start)
    else:
        clip_seconds = min(max_seconds, remaining)
    if clip_seconds + 1e-3 < min_seconds:
        return None
    return start, clip_seconds


def _non_speech_music_gaps(
    duration: float,
    speech_segments: Sequence[tuple[float, float]],
    *,
    margin: float = MUSIC_SPEECH_MARGIN_SECONDS,
) -> list[tuple[float, float]]:
    if duration <= 0:
        return []
    blocked: list[tuple[float, float]] = []
    for start, end in speech_segments:
        lo = max(0.0, start - margin)
        hi = min(duration, end + margin)
        if hi <= lo:
            continue
        if blocked and lo <= blocked[-1][1]:
            blocked[-1] = (blocked[-1][0], max(blocked[-1][1], hi))
        else:
            blocked.append((lo, hi))

    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for lo, hi in blocked:
        if lo > cursor:
            gaps.append((cursor, lo))
        cursor = max(cursor, hi)
    if cursor < duration:
        gaps.append((cursor, duration))
    return gaps


def _find_non_silent_window(
    samples: np.ndarray,
    *,
    region_start: float,
    region_end: float,
    min_seconds: float,
    max_seconds: float,
) -> tuple[float, float] | None:
    region_len = region_end - region_start
    if region_len + 1e-3 < min_seconds:
        return None
    start_idx = max(0, int(round(region_start * VAD_SAMPLE_RATE)))
    end_idx = min(samples.size, int(round(region_end * VAD_SAMPLE_RATE)))
    region = samples[start_idx:end_idx]
    if region.size == 0:
        return None

    frame_samples = max(1, int(round(AUDIO_FRAME_SECONDS * VAD_SAMPLE_RATE)))
    frame_count = max(1, math.ceil(region.size / frame_samples))
    first_active_frame: int | None = None
    for idx in range(frame_count):
        chunk = region[idx * frame_samples : (idx + 1) * frame_samples]
        if _is_audio_non_silent(chunk):
            first_active_frame = idx
            break
    if first_active_frame is None and not _is_audio_non_silent(region):
        return None

    win_len = min(region_len, max_seconds)
    if region_len <= max_seconds:
        if _is_audio_non_silent(region):
            return region_start, region_len
        win_len = min_seconds

    win_samples = max(1, int(round(win_len * VAD_SAMPLE_RATE)))
    if first_active_frame is not None:
        ideal_offset = min(
            max(0.0, first_active_frame * AUDIO_FRAME_SECONDS - 0.1),
            max(0.0, region_len - win_len),
        )
        ideal_idx = int(round(ideal_offset * VAD_SAMPLE_RATE))
        candidate = region[ideal_idx : ideal_idx + win_samples]
        if _is_audio_non_silent(candidate):
            return region_start + ideal_offset, win_len

    step_samples = max(1, int(round(0.2 * VAD_SAMPLE_RATE)))
    best_rms = 0.0
    best_idx = 0
    max_start_idx = max(0, region.size - win_samples)
    for offset_idx in range(0, max_start_idx + 1, step_samples):
        rms = _audio_rms(region[offset_idx : offset_idx + win_samples])
        if rms > best_rms:
            best_rms = rms
            best_idx = offset_idx
    if max_start_idx % step_samples != 0:
        rms = _audio_rms(region[max_start_idx : max_start_idx + win_samples])
        if rms > best_rms:
            best_rms = rms
            best_idx = max_start_idx
    if best_rms < AUDIO_SILENCE_RMS_THRESHOLD:
        return None
    return region_start + best_idx / VAD_SAMPLE_RATE, win_len


def _encode_reference_audio_segment(
    source: Path,
    output_dir: str | Path,
    *,
    filename: str,
    start_seconds: float,
    clip_seconds: float,
    min_seconds: float,
) -> tuple[Path, float] | None:
    started = time.monotonic()
    destination_dir = Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / filename
    command = [
        utils.get_ffmpeg_binary(),
        "-y",
        "-v",
        "error",
        "-ss",
        f"{start_seconds:.3f}",
        "-t",
        f"{clip_seconds:.3f}",
        "-i",
        str(source),
        "-vn",
        "-acodec",
        "libmp3lame",
        "-b:a",
        "128k",
        "-ar",
        "44100",
        str(destination),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True)
        if not destination.is_file():
            logger.warning(
                "pipeline timing: stage=ref_audio_encode, codec=libmp3lame, result=missing, elapsed_s={:.3f}",
                time.monotonic() - started,
            )
            return None
        size = destination.stat().st_size
        if size <= 0 or size > MAX_AUDIO_REFERENCE_BYTES:
            destination.unlink(missing_ok=True)
            logger.warning(
                "pipeline timing: stage=ref_audio_encode, codec=libmp3lame, result=invalid_size, elapsed_s={:.3f}",
                time.monotonic() - started,
            )
            return None
        decoded = _decode_audio_mono_16k(destination)
        if decoded is None:
            destination.unlink(missing_ok=True)
            logger.warning(
                "pipeline timing: stage=ref_audio_encode, codec=libmp3lame, result=unreadable, elapsed_s={:.3f}",
                time.monotonic() - started,
            )
            return None
        mp3_samples, actual_duration = decoded
        if actual_duration + 1e-3 < min_seconds or not _is_audio_non_silent(mp3_samples):
            destination.unlink(missing_ok=True)
            logger.info(
                "pipeline timing: stage=ref_audio_encode, codec=libmp3lame, result=silent_or_short, elapsed_s={:.3f}",
                time.monotonic() - started,
            )
            return None
        logger.info(
            "pipeline timing: stage=ref_audio_encode, codec=libmp3lame, duration_s={:.3f}, result=ok, elapsed_s={:.3f}",
            actual_duration,
            time.monotonic() - started,
        )
        return destination, actual_duration
    except Exception as exc:
        destination.unlink(missing_ok=True)
        logger.warning(
            "pipeline timing: stage=ref_audio_encode, codec=libmp3lame, result=failed, error={}, elapsed_s={:.3f}",
            type(exc).__name__,
            time.monotonic() - started,
        )
        logger.warning(
            f"could not extract reference audio from {source.name}: {type(exc).__name__}"
        )
        return None


def extract_reference_audio(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    filename: str,
    min_seconds: float,
    max_seconds: float = DEFAULT_AUDIO_REFERENCE_MAX_SECONDS,
) -> tuple[Path, float] | None:
    """Extract a bounded MP3 reference audio segment within provider duration limits."""
    source = Path(video_path)
    if not source.is_file():
        return None
    try:
        decoded = _decode_audio_mono_16k(source)
    except Exception as exc:
        logger.warning(
            f"could not inspect audio stream in {source.name}: {type(exc).__name__}"
        )
        return None
    if decoded is None:
        return None
    samples, audio_duration = decoded
    if audio_duration + 1e-3 < min_seconds:
        logger.info(
            f"skipping reference audio from {source.name}: "
            f"duration={audio_duration:.2f}s < min={min_seconds:.2f}s"
        )
        return None

    window = _find_non_silent_window(
        samples,
        region_start=0.0,
        region_end=audio_duration,
        min_seconds=min_seconds,
        max_seconds=max_seconds,
    )
    if window is None:
        return None
    start_seconds, clip_seconds = window
    return _encode_reference_audio_segment(
        source,
        output_dir,
        filename=filename,
        start_seconds=start_seconds,
        clip_seconds=clip_seconds,
        min_seconds=min_seconds,
    )


def audio_file_to_data_uri(audio_path: str | Path) -> str:
    encoded = base64.b64encode(Path(audio_path).read_bytes()).decode("ascii")
    return f"data:audio/mp3;base64,{encoded}"


def _replace_media_placeholders(prompt: str, refs: ShotReferences, *, provider: str) -> str:
    """Translate neutral @imgN placeholders into provider-native reference syntax."""
    mapping: dict[str, str] = {}
    if refs.first_frame_ref_id:
        mapping[refs.first_frame_ref_id.lower()] = (
            "首帧画面" if provider == "volcengine_seedance" else "the first frame"
        )
    if refs.last_frame_ref_id:
        mapping[refs.last_frame_ref_id.lower()] = (
            "尾帧画面" if provider == "volcengine_seedance" else "the last frame"
        )
    for position, ref_id in enumerate(refs.image_ref_ids, start=1):
        if ref_id:
            mapping[ref_id.lower()] = (
                f"@图片{position}" if provider == "volcengine_seedance" else f"@Image{position}"
            )
    if not mapping:
        return prompt

    def repl(match: re.Match[str]) -> str:
        key = match.group(1).lower()
        return mapping.get(key, match.group(0))

    return re.sub(r"@(img[1-9]\d*)\b", repl, prompt, flags=re.IGNORECASE)


def augment_prompt_with_references(
    prompt: str,
    refs: ShotReferences,
    *,
    provider: str,
    include_audio: bool | None = None,
) -> str:
    """Prepend provider-specific continuity bindings for reference images and audio."""
    has_first = bool(refs.first_frame_uri or refs.first_frame_path)
    has_last = bool(refs.last_frame_uri or refs.last_frame_path)
    has_images = bool(refs.image_data_uris or refs.image_paths)
    has_audio = (
        bool(refs.audio_path or refs.audio_data_uri)
        if include_audio is None
        else bool(include_audio)
    )
    if not has_first and not has_last and not has_images and not has_audio:
        return prompt

    prompt = _replace_media_placeholders(prompt, refs, provider=provider)
    has_user_images = (
        has_first
        or has_last
        or any(role in {"user_reference", "user_anchor"} for role in refs.image_roles)
    )

    parts: list[str] = []
    if has_user_images:
        if provider == "volcengine_seedance":
            if has_first and has_last:
                parts.append(
                    "首尾帧控制说明：以提供的首帧画面作为起始画面、尾帧画面作为结束画面，平滑自然地衔接中间动作与镜头运动，保持主体与场景一致。"
                )
            elif has_first:
                parts.append(
                    "首帧控制说明：以提供的首帧画面作为起始画面自然展开动态动作与运镜，严格保持首帧中的主体外观、构图与场景风格。"
                )
            if has_images:
                descs: list[str] = []
                for idx, role in enumerate(refs.image_roles, start=1):
                    if role == "user_reference":
                        descs.append(
                            f"@图片{idx}为用户提供的原始参考图，请严格保持与@图片{idx}一致的主体外观、关键细节与核心视觉风格"
                        )
                    elif role == "user_anchor":
                        descs.append(
                            f"@图片{idx}为用户提供的原始主体锚定图，请全程严格保持与@图片{idx}一致的人物/商品外观、细节与画风"
                        )
                    elif role == "previous_tail":
                        descs.append(f"@图片{idx}为上一镜头的近尾画面，用于自然承接场景光影与转场")
                    elif role == "first_anchor":
                        descs.append(f"@图片{idx}为第1镜头的锚定画面，用于保持整体画风与场景一致")
                    else:
                        descs.append(f"@图片{idx}为参考画面")
                parts.append("参考素材说明：" + "；".join(descs) + "。")
            if has_audio:
                if refs.audio_role == "music_only":
                    parts.append(
                        "@音频1为前序镜头的纯配乐参考：本镜头无台词、无旁白、无人声，仅延续@音频1的背景音乐风格、配器与氛围，严禁生成任何说话声或复述前序台词。"
                    )
                else:
                    parts.append(
                        "@音频1为前序镜头的音色与配乐参考：仅继承@音频1的旁白音色、说话风格与背景音乐基调，严禁复述或重复@音频1中的旧台词，严格只说本镜头指定的新台词。"
                    )
        else:
            if has_first and has_last:
                parts.append(
                    "Keyframe control: start from the provided first frame and transition smoothly to the provided last frame while preserving subject identity, scene layout, and lighting."
                )
            elif has_first:
                parts.append(
                    "Keyframe control: begin directly from the provided first frame and animate the scene naturally while preserving subject appearance, wardrobe, objects, and visual style."
                )
            if has_images:
                descs = []
                for idx, role in enumerate(refs.image_roles, start=1):
                    if role == "user_reference":
                        descs.append(
                            f"@Image{idx} is the user-provided reference image; strictly preserve its subject identity, key product/character details, and core visual style"
                        )
                    elif role == "user_anchor":
                        descs.append(
                            f"@Image{idx} is the user's original anchor image; strictly preserve its subject identity, key details, and rendering style throughout this shot"
                        )
                    elif role == "previous_tail":
                        descs.append(
                            f"@Image{idx} is the near-end frame of the immediately preceding shot for seamless lighting and motion transition"
                        )
                    elif role == "first_anchor":
                        descs.append(
                            f"@Image{idx} is the anchor frame from Shot 1 establishing overall visual consistency"
                        )
                    else:
                        descs.append(f"@Image{idx} is a visual reference image")
                parts.append("Reference media: " + "; ".join(descs) + ".")
            if has_audio:
                if refs.audio_role == "music_only":
                    parts.append(
                        "Audio 1 is a music and ambience reference from an earlier shot: "
                        "this shot has NO spoken dialogue or narration; inherit ONLY Audio 1's background music style, "
                        "instrumentation, and atmosphere, and do NOT generate any speech or narrator voice."
                    )
                else:
                    parts.append(
                        "Audio 1 is a voice and soundtrack reference from an earlier shot: "
                        "inherit ONLY Audio 1's narrator voice timbre, pitch, pacing, and background music tone; "
                        "do NOT repeat or replay the spoken words from Audio 1—speak strictly the new line specified for this shot."
                    )
        header = " ".join(parts)
        return f"{header}\n\n{prompt}" if header else prompt

    if provider == "volcengine_seedance":
        if refs.image_roles == ("previous_tail",):
            parts.append(
                "参考素材说明：@图片1为上一镜头的近尾画面，请保持与@图片1一致的角色外貌、服装、场景布置、光影与整体画风，并自然承接画面。"
            )
        elif refs.image_roles == ("first_anchor", "previous_tail"):
            parts.append(
                "参考素材说明：@图片1为第1镜头的锚定画面，用于锁定主体外貌、服装、场景与画风；@图片2为上一镜头的近尾画面，用于自然衔接转场。请全程保持与@图片1一致的主体形象与画风，同时顺畅承接@图片2。"
            )
        elif refs.image_roles == ("first_anchor",):
            parts.append(
                "参考素材说明：@图片1为第1镜头的锚定画面，用于锁定主体外貌、服装、场景布置、光影与整体画风，请全程保持与@图片1一致。"
            )
        elif has_images:
            parts.append(
                "参考素材说明：@图片1为前序镜头参考画面，请保持一致的主体形象、场景布置、光影与整体画风。"
            )
        if has_audio:
            if refs.audio_role == "music_only":
                parts.append(
                    "@音频1为前序镜头的纯配乐参考：本镜头无台词、无旁白、无人声，仅延续@音频1的背景音乐风格、配器与氛围，严禁生成任何说话声或复述前序台词。"
                )
            else:
                parts.append(
                    "@音频1为前序镜头的音色与配乐参考：仅继承@音频1的旁白音色、说话风格与背景音乐基调，严禁复述或重复@音频1中的旧台词，严格只说本镜头指定的新台词。"
                )
    else:
        if refs.image_roles == ("previous_tail",):
            parts.append(
                "Continuity references: Image 1 is the near-end frame of the immediately preceding shot. "
                "Maintain consistent subject appearance, wardrobe, setting, lighting, color palette, and visual style from Image 1 while continuing seamlessly."
            )
        elif refs.image_roles == ("first_anchor", "previous_tail"):
            parts.append(
                "Continuity references: Image 1 is the anchor frame from Shot 1 establishing the core subject appearance, wardrobe, setting, and visual style; "
                "Image 2 is the near-end frame of the immediately preceding shot for seamless transition. "
                "Keep identity, wardrobe, lighting, and rendering style consistent with Image 1 while continuing naturally from Image 2."
            )
        elif refs.image_roles == ("first_anchor",):
            parts.append(
                "Continuity references: Image 1 is the anchor frame from Shot 1 establishing the core subject appearance, wardrobe, setting, lighting, and visual style. "
                "Keep identity, wardrobe, lighting, and rendering style consistent with Image 1."
            )
        elif has_images:
            parts.append(
                "Continuity references: Image 1 is a visual reference frame from a preceding shot. "
                "Maintain consistent subject appearance, wardrobe, setting, lighting, and visual style."
            )
        if has_audio:
            if refs.audio_role == "music_only":
                parts.append(
                    "Audio 1 is a music and ambience reference from an earlier shot: "
                    "this shot has NO spoken dialogue or narration; inherit ONLY Audio 1's background music style, "
                    "instrumentation, and atmosphere, and do NOT generate any speech or narrator voice."
                )
            else:
                parts.append(
                    "Audio 1 is a voice and soundtrack reference from an earlier shot: "
                    "inherit ONLY Audio 1's narrator voice timbre, pitch, pacing, and background music tone; "
                    "do NOT repeat or replay the spoken words from Audio 1—speak strictly the new line specified for this shot."
                )

    header = " ".join(parts)
    return f"{header}\n\n{prompt}" if header else prompt


class ReferenceSession:
    """Caches extracted anchor frames, audio references, and temporary uploads across a task."""

    def __init__(self, work_dir: str | Path):
        self.work_dir = Path(work_dir)
        self._anchor_cache: dict[str, str | None] = {}
        self._user_image_uri_cache: dict[str, str] = {}
        self._audio_analysis_cache: dict[
            str, tuple[np.ndarray, float, list[tuple[float, float]] | None] | None
        ] = {}
        self._audio_cache: dict[tuple[str, float, str], tuple[Path, float] | None] = {}
        self.wan3_oss_cache: dict[tuple[str, str, str], str | None] = {}

    def _user_image_uri(self, file_path: str, media_type: str = "") -> str:
        if file_path not in self._user_image_uri_cache:
            self._user_image_uri_cache[file_path] = image_file_to_data_uri(file_path, media_type)
        return self._user_image_uri_cache[file_path]

    def _anchor_frame(self, clip_path: str) -> str | None:
        if clip_path not in self._anchor_cache:
            self._anchor_cache[clip_path] = extract_frame_data_uri(clip_path, mode="anchor")
        return self._anchor_cache[clip_path]

    def _analyze_audio(
        self, clip_path: str
    ) -> tuple[np.ndarray, float, list[tuple[float, float]] | None] | None:
        if clip_path not in self._audio_analysis_cache:
            source = Path(clip_path)
            if not source.is_file():
                self._audio_analysis_cache[clip_path] = None
            else:
                decode_started = time.monotonic()
                try:
                    decoded = _decode_audio_mono_16k(source)
                except Exception as exc:
                    logger.warning(
                        "pipeline timing: stage=ref_audio_decode, result=failed, error={}, elapsed_s={:.3f}",
                        type(exc).__name__,
                        time.monotonic() - decode_started,
                    )
                    logger.warning(
                        f"could not inspect audio stream in {source.name}: {type(exc).__name__}"
                    )
                    decoded = None
                if decoded is None:
                    self._audio_analysis_cache[clip_path] = None
                else:
                    samples, duration = decoded
                    logger.info(
                        "pipeline timing: stage=ref_audio_decode, duration_s={:.3f}, result=ok, elapsed_s={:.3f}",
                        duration,
                        time.monotonic() - decode_started,
                    )
                    speech = _detect_speech_segments(samples)
                    self._audio_analysis_cache[clip_path] = (samples, duration, speech)
        return self._audio_analysis_cache[clip_path]

    def _extract_cached_audio(
        self,
        clip_path: str,
        *,
        shot_index: int,
        min_seconds: float,
        purpose: str,
    ) -> tuple[Path, float] | None:
        key = (clip_path, min_seconds, purpose)
        if key in self._audio_cache:
            return self._audio_cache[key]

        analysis = self._analyze_audio(clip_path)
        if analysis is None:
            self._audio_cache[key] = None
            return None
        samples, duration, speech = analysis
        if duration + 1e-3 < min_seconds:
            self._audio_cache[key] = None
            return None

        window: tuple[float, float] | None = None
        if purpose == "voice":
            if speech:
                window = _speech_reference_window(
                    duration,
                    speech,
                    min_seconds=min_seconds,
                    max_seconds=DEFAULT_AUDIO_REFERENCE_MAX_SECONDS,
                )
        elif purpose == "energy":
            window = _find_non_silent_window(
                samples,
                region_start=0.0,
                region_end=duration,
                min_seconds=min_seconds,
                max_seconds=DEFAULT_AUDIO_REFERENCE_MAX_SECONDS,
            )
        elif purpose == "music_whole":
            if speech is not None and not speech:
                window = _find_non_silent_window(
                    samples,
                    region_start=0.0,
                    region_end=duration,
                    min_seconds=min_seconds,
                    max_seconds=DEFAULT_AUDIO_REFERENCE_MAX_SECONDS,
                )
        elif purpose == "music_gap":
            if speech:
                gaps = _non_speech_music_gaps(
                    duration,
                    speech,
                    margin=MUSIC_SPEECH_MARGIN_SECONDS,
                )
                gaps.sort(key=lambda item: item[1] - item[0], reverse=True)
                for gap_start, gap_end in gaps:
                    if gap_end - gap_start + 1e-3 < min_seconds:
                        continue
                    candidate = _find_non_silent_window(
                        samples,
                        region_start=gap_start,
                        region_end=gap_end,
                        min_seconds=min_seconds,
                        max_seconds=DEFAULT_AUDIO_REFERENCE_MAX_SECONDS,
                    )
                    if candidate is not None:
                        window = candidate
                        break

        if window is None:
            self._audio_cache[key] = None
            return None

        start_seconds, clip_seconds = window
        extracted = _encode_reference_audio_segment(
            Path(clip_path),
            self.work_dir,
            filename=f"ref-audio-shot-{shot_index}-{purpose}.mp3",
            start_seconds=start_seconds,
            clip_seconds=clip_seconds,
            min_seconds=min_seconds,
        )
        self._audio_cache[key] = extracted
        return extracted

    def _select_audio_reference(
        self,
        completed_clips: Sequence[tuple[int, str, Any]],
        *,
        min_seconds: float,
        current_has_narration: bool,
    ) -> tuple[Path, float, int, str] | None:
        if current_has_narration:
            spoken_candidates = [
                entry for entry in completed_clips if _has_spoken_narration(entry[2])
            ]
            for pos, clip_path, plan in spoken_candidates:
                shot_num = getattr(plan, "index", pos + 1)
                extracted = self._extract_cached_audio(
                    clip_path,
                    shot_index=shot_num,
                    min_seconds=min_seconds,
                    purpose="voice",
                )
                if extracted is not None:
                    return extracted[0], extracted[1], shot_num, "voice_and_music"

            fallback_candidates = list(spoken_candidates) + [
                entry for entry in reversed(completed_clips) if entry not in spoken_candidates
            ]
            for pos, clip_path, plan in fallback_candidates:
                shot_num = getattr(plan, "index", pos + 1)
                extracted = self._extract_cached_audio(
                    clip_path,
                    shot_index=shot_num,
                    min_seconds=min_seconds,
                    purpose="energy",
                )
                if extracted is not None:
                    return extracted[0], extracted[1], shot_num, "voice_and_music"
            return None

        # Silent current shot: prefer whole speech-free tracks, then cut pure-music gaps.
        for pos, clip_path, plan in reversed(completed_clips):
            shot_num = getattr(plan, "index", pos + 1)
            extracted = self._extract_cached_audio(
                clip_path,
                shot_index=shot_num,
                min_seconds=min_seconds,
                purpose="music_whole",
            )
            if extracted is not None:
                return extracted[0], extracted[1], shot_num, "music_only"

        for pos, clip_path, plan in reversed(completed_clips):
            shot_num = getattr(plan, "index", pos + 1)
            extracted = self._extract_cached_audio(
                clip_path,
                shot_index=shot_num,
                min_seconds=min_seconds,
                purpose="music_gap",
            )
            if extracted is not None:
                return extracted[0], extracted[1], shot_num, "music_only"
        return None

    def build_for_shot(
        self,
        shot_position: int,
        completed_clips: Sequence[tuple[int, str, Any]],
        *,
        run_config,
        current_plan: Any = None,
        serial_enabled: bool = True,
    ) -> ShotReferences | None:
        user_media = tuple(getattr(current_plan, "user_media", ()) or ())
        can_use_serial = bool(serial_enabled and shot_position > 0 and completed_clips)
        if not user_media and not can_use_serial:
            return None
        started = time.monotonic()

        source = getattr(run_config, "source", "")
        family = str(getattr(run_config, "model_family", "") or "").strip().lower()
        exclusive = bool(
            getattr(run_config, "keyframe_reference_exclusive", source == "wan3")
        )

        def _encode_or_defer(item: Any) -> tuple[str | None, str | None]:
            file_path = str(item.file_path)
            size_bytes = int(getattr(item, "size_bytes", 0) or 0)
            if size_bytes <= 0:
                try:
                    size_bytes = Path(file_path).stat().st_size
                except OSError:
                    size_bytes = 0
            # Hybrid Wan3 transfer: <= 4MB inline Base64; > 4MB upload via temporary OSS.
            if source == "wan3" and size_bytes > WAN3_INLINE_IMAGE_MAX_BYTES:
                return None, file_path
            return self._user_image_uri(file_path, getattr(item, "media_type", "")), file_path

        first_frame_uri: str | None = None
        first_frame_path: str | None = None
        first_frame_ref_id: str | None = None
        last_frame_uri: str | None = None
        last_frame_path: str | None = None
        last_frame_ref_id: str | None = None

        image_uris: list[str] = []
        image_paths: list[str | None] = []
        image_roles: list[str] = []
        image_ref_ids: list[str | None] = []
        video_paths: list[str | None] = []
        video_roles: list[str] = []
        video_ref_ids: list[str | None] = []

        for item in user_media:
            if item.role == "first_frame":
                uri, path = _encode_or_defer(item)
                first_frame_uri = uri
                first_frame_path = path
                first_frame_ref_id = item.ref_id
            elif item.role == "last_frame":
                uri, path = _encode_or_defer(item)
                last_frame_uri = uri
                last_frame_path = path
                last_frame_ref_id = item.ref_id
            elif item.role == "reference_image":
                uri, path = _encode_or_defer(item)
                image_uris.append(uri or "")
                image_paths.append(path)
                image_roles.append("user_anchor" if getattr(item, "is_anchor", False) else "user_reference")
                image_ref_ids.append(item.ref_id)
            elif item.role in {"reference_video", "source_video"}:
                video_paths.append(str(item.file_path))
                video_roles.append(item.role)
                video_ref_ids.append(item.ref_id)

        # Multi-shot end-frame continuity: if shot > 1 specifies last_frame without first_frame,
        # bridge seamlessly from the previous shot's tail frame as first_frame.
        if (last_frame_uri or last_frame_path) and not (first_frame_uri or first_frame_path):
            if shot_position > 0 and completed_clips:
                prev_tail = extract_frame_data_uri(completed_clips[-1][1], mode="tail")
                if prev_tail:
                    first_frame_uri = prev_tail

        has_keyframes = bool(first_frame_uri or first_frame_path or last_frame_uri or last_frame_path)
        has_user_ref_images = bool(image_roles)

        anchor_shot: int | None = None
        tail_shot: int | None = None
        audio_path: str | None = None
        audio_data_uri: str | None = None
        audio_duration = 0.0
        audio_shot: int | None = None
        audio_role = ""

        # Wan3 strictly separates keyframe family (first_frame/last_frame) from reference family
        # (reference_image/reference_audio). Never mix serial references into a keyframe shot.
        allow_reference_family = not (exclusive and has_keyframes)

        if allow_reference_family and can_use_serial:
            first_pos, first_path, first_plan = completed_clips[0]
            prev_pos, prev_path, prev_plan = completed_clips[-1]
            first_shot_num = getattr(first_plan, "index", first_pos + 1)
            prev_shot_num = getattr(prev_plan, "index", prev_pos + 1)

            if has_user_ref_images:
                # Dual-anchor strategy: user's original image replaces Shot 1's extracted anchor;
                # append only the previous shot's near-end frame for smooth lighting/motion continuity.
                tail_uri = extract_frame_data_uri(prev_path, mode="tail")
                if tail_uri:
                    image_uris.append(tail_uri)
                    image_paths.append(None)
                    image_roles.append("previous_tail")
                    image_ref_ids.append(None)
                    tail_shot = prev_shot_num
            elif shot_position == 1:
                tail_uri = extract_frame_data_uri(prev_path, mode="tail")
                if tail_uri:
                    image_uris.append(tail_uri)
                    image_paths.append(None)
                    image_roles.append("previous_tail")
                    image_ref_ids.append(None)
                    tail_shot = prev_shot_num
            else:
                anchor_uri = self._anchor_frame(first_path)
                if anchor_uri:
                    image_uris.append(anchor_uri)
                    image_paths.append(None)
                    image_roles.append("first_anchor")
                    image_ref_ids.append(None)
                    anchor_shot = first_shot_num
                tail_uri = extract_frame_data_uri(prev_path, mode="tail")
                if tail_uri:
                    image_uris.append(tail_uri)
                    image_paths.append(None)
                    image_roles.append("previous_tail")
                    image_ref_ids.append(None)
                    tail_shot = prev_shot_num

            has_any_visual = bool(
                first_frame_uri
                or first_frame_path
                or last_frame_uri
                or last_frame_path
                or any(image_uris)
                or any(image_paths)
            )
            seedance_20_needs_visual = (
                source == "volcengine_seedance"
                and family.startswith("seedance-2.0")
                and not has_any_visual
            )
            if getattr(run_config, "generate_audio", False) and not seedance_20_needs_visual:
                min_seconds = PROVIDER_MIN_AUDIO_SECONDS.get(source, 2.0)
                current_has_narration = (
                    True if current_plan is None else _has_spoken_narration(current_plan)
                )
                selected = self._select_audio_reference(
                    completed_clips,
                    min_seconds=min_seconds,
                    current_has_narration=current_has_narration,
                )
                if selected is not None:
                    extracted_path, audio_duration, audio_shot, audio_role = selected
                    audio_path = str(extracted_path)
                    if source == "volcengine_seedance":
                        audio_data_uri = audio_file_to_data_uri(extracted_path)

        refs = ShotReferences(
            image_data_uris=tuple(image_uris),
            image_roles=tuple(image_roles),
            audio_path=audio_path,
            audio_data_uri=audio_data_uri,
            audio_duration=audio_duration,
            audio_source_shot=audio_shot,
            audio_role=audio_role,
            anchor_source_shot=anchor_shot,
            tail_source_shot=tail_shot,
            first_frame_uri=first_frame_uri,
            first_frame_path=first_frame_path,
            first_frame_ref_id=first_frame_ref_id,
            last_frame_uri=last_frame_uri,
            last_frame_path=last_frame_path,
            last_frame_ref_id=last_frame_ref_id,
            image_paths=tuple(image_paths),
            image_ref_ids=tuple(image_ref_ids),
            video_paths=tuple(video_paths),
            video_roles=tuple(video_roles),
            video_ref_ids=tuple(video_ref_ids),
        )
        logger.info(
            "pipeline timing: stage=extracting_reference, shot={}, provider={}, first_frame={}, last_frame={}, images={}, has_audio={}, result={}, elapsed_s={:.3f}",
            getattr(current_plan, "index", shot_position + 1),
            source,
            bool(first_frame_uri or first_frame_path),
            bool(last_frame_uri or last_frame_path),
            len(image_roles),
            bool(audio_path or audio_data_uri),
            "ok" if refs.has_media else "empty",
            time.monotonic() - started,
        )
        return refs if refs.has_media else None
