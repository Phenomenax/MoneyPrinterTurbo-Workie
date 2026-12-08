"""FFmpeg concatenation, codec auto-detection, and lazy-loaded MoviePy video rendering."""

from __future__ import annotations

import gc
import hashlib
import itertools
import math
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from functools import lru_cache
from typing import Callable, List

from loguru import logger

from app.config import config
from app.models import const
from app.models.schema import (
    ImageMotion,
    MaterialInfo,
    VideoAspect,
    VideoConcatMode,
    VideoFitMode,
    VideoParams,
    VideoTransitionMode,
)
from app.services import bgm as bgm_service
from app.utils import file_security, logging_utils, utils


def __getattr__(name: str):
    if name in {
        "AudioFileClip",
        "ColorClip",
        "CompositeAudioClip",
        "CompositeVideoClip",
        "ImageClip",
        "TextClip",
        "VideoFileClip",
        "afx",
        "concatenate_videoclips",
    }:
        import moviepy

        value = getattr(moviepy, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class SubClippedVideoClip:
    def __init__(
        self,
        file_path,
        start_time=None,
        end_time=None,
        width=None,
        height=None,
        duration=None,
        source_file_path=None,
    ):
        self.file_path = file_path
        self.start_time = start_time
        self.end_time = end_time
        self.width = width
        self.height = height
        self.source_file_path = source_file_path or file_path
        self.duration = (end_time - start_time) if duration is None else duration


audio_codec = "aac"
audio_bitrate = "192k"
fps = 30
_VIDEO_DURATION_SAFETY_MARGIN = 0.1
_MIN_MATERIAL_DIMENSION = 480
_MIN_DIMENSION_TOLERANCE = 10
_CLIP_PROCESSING_CONCURRENCY = 1
_DEFAULT_VIDEO_CODEC = "libx264"
_AUTO_VIDEO_CODEC = "auto"
_FFMPEG_CONCAT_HEARTBEAT_SECONDS = 30.0
_DEFAULT_FFMPEG_CONCAT_TIMEOUT_SECONDS = 3600
_SUPPORTED_VIDEO_CODECS = (
    "auto",
    "libx264",
    "h264_nvenc",
    "h264_amf",
    "h264_qsv",
    "h264_mf",
    "h264_videotoolbox",
)
_HARDWARE_PROBE_TIMEOUT_SECONDS = 5
_runtime_disabled_video_codecs: set[str] = set()
_BT709_VIDEO_FILTER = (
    "scale=out_color_matrix=bt709:out_range=tv,"
    "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
)
_BT709_FFMPEG_PARAMS = ["-vf", _BT709_VIDEO_FILTER]


def _get_clip_processing_concurrency() -> int:
    try:
        concurrency = int(config.app.get("video_clip_concurrency", _CLIP_PROCESSING_CONCURRENCY))
    except (TypeError, ValueError):
        concurrency = _CLIP_PROCESSING_CONCURRENCY
    return max(1, min(8, concurrency))


def _get_required_video_duration(audio_duration: float) -> float:
    if audio_duration <= 0:
        return 0.0
    return audio_duration + _VIDEO_DURATION_SAFETY_MARGIN


def is_material_resolution_acceptable(width: int, height: int) -> bool:
    min_dim = _MIN_MATERIAL_DIMENSION - _MIN_DIMENSION_TOLERANCE
    return min(width, height) >= min_dim


def get_ffmpeg_binary() -> str:
    return utils.get_ffmpeg_binary()


def _get_configured_video_codec() -> str:
    configured = str(config.app.get("video_codec", _AUTO_VIDEO_CODEC) or _AUTO_VIDEO_CODEC).strip()
    if configured not in _SUPPORTED_VIDEO_CODECS:
        logger.warning(f"unsupported video codec configured: {configured}, fallback to {_DEFAULT_VIDEO_CODEC}")
        return _DEFAULT_VIDEO_CODEC
    return configured


def _auto_video_codec_candidates() -> tuple[str, ...]:
    return ("h264_videotoolbox",) if sys.platform == "darwin" else ("h264_nvenc",)


@lru_cache(maxsize=16)
def _ffmpeg_encoder_exists(ffmpeg_binary: str, codec: str) -> bool:
    try:
        result = subprocess.run(
            [ffmpeg_binary, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and codec in result.stdout


@lru_cache(maxsize=16)
def _ffmpeg_encoder_usable(ffmpeg_binary: str, codec: str) -> bool:
    if codec == _DEFAULT_VIDEO_CODEC:
        return True
    if not _ffmpeg_encoder_exists(ffmpeg_binary, codec):
        return False
    command = [
        ffmpeg_binary,
        "-hide_banner",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.04:r=25",
        "-frames:v",
        "1",
        "-c:v",
        codec,
        "-pix_fmt",
        "yuv420p",
        "-f",
        "null",
        "-",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=_HARDWARE_PROBE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _resolve_auto_video_codec() -> str:
    ffmpeg_binary = utils.get_ffmpeg_binary()
    for candidate in _auto_video_codec_candidates():
        if candidate in _runtime_disabled_video_codecs:
            continue
        if _ffmpeg_encoder_usable(ffmpeg_binary, candidate):
            logger.info(f"auto-selected hardware video codec: {candidate}")
            return candidate
    return _DEFAULT_VIDEO_CODEC


def _get_effective_video_codec(preferred_codec: str | None = None) -> str:
    selected_codec = preferred_codec or _get_configured_video_codec()
    if selected_codec == _AUTO_VIDEO_CODEC:
        return _resolve_auto_video_codec()
    if selected_codec == _DEFAULT_VIDEO_CODEC:
        return _DEFAULT_VIDEO_CODEC
    if selected_codec in _runtime_disabled_video_codecs:
        return _DEFAULT_VIDEO_CODEC
    if not _ffmpeg_encoder_exists(utils.get_ffmpeg_binary(), selected_codec):
        return _DEFAULT_VIDEO_CODEC
    return selected_codec


def _disable_runtime_video_codec(codec: str, reason: str):
    if codec == _DEFAULT_VIDEO_CODEC:
        return
    _runtime_disabled_video_codecs.add(codec)
    logger.warning(f"video codec {codec} failed, fallback to {_DEFAULT_VIDEO_CODEC}. reason: {reason}")


def _get_temp_audio_dir(output_dir: str) -> str:
    return tempfile.gettempdir() if sys.platform == "win32" else output_dir


def _write_videofile_with_codec_fallback(
    clip, output_file: str, codec: str, atomic_output: bool = False, **kwargs
):
    kwargs.setdefault("ffmpeg_params", _BT709_FFMPEG_PARAMS)
    if atomic_output:
        output_dir = os.path.dirname(os.path.abspath(output_file))
        descriptor, temp_output = tempfile.mkstemp(
            prefix=f".{os.path.basename(output_file)}.",
            suffix=os.path.splitext(output_file)[1] or ".mp4",
            dir=output_dir,
        )
        os.close(descriptor)
        os.unlink(temp_output)
        try:
            used_codec = _write_videofile_with_codec_fallback(clip, temp_output, codec, **kwargs)
            os.replace(temp_output, output_file)
            return used_codec
        finally:
            try:
                os.unlink(temp_output)
            except OSError:
                pass

    effective_codec = _get_effective_video_codec(codec)
    try:
        clip.write_videofile(output_file, codec=effective_codec, **kwargs)
        return effective_codec
    except Exception as exc:
        if effective_codec == _DEFAULT_VIDEO_CODEC:
            raise
        clip.write_videofile(output_file, codec=_DEFAULT_VIDEO_CODEC, **kwargs)
        _disable_runtime_video_codec(effective_codec, str(exc))
        return _DEFAULT_VIDEO_CODEC


def _format_ffmpeg_concat_path(file_path: str) -> str:
    absolute_path = os.path.abspath(file_path).replace(os.sep, "/")
    return absolute_path.replace("'", "'\\''")


def _describe_concat_output_progress(output_file: str) -> str:
    try:
        size = os.path.getsize(output_file)
    except OSError:
        return "output size not available"
    return f"output size: {size / (1024 * 1024):.2f} MB"


def _run_concat_with_heartbeat(command: list[str], output_file: str):
    started_at = time.monotonic()
    stop_event = threading.Event()

    def log_heartbeat() -> None:
        while not stop_event.wait(_FFMPEG_CONCAT_HEARTBEAT_SECONDS):
            logger.info(
                "ffmpeg concat still running: "
                f"elapsed={time.monotonic() - started_at:.0f}s, "
                f"{_describe_concat_output_progress(output_file)}"
            )

    reporter = threading.Thread(
        target=logging_utils.bind_log_scope(log_heartbeat), daemon=True
    )
    reporter.start()
    try:
        configured_timeout = config.app.get(
            "ffmpeg_concat_timeout_seconds", _DEFAULT_FFMPEG_CONCAT_TIMEOUT_SECONDS
        )
        try:
            timeout_seconds = float(configured_timeout)
        except (TypeError, ValueError) as exc:
            raise ValueError("ffmpeg_concat_timeout_seconds must be positive") from exc
        if isinstance(configured_timeout, bool) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("ffmpeg_concat_timeout_seconds must be positive")
        try:
            return subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"ffmpeg concat exceeded {timeout_seconds:g} seconds") from exc
    finally:
        stop_event.set()


def concat_video_clips_with_ffmpeg(
    clip_files: List[str],
    output_file: str,
    threads: int,
    output_dir: str,
    max_duration: float | None = None,
    stream_copy: bool = False,
    preserve_audio: bool = False,
):
    concat_list_file = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix="ffmpeg-concat-",
            suffix=".txt",
            dir=output_dir,
            delete=False,
        ) as fp:
            concat_list_file = fp.name
            for clip_file in clip_files:
                fp.write(f"file '{_format_ffmpeg_concat_path(clip_file)}'\n")
    except Exception:
        if concat_list_file:
            delete_files(concat_list_file)
        raise

    staged_output = None

    def build_command(codec: str) -> list[str]:
        command = [
            utils.get_ffmpeg_binary(),
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_list_file,
            "-c:v",
            codec,
        ]
        if preserve_audio:
            command.extend(["-map", "0:v:0", "-map", "0:a:0", "-c:a", "aac", "-ar", "48000", "-ac", "2"])
        if codec == "copy" and not preserve_audio:
            command.extend(["-map", "0:v:0", "-an"])
        elif codec != "copy":
            command.extend(["-threads", str(threads or 2), "-vf", _BT709_VIDEO_FILTER, "-pix_fmt", "yuv420p"])
        if max_duration is not None and max_duration > 0:
            command.extend(["-t", f"{max_duration:.3f}"])
        command.append(staged_output)
        return command

    def run_concat(codec: str) -> str:
        result = _run_concat_with_heartbeat(build_command(codec), staged_output)
        if result.returncode != 0:
            raise RuntimeError((result.stderr or result.stdout or "").strip() or "ffmpeg concat failed")
        if codec == "copy" and os.path.getsize(staged_output) == 0:
            raise RuntimeError("ffmpeg concat produced no output")
        return codec

    try:
        descriptor, staged_output = tempfile.mkstemp(
            prefix=".ffmpeg-concat-",
            suffix=os.path.splitext(output_file)[1] or ".mp4",
            dir=os.path.dirname(os.path.abspath(output_file)),
        )
        os.close(descriptor)
        result_codec = None
        if stream_copy and max_duration is None:
            try:
                result_codec = run_concat("copy")
            except TimeoutError:
                raise
            except Exception as exc:
                logger.warning(f"ffmpeg stream copy failed, retrying with encoding: {exc}")
        if result_codec is None:
            effective_codec = _get_effective_video_codec()
            try:
                result_codec = run_concat(effective_codec)
            except TimeoutError:
                raise
            except Exception as exc:
                if effective_codec == _DEFAULT_VIDEO_CODEC:
                    raise
                result_codec = run_concat(_DEFAULT_VIDEO_CODEC)
                _disable_runtime_video_codec(effective_codec, str(exc))
        if os.path.getsize(staged_output) == 0:
            raise RuntimeError("ffmpeg concat produced no output")
        os.replace(staged_output, output_file)
        return result_codec
    finally:
        delete_files([concat_list_file, staged_output])


def _open_video_clip_quietly(video_path: str, **kwargs):
    from moviepy import VideoFileClip

    with open(os.devnull, "w", encoding="utf-8") as devnull, redirect_stdout(devnull):
        return VideoFileClip(video_path, **kwargs)


def _open_image_clip_with_fallback(image_path: str):
    import numpy as np
    from moviepy import ImageClip
    from PIL import Image, ImageOps

    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image)
        mode = "RGBA" if ("A" in image.getbands() or "transparency" in image.info) else "RGB"
        converted = image.convert(mode)
        frame = np.asarray(converted)
    return ImageClip(frame), image_path


def close_clip(clip):
    if clip is None:
        return
    try:
        if hasattr(clip, "reader") and clip.reader is not None:
            clip.reader.close()
        if hasattr(clip, "audio") and clip.audio is not None:
            if hasattr(clip.audio, "reader") and clip.audio.reader is not None:
                clip.audio.reader.close()
            del clip.audio
        if hasattr(clip, "mask") and clip.mask is not None:
            if hasattr(clip.mask, "reader") and clip.mask.reader is not None:
                clip.mask.reader.close()
            del clip.mask
        if hasattr(clip, "clips") and clip.clips:
            for child in clip.clips:
                close_clip(child)
        clip.close()
    except Exception as exc:
        logger.debug(f"close_clip ignored error: {exc}")
    gc.collect()


def delete_files(files: List[str] | str):
    if isinstance(files, str):
        files = [files]
    for file in dict.fromkeys(files):
        if not file:
            continue
        try:
            os.remove(file)
        except OSError:
            pass


def get_bgm_file(bgm_type: str = "random", bgm_file: str = ""):
    if not bgm_type:
        return ""
    if bgm_type == "custom" and bgm_file:
        try:
            return bgm_service.resolve_bgm_file(bgm_file)
        except ValueError as exc:
            logger.warning(f"ignore unsafe or missing custom bgm file: {bgm_file}, error: {exc}")
            return ""
    if bgm_type == "random":
        files = bgm_service.list_bgm_files()
        return random.choice(files) if files else ""
    return ""


def _fit_clip_to_canvas(
    clip,
    *,
    target_width: int,
    target_height: int,
    fit_mode: VideoFitMode | str = VideoFitMode.cover,
):
    source_width, source_height = (int(value) for value in clip.size)
    target_width, target_height = int(target_width), int(target_height)
    if min(source_width, source_height, target_width, target_height) <= 0:
        raise ValueError(
            f"video dimensions must be positive: source={source_width}x{source_height}, target={target_width}x{target_height}"
        )
    mode = VideoFitMode(fit_mode)
    if (source_width, source_height) == (target_width, target_height):
        return clip
    if source_width * target_height == source_height * target_width:
        return clip.resized(new_size=(target_width, target_height))

    width_scale = target_width / source_width
    height_scale = target_height / source_height
    if mode == VideoFitMode.cover:
        scale_factor = max(width_scale, height_scale)
        resized_width = max(target_width, math.ceil(source_width * scale_factor))
        resized_height = max(target_height, math.ceil(source_height * scale_factor))
        resized_clip = clip.resized(new_size=(resized_width, resized_height))
        return resized_clip.cropped(
            x1=max(0, (resized_width - target_width) // 2),
            y1=max(0, (resized_height - target_height) // 2),
            width=target_width,
            height=target_height,
        )

    from moviepy import ColorClip, CompositeVideoClip

    scale_factor = min(width_scale, height_scale)
    resized_width = max(1, min(target_width, int(source_width * scale_factor)))
    resized_height = max(1, min(target_height, int(source_height * scale_factor)))
    background = ColorClip(size=(target_width, target_height), color=(0, 0, 0)).with_duration(clip.duration)
    resized_clip = clip.resized(new_size=(resized_width, resized_height)).with_position("center")
    return CompositeVideoClip([background, resized_clip], size=(target_width, target_height)).with_duration(clip.duration)


def _fit_storyboard_playback(clip, target_seconds: float):
    duration = float(clip.duration or 0)
    if duration > target_seconds + 1e-3:
        return clip.subclipped(0, target_seconds)
    gap = target_seconds - duration
    if gap <= 1e-3:
        return clip
    if gap > (1.0 / fps) + 1e-3:
        raise RuntimeError(
            f"storyboard shot is short by {gap:.3f}s after playback speed; it was not padded from another shot"
        )
    from moviepy import ImageClip, concatenate_videoclips

    last_time = min(max(duration - (1.0 / fps), 0.0), max(duration - 1e-3, 0.0))
    pad = ImageClip(clip.get_frame(last_time)).with_duration(gap).with_fps(fps)
    fitted = concatenate_videoclips([clip, pad], method="compose")
    return fitted.subclipped(0, target_seconds) if fitted.duration > target_seconds + 1e-3 else fitted


def _combine_storyboard_shots(
    combined_video_path: str,
    video_paths: List[str],
    shot_plan: list,
    *,
    video_aspect: VideoAspect,
    video_transition_mode: VideoTransitionMode,
    threads: int,
    clip_speed: float,
    video_fit_mode: VideoFitMode,
    used_video_paths: List[str] | None,
    progress_callback: Callable[[float], None] | None,
) -> str:
    _ = video_transition_mode
    if len(video_paths) != len(shot_plan):
        raise RuntimeError(
            f"storyboard materials do not match the shot timeline: materials={len(video_paths)}, shots={len(shot_plan)}"
        )
    speed = utils.normalize_clip_speed(clip_speed)
    video_width, video_height = VideoAspect(video_aspect).to_resolution()
    fit_mode = VideoFitMode(video_fit_mode)
    output_dir = os.path.dirname(combined_video_path)
    clip_files: list[str] = []
    clip_codecs: set[str] = set()
    try:
        for index, (video_path, plan) in enumerate(zip(video_paths, shot_plan)):
            target = float(plan.target_playback_seconds)
            required_source = float(getattr(plan, "required_source_seconds", target * speed) or target * speed)
            source_clip = clip = clip_file = None
            try:
                source_clip = _open_video_clip_quietly(video_path, audio=False)
                source_duration = float(source_clip.duration or 0)
                allowed_shortfall = (1.0 / fps) * (required_source / target if target > 0 else 1.0)
                if source_duration + allowed_shortfall + 1e-4 < required_source:
                    raise RuntimeError(
                        f"shot {getattr(plan, 'index', index + 1)} material is too short: "
                        f"available={source_duration:.3f}s, required={required_source:.3f}s. "
                        "No additional paid generation was submitted."
                    )
                clip = source_clip.subclipped(0, min(source_duration, required_source))
                if speed != 1.0:
                    clip = clip.with_speed_scaled(speed)
                if tuple(clip.size) != (video_width, video_height):
                    clip = _fit_clip_to_canvas(
                        clip, target_width=video_width, target_height=video_height, fit_mode=fit_mode
                    )
                clip = _fit_storyboard_playback(clip, target)
                with tempfile.NamedTemporaryFile(
                    dir=output_dir or ".", prefix="temp-clip-", suffix=".mp4", delete=False
                ) as temporary_clip:
                    clip_file = temporary_clip.name
                clip_codec = _write_videofile_with_codec_fallback(
                    clip,
                    clip_file,
                    codec=_get_configured_video_codec(),
                    logger=None,
                    fps=fps,
                    threads=threads,
                    ffmpeg_params=[
                        "-vf",
                        f"{_BT709_VIDEO_FILTER},tpad=stop_mode=clone:stop=1",
                        "-frames:v",
                        str(int(round(target * fps))),
                    ],
                )
                clip_files.append(clip_file)
                clip_codecs.add(clip_codec)
                clip_file = None
                if used_video_paths is not None:
                    used_video_paths.append(video_path)
                if progress_callback is not None:
                    try:
                        progress_callback((index + 1) / len(shot_plan))
                    except Exception:
                        pass
            finally:
                close_clip(clip if clip is not None else source_clip)
                if clip_file:
                    delete_files(clip_file)
        concat_video_clips_with_ffmpeg(
            clip_files=clip_files,
            output_file=combined_video_path,
            threads=threads,
            output_dir=output_dir,
            max_duration=None,
            stream_copy=clip_codecs == {_DEFAULT_VIDEO_CODEC},
        )
    finally:
        delete_files(clip_files)
    return combined_video_path


def combine_videos(
    combined_video_path: str,
    video_paths: List[str],
    audio_file: str,
    video_aspect: VideoAspect = VideoAspect.portrait,
    video_concat_mode: VideoConcatMode = VideoConcatMode.random,
    video_transition_mode: VideoTransitionMode = None,
    max_clip_duration: int = 5,
    threads: int = 2,
    clip_speed: float = 1.0,
    video_fit_mode: VideoFitMode = VideoFitMode.cover,
    used_video_paths: List[str] | None = None,
    progress_callback: Callable[[float], None] | None = None,
    storyboard_shot_plan: list | None = None,
    **_extra,
) -> str:
    if storyboard_shot_plan is not None:
        return _combine_storyboard_shots(
            combined_video_path,
            video_paths,
            storyboard_shot_plan,
            video_aspect=video_aspect,
            video_transition_mode=video_transition_mode,
            threads=threads,
            clip_speed=clip_speed,
            video_fit_mode=video_fit_mode,
            used_video_paths=used_video_paths,
            progress_callback=progress_callback,
        )
    from app.services import voice

    audio_duration = voice.get_audio_duration(audio_file)
    required_video_duration = _get_required_video_duration(audio_duration)
    normalized_clip_speed = utils.normalize_clip_speed(clip_speed)
    source_clip_duration = max_clip_duration * normalized_clip_speed
    output_dir = os.path.dirname(combined_video_path)
    video_width, video_height = VideoAspect(video_aspect).to_resolution()
    fit_mode = VideoFitMode(video_fit_mode)
    concat_mode = VideoConcatMode(video_concat_mode or VideoConcatMode.random)

    subclipped_items: list[SubClippedVideoClip] = []
    for video_path in video_paths:
        clip = None
        try:
            clip = _open_video_clip_quietly(video_path)
            clip_duration = float(clip.duration)
            clip_w, clip_h = clip.size
        except Exception as exc:
            logger.warning(f"skipping unreadable video source: {video_path}, error={exc}")
            continue
        finally:
            close_clip(clip)
        start_time = 0.0
        while start_time < clip_duration:
            end_time = min(start_time + source_clip_duration, clip_duration)
            if end_time > start_time:
                subclipped_items.append(
                    SubClippedVideoClip(
                        file_path=video_path,
                        start_time=start_time,
                        end_time=end_time,
                        width=clip_w,
                        height=clip_h,
                        source_file_path=video_path,
                    )
                )
            start_time = end_time
            if concat_mode.value == VideoConcatMode.sequential.value:
                break
    if concat_mode.value == VideoConcatMode.random.value:
        random.shuffle(subclipped_items)

    def process_one(item: SubClippedVideoClip):
        source_clip = clip = clip_file = None
        try:
            source_clip = _open_video_clip_quietly(item.file_path)
            clip = source_clip.subclipped(item.start_time, item.end_time)
            if normalized_clip_speed != 1.0:
                clip = clip.with_speed_scaled(normalized_clip_speed)
            if tuple(clip.size) != (video_width, video_height):
                clip = _fit_clip_to_canvas(
                    clip, target_width=video_width, target_height=video_height, fit_mode=fit_mode
                )
            if clip.duration > max_clip_duration:
                clip = clip.subclipped(0, max_clip_duration)
            with tempfile.NamedTemporaryFile(
                dir=output_dir or ".", prefix="temp-clip-", suffix=".mp4", delete=False
            ) as tmp:
                clip_file = tmp.name
            _write_videofile_with_codec_fallback(
                clip, clip_file, codec=_get_configured_video_codec(), logger=None, fps=fps
            )
            saved_dur = clip.duration
            out = SubClippedVideoClip(
                file_path=clip_file,
                duration=saved_dur,
                width=video_width,
                height=video_height,
                source_file_path=item.source_file_path,
            )
            clip_file = None
            return out
        except Exception as exc:
            logger.error(f"failed to process clip: {exc}")
            return None
        finally:
            close_clip(clip if clip is not None else source_clip)
            if clip_file:
                delete_files(clip_file)

    processed_clips: list[SubClippedVideoClip] = []
    video_duration = 0.0
    workers = min(_get_clip_processing_concurrency(), max(1, len(subclipped_items)))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="clip-process") as executor:
        for processed in executor.map(logging_utils.bind_log_scope(process_one), subclipped_items):
            if processed is None:
                continue
            processed_clips.append(processed)
            video_duration += processed.duration
            if progress_callback is not None and required_video_duration > 0:
                try:
                    progress_callback(min(1.0, video_duration / required_video_duration))
                except Exception:
                    pass
            if video_duration >= required_video_duration:
                break

    if not processed_clips:
        if video_paths:
            raise RuntimeError("no readable video clips available for merging")
        return combined_video_path
    if video_duration < required_video_duration:
        base = processed_clips.copy()
        for clip in itertools.cycle(base):
            if video_duration >= required_video_duration:
                break
            processed_clips.append(clip)
            video_duration += clip.duration

    clip_files = [c.file_path for c in processed_clips]
    try:
        concat_video_clips_with_ffmpeg(
            clip_files=clip_files,
            output_file=combined_video_path,
            threads=threads,
            output_dir=output_dir,
            max_duration=audio_duration,
        )
        if used_video_paths is not None:
            elapsed = 0.0
            for c in processed_clips:
                if elapsed >= audio_duration:
                    break
                used_video_paths.append(c.source_file_path)
                elapsed += c.duration
    finally:
        delete_files(clip_files)
    return combined_video_path


def validate_subtitle_colors(params: VideoParams) -> None:
    if not params.subtitle_enabled:
        return
    from PIL import ImageColor

    colors = [("text_fore_color", params.text_fore_color)]
    if int(params.stroke_width) > 0:
        colors.append(("stroke_color", params.stroke_color))
    if isinstance(params.text_background_color, str):
        colors.append(("text_background_color", params.text_background_color))
    for field, value in colors:
        if value is None:
            continue
        try:
            ImageColor.getcolor(value, "RGBA")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid subtitle color: {field}") from exc


def subtitle_colors_are_indistinguishable(params: VideoParams) -> bool:
    if not params.subtitle_enabled or not params.text_background_color:
        return False

    def normalize(value):
        if isinstance(value, bool):
            return "#000000" if value else ""
        return str(value or "").strip().lower()

    text_color = normalize(params.text_fore_color)
    bg_color = normalize(params.text_background_color)
    return bool(text_color and text_color == bg_color)


def generate_video(
    video_path: str,
    audio_path: str,
    subtitle_path: str,
    output_file: str,
    params: VideoParams,
    bgm_file_override: str | None = None,
) -> bool:
    """Mux combined video with narration audio, optional BGM, and optional ASS subtitles via FFmpeg."""
    from pathlib import Path

    aspect = VideoAspect(params.video_aspect)
    width, height = aspect.to_resolution()
    use_bgm = bgm_service.should_use_bgm(params.bgm_type, params.bgm_volume)
    bgm_file = (
        bgm_file_override
        if bgm_file_override is not None
        else (get_bgm_file(params.bgm_type, params.bgm_file) if use_bgm else "")
    )
    voice_vol = 1.0 if params.voice_volume is None else float(params.voice_volume)
    bgm_vol = float(params.bgm_volume or 0.2) if bgm_file else 0.0
    out_resolved = Path(output_file).resolve()
    out_resolved.parent.mkdir(parents=True, exist_ok=True)

    has_subtitles = bool(params.subtitle_enabled and subtitle_path and os.path.isfile(subtitle_path))
    with tempfile.TemporaryDirectory(prefix="mpt-render-", dir=out_resolved.parent) as tmp:
        tmp_dir = Path(tmp)
        vf_parts: list[str] = []
        if has_subtitles:
            from app.services import storyboard_native_subtitles as nsub

            cues = nsub.load_srt_cues(subtitle_path)
            if cues:
                font_path = nsub.resolve_subtitle_font_path(params.font_name)
                font_family, font_bold = nsub.extract_font_face(font_path)
                fonts_dir = tmp_dir / "fonts"
                fonts_dir.mkdir(exist_ok=True)
                import shutil

                shutil.copyfile(font_path, fonts_dir / font_path.name)
                ass_text = nsub.build_ass_content(
                    cues,
                    params=params,
                    width=width,
                    height=height,
                    font_family=font_family,
                    font_bold=font_bold,
                )
                (tmp_dir / "sub.ass").write_text(ass_text, encoding="utf-8-sig")
                vf_parts.append("ass=filename=sub.ass:fontsdir=fonts")

        inputs = ["-i", str(Path(video_path).resolve()), "-i", str(Path(audio_path).resolve())]
        if bgm_file and os.path.isfile(bgm_file):
            inputs.extend(["-stream_loop", "-1", "-i", str(Path(bgm_file).resolve())])
            af = (
                f"[1:a]volume={voice_vol}[v_a];"
                f"[2:a]volume={bgm_vol}[b_a];"
                f"[v_a][b_a]amix=inputs=2:duration=first:dropout_transition=2[aout]"
            )
            audio_map = ["-filter_complex", af, "-map", "[aout]"]
        else:
            audio_map = ["-map", "1:a:0"]
            if voice_vol != 1.0:
                audio_map.extend(["-af", f"volume={voice_vol}"])

        staged = tmp_dir / "final.mp4"
        codec = _get_effective_video_codec()
        cmd = [
            utils.get_ffmpeg_binary(),
            "-y",
            "-v",
            "error",
            *inputs,
            "-map",
            "0:v:0",
            *audio_map,
        ]
        if vf_parts:
            cmd.extend(["-vf", ",".join(vf_parts), "-c:v", codec, "-pix_fmt", "yuv420p"])
        else:
            cmd.extend(["-c:v", "copy"])
        cmd.extend(["-c:a", audio_codec, "-b:a", audio_bitrate, "-shortest", "-movflags", "+faststart", str(staged)])
        res = subprocess.run(cmd, cwd=str(tmp_dir), capture_output=True, text=True, check=False)
        if res.returncode != 0 and vf_parts and codec != _DEFAULT_VIDEO_CODEC:
            cmd[cmd.index("-c:v") + 1] = _DEFAULT_VIDEO_CODEC
            res = subprocess.run(cmd, cwd=str(tmp_dir), capture_output=True, text=True, check=False)
            if res.returncode == 0:
                _disable_runtime_video_codec(codec, (res.stderr or "").strip())
        if res.returncode != 0 or not staged.is_file():
            raise RuntimeError(f"FFmpeg final video render failed: {(res.stderr or '').strip()}")
        os.replace(staged, out_resolved)
    return True


def render_image_zoom_video(
    image_path: str, clip_duration: int = 5, image_motion: ImageMotion = ImageMotion.zoom
) -> str:
    from moviepy import CompositeVideoClip

    motion = ImageMotion(image_motion)
    clip, _ = _open_image_clip_with_fallback(image_path)
    clip = clip.with_duration(clip_duration).with_position("center")
    temp_path = ""
    try:
        image_clip = (
            clip.resized(lambda t: 1 + (clip_duration * 0.03) * (t / clip.duration))
            if motion == ImageMotion.zoom
            else clip
        )
        final_clip = CompositeVideoClip([image_clip], bg_color=(0, 0, 0))
        try:
            source_digest = hashlib.sha256(os.fsencode(os.path.abspath(image_path)))
            source_frame = clip.get_frame(0)
            source_digest.update(str(source_frame.shape).encode())
            source_digest.update(source_frame.tobytes())
            if clip.mask is not None:
                source_digest.update(clip.mask.get_frame(0).tobytes())
            source_identity = source_digest.hexdigest()
            duration_identity = hashlib.sha256(str(clip_duration).encode()).hexdigest()[:16]
            video_file = os.path.join(
                os.path.dirname(image_path),
                f"{source_identity}.{motion.value}-{duration_identity}.mp4",
            )
            descriptor, temp_path = tempfile.mkstemp(
                prefix=".image-zoom-",
                suffix=".mp4",
                dir=os.path.dirname(os.path.abspath(video_file)),
            )
            os.close(descriptor)
            final_clip.write_videofile(
                temp_path, fps=30, logger=None, ffmpeg_params=_BT709_FFMPEG_PARAMS
            )
        finally:
            close_clip(final_clip)
        os.replace(temp_path, video_file)
        temp_path = ""
        return video_file
    finally:
        close_clip(clip)
        if temp_path:
            delete_files(temp_path)


def preprocess_video(
    materials: List[MaterialInfo], clip_duration=4, image_motion: ImageMotion = ImageMotion.zoom
):
    if not materials:
        return []
    valid_materials: list[MaterialInfo] = []
    local_videos_dir = utils.storage_dir("local_videos", create=True)
    for material in materials:
        if not material.url:
            continue
        try:
            material_source_path = file_security.resolve_path_within_directory(
                local_videos_dir, material.url
            )
        except ValueError as exc:
            logger.warning(f"skip unsafe local material: {material.url}, error: {exc}")
            continue

        ext = utils.parse_extension(material_source_path)
        is_image = ext in const.FILE_TYPE_IMAGES
        try:
            if is_image:
                clip, material_source_path = _open_image_clip_with_fallback(material_source_path)
            else:
                clip = _open_video_clip_quietly(material_source_path)
        except Exception:
            try:
                clip, material_source_path = _open_image_clip_with_fallback(material_source_path)
                is_image = True
            except Exception as exc:
                logger.warning(f"skip unreadable local material: {material.url}, error: {exc}")
                continue
        try:
            width, height = clip.size[0], clip.size[1]
            if not is_material_resolution_acceptable(width, height):
                close_clip(clip)
                continue
            close_clip(clip)
            if is_image:
                material.url = render_image_zoom_video(
                    material_source_path, clip_duration, image_motion=image_motion
                )
            else:
                material.url = material_source_path
        except Exception:
            close_clip(clip)
            raise
        valid_materials.append(material)
    return valid_materials
