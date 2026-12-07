"""Opt-in storyboard audio: deterministic requests and local assembly with audio.

Keep the planning API standard-library-only so Workie's standalone helper can
preflight every item without importing MPT startup or installing media packages.
"""
from __future__ import annotations

import hashlib
import math
import os
import shutil
import struct
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

NATIVE_STORYBOARD_API_VERSION = 1
FADE_SECONDS = 0.2
FPS = 30
SAMPLE_RATE = 48000
MAX_USER_IMAGE_BYTES = 20 * 1024 * 1024
MAX_USER_VIDEO_BYTES = 200 * 1024 * 1024
_NO_AUDIO_FAMILIES = {"seedance-1.0-pro", "seedance-1.0-pro-fast"}
_VIDEO_MEDIA_ROLES = frozenset({"reference_video", "source_video"})
_INSPECT_CLIP_CACHE_LOCK = threading.Lock()
_INSPECT_CLIP_CACHE: dict[tuple[str, int, int], dict[str, float | int]] = {}
_INSPECT_CLIP_CACHE_MAX = 256


class NativeStoryboardError(ValueError):
    def __init__(self, message, *, stage="preflight", shot=None, remote_id=None):
        self.stage, self.shot, self.remote_id = stage, shot, remote_id
        prefix = f"shot {shot}: " if shot is not None else ""
        suffix = f" (remote task {remote_id})" if remote_id else ""
        super().__init__(prefix + message + suffix)


@dataclass(frozen=True)
class ShotUserMedia:
    ref_id: str
    role: str
    file_path: str
    sha256: str
    media_type: str
    size_bytes: int
    is_anchor: bool = False


@dataclass
class NativeShotPlan:
    index: int
    prompt: str
    planned_seconds: float
    request_seconds: int
    remote_task_id: str | None = None
    material_seconds: float = 0
    material_path: str = ""
    narration: str = ""
    user_media: tuple[ShotUserMedia, ...] = ()


def _sniff_image_metadata(path: Path) -> tuple[str, int, int, int, str]:
    """Validate a local image file with standard-library header parsing only."""
    if not path.is_file():
        raise NativeStoryboardError(f"reference image does not exist: {path.name}")
    size = path.stat().st_size
    if size <= 0:
        raise NativeStoryboardError(f"reference image is empty: {path.name}")
    if size > MAX_USER_IMAGE_BYTES:
        raise NativeStoryboardError(
            f"reference image exceeds {MAX_USER_IMAGE_BYTES // (1024 * 1024)}MB limit: {path.name}"
        )
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        head = stream.read(65536)
        digest.update(head)
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    sha = digest.hexdigest()

    if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        width, height = struct.unpack(">II", head[16:24])
        if width > 0 and height > 0:
            return "image/png", width, height, size, sha
    if len(head) >= 3 and head[:3] == b"\xff\xd8\xff":
        dims = _jpeg_dimensions(head)
        if dims is not None:
            return "image/jpeg", dims[0], dims[1], size, sha
        return "image/jpeg", 0, 0, size, sha
    if len(head) >= 30 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp", 0, 0, size, sha
    if len(head) >= 26 and head[:2] == b"BM":
        width, height = struct.unpack("<ii", head[18:26])
        return "image/bmp", abs(width), abs(height), size, sha
    raise NativeStoryboardError(
        f"unsupported or corrupted reference image format (expected JPG/PNG/WEBP/BMP): {path.name}"
    )


def _sniff_video_metadata(path: Path) -> tuple[str, int, int, int, str]:
    """Validate a local reference/source video file using stdlib header sniffing."""
    if not path.is_file():
        raise NativeStoryboardError(f"reference video does not exist: {path.name}")
    size = path.stat().st_size
    if size <= 0:
        raise NativeStoryboardError(f"reference video is empty: {path.name}")
    if size > MAX_USER_VIDEO_BYTES:
        raise NativeStoryboardError(
            f"reference video exceeds {MAX_USER_VIDEO_BYTES // (1024 * 1024)}MB limit: {path.name}"
        )
    with path.open("rb") as stream:
        head = stream.read(32)
        stream.seek(0)
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if len(head) >= 12 and head[4:8] == b"ftyp":
        brand = head[8:12]
        mime = "video/quicktime" if brand == b"qt  " else "video/mp4"
        return mime, 0, 0, size, sha
    if len(head) >= 4 and head[:4] == b"\x1a\x45\xdf\xa3":
        return "video/webm" if path.suffix.lower() == ".webm" else "video/x-matroska", 0, 0, size, sha
    raise NativeStoryboardError(
        f"unsupported or corrupted reference video format (expected MP4/MOV/WEBM/MKV): {path.name}"
    )


def _jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    index = 2
    length = len(data)
    while index + 4 <= length:
        if data[index] != 0xFF:
            break
        while index < length and data[index] == 0xFF:
            index += 1
        if index >= length:
            break
        marker = data[index]
        index += 1
        if marker in {0xD8, 0xD9, 0x01} or 0xD0 <= marker <= 0xD7:
            continue
        if index + 2 > length:
            break
        seg_len = struct.unpack(">H", data[index : index + 2])[0]
        if seg_len < 2 or index + seg_len > length:
            break
        if marker in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
            if seg_len >= 7:
                height, width = struct.unpack(">HH", data[index + 3 : index + 7])
                if width > 0 and height > 0:
                    return width, height
            break
        index += seg_len
    return None


def _validate_shot_media(shot, run_config, meta_cache: dict[str, tuple[str, int, int, int, str]]) -> tuple[ShotUserMedia, ...]:
    bindings = tuple(getattr(shot, "reference_media", ()) or ())
    if not bindings:
        return ()

    supports_first = getattr(run_config, "supports_first_frame", True)
    supports_last = getattr(run_config, "supports_last_frame", True)
    supports_ref = getattr(
        run_config,
        "supports_reference_image",
        getattr(run_config, "model_family", "") not in _NO_AUDIO_FAMILIES,
    )
    max_refs = getattr(run_config, "max_reference_images", 20 if run_config.source == "wan3" else 9)
    exclusive = getattr(run_config, "keyframe_reference_exclusive", run_config.source == "wan3")
    supports_v2v = bool(getattr(run_config, "supports_video_to_video", False))
    max_ref_videos = int(getattr(run_config, "max_reference_videos", 0) or 0)

    has_explicit_keyframe = any(
        b.role in {"first_frame", "last_frame"} and not b.is_anchor for b in bindings
    )
    resolved: list[ShotUserMedia] = []
    for binding in bindings:
        role = binding.role
        if binding.is_anchor:
            if not supports_ref:
                continue
            if exclusive and has_explicit_keyframe:
                continue
        if role == "first_frame" and not supports_first:
            raise NativeStoryboardError(
                f"模型 {run_config.model_family} 不支持首帧图生视频（first_frame）",
                shot=shot.index,
            )
        if role == "last_frame" and not supports_last:
            raise NativeStoryboardError(
                f"模型 {run_config.model_family} 不支持尾帧控制（last_frame）",
                shot=shot.index,
            )
        if role == "reference_image" and not supports_ref:
            raise NativeStoryboardError(
                f"模型 {run_config.model_family} 不支持参考图模式（reference_image），"
                "请改用首帧模式或切换至 Wan3 / Seedance 2.x",
                shot=shot.index,
            )
        if role in _VIDEO_MEDIA_ROLES and not supports_v2v:
            raise NativeStoryboardError(
                f"模型 {run_config.model_family} 不支持视频生视频/参考视频（{role}）",
                shot=shot.index,
            )
        path_key = str(binding.path)
        if path_key not in meta_cache:
            try:
                meta_cache[path_key] = (
                    _sniff_video_metadata(Path(path_key))
                    if role in _VIDEO_MEDIA_ROLES
                    else _sniff_image_metadata(Path(path_key))
                )
            except NativeStoryboardError as exc:
                raise NativeStoryboardError(str(exc), shot=shot.index) from exc
        media_type, _w, _h, size, sha = meta_cache[path_key]
        resolved.append(
            ShotUserMedia(
                ref_id=binding.ref_id,
                role=role,
                file_path=path_key,
                sha256=sha,
                media_type=media_type,
                size_bytes=size,
                is_anchor=binding.is_anchor,
            )
        )

    first_count = sum(1 for item in resolved if item.role == "first_frame")
    last_count = sum(1 for item in resolved if item.role == "last_frame")
    ref_count = sum(1 for item in resolved if item.role == "reference_image")
    ref_video_count = sum(1 for item in resolved if item.role in _VIDEO_MEDIA_ROLES)
    if first_count > 1:
        raise NativeStoryboardError("单个镜头最多只能指定 1 张首帧图片（first_frame）", shot=shot.index)
    if last_count > 1:
        raise NativeStoryboardError("单个镜头最多只能指定 1 张尾帧图片（last_frame）", shot=shot.index)
    if last_count == 1 and first_count == 0 and shot.index == 1:
        raise NativeStoryboardError(
            "第 1 镜使用尾帧图片（last_frame）时必须同时指定首帧图片（first_frame）",
            shot=shot.index,
        )
    if exclusive and (first_count > 0 or last_count > 0) and ref_count > 0:
        raise NativeStoryboardError(
            f"模型 {run_config.model_family} 不允许在同一镜头内混用首尾帧（first_frame/last_frame）"
            "与参考图（reference_image）",
            shot=shot.index,
        )
    if ref_count > max_refs:
        raise NativeStoryboardError(
            f"模型 {run_config.model_family} 单镜最多支持 {max_refs} 张参考图，当前有 {ref_count} 张",
            shot=shot.index,
        )
    if ref_video_count > 0 and max_ref_videos > 0 and ref_video_count > max_ref_videos:
        raise NativeStoryboardError(
            f"模型 {run_config.model_family} 单镜最多支持 {max_ref_videos} 个参考视频，当前有 {ref_video_count} 个",
            shot=shot.index,
        )
    return tuple(resolved)


def validate_native_arguments(arguments):
    """Reject explicit replacement audio/BGM/timing conflicts before any paid submission."""
    supplied = {item.split("=", 1)[0] for item in arguments if item.startswith("--")}
    conflicts = supplied & {
        "--custom-audio-file", "--video-music-prompt", "--sonilo-bgm-prompt",
        "--video-clip-duration", "--rounded-subtitle-background",
    }
    conflicts.update(key for key in supplied if key.startswith((
        "--voice-", "--bgm-",
    )))
    if conflicts:
        raise NativeStoryboardError(
            "native storyboard audio conflicts with " + ", ".join(sorted(conflicts))
            + "; describe speech and music in the storyboard instead"
        )

    def value(option):
        for index, token in enumerate(arguments):
            if token.startswith(option + "="):
                return token.split("=", 1)[1]
            if token == option and index + 1 < len(arguments):
                return arguments[index + 1]
        return None

    speed = value("--video-clip-speed")
    if speed is not None and (not math.isfinite(float(speed)) or float(speed) != 1):
        raise NativeStoryboardError("native storyboard audio requires --video-clip-speed 1")
    transition = value("--video-transition-mode")
    if transition is not None and transition != "none":
        raise NativeStoryboardError("native storyboard audio requires no overlapping transitions")
    if value("--video-count") not in {None, "1"}:
        raise NativeStoryboardError("native storyboard audio produces one video per storyboard")
    animation = value("--subtitle-animation")
    if animation is not None and animation != "none":
        raise NativeStoryboardError("native storyboard subtitles do not support entrance animations")
    if "--custom-position" in supplied and value("--subtitle-position") != "custom":
        raise NativeStoryboardError("--custom-position requires --subtitle-position custom")
    if (
        "--no-subtitle-background-enabled" in supplied
        and "--subtitle-background-color" in supplied
    ):
        raise NativeStoryboardError(
            "--subtitle-background-color cannot be combined with "
            "--no-subtitle-background-enabled"
        )


def audio_run_config(run_config):
    if run_config is None or run_config.source not in {"wan3", "volcengine_seedance"}:
        raise NativeStoryboardError("native storyboard audio requires environment video configuration")
    # sends_generate_audio describes a Seedance payload switch, not Wan3 audio
    # capability. Unknown gateway names are tried with audio enabled.
    if run_config.source == "volcengine_seedance" and run_config.model_family in _NO_AUDIO_FAMILIES:
        raise NativeStoryboardError(f"{run_config.model_family} does not support native audio")
    return replace(run_config, generate_audio=True,
                   send_generate_audio=run_config.source == "volcengine_seedance")


def build_generation_plan(storyboard, run_config):
    audio_run_config(run_config)
    if not getattr(storyboard, "shots", None):
        raise NativeStoryboardError("native storyboard has no timed shots")
    if not hasattr(storyboard, "narration_voice") or not hasattr(storyboard, "captions_guidance"):
        raise NativeStoryboardError("native storyboard must use parse_native_storyboard")
    visual_continuity = (getattr(storyboard, "visual_continuity", "") or "").strip()
    media_meta_cache: dict[str, tuple[str, int, int, int, str]] = {}
    plans = []
    for position, shot in enumerate(storyboard.shots, start=1):
        user_media = _validate_shot_media(shot, run_config, media_meta_cache)
        milliseconds = round(shot.planned_end_seconds * 1000) - round(shot.planned_start_seconds * 1000)
        if milliseconds <= 0:
            raise NativeStoryboardError("planned duration must be positive", shot=shot.index)
        seconds = (milliseconds + 999) // 1000
        if not run_config.min_duration <= seconds <= run_config.max_duration:
            raise NativeStoryboardError(
                f"request {seconds}s is outside model range {run_config.min_duration}–"
                f"{run_config.max_duration}s; revise and approve the storyboard", shot=shot.index,
            )
        if shot.narration and not storyboard.narration_voice.strip():
            raise NativeStoryboardError("spoken shots require Narration voice", shot=shot.index)
        lines = [
            "Generate this single self-contained shot with synchronized video and native audio.",
        ]
        if visual_continuity:
            lines.append(
                "Whole-video visual continuity anchor (apply consistently across every shot; "
                "do not alter recurring subject appearance, clothing, core objects, primary "
                "setting layout, lighting, color palette or rendering style unless the shot "
                "description explicitly specifies a change):\n"
                + visual_continuity
            )
        lines.extend([
            "Shot type and visual description:\n" + shot.prompt,
            f"Requested duration: {seconds} seconds. Keep the first and last 0.2 seconds free "
            "of narration or dialogue; finish the spoken line between these margins. "
            "Do not cut spoken words at either boundary.",
            "Whole-video narration voice (description only, do not read aloud):\n"
            + (storyboard.narration_voice or "No narration."),
            "Apply this exact narrator profile to every spoken shot: keep the same perceived "
            "speaker, accent, age, pitch range, timbre, delivery, pace and recording character. "
            "Do not reinterpret or vary the narrator between segments.",
        ])
        if shot.narration:
            lines.append("Speak exactly the following line, without additions or omissions. "
                         "Do not speak instructions or headings:\n" + shot.narration)
        else:
            lines.append("No dialogue, narration or extra voices in this shot.")
        if storyboard.music_mood:
            lines.append("Whole-video music design (context only, do not read aloud):\n"
                         + storyboard.music_mood)
        lines.append(
            f"Current music segment: {position} of {len(storyboard.shots)}. "
            f"Planned position in the whole video: {shot.planned_start_seconds:g}–"
            f"{shot.planned_end_seconds:g} seconds. Generate only this {seconds}-second segment; "
            "do not generate the whole soundtrack or compress all segments into this clip. "
            "Use the whole-video design to place this segment, not to add sounds from other shots. "
            "The current shot's concrete music / sound-effect instructions take precedence; "
            "if they specify no music or effects, do not add them from the whole-video design."
        )
        lines.append("Music / sound effects for this shot (do not read aloud):\n"
                     + (shot.music_sfx or "No background music and no additional sound effects."))
        lines.append(
            "Do not render or burn in any subtitles, captions, on-screen text, titles or "
            "watermarks anywhere in the video frame; keep the visuals completely free of text overlays."
        )
        plans.append(
            NativeShotPlan(
                shot.index,
                "\n\n".join(lines),
                milliseconds / 1000,
                seconds,
                narration=shot.narration,
                user_media=user_media,
            )
        )
    return plans


def _inspect_clip_full_decode(filename):
    """Full frame decode fallback when packet timestamps/durations are missing or unreliable."""
    import av

    starts, ends = {"video": [], "audio": []}, {"video": [], "audio": []}
    counts = {"video": 0, "audio": 0}
    elapsed = {"video": 0.0, "audio": 0.0}
    regular = {"video": True, "audio": True}
    with av.open(str(filename), options={"err_detect": "explode"}) as media:
        if not media.streams.video or not media.streams.audio:
            raise NativeStoryboardError("video has no usable video/audio track", stage="audio_validation")
        stream = media.streams.video[0]
        width, height = stream.width, stream.height
        rate = float(stream.average_rate or FPS)
        for frame in media.decode(video=0, audio=0):
            kind = "audio" if isinstance(frame, av.AudioFrame) else "video"
            if getattr(frame, "is_corrupt", False):
                raise NativeStoryboardError("corrupt media frame", stage="audio_validation")
            count = frame.samples if kind == "audio" else 1
            if count <= 0:
                continue
            length = frame.samples / frame.sample_rate if kind == "audio" else float(
                (getattr(frame, "duration", 0) or 0) * (frame.time_base or 0)
            ) or 1 / rate
            start = float(frame.time) if frame.time is not None else (ends[kind][-1] if ends[kind] else 0)
            if not math.isfinite(start) or not math.isfinite(length) or length <= 0:
                raise NativeStoryboardError("invalid media timestamps", stage="audio_validation")
            step = frame.samples / frame.sample_rate if kind == "audio" else 1 / rate
            tolerance = float(frame.time_base or 0) + 1e-7
            if starts[kind] and abs(start - starts[kind][0] - elapsed[kind]) > tolerance:
                regular[kind] = False
            if abs(length - step) > tolerance:
                regular[kind] = False
            elapsed[kind] += step
            starts[kind].append(start)
            ends[kind].append(start + length)
            counts[kind] += count
    if not all(counts.values()) or width <= 0 or height <= 0:
        raise NativeStoryboardError("video/audio track contains no valid frames or samples", stage="audio_validation")
    origin = min(min(starts["video"]), min(starts["audio"]))
    extent = {kind: starts[kind][0] + elapsed[kind] if regular[kind] else max(ends[kind])
              for kind in counts}
    duration = max(extent.values()) - origin
    return {"duration": duration, "width": width, "height": height,
            "video_offset": min(starts["video"]) - origin,
            "audio_offset": min(starts["audio"]) - origin, "audio_samples": counts["audio"]}


def inspect_clip(filename):
    """Verify both tracks and compute exact timeline without full 1080p video decoding.

    Demuxes video packets (decoding only until the first video frame verifies
    decodability & dimensions) while decoding audio packets completely to catch
    corrupt audio frames and measure exact samples. Falls back to full decode
    when video packet timestamps/durations are missing. Results are stat-cached.
    """
    import av

    resolved_path = Path(filename).resolve()
    try:
        st = resolved_path.stat()
        cache_key = (str(resolved_path), st.st_mtime_ns, st.st_size)
    except OSError:
        cache_key = None

    if cache_key is not None:
        with _INSPECT_CLIP_CACHE_LOCK:
            cached = _INSPECT_CLIP_CACHE.get(cache_key)
            if cached is not None:
                return dict(cached)

    v_spans: list[tuple[float, float, float]] = []
    a_starts: list[float] = []
    a_ends: list[float] = []
    a_counts = 0
    a_elapsed = 0.0
    a_regular = True
    decoded_v_ok = False
    need_full_decode = False

    with av.open(str(filename), options={"err_detect": "explode"}) as media:
        if not media.streams.video or not media.streams.audio:
            raise NativeStoryboardError("video has no usable video/audio track", stage="audio_validation")
        v_stream = media.streams.video[0]
        a_stream = media.streams.audio[0]
        width, height = v_stream.width, v_stream.height
        rate = float(v_stream.average_rate or FPS)
        v_stream_tb = float(v_stream.time_base or 0)

        for packet in media.demux(v_stream, a_stream):
            if getattr(packet, "is_corrupt", False):
                raise NativeStoryboardError("corrupt media frame", stage="audio_validation")
            stream_type = packet.stream.type
            if stream_type == "video":
                if not decoded_v_ok:
                    for frame in packet.decode():
                        if getattr(frame, "is_corrupt", False):
                            raise NativeStoryboardError("corrupt media frame", stage="audio_validation")
                        if frame.width > 0 and frame.height > 0:
                            width, height = frame.width, frame.height
                        decoded_v_ok = True
                        break
                if packet.size <= 0 and packet.pts is None and packet.dts is None:
                    continue
                tb = float(packet.time_base or 0) or v_stream_tb
                if packet.pts is None or tb <= 0:
                    need_full_decode = True
                    break
                start = float(packet.pts) * tb
                length = (float(packet.duration) * tb) if packet.duration else (1.0 / rate)
                if not math.isfinite(start) or not math.isfinite(length) or length <= 0:
                    raise NativeStoryboardError("invalid media timestamps", stage="audio_validation")
                v_spans.append((start, length, tb))
            elif stream_type == "audio":
                for frame in packet.decode():
                    if getattr(frame, "is_corrupt", False):
                        raise NativeStoryboardError("corrupt media frame", stage="audio_validation")
                    if frame.samples <= 0:
                        continue
                    length = frame.samples / frame.sample_rate
                    start = float(frame.time) if frame.time is not None else (a_ends[-1] if a_ends else 0.0)
                    if not math.isfinite(start) or not math.isfinite(length) or length <= 0:
                        raise NativeStoryboardError("invalid media timestamps", stage="audio_validation")
                    tolerance = float(frame.time_base or 0) + 1e-7
                    if a_starts and abs(start - a_starts[0] - a_elapsed) > tolerance:
                        a_regular = False
                    a_elapsed += length
                    a_starts.append(start)
                    a_ends.append(start + length)
                    a_counts += frame.samples

        if not need_full_decode and not decoded_v_ok and v_spans:
            for frame in v_stream.codec_context.decode(None):
                if getattr(frame, "is_corrupt", False):
                    raise NativeStoryboardError("corrupt media frame", stage="audio_validation")
                if frame.width > 0 and frame.height > 0:
                    width, height = frame.width, frame.height
                decoded_v_ok = True
                break

    if need_full_decode:
        result = _inspect_clip_full_decode(filename)
    else:
        if not decoded_v_ok or not v_spans or a_counts <= 0 or width <= 0 or height <= 0:
            raise NativeStoryboardError("video/audio track contains no valid frames or samples", stage="audio_validation")
        v_spans.sort(key=lambda item: item[0])
        v_first = v_spans[0][0]
        v_elapsed = 0.0
        v_regular = True
        v_max_end = v_first
        step = 1.0 / rate
        for idx, (start, length, tb) in enumerate(v_spans):
            tolerance = tb + 1e-7
            if idx > 0 and abs(start - v_first - v_elapsed) > tolerance:
                v_regular = False
            if abs(length - step) > tolerance:
                v_regular = False
            v_elapsed += step
            end = start + length
            if end > v_max_end:
                v_max_end = end
        v_extent = (v_first + v_elapsed) if v_regular else v_max_end
        a_min = min(a_starts)
        a_extent = (a_starts[0] + a_elapsed) if a_regular else max(a_ends)
        origin = min(v_first, a_min)
        duration = max(v_extent, a_extent) - origin
        result = {
            "duration": duration,
            "width": width,
            "height": height,
            "video_offset": v_first - origin,
            "audio_offset": a_min - origin,
            "audio_samples": a_counts,
        }

    if cache_key is not None:
        with _INSPECT_CLIP_CACHE_LOCK:
            if len(_INSPECT_CLIP_CACHE) >= _INSPECT_CLIP_CACHE_MAX:
                _INSPECT_CLIP_CACHE.clear()
            _INSPECT_CLIP_CACHE[cache_key] = dict(result)
    return result


_MAX_AUTO_NATIVE_THREADS = 8


def _resolve_native_threads(threads: int | None) -> int:
    cpu_count = os.cpu_count() or 2
    auto_threads = max(2, min(cpu_count, _MAX_AUTO_NATIVE_THREADS))
    if threads is None or threads <= 0:
        return auto_threads
    if threads <= 2 and cpu_count > 2:
        return auto_threads
    return min(int(threads), max(cpu_count, 1))


def _build_native_video_codec_args(codec: str) -> list[str]:
    if codec == "h264_nvenc":
        return ["-c:v", codec, "-preset", "p4", "-cq", "19"]
    if codec == "h264_videotoolbox":
        return ["-c:v", codec, "-q:v", "65"]
    if codec == "h264_qsv":
        return ["-c:v", codec, "-global_quality", "20"]
    if codec == "h264_amf":
        return [
            "-c:v",
            codec,
            "-quality",
            "balanced",
            "-rc",
            "cqp",
            "-qp_i",
            "20",
            "-qp_p",
            "20",
        ]
    if codec == "h264_mf":
        return ["-c:v", codec]
    return ["-c:v", "libx264", "-preset", "fast"]


def render_native(clips, plans, output_file, *, aspect, threads=2, fit_mode="cover"):
    """Normalize to frame-aligned PCM intermediates; encode AAC once after concatenation."""
    from loguru import logger

    from app.models.schema import VideoAspect
    from app.services import video
    from app.utils import utils

    if len(clips) != len(plans) or not clips:
        raise NativeStoryboardError("native material count does not match the shots", stage="combine")
    render_started = time.monotonic()
    # Validate ALL downloaded outputs before writing a final video. These files
    # are already completed checkpoints: local failures never authorize resubmission.
    validate_started = time.monotonic()
    media_info = []
    for clip, plan in zip(clips, plans, strict=True):
        shot_validate_started = time.monotonic()
        try:
            info = inspect_clip(clip)
            media_info.append(info)
            logger.info(
                "pipeline timing: stage=audio_validation, shot={}, result=ok, elapsed_s={:.3f}",
                plan.index,
                time.monotonic() - shot_validate_started,
            )
        except Exception as exc:
            logger.warning(
                "pipeline timing: stage=audio_validation, shot={}, result=failed, elapsed_s={:.3f}",
                plan.index,
                time.monotonic() - shot_validate_started,
            )
            raise NativeStoryboardError(str(exc), stage="audio_validation", shot=plan.index,
                                        remote_id=plan.remote_task_id) from exc
    validate_elapsed = time.monotonic() - validate_started
    width, height = VideoAspect(aspect).to_resolution()
    encode_threads = _resolve_native_threads(threads)
    root = Path(output_file).resolve().parent
    root.mkdir(parents=True, exist_ok=True)
    primary_codec = video._get_effective_video_codec()
    codec_attempts = [primary_codec]
    if primary_codec != "libx264":
        codec_attempts.append("libx264")

    fallback_reason = ""
    used_codec = primary_codec
    concat_codec = ""
    final_info = None
    frame_counts = [max(1, math.ceil(info["duration"] * FPS - 1e-7)) for info in media_info]

    with tempfile.TemporaryDirectory(prefix="native-render-", dir=root) as temporary:
        for attempt_index, codec in enumerate(codec_attempts):
            attempt_dir = Path(temporary) / f"attempt-{attempt_index}-{codec}"
            attempt_dir.mkdir(parents=True, exist_ok=True)
            attempt_started = time.monotonic()
            encode_started = attempt_started
            normalized: list[str] = [""] * len(clips)
            try:
                codec_args = _build_native_video_codec_args(codec)
                max_workers = (
                    min(len(clips), 3)
                    if codec != "libx264"
                    else min(len(clips), max(1, (os.cpu_count() or 2) // 2), 4)
                )
                worker_threads = max(1, encode_threads // max(1, max_workers))
                ffmpeg_bin = utils.get_ffmpeg_binary()

                def _normalize_one(index: int, clip, info, frames: int) -> tuple[int, str]:
                    shot_started = time.monotonic()
                    duration = info["duration"]
                    padded_seconds = frames / FPS
                    samples = frames * (SAMPLE_RATE // FPS)
                    fade = min(FADE_SECONDS, duration / 2)
                    scale = (
                        f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
                        if fit_mode == "cover"
                        else f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
                    )
                    visual_filter = (
                        f"setpts=PTS-STARTPTS,{scale},setsar=1,"
                        f"tpad=start_duration={info['video_offset']:.9f}:start_mode=clone,"
                        f"fps={FPS},tpad=stop_mode=clone:stop_duration={padded_seconds:.9f},"
                        f"trim=end_frame={frames},setpts=PTS-STARTPTS"
                    )
                    audio_filter = (
                        f"asetpts=PTS-STARTPTS,aresample={SAMPLE_RATE}:async=1:first_pts=0,"
                        f"aformat=sample_fmts=s16:channel_layouts=stereo,"
                        f"adelay={round(info['audio_offset'] * SAMPLE_RATE)}S:all=1,"
                        f"afade=t=in:st=0:d={fade:.9f},"
                        f"afade=t=out:st={duration - fade:.9f}:d={fade:.9f},"
                        f"apad=whole_len={samples},atrim=end_sample={samples},asetpts=N/SR/TB"
                    )
                    target = str(attempt_dir / f"shot-{index:04d}.mkv")
                    command = [
                        ffmpeg_bin, "-y", "-v", "error", "-i", str(clip),
                        "-map", "0:v:0", "-map", "0:a:0", "-vf", visual_filter,
                        "-af", audio_filter, *codec_args,
                        "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE),
                        "-ac", "2", "-threads", str(worker_threads), target,
                    ]
                    result = video._run_concat_with_heartbeat(command, target)
                    shot_elapsed = time.monotonic() - shot_started
                    if result.returncode:
                        logger.warning(
                            "pipeline timing: stage=combine_encode, shot={}, codec={}, result=failed, elapsed_s={:.3f}",
                            plans[index].index,
                            codec,
                            shot_elapsed,
                        )
                        raise NativeStoryboardError(
                            "native normalization failed: " + (result.stderr or ""),
                            stage="combine",
                            shot=plans[index].index,
                            remote_id=plans[index].remote_task_id,
                        )
                    logger.info(
                        "pipeline timing: stage=combine_encode, shot={}, codec={}, result=ok, elapsed_s={:.3f}",
                        plans[index].index,
                        codec,
                        shot_elapsed,
                    )
                    return index, target

                if max_workers <= 1:
                    for index, (clip, info, frames) in enumerate(
                        zip(clips, media_info, frame_counts, strict=True)
                    ):
                        _, target = _normalize_one(index, clip, info, frames)
                        normalized[index] = target
                else:
                    with ThreadPoolExecutor(
                        max_workers=max_workers, thread_name_prefix="native-encode"
                    ) as pool:
                        futures = [
                            pool.submit(_normalize_one, index, clip, info, frames)
                            for index, (clip, info, frames) in enumerate(
                                zip(clips, media_info, frame_counts, strict=True)
                            )
                        ]
                        first_error: BaseException | None = None
                        for fut in futures:
                            try:
                                idx, target = fut.result()
                                normalized[idx] = target
                            except TimeoutError as exc:
                                first_error = exc
                            except Exception as exc:
                                if first_error is None:
                                    first_error = exc
                        if first_error is not None:
                            raise first_error
                encode_elapsed = time.monotonic() - encode_started
                concat_started = time.monotonic()
                staged = str(attempt_dir / "final.mp4")
                concat_codec = video.concat_video_clips_with_ffmpeg(
                    normalized,
                    staged,
                    threads,
                    str(attempt_dir),
                    stream_copy=True,
                    preserve_audio=True,
                )
                final_info = inspect_clip(staged)
                concat_elapsed = time.monotonic() - concat_started
                if attempt_index > 0:
                    video._disable_runtime_video_codec(primary_codec, fallback_reason)
                os.replace(staged, output_file)
                used_codec = codec
                logger.info(
                    "pipeline timing: stage=combine, shots={}, codec={}, concat_codec={}, "
                    "fallback_from={}, fallback_reason={}, validate_s={:.3f}, encode_s={:.3f}, "
                    "concat_s={:.3f}, elapsed_s={:.3f}, result=ok",
                    len(clips),
                    used_codec,
                    concat_codec,
                    primary_codec if attempt_index > 0 else "none",
                    fallback_reason[:200] if attempt_index > 0 else "",
                    validate_elapsed,
                    encode_elapsed,
                    concat_elapsed,
                    time.monotonic() - render_started,
                )
                break
            except TimeoutError:
                shutil.rmtree(attempt_dir, ignore_errors=True)
                logger.warning(
                    "pipeline timing: stage=combine, shots={}, codec={}, result=timeout, elapsed_s={:.3f}",
                    len(clips),
                    codec,
                    time.monotonic() - render_started,
                )
                raise
            except Exception as exc:
                shutil.rmtree(attempt_dir, ignore_errors=True)
                if attempt_index + 1 < len(codec_attempts):
                    fallback_reason = str(exc).strip() or type(exc).__name__
                    logger.warning(
                        "native normalization with {} failed after {:.3f}s; "
                        "cleaning temporary outputs and retrying all shots with libx264: {}",
                        codec,
                        time.monotonic() - attempt_started,
                        fallback_reason,
                    )
                    continue
                logger.warning(
                    "pipeline timing: stage=combine, shots={}, codec={}, result=failed, elapsed_s={:.3f}",
                    len(clips),
                    codec,
                    time.monotonic() - render_started,
                )
                raise
    return {"videos": [str(Path(output_file).resolve())], "combined_videos": [],
            "actual_seconds": [info["duration"] for info in media_info],
            "frame_counts": frame_counts, "output_seconds": final_info["duration"]}


def run(task_id, params, storyboard, run_config, *, stop_at="video", explicit_clip_duration=None):
    from app.models import const
    from app.services import generation_progress, state, storyboard_checkpoint, task, task_artifacts
    from app.utils import utils

    try:
        if stop_at != "video" or explicit_clip_duration is not None or params.video_count != 1:
            raise NativeStoryboardError("native audio requires a complete single storyboard video without fixed clip duration")
        if params.video_clip_speed != 1:
            raise NativeStoryboardError("native audio requires playback speed 1")
        audio_config = audio_run_config(run_config)
        if audio_config.source != params.video_source:
            raise NativeStoryboardError("environment video source does not match the selected source")
        plans = build_generation_plan(storyboard, audio_config)
        if not utils.check_ffmpeg_ready():
            raise NativeStoryboardError("FFmpeg is unavailable")
        needs_subtitles = False
        if getattr(params, "subtitle_enabled", True):
            from app.services import storyboard_native_subtitles

            needs_subtitles = storyboard_native_subtitles.has_spoken_shots(plans)
            if needs_subtitles:
                storyboard_native_subtitles.ensure_native_whisper_ready(params, plans)
    except (ValueError, OSError) as exc:
        return task._mark_task_failed(task_id, "preflight", str(exc))

    prompts = [plan.prompt for plan in plans]
    task.save_script_data(task_id, storyboard.video_script, prompts, params)

    def diagnostics():
        task_artifacts.patch_script_data(
            task_id, storyboard_audio_mode="native",
            planned_total_seconds=sum(plan.planned_seconds for plan in plans),
            request_total_seconds=sum(plan.request_seconds for plan in plans),
            native_shots=[dict(index=plan.index, prompt=plan.prompt,
                               planned_seconds=plan.planned_seconds, request_seconds=plan.request_seconds,
                               actual_seconds=plan.material_seconds, material_path=plan.material_path,
                               remote_task_id=plan.remote_task_id) for plan in plans],
        )

    diagnostics()
    generation_progress.stage("materials")
    pipeline = "native_subtitled" if needs_subtitles else "native"
    state.state.update_task(
        task_id,
        stage="materials",
        progress=40,
        clips_completed=0,
        clips_total=len(plans),
        clips_reused=0,
        storyboard_audio_mode="native",
        pipeline=pipeline,
    )
    try:
        clips = task.get_video_materials(task_id, params, prompts, 0, shot_plan=plans,
                                         video_run_config=audio_config)
        diagnostics()
        if not clips:
            return task._mark_task_failed(task_id, "materials", "no native materials")
        task_root = Path(utils.task_dir(task_id))
        final_output = str(task_root / "final-1.mp4")
        if needs_subtitles:
            from app.services import storyboard_native_subtitles

            def stitch_clean():
                generation_progress.stage("rendering")
                state.state.update_task(
                    task_id, stage="combine", progress=50, materials=clips
                )
                clean_output = str(task_root / "native-clean.mp4")
                stitched = render_native(
                    clips,
                    plans,
                    clean_output,
                    aspect=params.video_aspect,
                    threads=params.n_threads,
                    fit_mode=params.video_fit_mode,
                )
                return {
                    "clean_video": stitched["videos"][0],
                    "actual_seconds": stitched["actual_seconds"],
                    "frame_counts": stitched.get("frame_counts", []),
                    "output_seconds": stitched["output_seconds"],
                }

            stitched = storyboard_checkpoint.run("combine", stitch_clean)

            def prepare_subtitles():
                generation_progress.stage("subtitles")
                state.state.update_task(task_id, stage="subtitles", progress=70)
                sub_info = storyboard_native_subtitles.generate_native_subtitles(
                    stitched["clean_video"],
                    plans,
                    stitched.get("frame_counts", []),
                    str(task_root / "subtitle.srt"),
                    params=params,
                    fps=FPS,
                )
                return {
                    "subtitle_path": sub_info["subtitle_path"],
                    "cue_count": sub_info["cue_count"],
                }

            subtitled = storyboard_checkpoint.run("native_subtitles", prepare_subtitles)
            generation_progress.stage("rendering")
            state.state.update_task(
                task_id,
                stage="render",
                progress=85,
                materials=clips,
                subtitle_path=subtitled["subtitle_path"],
            )

            def finalize_render():
                burned = storyboard_native_subtitles.burn_native_subtitles(
                    stitched["clean_video"],
                    subtitled["subtitle_path"],
                    final_output,
                    params=params,
                    aspect=params.video_aspect,
                    threads=params.n_threads,
                )
                return {
                    "videos": burned["videos"],
                    "combined_videos": [],
                    "actual_seconds": stitched["actual_seconds"],
                    "frame_counts": stitched["frame_counts"],
                    "output_seconds": burned["output_seconds"],
                    "subtitle_path": subtitled["subtitle_path"],
                }

            rendered = storyboard_checkpoint.run("render", finalize_render)
        else:
            generation_progress.stage("rendering")
            state.state.update_task(task_id, stage="combine", progress=50, materials=clips)
            rendered = storyboard_checkpoint.run("render", lambda: render_native(
                clips, plans, final_output,
                aspect=params.video_aspect, threads=params.n_threads, fit_mode=params.video_fit_mode,
            ))
        subtitle_path = rendered.get("subtitle_path", "")
        if rendered.get("frame_counts"):
            from app.services.storyboard_revision import publish_manifest

            publish_manifest(task_root, rendered, clips, plans,
                             audio_config, params.video_aspect)
        for plan, actual in zip(plans, rendered["actual_seconds"], strict=True):
            plan.material_seconds = actual
        diagnostics()
        task_artifacts.patch_script_data(task_id, actual_total_seconds=sum(rendered["actual_seconds"]),
                                         output_seconds=rendered["output_seconds"],
                                         subtitle_enabled=bool(params.subtitle_enabled),
                                         subtitle_path=subtitle_path)
        result = dict(state=const.TASK_STATE_COMPLETE, videos=rendered["videos"], combined_videos=[],
                      script=storyboard.video_script, terms=prompts, materials=clips,
                      storyboard_audio_mode="native", audio_file="", subtitle_path=subtitle_path,
                      audio_duration=rendered["output_seconds"])
        state.state.update_task(task_id, **result, progress=100, stage="complete")
        return result
    except Exception as exc:
        diagnostics()
        return task._mark_task_failed(task_id, getattr(exc, "stage", "combine"), str(exc),
                                      details={"materials": [plan.material_path for plan in plans if plan.material_path],
                                               "storyboard_audio_mode": "native"})
