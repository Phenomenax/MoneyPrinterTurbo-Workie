from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Sequence
from uuid import UUID, uuid4

if TYPE_CHECKING:
    from app.models.schema import MaterialInfo, VideoParams


DEFAULT_VOICE_NAME = "zh-CN-XiaoxiaoNeural-Female"
UI_VOICE_MODE_NONE = "none"
UI_VOICE_MODE_UPLOAD = "upload"
UI_VOICE_MODES_WITHOUT_TTS = frozenset({UI_VOICE_MODE_NONE, UI_VOICE_MODE_UPLOAD})
DEFAULT_SUBTITLE_POSITION = "bottom"
DEFAULT_CUSTOM_POSITION = 70.0
_PIPELINE_STAGES = ("script", "terms", "audio", "subtitle", "materials", "video")
_CUSTOM_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
_CLIP_SPEED_MIN = 0.5
_CLIP_SPEED_MAX = 2.0

_CLI_VIDEO_SOURCES = (
    "wan3",
    "volcengine_seedance",
    "local",
)

_TRANSITION_MODE_VALUES = {
    "none": None,
    "shuffle": "Shuffle",
    "fade-in": "FadeIn",
    "fade-out": "FadeOut",
    "slide-in": "SlideIn",
    "slide-out": "SlideOut",
    "zoom-in": "ZoomIn",
    "zoom-out": "ZoomOut",
}
_SUBTITLE_POSITION_VALUES = ("top", "center", "bottom", "two_thirds_bottom", "custom")
_SUBTITLE_DISPLAY_MODE_VALUES = ("sentence", "word_by_word")
_SUBTITLE_ANIMATION_VALUES = ("none", "pop_spring")


class _CliHelpFormatter(
    argparse.ArgumentDefaultsHelpFormatter,
    argparse.RawDescriptionHelpFormatter,
):
    def _get_help_string(self, action):
        help_text = action.help or ""
        if (
            "%(default)" not in help_text
            and action.default not in (None, "", argparse.SUPPRESS)
            and action.option_strings
            and "default:" not in help_text.lower()
        ):
            help_text += " (default: %(default)s)"
        return help_text


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"value must be >= 1, got {parsed}")
    return parsed


def _paragraph_count(value: str) -> int:
    parsed = int(value)
    if parsed < 1 or parsed > 10:
        raise argparse.ArgumentTypeError(f"paragraph-number must be between 1 and 10, got {parsed}")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError(f"value must be a finite number >= 0, got {value!r}")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError(f"value must be a finite number > 0, got {value!r}")
    return parsed


def _clip_speed(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not _CLIP_SPEED_MIN <= parsed <= _CLIP_SPEED_MAX:
        raise argparse.ArgumentTypeError(
            f"video-clip-speed must be between {_CLIP_SPEED_MIN} and {_CLIP_SPEED_MAX}, got {value!r}"
        )
    return parsed


def _percent_position(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0 or parsed > 100:
        raise argparse.ArgumentTypeError(f"custom-position must be between 0 and 100, got {value!r}")
    return parsed


def _hex_color(value: str) -> str:
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise argparse.ArgumentTypeError(f"color must use #RRGGBB format, got {value!r}")
    return value


def _choice_validator(allowed: tuple[str, ...], label: str):
    def _validate(value: str) -> str:
        if value not in allowed:
            raise argparse.ArgumentTypeError(f"{label} must be one of: {', '.join(allowed)}, got {value!r}")
        return value

    return _validate


_subtitle_position = _choice_validator(_SUBTITLE_POSITION_VALUES, "subtitle-position")
_subtitle_display_mode = _choice_validator(_SUBTITLE_DISPLAY_MODE_VALUES, "subtitle-display-mode")
_subtitle_animation = _choice_validator(_SUBTITLE_ANIMATION_VALUES, "subtitle-animation")


def _task_id(value: str) -> str:
    try:
        return str(UUID(value.strip()))
    except (AttributeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"task-id must be a valid UUID, got {value!r}") from exc


def _transition_mode(value: str) -> str | None:
    normalized = value.strip().lower()
    if normalized not in _TRANSITION_MODE_VALUES:
        raise argparse.ArgumentTypeError(
            f"video-transition-mode must be one of: {', '.join(_TRANSITION_MODE_VALUES)}"
        )
    return _TRANSITION_MODE_VALUES[normalized]


def _video_fit_mode(value: str) -> str:
    normalized = value.strip().lower()
    if normalized not in {"cover", "contain"}:
        raise argparse.ArgumentTypeError("video-fit-mode must be one of: cover, contain")
    return normalized


def _image_motion(value: str) -> str:
    normalized = value.strip().lower()
    if normalized not in {"static", "zoom"}:
        raise argparse.ArgumentTypeError("image-motion must be one of: static, zoom")
    return normalized


def _bgm_type(value: str) -> str:
    normalized = value.strip().lower()
    if normalized == "none":
        return ""
    if normalized in {"", "random", "custom"}:
        return normalized
    raise argparse.ArgumentTypeError("bgm-type must be one of: none, random, custom")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mpt cli" if __name__ == "app.cli" else None,
        description=(
            "Generate MoneyPrinterTurbo videos via CLI.\n"
            "Outputs one JSON object to stdout; runtime logs go to stderr."
        ),
        formatter_class=_CliHelpFormatter,
    )

    content = parser.add_argument_group("script and content")
    content.add_argument("--video-subject", default="", help="video topic; required unless --video-script is provided")
    content.add_argument("--video-script", default="", help="complete script; skips LLM script generation")
    content.add_argument("--storyboard", default=None, metavar="PATH", help="Workie storyboard Markdown file")
    content.add_argument(
        "--storyboard-audio-mode", choices=["tts", "native"], default="tts",
        help="storyboard audio pipeline (default: tts); native retains model audio and captions",
    )
    content.add_argument("--video-terms", default=None, help="comma-separated material search terms")
    content.add_argument("--video-language", default=None, help="script language code, e.g. zh-CN or en-US")
    content.add_argument("--paragraph-number", type=_paragraph_count, default=None, help="generated script paragraphs (1-10)")
    content.add_argument("--video-script-prompt", default=None, help="additional requirements for LLM script generation")
    content.add_argument("--custom-system-prompt", default=None, help="replace the default LLM system prompt")

    material = parser.add_argument_group("materials and pipeline")
    material.add_argument("--video-source", default="wan3", choices=_CLI_VIDEO_SOURCES, help="video material provider")
    material.add_argument("--video-materials", default="", metavar="PATH[,PATH...]", help="comma-separated local media paths for --video-source local")
    material.add_argument("--stop-at", default="video", choices=_PIPELINE_STAGES, help="stop after this pipeline stage")
    material.add_argument(
        "--confirm-seedance-charge", action="store_true",
        help="confirm that Volcano Engine Seedance creates paid Ark tasks",
    )

    video = parser.add_argument_group("video output")
    video.add_argument("--video-count", type=_positive_int, default=1, help="number of output videos, at least 1")
    video.add_argument("--video-aspect", choices=["9:16", "16:9", "1:1"], default=None, help="output aspect ratio")
    video.add_argument("--video-fit-mode", type=_video_fit_mode, choices=["cover", "contain"], default=None, help="cover or contain")
    video.add_argument("--video-concat-mode", choices=["random", "sequential"], default=None, help="clip concatenation order")
    video.add_argument("--image-motion", type=_image_motion, choices=["static", "zoom"], default=None, help="motion for images")
    video.add_argument(
        "--video-transition-mode", type=_transition_mode, default=None,
        metavar="{none,shuffle,fade-in,fade-out,slide-in,slide-out,zoom-in,zoom-out}",
        help="transition applied between source clips",
    )
    video.add_argument("--video-clip-duration", type=_positive_int, default=None, help="max duration of each source clip in seconds")
    video.add_argument("--video-clip-speed", type=_clip_speed, default=None, help="playback speed multiplier (0.5-2.0)")
    video.add_argument(
        "--match-materials-to-script", default=None, action=argparse.BooleanOptionalAction,
        help="preserve script keyword order while selecting and concatenating materials",
    )
    video.add_argument("--n-threads", type=_positive_int, default=None, help="FFmpeg worker thread count")

    audio = parser.add_argument_group("voiceover and background music")
    audio.add_argument("--voice-name", default=None, help=f"TTS voice identifier (default: {DEFAULT_VOICE_NAME}; use 'no-voice' for silent)")
    audio.add_argument("--voice-volume", type=_non_negative_float, default=None, help="voiceover volume multiplier >= 0")
    audio.add_argument("--voice-rate", type=_positive_float, default=None, help="speech rate multiplier > 0")
    audio.add_argument("--custom-audio-file", default=None, metavar="PATH", help="existing MP3/WAV/M4A/AAC/FLAC/OGG voiceover")
    audio.add_argument("--bgm-type", type=_bgm_type, default=None, metavar="{none,random,custom}", help="background music mode")
    audio.add_argument("--sonilo-bgm-prompt", default=None, help="legacy music prompt option")
    audio.add_argument("--video-music-prompt", default=None, help="legacy AI music prompt option")
    audio.add_argument("--bgm-file", default=None, metavar="PATH", help="custom audio file inside storage/bgm or resource/songs")
    audio.add_argument("--bgm-volume", type=_non_negative_float, default=None, help="background music volume multiplier >= 0")

    subtitle = parser.add_argument_group("subtitles")
    subtitle.add_argument("--subtitle-enabled", default=None, action=argparse.BooleanOptionalAction, help="enable or disable subtitles")
    subtitle.add_argument("--font-name", default=None, help="subtitle font filename inside resource/fonts")
    subtitle.add_argument("--subtitle-position", choices=_SUBTITLE_POSITION_VALUES, default=None, help="subtitle vertical position")
    subtitle.add_argument("--subtitle-display-mode", choices=_SUBTITLE_DISPLAY_MODE_VALUES, default=None, help="sentence or word_by_word")
    subtitle.add_argument("--subtitle-animation", choices=_SUBTITLE_ANIMATION_VALUES, default=None, help="subtitle entrance animation")
    subtitle.add_argument("--custom-position", type=_percent_position, default=None, help="custom position percent from top (0-100)")
    subtitle.add_argument("--text-fore-color", type=_hex_color, default=None, help="subtitle text color (#RRGGBB)")
    subtitle.add_argument("--font-size", type=_positive_int, default=None, help="subtitle font size")
    subtitle.add_argument("--stroke-color", type=_hex_color, default=None, help="subtitle outline color (#RRGGBB)")
    subtitle.add_argument("--stroke-width", type=_non_negative_float, default=None, help="subtitle outline width >= 0")
    subtitle.add_argument("--subtitle-background-enabled", default=None, action=argparse.BooleanOptionalAction, help="enable subtitle background")
    subtitle.add_argument("--subtitle-background-color", type=_hex_color, default=None, help="subtitle background color (#RRGGBB)")
    subtitle.add_argument("--rounded-subtitle-background", default=None, action=argparse.BooleanOptionalAction, help="rounded subtitle background")

    execution = parser.add_argument_group("execution")
    execution.add_argument("--progress-file", default=None, metavar="PATH", help="atomic JSON progress snapshot for a single task")
    execution.add_argument(
        "--video-config-from-env", action="store_true",
        help="read explicit --video-source credentials, base URL and model from MPT_<PROVIDER>_* env vars once",
    )
    execution_mode = execution.add_mutually_exclusive_group()
    execution_mode.add_argument("--task-id", type=_task_id, default=None, help="custom UUID for storage/tasks/<task-id>")
    execution_mode.add_argument("--batch-file", default=None, metavar="PATH", help="unsupported legacy batch option")

    parser.add_argument("--revision-plan", type=Path, help="frozen native storyboard revision plan")
    parser.add_argument("--revision-plan-sha256", help="expected digest of the authorized revision plan")
    parser.add_argument("--storyboard-checkpoint", action="store_true", help="save resumable storyboard checkpoints")
    parser.add_argument("--resume-storyboard", action="store_true", help="resume the same checkpointed task")
    parser.add_argument("--allow-checkpoint-rebuild", action="store_true", help="explicitly approve rebuilding missing/damaged checkpoint files")

    args = parser.parse_args(argv)
    supplied = list(sys.argv[1:] if argv is None else argv)

    if args.batch_file:
        if args.progress_file:
            parser.error("--progress-file is only supported for a single task")
        parser.error("--batch-file is no longer supported; run single tasks instead")

    if args.storyboard_audio_mode == "native":
        from app.services.storyboard_native import validate_native_arguments

        if not args.storyboard or args.stop_at != "video" or not args.video_config_from_env:
            parser.error("native audio requires --storyboard, --stop-at video and --video-config-from-env for a single task")
        try:
            validate_native_arguments(supplied)
        except ValueError as exc:
            parser.error(str(exc))

    if args.revision_plan and (args.storyboard_audio_mode != "native" or not args.storyboard_checkpoint):
        parser.error("--revision-plan requires native audio and --storyboard-checkpoint")

    if args.storyboard_checkpoint or args.resume_storyboard or args.allow_checkpoint_rebuild:
        if not args.storyboard or not args.task_id:
            parser.error("storyboard checkpoints require --storyboard and --task-id for a single task")
        if args.allow_checkpoint_rebuild and not args.resume_storyboard:
            parser.error("--allow-checkpoint-rebuild requires --resume-storyboard")
        args.storyboard_checkpoint = True

    if args.video_config_from_env:
        from app.services.video_run_config import SOURCES as ENV_VIDEO_SOURCES

        if not any(token.split("=", 1)[0] == "--video-source" for token in supplied):
            parser.error("--video-config-from-env requires an explicit --video-source")
        if args.video_source not in ENV_VIDEO_SOURCES:
            parser.error("--video-config-from-env supports --video-source " + " or ".join(ENV_VIDEO_SOURCES))

    args.storyboard_data = None
    if args.storyboard is not None:
        if (
            args.video_terms is not None
            or args.video_script
            or any(token.split("=", 1)[0] in {"--video-script", "--video-terms"} for token in supplied)
        ):
            parser.error("--storyboard cannot be combined with --video-script or --video-terms")
        if args.video_concat_mode == "random":
            parser.error("--storyboard requires sequential concatenation")
        if args.match_materials_to_script is False:
            parser.error("--storyboard cannot disable material ordering")
        from app.services.storyboard import parse_native_storyboard, parse_storyboard

        try:
            args.storyboard_data = (
                parse_native_storyboard(args.storyboard)
                if args.storyboard_audio_mode == "native"
                else parse_storyboard(args.storyboard, require_shot_timing=True)
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        args.video_script = args.storyboard_data.video_script
        args.video_terms = args.storyboard_data.video_terms
        args.video_subject = args.video_subject.strip() or args.storyboard_data.title
        args.video_aspect = args.video_aspect or args.storyboard_data.aspect
        args.video_concat_mode = "sequential"
        args.match_materials_to_script = True

    args.video_aspect = args.video_aspect or "9:16"

    if not args.video_subject.strip() and not args.video_script.strip():
        parser.error("one of --video-subject or --video-script is required")
    if args.video_source == "local" and args.stop_at == "terms":
        parser.error("--stop-at terms has no effect with --video-source local")

    stage_requires_materials = args.stop_at in {"materials", "video"}
    has_video_materials = bool((args.video_materials or "").strip())
    if args.video_source == "local" and stage_requires_materials and not has_video_materials:
        parser.error("--video-materials is required with --video-source local when --stop-at is materials or video")
    if args.video_source != "local" and has_video_materials:
        parser.error("--video-materials can only be used with --video-source local")
    if args.video_source == "volcengine_seedance" and stage_requires_materials and not args.confirm_seedance_charge:
        parser.error("--confirm-seedance-charge is required with --video-source volcengine_seedance")

    if args.bgm_file:
        if args.bgm_type in (None, "custom"):
            args.bgm_type = "custom"
        else:
            parser.error("--bgm-file can only be combined with --bgm-type custom")
    if args.sonilo_bgm_prompt or args.video_music_prompt:
        parser.error("AI music generation providers are not enabled; use --bgm-type none, random, or custom")
    if args.custom_position is not None and args.subtitle_position != "custom":
        parser.error("--custom-position requires --subtitle-position custom")
    if args.stop_at == "subtitle" and args.subtitle_enabled is False:
        parser.error("--stop-at subtitle cannot be combined with --no-subtitle-enabled")
    if args.subtitle_background_enabled is False and (
        args.subtitle_background_color is not None or args.rounded_subtitle_background is True
    ):
        parser.error("subtitle background color or rounding cannot be enabled with --no-subtitle-background-enabled")

    return args


def _ui_config_value(ui_config, key: str, expected_type, checker=None):
    value = ui_config.get(key)
    if value is None or isinstance(value, bool) != (expected_type is bool):
        return None
    if expected_type is float and isinstance(value, int):
        value = float(value)
    if not isinstance(value, expected_type) or (expected_type is str and not value.strip()):
        return None
    if checker is not None:
        try:
            return checker(str(value))
        except argparse.ArgumentTypeError:
            return None
    return value


def _resolve_subtitle_enabled(args: argparse.Namespace, ui_config) -> bool:
    if args.subtitle_enabled is not None:
        return args.subtitle_enabled
    if args.stop_at == "subtitle":
        return True
    saved = _ui_config_value(ui_config, "subtitle_enabled", bool)
    return True if saved is None else saved


def _resolve_voice_name(args: argparse.Namespace, ui_config) -> str:
    from app.services.voice import NO_VOICE_NAME

    if args.voice_name:
        return args.voice_name
    if _ui_config_value(ui_config, "voice_mode", str) in UI_VOICE_MODES_WITHOUT_TTS:
        return NO_VOICE_NAME
    return _ui_config_value(ui_config, "voice_name", str) or DEFAULT_VOICE_NAME


def build_video_params(args: argparse.Namespace) -> VideoParams:
    from app.config import config
    from app.models.schema import MaterialInfo, VideoParams

    if args.storyboard_audio_mode == "native":
        subtitle_enabled = True if args.subtitle_enabled is None else args.subtitle_enabled
        if args.subtitle_background_enabled is False:
            text_background_color: bool | str = False
        elif args.subtitle_background_color is not None:
            text_background_color = args.subtitle_background_color
        elif args.subtitle_background_enabled is True:
            text_background_color = True
        else:
            text_background_color = False
        return VideoParams(
            video_subject=args.video_subject.strip(),
            video_script=args.video_script,
            video_terms=args.video_terms,
            video_source=args.video_source,
            video_count=1,
            video_aspect=args.video_aspect,
            voice_name="no-voice",
            voice_rate=1,
            voice_volume=1,
            custom_audio_file="",
            subtitle_enabled=subtitle_enabled,
            font_name=args.font_name if args.font_name is not None else ("STHeitiMedium.ttc" if subtitle_enabled else ""),
            subtitle_position=args.subtitle_position if args.subtitle_position is not None else DEFAULT_SUBTITLE_POSITION,
            subtitle_display_mode=args.subtitle_display_mode if args.subtitle_display_mode is not None else "sentence",
            subtitle_animation="none",
            custom_position=args.custom_position if args.custom_position is not None else DEFAULT_CUSTOM_POSITION,
            text_fore_color=args.text_fore_color if args.text_fore_color is not None else "#FFFFFF",
            font_size=args.font_size if args.font_size is not None else 60,
            stroke_color=args.stroke_color if args.stroke_color is not None else "#000000",
            stroke_width=args.stroke_width if args.stroke_width is not None else 1.5,
            text_background_color=text_background_color,
            rounded_subtitle_background=False,
            bgm_type="",
            bgm_file="",
            bgm_volume=0,
            video_clip_speed=1,
            video_transition_mode=None,
            video_concat_mode="sequential",
            match_materials_to_script=True,
            video_fit_mode=args.video_fit_mode or "cover",
            n_threads=args.n_threads or 2,
        )

    ui_config = config.ui
    video_terms = args.video_terms
    if isinstance(video_terms, str) and video_terms:
        video_terms = [t.strip() for t in re.split(r"[,，]", video_terms) if t.strip()]

    materials_arg = args.video_materials or ""
    video_materials = (
        [MaterialInfo(provider="local", url=item.strip(), duration=0) for item in materials_arg.split(",") if item.strip()]
        if materials_arg.strip()
        else None
    )

    params_kwargs: dict = {
        "video_subject": args.video_subject.strip(),
        "video_script": args.video_script,
        "video_terms": video_terms,
        "video_source": args.video_source,
        "video_materials": video_materials,
        "video_count": args.video_count,
        "video_aspect": args.video_aspect,
        "voice_name": _resolve_voice_name(args, ui_config),
        "subtitle_enabled": _resolve_subtitle_enabled(args, ui_config),
    }

    for name in (
        "video_language", "paragraph_number", "video_script_prompt", "custom_system_prompt",
        "video_fit_mode", "image_motion", "video_concat_mode", "video_transition_mode",
        "video_clip_duration", "video_clip_speed", "match_materials_to_script", "n_threads",
        "voice_volume", "voice_rate", "custom_audio_file", "bgm_type", "bgm_file", "bgm_volume",
        "font_name", "subtitle_position", "subtitle_display_mode", "subtitle_animation",
        "custom_position", "text_fore_color", "font_size", "stroke_color", "stroke_width",
        "rounded_subtitle_background",
    ):
        value = getattr(args, name)
        if value is not None:
            params_kwargs[name] = value

    for name, expected_type, checker in (
        ("video_clip_speed", float, _clip_speed),
        ("video_fit_mode", str, _video_fit_mode),
        ("image_motion", str, _image_motion),
        ("font_name", str, None),
        ("subtitle_display_mode", str, _subtitle_display_mode),
        ("subtitle_animation", str, _subtitle_animation),
        ("text_fore_color", str, _hex_color),
        ("font_size", int, _positive_int),
        ("rounded_subtitle_background", bool, None),
        ("voice_volume", float, _non_negative_float),
        ("voice_rate", float, _positive_float),
        ("stroke_color", str, _hex_color),
        ("stroke_width", float, _non_negative_float),
    ):
        if name not in params_kwargs:
            value = _ui_config_value(ui_config, name, expected_type, checker)
            if value is not None:
                params_kwargs[name] = value

    if "subtitle_position" not in params_kwargs:
        params_kwargs["subtitle_position"] = (
            _ui_config_value(ui_config, "subtitle_position", str, _subtitle_position) or DEFAULT_SUBTITLE_POSITION
        )
    if "custom_position" not in params_kwargs:
        saved = _ui_config_value(ui_config, "custom_position", float, _percent_position)
        params_kwargs["custom_position"] = DEFAULT_CUSTOM_POSITION if saved is None else saved

    if args.subtitle_background_enabled is False:
        params_kwargs["text_background_color"] = False
        params_kwargs["rounded_subtitle_background"] = False
    elif args.subtitle_background_color is not None:
        params_kwargs["text_background_color"] = args.subtitle_background_color
    elif args.subtitle_background_enabled is True:
        params_kwargs["text_background_color"] = (
            _ui_config_value(ui_config, "subtitle_background_color", str, _hex_color) or True
        )
    else:
        ui_enabled = _ui_config_value(ui_config, "subtitle_background_enabled", bool)
        ui_color = _ui_config_value(ui_config, "subtitle_background_color", str, _hex_color)
        if ui_enabled is False:
            params_kwargs["text_background_color"] = False
            if args.rounded_subtitle_background is None:
                params_kwargs["rounded_subtitle_background"] = False
        elif ui_color is not None:
            params_kwargs["text_background_color"] = ui_color
        elif ui_enabled is True:
            params_kwargs["text_background_color"] = True

    return VideoParams(**params_kwargs)


def _resolve_cli_file(raw_path: str, *, description: str, fallback_dir: str | None = None) -> str:
    expanded = os.path.expanduser(raw_path.strip())
    if not expanded:
        raise ValueError(f"{description} path cannot be empty")
    candidate = expanded if os.path.isabs(expanded) else os.path.join(os.getcwd(), expanded)
    resolved = os.path.realpath(candidate)
    if not os.path.isfile(resolved) and fallback_dir and not os.path.isabs(expanded):
        resolved = os.path.realpath(os.path.join(fallback_dir, expanded))
    if not os.path.isfile(resolved):
        raise ValueError(f"{description} file does not exist: {raw_path}")
    return resolved


def _path_is_within_directory(file_path: str, directory: str) -> bool:
    try:
        return os.path.commonpath([os.path.realpath(directory), os.path.realpath(file_path)]) == os.path.realpath(directory)
    except ValueError:
        return False


def _resolve_managed_resource_file(raw_path: str, *, resource_dir: str, description: str) -> str:
    from app.utils import utils

    expanded = os.path.expanduser(raw_path.strip())
    candidates = (
        [expanded]
        if os.path.isabs(expanded)
        else [os.path.join(resource_dir, expanded), os.path.join(utils.root_dir(), expanded)]
    )
    for candidate in candidates:
        resolved = os.path.realpath(candidate)
        if os.path.isfile(resolved) and _path_is_within_directory(resolved, resource_dir):
            return resolved
    raise ValueError(f"{description} file must exist inside {resource_dir}: {raw_path}")


def _validate_cli_files(params: VideoParams, stop_at: str) -> tuple[str, list[tuple[MaterialInfo, str, str]]]:
    from app.models import const
    from app.services import bgm as bgm_service
    from app.utils import utils

    local_material_extensions = {
        *(f".{ext}" for ext in const.FILE_TYPE_VIDEOS),
        *(f".{ext}" for ext in const.FILE_TYPE_IMAGES),
        ".avi",
        ".flv",
    }

    if params.custom_audio_file and stop_at not in {"script", "terms"}:
        params.custom_audio_file = _resolve_cli_file(params.custom_audio_file, description="custom audio")
        ext = os.path.splitext(params.custom_audio_file)[1].lower()
        if ext not in _CUSTOM_AUDIO_EXTENSIONS:
            raise ValueError(f"unsupported custom audio type {ext or '<none>'}")

    if params.bgm_type == "custom" and stop_at == "video":
        if not bgm_service.should_use_bgm(params.bgm_type, params.bgm_volume):
            params.bgm_file = ""
        elif not params.bgm_file:
            raise ValueError("--bgm-file is required when --bgm-type is custom")
        else:
            try:
                params.bgm_file = bgm_service.resolve_bgm_file(params.bgm_file)
            except ValueError as exc:
                supported = ", ".join(bgm_service.SUPPORTED_BGM_EXTENSIONS)
                raise ValueError(
                    f"background music must be a supported audio file inside storage/bgm or resource/songs ({supported}): {params.bgm_file}"
                ) from exc

    if params.subtitle_enabled and params.font_name and stop_at == "video":
        font_path = _resolve_managed_resource_file(params.font_name, resource_dir=utils.font_dir(), description="subtitle font")
        if not font_path.lower().endswith((".ttf", ".ttc")):
            raise ValueError("subtitle font must use the .ttf or .ttc extension")
        params.font_name = os.path.basename(font_path)

    if params.video_source != "local" or stop_at not in {"materials", "video"}:
        return "", []

    local_videos_dir = utils.storage_dir("local_videos")
    resolved_materials: list[tuple[MaterialInfo, str, str]] = []
    for item in params.video_materials or []:
        source_path = _resolve_cli_file(item.url, description="local material", fallback_dir=local_videos_dir)
        ext = os.path.splitext(source_path)[1].lower()
        if ext not in local_material_extensions:
            raise ValueError(f"unsupported local material type {ext or '<none>'}: {item.url}")
        resolved_materials.append((item, source_path, ext))
    return local_videos_dir, resolved_materials


def prepare_cli_files(params: VideoParams, stop_at: str) -> None:
    """Validate and stage local files for one trusted CLI task."""
    local_videos_dir, resolved_materials = _validate_cli_files(params, stop_at)
    if not resolved_materials:
        return
    os.makedirs(local_videos_dir, exist_ok=True)
    prepared: dict[str, str] = {}
    created: list[str] = []
    try:
        for item, source_path, ext in resolved_materials:
            target = prepared.get(source_path)
            if target is None:
                if _path_is_within_directory(source_path, local_videos_dir):
                    target = source_path
                else:
                    target = os.path.join(local_videos_dir, f"cli-material-{uuid4().hex}{ext}")
                    try:
                        os.link(source_path, target)
                    except OSError:
                        shutil.copy2(source_path, target)
                    created.append(target)
                prepared[source_path] = target
            item.url = target
    except Exception:
        for path in reversed(created):
            try:
                if os.path.isfile(path):
                    os.remove(path)
            except OSError:
                pass
        raise


def _video_run_config_from_environment(source: str, storyboard_resolution: str | None = None):
    """Freeze this process's environment selection once for the whole task."""
    from app.config import config
    from app.services import video_run_config as vrc
    from app.services import volcengine_seedance, wan3

    resolved = vrc.resolve_video_run_config(dict(os.environ), source, storyboard_resolution=storyboard_resolution)
    if isinstance(resolved, vrc.VideoInputRequired):
        raise ValueError("environment video configuration is incomplete or invalid: " + "; ".join(resolved.lines()))
    provider = wan3 if source == vrc.WAN3 else volcengine_seedance
    return resolved.with_runtime(
        proxies=dict(config.proxy),
        tls_verify=wan3._tls_verify(),
        poll_interval=provider.DEFAULT_POLL_INTERVAL_SECONDS,
        run_timeout=provider.DEFAULT_RUN_TIMEOUT_SECONDS,
    )


def run_cli(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    import app.config  # noqa: F401
    from loguru import logger
    from app.utils.logging_utils import configure_terminal_logger, get_logging_options

    configure_terminal_logger(sys.stderr, level=get_logging_options()[0], colorize=False)

    try:
        params = build_video_params(args)
        prepare_cli_files(params, stop_at=args.stop_at)
        video_run_config = (
            _video_run_config_from_environment(args.video_source, getattr(args.storyboard_data, "resolution", None))
            if args.video_config_from_env
            else None
        )
        if args.storyboard_audio_mode == "native":
            from app.services.storyboard_native import build_generation_plan

            build_generation_plan(args.storyboard_data, video_run_config)
    except (ValueError, OSError) as exc:
        logger.error(f"invalid CLI input: {exc}")
        return 2

    from app.services import task as tm
    from app.utils import utils

    task_id = args.task_id or utils.get_uuid()
    logger.info(f"start CLI task: task_id={task_id}, stop_at={args.stop_at}")
    reporter = None
    succeeded = False
    if args.progress_file:
        from app.services import state as sm
        from app.services.progress import TaskProgress

        reporter = TaskProgress(args.progress_file, task_id, sm.state)
        reporter.start()
    try:
        entrypoint = tm.start
        checkpoint_options: dict = {}
        if args.storyboard_checkpoint:
            from app.services.storyboard_checkpoint import start as checkpoint_start

            entrypoint = checkpoint_start
            checkpoint_options = {
                "resume": args.resume_storyboard,
                "allow_rebuild": args.allow_checkpoint_rebuild,
            }
            if args.revision_plan:
                frozen = args.revision_plan.read_bytes()
                if not args.revision_plan_sha256 or hashlib.sha256(frozen).hexdigest() != args.revision_plan_sha256:
                    raise ValueError("修改方案与已授权的摘要不一致，请重新预检。")
                checkpoint_options["revision_plan"] = json.loads(frozen)
        result = entrypoint(
            task_id=task_id,
            params=params,
            stop_at=args.stop_at,
            allow_server_file_input=True,
            storyboard_data=args.storyboard_data,
            storyboard_clip_duration=args.video_clip_duration,
            **({"storyboard_audio_mode": "native"} if args.storyboard_audio_mode == "native" else {}),
            **({"video_run_config": video_run_config} if video_run_config is not None else {}),
            **checkpoint_options,
        )
        succeeded = bool(result) and result.get("state") != tm.const.TASK_STATE_FAILED
    except Exception as exc:
        logger.exception(f"CLI task failed with an unexpected error: task_id={task_id}, error={exc}")
        print(json.dumps({
            "task_id": task_id,
            "result": {"state": tm.const.TASK_STATE_FAILED, "failed_stage": "runtime", "error": str(exc)},
        }, ensure_ascii=False))
        return 1
    finally:
        if reporter is not None:
            reporter.finish(succeeded)

    if not result or result.get("state") == tm.const.TASK_STATE_FAILED:
        failed_stage = result.get("failed_stage", "unknown") if result else "unknown"
        error = result.get("error", "unknown task error") if result else "empty result"
        logger.error(f"CLI task failed: task_id={task_id}, stop_at={args.stop_at}, stage={failed_stage}, error={error}")
        print(json.dumps({
            "task_id": task_id,
            "result": result or {"state": tm.const.TASK_STATE_FAILED, "failed_stage": failed_stage, "error": error},
        }, ensure_ascii=False))
        return 1

    print(json.dumps({"task_id": task_id, "result": result}, ensure_ascii=False))
    return 0


def main() -> int:
    from app.utils.logging_utils import force_utf8_console

    force_utf8_console()
    return run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
