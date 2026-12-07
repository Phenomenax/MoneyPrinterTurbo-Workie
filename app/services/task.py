"""Core video task pipeline orchestration (lazy-loading heavy media/AI modules)."""

from __future__ import annotations

import math
import os
import re
import tempfile
import threading
import time
from os import path
from typing import Any

from loguru import logger

from app.config import config
from app.models import const
from app.models.schema import VideoConcatMode, VideoParams
from app.services import generation_progress
from app.services import state as sm
from app.services import task_artifacts
from app.utils import file_security, utils
from app.utils.subtitle_writer import staged_subtitle_file

_TASK_FAILURE_STATE_WRITE_ATTEMPTS = 3
_TASK_FAILURE_STATE_RETRY_DELAY_SECONDS = 0.1
_LAZY_SERVICES = frozenset({
    "llm",
    "material",
    "storyboard_timing",
    "subtitle",
    "video",
    "voice",
    "volcengine_seedance",
    "wan3",
})


def _svc(name: str):
    """Load an optional service lazily while respecting monkeypatches on this module."""
    loaded = globals().get(name)
    if loaded is not None:
        return loaded
    import importlib

    module = importlib.import_module(f"app.services.{name}")
    globals()[name] = module
    return module


def __getattr__(name: str):
    if name in _LAZY_SERVICES:
        return _svc(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _mark_task_failed(
    task_id: str,
    stage: str,
    error: str,
    details: dict | None = None,
) -> dict:
    existing_task = None
    try:
        existing_task = sm.state.get_task(task_id)
    except Exception as exc:
        logger.warning(f"failed to read task state before failure update: {exc}")

    if (
        existing_task
        and existing_task.get("state") == const.TASK_STATE_FAILED
        and existing_task.get("error")
    ):
        return existing_task

    message = str(error or "unknown task error").strip()
    progress = int((existing_task or {}).get("progress", 0) or 0)
    logger.error(f"task failed, task_id: {task_id}, stage: {stage}, error: {message}")
    failure: dict[str, Any] = {
        "task_id": task_id,
        "state": const.TASK_STATE_FAILED,
        "progress": progress,
        "failed_stage": stage,
        "error": message,
    }
    failure_details = {
        key: existing_task[key]
        for key in (
            "error_key",
            "error_params",
            "videos",
            "combined_videos",
            "warnings",
            "failed_video_index",
            "stage",
            "clips_completed",
            "clips_total",
            "clips_reused",
            "pipeline",
            "generation_activity",
            "generation_started_at",
            "generation_submitted_at",
        )
        if existing_task and key in existing_task
    }
    failure_details.update(
        {key: value for key, value in dict(details or {}).items() if key not in failure}
    )
    failure.update(failure_details)
    fields = {key: value for key, value in failure.items() if key != "task_id"}
    for attempt in range(_TASK_FAILURE_STATE_WRITE_ATTEMPTS):
        try:
            if attempt == 0:
                sm.state.update_task(task_id, **fields)
            else:
                sm.state.patch_task(task_id, **fields)
            break
        except Exception as exc:
            if attempt + 1 == _TASK_FAILURE_STATE_WRITE_ATTEMPTS:
                logger.exception(
                    f"failed to persist task failure, task_id: {task_id}, error: {exc}"
                )
            else:
                time.sleep(_TASK_FAILURE_STATE_RETRY_DELAY_SECONDS)
    return failure


def _report_task_details(task_id: str, **details):
    try:
        sm.state.patch_task(task_id, **details)
    except Exception as exc:
        logger.warning(f"Task progress metadata unavailable: {type(exc).__name__}")


def _stage_progress_reporter(task_id: str, stage_start: float, stage_end: float):
    def report(fraction) -> None:
        try:
            fraction = max(0.0, min(1.0, float(fraction)))
        except (TypeError, ValueError):
            return
        try:
            sm.state.update_task(
                task_id,
                state=const.TASK_STATE_PROCESSING,
                progress=stage_start + (stage_end - stage_start) * fraction,
            )
        except Exception as exc:
            logger.warning(
                f"failed to update task progress: task_id={task_id}, error={type(exc).__name__}"
            )

    return report


def generate_script(task_id, params):
    logger.info("\n\n## generating video script")
    video_script = params.video_script.strip()
    if not video_script:
        video_script = _svc("llm").generate_script(
            video_subject=params.video_subject,
            language=params.video_language,
            paragraph_number=params.paragraph_number,
            video_script_prompt=params.video_script_prompt,
            custom_system_prompt=params.custom_system_prompt,
        )
    if not video_script:
        _mark_task_failed(task_id, "script", "failed to generate video script")
        return None
    return video_script


def generate_terms(task_id, params, video_script, *, amount=None):
    logger.info("\n\n## generating video terms")
    video_terms = params.video_terms
    if not video_terms:
        llm_mod = _svc("llm")
        generate = (
            llm_mod.generate_video_prompts
            if params.video_source == "wan3"
            else llm_mod.generate_terms
        )
        video_terms = generate(
            video_subject=params.video_subject,
            video_script=utils.remove_pause_tags(video_script),
            amount=amount or (8 if params.match_materials_to_script else 5),
            match_script_order=params.match_materials_to_script,
        )
    else:
        if isinstance(video_terms, str):
            video_terms = [term.strip() for term in re.split(r"[,，]", video_terms)]
        elif isinstance(video_terms, list):
            video_terms = [term.strip() for term in video_terms]
        else:
            raise ValueError("video_terms must be a string or a list of strings.")
        video_terms = [term for term in video_terms if term]

    if not video_terms:
        _mark_task_failed(task_id, "terms", "failed to generate video search terms")
        return None
    return video_terms


def save_script_data(task_id, video_script, video_terms, params):
    task_artifacts.write_script_data(
        task_id,
        {"script": video_script, "search_terms": video_terms, "params": params},
    )


def resolve_custom_audio_file(
    task_id: str,
    custom_audio_file: str | None,
    *,
    allow_server_file_input: bool = False,
) -> str:
    requested_file = (custom_audio_file or "").strip()
    if not requested_file:
        return ""
    task_dir = utils.task_dir(task_id)
    try:
        return file_security.resolve_path_within_directory(task_dir, requested_file)
    except ValueError as exc:
        task_dir_error = exc
    if str(task_dir_error) == "file does not exist":
        raise task_dir_error
    if not allow_server_file_input:
        raise ValueError(
            "custom audio file must be stored within the current task directory"
        ) from task_dir_error
    server_audio_file = path.realpath(
        requested_file
        if path.isabs(requested_file)
        else path.join(utils.root_dir(), requested_file)
    )
    if not path.isabs(requested_file):
        project_root = path.realpath(utils.root_dir())
        try:
            if path.commonpath([project_root, server_audio_file]) != project_root:
                raise ValueError(
                    "relative custom audio paths must stay within the project directory"
                )
        except ValueError as exc:
            raise ValueError(
                "custom audio file must be task-local or an existing server-side file"
            ) from exc
    if not path.isfile(server_audio_file):
        raise ValueError(
            "custom audio file does not exist or is not a file"
        ) from task_dir_error
    return server_audio_file


def generate_audio(
    task_id,
    params,
    video_script,
    voice_preview=None,
    *,
    allow_server_file_input: bool = False,
):
    _ = voice_preview
    voice_mod = _svc("voice")
    logger.info("\n\n## generating audio")
    requested_custom_audio_file = getattr(params, "custom_audio_file", None)
    try:
        custom_audio_file = resolve_custom_audio_file(
            task_id,
            requested_custom_audio_file,
            allow_server_file_input=allow_server_file_input,
        )
    except ValueError as exc:
        _mark_task_failed(task_id, "audio", f"invalid custom audio file: {exc}")
        return None, None, None

    if not custom_audio_file:
        audio_file = path.join(utils.task_dir(task_id), "audio.mp3")
        sub_maker = voice_mod.tts(
            text=video_script,
            voice_name=voice_mod.parse_voice_name(params.voice_name),
            voice_rate=params.voice_rate,
            voice_file=audio_file,
        )
        if sub_maker is None:
            _mark_task_failed(
                task_id,
                "audio",
                "failed to synthesize audio; verify the selected voice and TTS connectivity",
            )
            return None, None, None
        file_duration = voice_mod.get_audio_duration(audio_file)
        audio_duration = math.ceil(
            file_duration if file_duration > 0 else voice_mod.get_audio_duration(sub_maker)
        )
        if audio_duration == 0:
            _mark_task_failed(task_id, "audio", "generated audio duration is zero")
            return None, None, None
        return audio_file, audio_duration, sub_maker

    audio_duration = voice_mod.get_audio_duration(custom_audio_file)
    if audio_duration == 0:
        _mark_task_failed(task_id, "audio", "custom audio duration is zero")
        return None, None, None
    return custom_audio_file, audio_duration, None


def generate_subtitle(task_id, params, video_script, sub_maker, audio_file):
    logger.info("\n\n## generating subtitle")
    if not params.subtitle_enabled:
        return ""
    final_subtitle_path = path.join(utils.task_dir(task_id), "subtitle.srt")
    subtitle_provider = config.app.get("subtitle_provider", "edge").strip().lower()
    if not subtitle_provider:
        return ""
    if sub_maker is None and subtitle_provider != "whisper":
        return ""

    is_word_level = getattr(params, "subtitle_display_mode", "sentence") == "word_by_word"
    voice_mod = _svc("voice")
    subtitle_mod = _svc("subtitle")

    with staged_subtitle_file(final_subtitle_path) as subtitle_path:
        if subtitle_provider == "edge":
            voice_mod.create_subtitle(
                text=video_script,
                sub_maker=sub_maker,
                subtitle_file=subtitle_path,
                word_level=is_word_level,
            )
            if not os.path.exists(subtitle_path):
                logger.warning("edge subtitle generation did not produce a subtitle file")
                return ""
        if subtitle_provider == "whisper":
            subtitle_mod.create(
                audio_file=audio_file,
                subtitle_file=subtitle_path,
                word_level=is_word_level,
            )
            if not subtitle_mod.file_to_subtitles(subtitle_path):
                return ""
            if not is_word_level:
                subtitle_mod.correct(subtitle_file=subtitle_path, video_script=video_script)

        if not subtitle_mod.file_to_subtitles(subtitle_path):
            return ""
        os.replace(subtitle_path, final_subtitle_path)
        return final_subtitle_path


def _all_storyboard_shots_silent(storyboard_data) -> bool:
    shots = tuple(getattr(storyboard_data, "shots", ()) or ())
    return bool(shots) and all(
        not (getattr(shot, "narration", "") or "").strip() for shot in shots
    )


def _reject_storyboard_external_audio(params, voice_preview) -> None:
    st_mod = _svc("storyboard_timing")
    custom_audio = str(getattr(params, "custom_audio_file", "") or "").strip()
    if custom_audio:
        raise st_mod.StoryboardTimingError(
            "audio",
            "storyboard timing cannot use one external audio file for the whole video; "
            "provide per-shot audio or alignment information",
        )
    if voice_preview:
        raise st_mod.StoryboardTimingError(
            "audio",
            "storyboard timing cannot reuse a voice preview without supported per-shot alignment",
        )


def get_video_materials(
    task_id,
    params,
    video_terms,
    audio_duration,
    shot_plan: list | None = None,
    video_run_config=None,
):
    if params.video_source == "local":
        logger.info("\n\n## preprocess local materials")
        materials = _svc("video").preprocess_video(
            materials=params.video_materials,
            clip_duration=params.video_clip_duration,
            image_motion=params.image_motion,
        )
        if not materials:
            _mark_task_failed(
                task_id, "materials", "no valid local video materials were found"
            )
            return None
        return [material_info.url for material_info in materials]

    material_mod = _svc("material")
    wan3_mod = _svc("wan3")
    seedance_mod = _svc("volcengine_seedance")

    logger.info(f"\n\n## downloading videos from {params.video_source}")
    wan3_task_ids: list[str] = []
    seedance_task_ids: list[str] = []
    task_lock = threading.Lock()

    def record_wan3_task(remote_task_id):
        with task_lock:
            if remote_task_id not in wan3_task_ids:
                wan3_task_ids.append(remote_task_id)
            reference_saved = False
            try:
                material_mod._save_wan3_task_id(task_id, remote_task_id)
                reference_saved = True
            except Exception as exc:
                logger.warning(f"could not save Wan3 task ledger: {type(exc).__name__}")
            try:
                reference = {
                    "wan3_task_id": remote_task_id,
                    "wan3_task_ids": list(wan3_task_ids),
                }
                if not sm.state.patch_task(task_id, **reference):
                    sm.state.update_task(task_id, **reference)
            except Exception as exc:
                logger.warning(f"could not update Wan3 task state: {type(exc).__name__}")
            script_saved = task_artifacts.patch_script_data(
                task_id, wan3_task_id=remote_task_id, wan3_task_ids=list(wan3_task_ids)
            )
            if not reference_saved and not script_saved:
                raise RuntimeError("could not persist the Wan3 remote task reference")

    def record_seedance_task(remote_task_id):
        with task_lock:
            if remote_task_id not in seedance_task_ids:
                seedance_task_ids.append(remote_task_id)
            reference = {
                "volcengine_seedance_task_id": remote_task_id,
                "volcengine_seedance_task_ids": list(seedance_task_ids),
            }
            try:
                if not sm.state.patch_task(task_id, **reference):
                    sm.state.update_task(task_id, **reference)
            except Exception as exc:
                logger.warning(f"could not update Seedance task state: {type(exc).__name__}")
            task_artifacts.patch_script_data(task_id, **reference)

    provider_options: dict[str, Any] = {}
    if params.video_source == "wan3":
        provider_options = {
            "on_task_created": record_wan3_task,
            "on_clip_completed": lambda done, total: _report_task_details(
                task_id, clips_completed=done, clips_total=total
            ),
            "on_clips_reused": lambda reused: _report_task_details(
                task_id, clips_reused=reused
            ),
        }
    elif params.video_source == "volcengine_seedance" and video_run_config is not None:
        provider_options = {
            "on_task_created": record_seedance_task,
            "on_clip_completed": lambda done, total: _report_task_details(
                task_id, clips_completed=done, clips_total=total
            ),
            "on_clips_reused": lambda reused: _report_task_details(
                task_id, clips_reused=reused
            ),
        }
    if video_run_config is not None:
        provider_options["video_run_config"] = video_run_config

    try:
        downloaded_videos = material_mod.download_videos(
            task_id=task_id,
            search_terms=video_terms,
            source=params.video_source,
            video_aspect=params.video_aspect,
            video_concat_mode=(
                VideoConcatMode.sequential
                if params.match_materials_to_script
                else params.video_concat_mode
            ),
            audio_duration=(
                audio_duration
                if shot_plan is not None
                else audio_duration
                * params.video_count
                * (
                    max(1, utils.normalize_clip_speed(params.video_clip_speed))
                    if params.video_source == "wan3"
                    else 1
                )
            ),
            max_clip_duration=params.video_clip_duration,
            match_script_order=params.match_materials_to_script,
            image_motion=params.image_motion,
            shot_plan=shot_plan,
            progress_callback=_stage_progress_reporter(task_id, 40, 50),
            **provider_options,
        )
    except wan3_mod.Wan3Error as exc:
        remote_task_id = str(getattr(exc, "task_id", "") or "").strip()
        if remote_task_id and remote_task_id not in wan3_task_ids:
            wan3_task_ids.append(remote_task_id)
        details: dict[str, Any] = {"wan3_task_ids": list(wan3_task_ids)}
        if remote_task_id:
            details["wan3_task_id"] = remote_task_id
        _mark_task_failed(task_id, "materials", str(exc), details=details)
        return None
    except seedance_mod.VolcEngineSeedanceError as exc:
        remote_task_id = str(getattr(exc, "task_id", "") or "").strip()
        details = {"volcengine_seedance_task_id": remote_task_id} if remote_task_id else None
        if seedance_task_ids or (remote_task_id and video_run_config is not None):
            known = list(
                dict.fromkeys([*seedance_task_ids, *([remote_task_id] if remote_task_id else [])])
            )
            details = {**(details or {}), "volcengine_seedance_task_ids": known}
        _mark_task_failed(task_id, "materials", str(exc), details=details)
        return None
    if not downloaded_videos:
        _mark_task_failed(
            task_id,
            "materials",
            f"failed to download video materials from {params.video_source}",
        )
        return None
    return downloaded_videos


def generate_final_videos(
    task_id,
    params,
    downloaded_videos,
    audio_file,
    subtitle_path,
    audio_duration,
    *,
    partial_results: dict | None = None,
    shot_plan: list | None = None,
):
    video_mod = _svc("video")
    final_video_paths: list[str] = []
    combined_video_paths: list[str] = []
    warnings: list[dict[str, Any]] = []
    if partial_results is not None:
        partial_results.update(
            videos=final_video_paths,
            combined_videos=combined_video_paths,
            warnings=warnings,
        )
    if params.match_materials_to_script or params.video_source == "wan3":
        video_concat_mode = VideoConcatMode.sequential
    elif params.video_count == 1:
        video_concat_mode = params.video_concat_mode
    else:
        video_concat_mode = VideoConcatMode.random
    max_clip_duration = params.video_clip_duration
    if shot_plan is None and params.video_source == "wan3" and downloaded_videos:
        max_clip_duration = min(max_clip_duration, audio_duration / len(downloaded_videos))

    _progress = 50.0
    for i in range(params.video_count):
        index = i + 1
        if partial_results is not None:
            partial_results["failed_video_index"] = index
        combined_video_path = path.join(utils.task_dir(task_id), f"combined-{index}.mp4")
        _report_task_details(task_id, stage="combine")
        combine_share = 50 / params.video_count / 2
        video_mod.combine_videos(
            combined_video_path=combined_video_path,
            video_paths=downloaded_videos,
            audio_file=audio_file,
            video_aspect=params.video_aspect,
            video_fit_mode=params.video_fit_mode,
            video_concat_mode=video_concat_mode,
            video_transition_mode=params.video_transition_mode,
            max_clip_duration=max_clip_duration,
            threads=params.n_threads,
            clip_speed=params.video_clip_speed,
            progress_callback=_stage_progress_reporter(
                task_id, _progress, _progress + combine_share
            ),
            storyboard_shot_plan=shot_plan,
        )
        _progress += combine_share
        sm.state.update_task(task_id, progress=_progress, stage="render")

        final_video_path = path.join(utils.task_dir(task_id), f"final-{index}.mp4")
        video_mod.generate_video(
            video_path=combined_video_path,
            audio_path=audio_file,
            subtitle_path=subtitle_path,
            output_file=final_video_path,
            params=params,
        )
        final_video_paths.append(final_video_path)
        combined_video_paths.append(combined_video_path)
        _progress += combine_share
        sm.state.update_task(
            task_id,
            progress=_progress,
            videos=list(final_video_paths),
            combined_videos=list(combined_video_paths),
            warnings=list(warnings) or None,
        )
    return final_video_paths, combined_video_paths, warnings


def _run_pipeline(
    task_id,
    params: VideoParams,
    stop_at: str = "video",
    voice_preview: dict | None = None,
    allow_server_file_input: bool = False,
    storyboard_data=None,
    storyboard_clip_duration: int | None = None,
    video_run_config=None,
    storyboard_audio_mode="tts",
):
    logger.info(f"start task: {task_id}, stop_at: {stop_at}")
    sm.state.update_task(
        task_id,
        state=const.TASK_STATE_PROCESSING,
        progress=5,
        stage="materials" if storyboard_audio_mode == "native" else "script",
        clips_completed=None,
        clips_total=None,
        clips_reused=None,
        pipeline=None if storyboard_audio_mode == "native" else "tts",
        failed_stage=None,
        error=None,
        error_key=None,
        error_params=None,
        videos=[],
        combined_videos=[],
        warnings=None,
        failed_video_index=None,
        generation_started_at=time.time(),
    )

    generation_progress.stage("preparing")
    if storyboard_audio_mode == "native":
        from app.services import storyboard_native

        return storyboard_native.run(
            task_id,
            params,
            storyboard_data,
            video_run_config,
            stop_at=stop_at,
            explicit_clip_duration=storyboard_clip_duration,
        )

    if video_run_config is not None and video_run_config.source != params.video_source:
        return _mark_task_failed(
            task_id,
            "preflight",
            "the environment video configuration does not match the selected video source",
        )

    use_storyboard_timing = storyboard_data is not None
    storyboard_options: dict[str, Any] = {}
    if use_storyboard_timing:
        if not storyboard_data.shots:
            return _mark_task_failed(task_id, "preflight", "storyboard has no timed shots")
        if stop_at in {"materials", "video"}:
            try:
                storyboard_options = _svc("material").storyboard_generation_options(
                    params.video_source,
                    **({"video_run_config": video_run_config} if video_run_config is not None else {}),
                )
            except ValueError as exc:
                return _mark_task_failed(task_id, "preflight", str(exc))

    if stop_at == "video" and params.subtitle_enabled:
        try:
            _svc("video").validate_subtitle_colors(params)
        except ValueError as exc:
            return _mark_task_failed(task_id, "preflight", str(exc))

    if stop_at in {"materials", "video"}:
        if (
            not use_storyboard_timing
            and params.video_source != "local"
            and _svc("material").get_video_provider(params.video_source) is None
        ):
            return _mark_task_failed(
                task_id, "preflight", f"unsupported video source: {params.video_source!r}"
            )
        if params.video_source == "wan3":
            wan3_mod = _svc("wan3")
            try:
                if not wan3_mod.MIN_CLIP_SECONDS <= params.video_clip_duration <= wan3_mod.MAX_CLIP_SECONDS:
                    raise wan3_mod.Wan3Error("Wan3 clip duration must be an integer from 2 to 30 seconds")
                if video_run_config is None:
                    wan3_mod.validate_config()
            except wan3_mod.Wan3Error as exc:
                return _mark_task_failed(task_id, "preflight", str(exc))
        elif (
            params.video_source == "volcengine_seedance"
            and video_run_config is None
            and not _svc("volcengine_seedance").is_enabled()
        ):
            return _mark_task_failed(
                task_id, "preflight", "Volcano Engine Seedance requires an Ark API key"
            )

    if stop_at not in ("script", "terms") and not utils.check_ffmpeg_ready():
        return _mark_task_failed(
            task_id,
            "preflight",
            "ffmpeg is not available; install ffmpeg or set app.ffmpeg_path "
            "in config.toml to a working ffmpeg executable",
        )

    generation_progress.stage("script")
    storyboard_timeline = None
    silent_storyboard = use_storyboard_timing and _all_storyboard_shots_silent(storyboard_data)
    if silent_storyboard:
        video_script = (params.video_script or "").strip()
    else:
        video_script = generate_script(task_id, params)
    is_provider_error = (
        not use_storyboard_timing
        and not (params.video_script or "").strip()
        and isinstance(video_script, str)
        and video_script.startswith("Error: ")
    )
    if not silent_storyboard and (not video_script or is_provider_error):
        error = (
            video_script.removeprefix("Error: ").strip()
            if is_provider_error
            else "failed to generate video script"
        )
        return _mark_task_failed(task_id, "script", error)

    sm.state.update_task(task_id, state=const.TASK_STATE_PROCESSING, progress=10, stage="terms")
    if stop_at == "script":
        sm.state.update_task(
            task_id, state=const.TASK_STATE_COMPLETE, progress=100, script=video_script
        )
        return {"script": video_script}

    generation_progress.stage("terms")
    video_terms: Any = ""
    defer_wan3_prompts = (
        params.video_source == "wan3"
        and not params.video_terms
        and stop_at in {"materials", "video"}
    )
    if use_storyboard_timing:
        video_terms = [shot.prompt for shot in storyboard_data.shots]
    elif stop_at in {"terms", "materials", "video"} and params.video_source != "local" and not defer_wan3_prompts:
        video_terms = generate_terms(task_id, params, video_script)
        if not video_terms:
            return _mark_task_failed(task_id, "terms", "failed to generate video search terms")

    save_script_data(task_id, video_script, video_terms, params)
    if stop_at == "terms":
        sm.state.update_task(
            task_id, state=const.TASK_STATE_COMPLETE, progress=100, terms=video_terms
        )
        return {"script": video_script, "terms": video_terms}

    sm.state.update_task(task_id, state=const.TASK_STATE_PROCESSING, progress=20, stage="audio")
    generation_progress.stage("audio")
    if use_storyboard_timing:
        st_mod = _svc("storyboard_timing")
        from app.services.storyboard_checkpoint import run as checkpoint_run

        try:
            _reject_storyboard_external_audio(params, voice_preview)
            storyboard_timeline = checkpoint_run(
                "audio",
                lambda: st_mod.synthesize_timeline(
                    task_dir=utils.task_dir(task_id),
                    shots=storyboard_data.shots,
                    voice_name=params.voice_name,
                    voice_rate=params.voice_rate,
                ),
            )
            task_artifacts.patch_script_data(task_id, **storyboard_timeline.script_updates())
        except st_mod.StoryboardTimingError as exc:
            return _mark_task_failed(task_id, exc.stage, str(exc))
        audio_file = storyboard_timeline.audio_path
        audio_duration = storyboard_timeline.calibrated_total_seconds
        sub_maker = None
    else:
        audio_file, audio_duration, sub_maker = generate_audio(
            task_id,
            params,
            video_script,
            voice_preview=voice_preview,
            allow_server_file_input=allow_server_file_input,
        )
    if not audio_file:
        return _mark_task_failed(task_id, "audio", "failed to prepare narration audio")

    sm.state.update_task(task_id, state=const.TASK_STATE_PROCESSING, progress=30, stage="subtitles")
    if stop_at == "audio":
        audio_volume = 1.0 if params.voice_volume is None else float(params.voice_volume)
        if audio_volume != 1.0:
            descriptor, output_file = tempfile.mkstemp(
                prefix="audio-export-", suffix=".mp3", dir=utils.task_dir(task_id)
            )
            os.close(descriptor)
            export_ready = False
            try:
                export_ready = _svc("voice").apply_audio_volume(audio_file, output_file, audio_volume)
                if not export_ready:
                    return _mark_task_failed(task_id, "audio", "failed to apply audio export volume")
            finally:
                if not export_ready:
                    try:
                        os.remove(output_file)
                    except OSError:
                        pass
            audio_file = output_file
        sm.state.update_task(
            task_id, state=const.TASK_STATE_COMPLETE, progress=100, audio_file=audio_file
        )
        return {"audio_file": audio_file, "audio_duration": audio_duration}

    generation_progress.stage("subtitle")
    if use_storyboard_timing:
        st_mod = _svc("storyboard_timing")
        from app.services.storyboard_checkpoint import run as checkpoint_run

        subtitle_provider = str(config.app.get("subtitle_provider", "edge") or "edge")
        try:
            subtitle_path = checkpoint_run(
                "subtitles",
                lambda: st_mod.write_storyboard_subtitles(
                    storyboard_timeline,
                    subtitle_path=path.join(utils.task_dir(task_id), "subtitle.srt"),
                    subtitle_enabled=bool(params.subtitle_enabled),
                    subtitle_provider=subtitle_provider,
                    word_level=getattr(params, "subtitle_display_mode", "sentence") == "word_by_word",
                ),
            )
        except st_mod.StoryboardTimingError as exc:
            return _mark_task_failed(task_id, exc.stage, str(exc))
    else:
        subtitle_path = generate_subtitle(task_id, params, video_script, sub_maker, audio_file)

    if stop_at == "subtitle":
        if not subtitle_path:
            return _mark_task_failed(
                task_id,
                "subtitle",
                "failed to generate subtitles; verify the subtitle provider and timeline",
            )
        sm.state.update_task(
            task_id, state=const.TASK_STATE_COMPLETE, progress=100, subtitle_path=subtitle_path
        )
        return {"subtitle_path": subtitle_path}

    sm.state.update_task(task_id, state=const.TASK_STATE_PROCESSING, progress=40, stage="materials")
    if defer_wan3_prompts and not use_storyboard_timing:
        amount = max(
            1,
            math.ceil(
                audio_duration
                * params.video_count
                * max(1, utils.normalize_clip_speed(params.video_clip_speed))
                / params.video_clip_duration
            ),
        )
        video_terms = generate_terms(task_id, params, video_script, amount=amount)
        if not video_terms:
            return _mark_task_failed(task_id, "terms", "failed to generate video scene prompts")
        save_script_data(task_id, video_script, video_terms, params)

    shot_plan = None
    if use_storyboard_timing:
        st_mod = _svc("storyboard_timing")
        try:
            st_mod.build_generation_plan(
                storyboard_timeline,
                clip_speed=params.video_clip_speed,
                explicit_clip_duration=storyboard_clip_duration,
                **storyboard_options,
            )
        except st_mod.StoryboardTimingError as exc:
            task_artifacts.patch_script_data(task_id, **storyboard_timeline.script_updates())
            return _mark_task_failed(task_id, exc.stage, str(exc))
        task_artifacts.patch_script_data(task_id, **storyboard_timeline.script_updates())
        shot_plan = storyboard_timeline.shots

    generation_progress.stage("materials")
    downloaded_videos = get_video_materials(
        task_id,
        params,
        video_terms,
        audio_duration,
        shot_plan=shot_plan,
        **({"video_run_config": video_run_config} if video_run_config is not None else {}),
    )
    if use_storyboard_timing and storyboard_timeline is not None:
        task_artifacts.patch_script_data(task_id, **storyboard_timeline.script_updates())
    if not downloaded_videos:
        return _mark_task_failed(task_id, "materials", "failed to prepare video materials")

    if stop_at == "materials":
        sm.state.update_task(
            task_id, state=const.TASK_STATE_COMPLETE, progress=100, materials=downloaded_videos
        )
        return {"materials": downloaded_videos}

    sm.state.update_task(task_id, state=const.TASK_STATE_PROCESSING, progress=50, stage="combine")
    if type(params.video_concat_mode) is str:
        params.video_concat_mode = VideoConcatMode(params.video_concat_mode)

    generation_progress.stage("rendering")
    partial_results: dict[str, Any] = {}
    try:
        from app.services.storyboard_checkpoint import run as checkpoint_run

        final_video_paths, combined_video_paths, generation_warnings = checkpoint_run(
            "render",
            lambda: generate_final_videos(
                task_id,
                params,
                downloaded_videos,
                audio_file,
                subtitle_path,
                audio_duration,
                partial_results=partial_results,
                shot_plan=shot_plan,
            ),
        )
    except Exception as exc:
        logger.exception(f"video batch failed, task_id: {task_id}, error: {exc}")
        completed_count = len(partial_results.get("videos", []))
        partial_results["warnings"] = [
            w for w in partial_results.get("warnings", []) if w.get("video_index", 0) <= completed_count
        ] or None
        return _mark_task_failed(
            task_id, "video", f"{type(exc).__name__}: {exc}", details=partial_results
        )

    if not final_video_paths:
        return _mark_task_failed(task_id, "video", "failed to generate final video")

    logger.success(f"task {task_id} finished, generated {len(final_video_paths)} videos.")
    kwargs = {
        "videos": final_video_paths,
        "combined_videos": combined_video_paths,
        "script": video_script,
        "terms": video_terms,
        "audio_file": audio_file,
        "audio_duration": audio_duration,
        "subtitle_path": subtitle_path,
        "materials": downloaded_videos,
        "warnings": generation_warnings or None,
    }
    sm.state.update_task(task_id, state=const.TASK_STATE_COMPLETE, progress=100, **kwargs)
    return kwargs


def start(
    task_id,
    params: VideoParams,
    stop_at: str = "video",
    voice_preview: dict | None = None,
    allow_server_file_input: bool = False,
    storyboard_data=None,
    storyboard_clip_duration: int | None = None,
    video_run_config=None,
    storyboard_audio_mode="tts",
):
    with generation_progress.task_scope(task_id):
        try:
            return _run_pipeline(
                task_id,
                params,
                stop_at=stop_at,
                voice_preview=voice_preview,
                allow_server_file_input=allow_server_file_input,
                storyboard_data=storyboard_data,
                storyboard_clip_duration=storyboard_clip_duration,
                **({"storyboard_audio_mode": storyboard_audio_mode} if storyboard_audio_mode != "tts" else {}),
                **({"video_run_config": video_run_config} if video_run_config is not None else {}),
            )
        except Exception as exc:
            logger.exception(f"unexpected task pipeline failure, task_id: {task_id}, error: {exc}")
            return _mark_task_failed(task_id, "pipeline", f"{type(exc).__name__}: {exc}")
