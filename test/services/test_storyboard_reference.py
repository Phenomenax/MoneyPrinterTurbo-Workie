"""Serial visual and audio reference continuity tests for Wan3 and Seedance 2.x."""

from __future__ import annotations

import base64
import io
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.models.schema import VideoAspect, VideoParams
from app.services import (
    material,
    storyboard_checkpoint as cp,
    storyboard_native as native,
    storyboard_reference as ref,
    storyboard_revision as revision,
    video_run_config as vrc,
    volcengine_seedance as seedance,
    wan3,
)
from app.services.storyboard import parse_native_storyboard
from app.utils import utils


def _make_clip(target: Path, duration: float, *, color: str, frequency: int = 440, audio: bool = True) -> Path:
    command = [
        utils.get_ffmpeg_binary(),
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s=320x320:r=24:d={duration}",
    ]
    if audio:
        command += [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={frequency}:sample_rate=44100:duration={duration}",
            "-c:a",
            "aac",
        ]
    command += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(target)]
    subprocess.run(command, check=True, capture_output=True)
    return target


def _decode_rgb_mean(data_uri: str) -> tuple[float, float, float]:
    assert data_uri.startswith("data:image/jpeg;base64,")
    raw = base64.b64decode(data_uri.split(",", 1)[1])
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    raw_bytes = image.tobytes()
    count = len(raw_bytes) // 3
    return (
        sum(raw_bytes[0::3]) / count,
        sum(raw_bytes[1::3]) / count,
        sum(raw_bytes[2::3]) / count,
    )


def _run_config(source: str = "wan3", *, family: str | None = None, generate_audio: bool = True, concurrency: int = 3):
    if source == "wan3":
        return vrc.VideoRunConfig(
            source="wan3",
            model="wan3.0-video",
            model_family=family or "wan3",
            api_key="wan-secret-key",
            endpoint="https://ws.cn-beijing.maas.aliyuncs.com",
            resolution="720P",
            min_duration=2,
            max_duration=30,
            concurrency=concurrency,
            generate_audio=generate_audio,
            poll_interval=0.01,
            run_timeout=10.0,
        )
    resolved_family = family or "seedance-2.0"
    return vrc.VideoRunConfig(
        source="volcengine_seedance",
        model="doubao-seedance-2-0-260128" if resolved_family == "seedance-2.0" else "doubao-seedance-1-0-pro-250528",
        model_family=resolved_family,
        api_key="ark-secret-key",
        endpoint="https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks",
        resolution="720p",
        min_duration=4 if resolved_family.startswith("seedance-2") else 2,
        max_duration=15 if resolved_family == "seedance-2.0" else 30,
        concurrency=concurrency,
        send_generate_audio=resolved_family.startswith("seedance-2"),
        generate_audio=generate_audio,
        poll_interval=0.01,
        run_timeout=10.0,
    )


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("MPT_HOME", str(tmp_path))
    monkeypatch.delenv(ref.SERIAL_REFERENCE_ENV, raising=False)
    monkeypatch.setattr(material, "_persist_material_sources", lambda *_a, **_k: None)


def test_should_use_serial_references_matrix(monkeypatch):
    assert ref.should_use_serial_references(_run_config("wan3"), 2) is True
    assert ref.should_use_serial_references(_run_config("volcengine_seedance", family="seedance-2.0"), 3) is True
    assert ref.should_use_serial_references(_run_config("volcengine_seedance", family="seedance-2.5"), 2) is True
    assert ref.should_use_serial_references(_run_config("wan3"), 1) is False
    assert ref.should_use_serial_references(_run_config("wan3", generate_audio=False), 2) is False
    assert ref.should_use_serial_references(
        _run_config("volcengine_seedance", family="seedance-1.0-pro", generate_audio=False), 2
    ) is False

    monkeypatch.setenv(ref.SERIAL_REFERENCE_ENV, "0")
    assert ref.should_use_serial_references(_run_config("wan3"), 3) is False

    monkeypatch.setenv(ref.SERIAL_REFERENCE_ENV, "all")
    assert ref.should_use_serial_references(_run_config("wan3", generate_audio=False), 2) is True
    assert ref.should_use_serial_references(
        _run_config("volcengine_seedance", family="seedance-1.0-pro", generate_audio=False), 2
    ) is False


def test_reference_session_extracts_anchor_tail_and_audio_priority(tmp_path):
    clip1 = _make_clip(tmp_path / "shot1.mp4", 3.0, color="red", frequency=440)
    clip2 = _make_clip(tmp_path / "shot2.mp4", 3.0, color="green", frequency=660)
    plan1 = SimpleNamespace(index=1, narration="")
    plan2 = SimpleNamespace(index=2, narration="欢迎来到现场")

    session = ref.ReferenceSession(tmp_path / "refs")
    seedance_cfg = _run_config("volcengine_seedance", family="seedance-2.0")

    refs_shot2 = session.build_for_shot(1, [(0, str(clip1), plan1)], run_config=seedance_cfg)
    assert refs_shot2 is not None
    assert refs_shot2.image_roles == ("previous_tail",)
    assert len(refs_shot2.image_data_uris) == 1
    red_r, red_g, red_b = _decode_rgb_mean(refs_shot2.image_data_uris[0])
    assert red_r > 180 and red_g < 60 and red_b < 60
    assert refs_shot2.audio_source_shot == 1
    assert refs_shot2.audio_data_uri and refs_shot2.audio_data_uri.startswith("data:audio/mp3;base64,")

    refs_shot3 = session.build_for_shot(
        2, [(0, str(clip1), plan1), (1, str(clip2), plan2)], run_config=seedance_cfg
    )
    assert refs_shot3 is not None
    assert refs_shot3.image_roles == ("first_anchor", "previous_tail")
    assert len(refs_shot3.image_data_uris) == 2
    anchor_rgb = _decode_rgb_mean(refs_shot3.image_data_uris[0])
    tail_rgb = _decode_rgb_mean(refs_shot3.image_data_uris[1])
    assert anchor_rgb[0] > 180 and anchor_rgb[1] < 60
    assert tail_rgb[1] > 100 and tail_rgb[0] < 60
    assert refs_shot3.audio_source_shot == 2


def test_wan3_serial_generation_uploads_audio_once_and_sets_oss_resolve_header(tmp_path, monkeypatch):
    clips = [
        _make_clip(tmp_path / "out1.mp4", 3.0, color="red", frequency=440),
        _make_clip(tmp_path / "out2.mp4", 3.0, color="green", frequency=520),
        _make_clip(tmp_path / "out3.mp4", 3.0, color="blue", frequency=600),
    ]
    run_cfg = _run_config("wan3", concurrency=3)
    plans = [
        native.NativeShotPlan(index=1, prompt="Shot 1 prompt", planned_seconds=3.0, request_seconds=3, narration="第一句"),
        native.NativeShotPlan(index=2, prompt="Shot 2 prompt", planned_seconds=3.0, request_seconds=3, narration="第二句"),
        native.NativeShotPlan(index=3, prompt="Shot 3 prompt", planned_seconds=3.0, request_seconds=3, narration="第三句"),
    ]
    submitted_payloads = []
    submitted_headers = []
    upload_policy_calls = []
    oss_uploads = []
    in_flight = 0
    max_in_flight = 0

    def fake_get(url, **kwargs):
        if url.endswith("/api/v1/uploads"):
            upload_policy_calls.append((url, kwargs.get("params")))
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "data": {
                        "upload_host": "https://dashscope-oss.invalid",
                        "upload_dir": "dashscope-instant/acct/2026-11-26/dir",
                        "oss_access_key_id": "oss-id",
                        "signature": "oss-sig",
                        "policy": "oss-pol",
                        "x_oss_object_acl": "private",
                        "x_oss_forbid_overwrite": "true",
                    }
                },
            )
        task_num = int(url.rsplit("-", 1)[-1])
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "output": {
                    "task_status": "SUCCEEDED",
                    "video_url": f"https://media.invalid/clip-{task_num}.mp4",
                },
                "usage": {"output_video_duration": 3.0},
            },
        )

    def fake_post(url, **kwargs):
        nonlocal in_flight, max_in_flight
        if url == "https://dashscope-oss.invalid":
            assert "Authorization" not in (kwargs.get("headers") or {})
            oss_uploads.append(kwargs["files"]["key"][1])
            return SimpleNamespace(status_code=200)
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            submitted_payloads.append(kwargs["json"])
            submitted_headers.append(dict(kwargs["headers"]))
            task_index = len(submitted_payloads)
            return SimpleNamespace(
                status_code=200,
                json=lambda: {"output": {"task_id": f"wan-task-{task_index}"}},
            )
        finally:
            in_flight -= 1

    def fake_download(url, directory, provider, **kwargs):
        clip_num = int(url.rsplit("-", 1)[-1].split(".")[0])
        return str(clips[clip_num - 1])

    monkeypatch.setattr(wan3.requests, "get", fake_get)
    monkeypatch.setattr(wan3.requests, "post", fake_post)
    monkeypatch.setattr(material, "_save_generated_video_with_retry", fake_download)

    paths = material._download_storyboard_wan3(
        task_id="wan3-serial",
        shot_plan=plans,
        video_aspect=VideoAspect.portrait,
        material_directory=str(tmp_path),
        video_run_config=run_cfg,
    )
    assert paths == [str(clip) for clip in clips]
    assert max_in_flight == 1
    assert len(upload_policy_calls) == 1
    assert len(oss_uploads) == 1

    assert "media" not in submitted_payloads[0]["input"]
    assert "X-DashScope-OssResourceResolve" not in submitted_headers[0]

    shot2_media = submitted_payloads[1]["input"]["media"]
    assert [item["type"] for item in shot2_media] == ["reference_image", "reference_audio"]
    assert shot2_media[0]["url"].startswith("data:image/jpeg;base64,")
    assert shot2_media[1]["url"].startswith("oss://dashscope-instant/")
    assert submitted_headers[1]["X-DashScope-OssResourceResolve"] == "enable"
    assert "Image 1" in submitted_payloads[1]["input"]["prompt"]
    assert "Audio 1" in submitted_payloads[1]["input"]["prompt"]
    assert "do NOT repeat" in submitted_payloads[1]["input"]["prompt"]

    shot3_media = submitted_payloads[2]["input"]["media"]
    assert [item["type"] for item in shot3_media] == ["reference_image", "reference_image", "reference_audio"]
    assert shot3_media[2]["url"] == shot2_media[1]["url"]
    assert submitted_headers[2]["X-DashScope-OssResourceResolve"] == "enable"
    assert "Image 2" in submitted_payloads[2]["input"]["prompt"]


def test_wan3_upload_failure_keeps_visual_references(tmp_path, monkeypatch):
    clips = [
        _make_clip(tmp_path / "w1.mp4", 3.0, color="red", frequency=440),
        _make_clip(tmp_path / "w2.mp4", 3.0, color="blue", frequency=520),
    ]
    run_cfg = _run_config("wan3", concurrency=3)
    plans = [
        native.NativeShotPlan(index=1, prompt="Shot 1", planned_seconds=3.0, request_seconds=3, narration="开场"),
        native.NativeShotPlan(index=2, prompt="Shot 2", planned_seconds=3.0, request_seconds=3, narration="收尾"),
    ]
    payloads = []
    headers_seen = []

    def fake_get(url, **kwargs):
        if url.endswith("/api/v1/uploads"):
            return SimpleNamespace(status_code=404, json=lambda: {"message": "unsupported region"})
        task_num = int(url.rsplit("-", 1)[-1])
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "output": {"task_status": "SUCCEEDED", "video_url": f"https://media.invalid/w-{task_num}.mp4"},
                "usage": {"output_video_duration": 3.0},
            },
        )

    def fake_post(url, **kwargs):
        payloads.append(kwargs["json"])
        headers_seen.append(dict(kwargs["headers"]))
        return SimpleNamespace(status_code=200, json=lambda: {"output": {"task_id": f"w-{len(payloads)}"}})

    monkeypatch.setattr(wan3.requests, "get", fake_get)
    monkeypatch.setattr(wan3.requests, "post", fake_post)
    monkeypatch.setattr(
        material,
        "_save_generated_video_with_retry",
        lambda url, *_a, **_k: str(clips[int(url.rsplit("-", 1)[-1].split(".")[0]) - 1]),
    )

    material._download_storyboard_wan3(
        task_id="wan3-upload-404",
        shot_plan=plans,
        video_aspect=VideoAspect.portrait,
        material_directory=str(tmp_path),
        video_run_config=run_cfg,
    )
    assert [item["type"] for item in payloads[1]["input"]["media"]] == ["reference_image"]
    assert "X-DashScope-OssResourceResolve" not in headers_seen[1]
    assert "Audio 1" not in payloads[1]["input"]["prompt"]


def test_seedance_serial_payload_and_4xx_rejection_aborts_without_downgrade(tmp_path, monkeypatch):
    clips = [
        _make_clip(tmp_path / "s1.mp4", 4.0, color="red", frequency=440),
        _make_clip(tmp_path / "s2.mp4", 4.0, color="green", frequency=520),
        _make_clip(tmp_path / "s3.mp4", 4.0, color="blue", frequency=600),
    ]
    run_cfg = _run_config("volcengine_seedance", family="seedance-2.0", concurrency=3)
    plans = [
        native.NativeShotPlan(index=1, prompt="镜头1", planned_seconds=4.0, request_seconds=4, narration="你好"),
        native.NativeShotPlan(index=2, prompt="镜头2", planned_seconds=4.0, request_seconds=4, narration="继续"),
        native.NativeShotPlan(index=3, prompt="镜头3", planned_seconds=4.0, request_seconds=4, narration="结束"),
    ]
    payloads = []

    def fake_post(url, **kwargs):
        payloads.append(kwargs["json"])
        return SimpleNamespace(status_code=200, json=lambda: {"id": f"cgt-{len(payloads)}"})

    def fake_get(url, **kwargs):
        num = int(url.rsplit("-", 1)[-1])
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"id": f"cgt-{num}", "status": "succeeded", "content": {"video_url": f"https://media.invalid/s-{num}.mp4"}},
        )

    monkeypatch.setattr(seedance.requests, "post", fake_post)
    monkeypatch.setattr(seedance.requests, "get", fake_get)
    monkeypatch.setattr(
        material,
        "_save_generated_video_with_retry",
        lambda url, *_a, **_k: str(clips[int(url.rsplit("-", 1)[-1].split(".")[0]) - 1]),
    )

    saved = material._download_storyboard_seedance(
        task_id="seedance-serial",
        shot_plan=plans,
        video_aspect=VideoAspect.portrait,
        material_directory=str(tmp_path),
        video_run_config=run_cfg,
    )
    assert saved == [str(clip) for clip in clips]
    assert [item["type"] for item in payloads[0]["content"]] == ["text"]
    assert [(item["type"], item.get("role")) for item in payloads[1]["content"]] == [
        ("text", None),
        ("image_url", "reference_image"),
        ("audio_url", "reference_audio"),
    ]
    assert payloads[1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert payloads[1]["content"][2]["audio_url"]["url"].startswith("data:audio/mp3;base64,")
    assert "@图片1" in payloads[1]["content"][0]["text"]
    assert "@音频1" in payloads[1]["content"][0]["text"]

    assert [(item["type"], item.get("role")) for item in payloads[2]["content"]] == [
        ("text", None),
        ("image_url", "reference_image"),
        ("image_url", "reference_image"),
        ("audio_url", "reference_audio"),
    ]
    assert "@图片1" in payloads[2]["content"][0]["text"]
    assert "@图片2" in payloads[2]["content"][0]["text"]
    assert "@音频1" in payloads[2]["content"][0]["text"]

    # Verify 4xx rejection (e.g. real human face policy) aborts immediately without silent text-only retry.
    reject_calls = []

    def fake_post_reject(url, **kwargs):
        reject_calls.append(kwargs["json"])
        if len(reject_calls) == 2:
            return SimpleNamespace(
                status_code=400,
                json=lambda: {
                    "error": {
                        "code": "InvalidParameter.FaceNotSupported",
                        "message": "Real human face in reference_image is not supported",
                    }
                },
            )
        return SimpleNamespace(status_code=200, json=lambda: {"id": f"cgt-r-{len(reject_calls)}"})

    monkeypatch.setattr(seedance.requests, "post", fake_post_reject)
    with pytest.raises(seedance.VolcEngineSeedanceError, match="Real human face"):
        material._download_storyboard_seedance(
            task_id="seedance-reject",
            shot_plan=plans,
            video_aspect=VideoAspect.portrait,
            material_directory=str(tmp_path),
            video_run_config=run_cfg,
        )
    assert len(reject_calls) == 2


def test_partial_revision_shot1_reuses_shot2_and_shot2_inherits_shot1_refs(tmp_path, monkeypatch):
    monkeypatch.setattr(VideoAspect, "to_resolution", lambda self: (320, 320))
    board_text = """# Storyboard — Coffee

**Aspect:** 9:16
**Resolution:** 720p

## Beats (timed)

| Time | Shot type | On-screen / B-roll | VO / on-camera line | Music / SFX |
| --- | --- | --- | --- | --- |
| 0–4 | Wide | Pour coffee shot 1 | 第一句旁白 | 轻音乐 |
| 4–8 | Close-up | Lift cup shot 2 | 第二句旁白 | 轻音乐 |

## Visual continuity

Warm light oak desk.

## Narration voice

Warm female narrator.

## Music mood

Soft acoustic guitar.
"""
    board_path = tmp_path / "board.md"
    board_path.write_text(board_text, encoding="utf-8")
    board = parse_native_storyboard(board_path)
    run_cfg = _run_config("volcengine_seedance", family="seedance-2.0", concurrency=3)
    cache_dir = Path(utils.storage_dir("cache_videos", create=True))
    recorded = []

    def fake_seedance(prompt, seconds, aspect, **kwargs):
        recorded.append({
            "prompt": prompt,
            "reference_images": tuple(kwargs.get("reference_images") or ()),
            "reference_audios": tuple(kwargs.get("reference_audios") or ()),
        })
        remote_id = f"cgt-rev-{len(recorded)}"
        kwargs["on_task_created"](remote_id)
        color = "red" if len(recorded) % 2 == 1 else "green"
        _make_clip(cache_dir / f"{remote_id}.mp4", 4.0, color=color, frequency=440)
        return seedance._material(
            {"content": {"video_url": f"https://media.invalid/{remote_id}.mp4"}},
            remote_id,
            "volcengine_seedance",
            prompt,
            seconds,
            {"id": remote_id},
        )

    monkeypatch.setattr(seedance, "generate_coordinated_clip", fake_seedance)
    monkeypatch.setattr(
        material,
        "_save_generated_video_with_retry",
        lambda url, *_a, **_k: str(cache_dir / url.rsplit("/", 1)[-1]),
    )

    options = dict(
        params=VideoParams(video_subject="Coffee", video_source="volcengine_seedance", video_aspect="9:16", subtitle_enabled=False),
        storyboard_data=board,
        video_run_config=run_cfg,
        storyboard_audio_mode="native",
    )
    parent = cp.start(task_id="rev-parent", **options)
    assert len(recorded) == 2
    assert not recorded[0]["reference_images"] and not recorded[0]["reference_audios"]
    assert len(recorded[1]["reference_images"]) == 1 and len(recorded[1]["reference_audios"]) == 1

    root = Path(utils.task_dir("rev-parent"))
    source = dict(task_id="rev-parent", final_sha256=cp.digest(parent["videos"][0]))

    # Revise shot 2 only: shot 1 reused, regenerated shot 2 still receives shot 1's visual & audio refs.
    board_path.write_text(board_text.replace("Lift cup shot 2", "Steam rising shot 2"), encoding="utf-8")
    board_shot2 = parse_native_storyboard(board_path)
    plan_shot2, _ = revision.preflight(root.parent, source, board_shot2, run_cfg, "9:16", "partial", [2])
    assert [row["action"] for row in plan_shot2["shots"]] == ["reuse", "generate"]
    cp.start(task_id="rev-shot2", revision_plan=plan_shot2, **{**options, "storyboard_data": board_shot2})
    assert len(recorded) == 3
    assert "Steam rising shot 2" in recorded[2]["prompt"]
    assert len(recorded[2]["reference_images"]) == 1
    assert len(recorded[2]["reference_audios"]) == 1

    # Revise shot 1 only: shot 1 regenerated, shot 2 continues to be reused without extra billing.
    board_path.write_text(board_text.replace("Pour coffee shot 1", "Grind beans shot 1"), encoding="utf-8")
    board_shot1 = parse_native_storyboard(board_path)
    plan_shot1, _ = revision.preflight(root.parent, source, board_shot1, run_cfg, "9:16", "partial", [1])
    assert [row["action"] for row in plan_shot1["shots"]] == ["generate", "reuse"]
    cp.start(task_id="rev-shot1", revision_plan=plan_shot1, **{**options, "storyboard_data": board_shot1})
    assert len(recorded) == 4
    assert "Grind beans shot 1" in recorded[3]["prompt"]
    assert not recorded[3]["reference_images"] and not recorded[3]["reference_audios"]


def _make_segmented_video(target: Path, segments: list[tuple[str, float]], *, audio_filter: str) -> Path:
    inputs = []
    filter_parts = []
    for idx, (color_expr, duration) in enumerate(segments):
        inputs += ["-f", "lavfi", "-i", f"color=c={color_expr}:s=160x160:r=20:d={duration}"]
        filter_parts.append(f"[{idx}:v]")
    total_duration = sum(d for _, d in segments)
    inputs += ["-f", "lavfi", "-i", audio_filter]
    filter_complex = (
        "".join(filter_parts)
        + f"concat=n={len(segments)}:v=1:a=0[v]"
    )
    command = [
        utils.get_ffmpeg_binary(),
        "-y",
        "-v",
        "error",
        *inputs,
        "-filter_complex",
        filter_complex,
        "-map",
        "[v]",
        "-map",
        f"{len(segments)}:a",
        "-t",
        f"{total_duration:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(target),
    ]
    subprocess.run(command, check=True, capture_output=True)
    return target


def test_shot2_reference_dir_unwritable_keeps_checkpoint_resumable_and_reuses_shot1(tmp_path, monkeypatch):
    clips = [
        _make_clip(tmp_path / "shot1.mp4", 3.0, color="red", frequency=440),
        _make_clip(tmp_path / "shot2.mp4", 3.0, color="green", frequency=520),
    ]
    run_cfg = _run_config("wan3", concurrency=2)
    plans = [
        native.NativeShotPlan(index=1, prompt="Shot 1", planned_seconds=3.0, request_seconds=3, narration="开场"),
        native.NativeShotPlan(index=2, prompt="Shot 2", planned_seconds=3.0, request_seconds=3, narration="第二镜"),
    ]
    task_id = "resume-unwritable-ref"
    task_dir = Path(utils.task_dir(task_id))
    ref_dir = task_dir / "reference-media"
    posts = []

    def fake_get(url, **kwargs):
        if url.endswith("/api/v1/uploads"):
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "data": {
                        "upload_host": "https://dashscope-oss.invalid",
                        "upload_dir": "dashscope-instant/acct/dir",
                        "oss_access_key_id": "id",
                        "signature": "sig",
                        "policy": "pol",
                        "x_oss_object_acl": "private",
                        "x_oss_forbid_overwrite": "true",
                    }
                },
            )
        task_num = int(url.rsplit("-", 1)[-1])
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "output": {
                    "task_status": "SUCCEEDED",
                    "video_url": f"https://media.invalid/clip-{task_num}.mp4",
                },
                "usage": {"output_video_duration": 3.0},
            },
        )

    def fake_post(url, **kwargs):
        if url == "https://dashscope-oss.invalid":
            return SimpleNamespace(status_code=200)
        posts.append(kwargs["json"])
        idx = len(posts)
        if idx == 1:
            # Block reference-media directory creation before shot 2 prepares references.
            ref_dir.parent.mkdir(parents=True, exist_ok=True)
            ref_dir.write_text("blocker", encoding="utf-8")
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"output": {"task_id": f"wan-u-{idx}"}},
        )

    monkeypatch.setattr(wan3.requests, "get", fake_get)
    monkeypatch.setattr(wan3.requests, "post", fake_post)
    monkeypatch.setattr(
        material,
        "_save_generated_video_with_retry",
        lambda url, *_a, **_k: str(clips[int(url.rsplit("-", 1)[-1].split(".")[0]) - 1]),
    )

    with cp.scope(task_dir, "same-id", enabled=True) as checkpoint:
        with pytest.raises(OSError, match="storyboard shot 2"):
            material._download_storyboard_wan3(
                task_id=task_id,
                shot_plan=plans,
                video_aspect=VideoAspect.portrait,
                material_directory=str(tmp_path),
                video_run_config=run_cfg,
            )
        assert checkpoint.clip(1)["status"] == "completed"
        assert checkpoint.clip(2)["status"] == "pending"
        assert len(posts) == 1

    # Fix the blocked reference directory and resume: shot 1 must be reused, shot 2 submitted once.
    ref_dir.unlink()
    with cp.scope(task_dir, "same-id", enabled=True, resume=True) as checkpoint:
        saved = material._download_storyboard_wan3(
            task_id=task_id,
            shot_plan=plans,
            video_aspect=VideoAspect.portrait,
            material_directory=str(tmp_path),
            video_run_config=run_cfg,
        )
        assert saved == [str(clip) for clip in clips]
        assert checkpoint.clip(1)["status"] == "completed"
        assert checkpoint.clip(2)["status"] == "completed"
    assert len(posts) == 2
    assert [item["type"] for item in posts[1]["input"]["media"]] == ["reference_image", "reference_audio"]


@pytest.mark.parametrize("source", ["wan3", "volcengine_seedance"])
def test_before_submit_checkpoint_save_failure_rolls_back_and_releases_slot(tmp_path, monkeypatch, source):
    run_cfg = _run_config(source, family="seedance-2.0" if source == "volcengine_seedance" else "wan3")
    plans = [
        native.NativeShotPlan(index=1, prompt="Shot 1", planned_seconds=4.0, request_seconds=4, narration="第一句"),
    ]
    task_dir = Path(utils.task_dir(f"fail-save-{source}"))
    post_calls = []

    def unexpected_post(*args, **kwargs):
        post_calls.append((args, kwargs))
        pytest.fail("POST must not be sent when before_submit checkpoint save fails")

    if source == "wan3":
        monkeypatch.setattr(wan3.requests, "post", unexpected_post)
    else:
        monkeypatch.setattr(seedance.requests, "post", unexpected_post)

    with cp.scope(task_dir, "save-fail-id", enabled=True) as checkpoint:
        real_save = checkpoint.save
        calls = {"count": 0}

        def fail_on_begin_save():
            calls["count"] += 1
            if calls["count"] >= 2:
                raise OSError("disk full")
            return real_save()

        monkeypatch.setattr(checkpoint, "save", fail_on_begin_save)
        with pytest.raises(OSError, match="storyboard shot 1.*disk full"):
            if source == "wan3":
                material._download_storyboard_wan3(
                    task_id=f"fail-save-{source}",
                    shot_plan=plans,
                    video_aspect=VideoAspect.portrait,
                    material_directory=str(tmp_path),
                    video_run_config=run_cfg,
                )
            else:
                material._download_storyboard_seedance(
                    task_id=f"fail-save-{source}",
                    shot_plan=plans,
                    video_aspect=VideoAspect.portrait,
                    material_directory=str(tmp_path),
                    video_run_config=run_cfg,
                )
        assert checkpoint.clip(1)["status"] == "pending"
        assert post_calls == []

    slot_files = list((tmp_path / ".agent-logs").rglob("slot-*.json"))
    assert slot_files
    assert all(slot_file.read_text(encoding="utf-8").strip() == "null" for slot_file in slot_files)


@pytest.mark.parametrize("source", ["wan3", "volcengine_seedance"])
def test_post_response_lost_retains_submitting_fence_without_resubmit(tmp_path, monkeypatch, source):
    run_cfg = _run_config(source, family="seedance-2.0" if source == "volcengine_seedance" else "wan3")
    plans = [
        native.NativeShotPlan(index=1, prompt="Shot 1", planned_seconds=4.0, request_seconds=4, narration="第一句"),
    ]
    task_dir = Path(utils.task_dir(f"lost-post-{source}"))
    post_calls = []

    def lost_post(*args, **kwargs):
        post_calls.append(1)
        raise ConnectionError("connection reset after send")

    if source == "wan3":
        monkeypatch.setattr(wan3.requests, "post", lost_post)
        expected_err = wan3.Wan3UnconfirmedTaskError
    else:
        monkeypatch.setattr(seedance.requests, "post", lost_post)
        expected_err = seedance.VolcEngineSeedanceUnconfirmedTaskError

    with cp.scope(task_dir, "lost-post-id", enabled=True) as checkpoint:
        with pytest.raises(expected_err):
            if source == "wan3":
                material._download_storyboard_wan3(
                    task_id=f"lost-post-{source}",
                    shot_plan=plans,
                    video_aspect=VideoAspect.portrait,
                    material_directory=str(tmp_path),
                    video_run_config=run_cfg,
                )
            else:
                material._download_storyboard_seedance(
                    task_id=f"lost-post-{source}",
                    shot_plan=plans,
                    video_aspect=VideoAspect.portrait,
                    material_directory=str(tmp_path),
                    video_run_config=run_cfg,
                )
        assert checkpoint.clip(1)["status"] == "submitting"
        assert checkpoint.clip(1).get("remote_id") is None

    with cp.scope(task_dir, "lost-post-id", enabled=True, resume=True):
        with pytest.raises(cp.CheckpointError, match="no remote ID"):
            if source == "wan3":
                material._download_storyboard_wan3(
                    task_id=f"lost-post-{source}",
                    shot_plan=plans,
                    video_aspect=VideoAspect.portrait,
                    material_directory=str(tmp_path),
                    video_run_config=run_cfg,
                )
            else:
                material._download_storyboard_seedance(
                    task_id=f"lost-post-{source}",
                    shot_plan=plans,
                    video_aspect=VideoAspect.portrait,
                    material_directory=str(tmp_path),
                    video_run_config=run_cfg,
                )
    assert len(post_calls) == 1


def test_dark_frame_avoidance_and_all_dark_window_fallback(tmp_path):
    # Fade-out to black at the tail: 0-2.8s red, 2.8-4.0s black -> tail search avoids black and picks red.
    fade_clip = _make_segmented_video(
        tmp_path / "fade.mp4",
        [("red", 2.8), ("black", 1.2)],
        audio_filter="sine=frequency=440:sample_rate=44100:duration=4.0",
    )
    tail_uri = ref.extract_frame_data_uri(fade_clip, mode="tail")
    assert tail_uri is not None
    r, g, b = _decode_rgb_mean(tail_uri)
    assert r > 180 and g < 60 and b < 60

    # Dark middle around 30% anchor (1.5s): 0-1.0s green, 1.0-2.0s black, 2.0-5.0s green -> avoids black.
    dark_anchor_clip = _make_segmented_video(
        tmp_path / "dark_anchor.mp4",
        [("green", 1.0), ("black", 1.0), ("green", 3.0)],
        audio_filter="sine=frequency=440:sample_rate=44100:duration=5.0",
    )
    anchor_uri = ref.extract_frame_data_uri(dark_anchor_clip, mode="anchor")
    assert anchor_uri is not None
    r, g, b = _decode_rgb_mean(anchor_uri)
    assert g > 100 and r < 60

    # Dark background with a visible bright subject must NOT be classified as dark.
    night_img = Image.new("RGB", (160, 160), (5, 5, 5))
    for x in range(55, 105):
        for y in range(55, 105):
            night_img.putpixel((x, y), (200, 200, 200))
    assert ref._is_dark_frame(night_img) is False
    assert ref._is_dark_frame(Image.new("RGB", (160, 160), (6, 6, 6))) is True

    # All-dark tail search window (0-1.2s red outside 2.0s window, 1.2-4.0s black): falls back to target frame.
    all_dark_tail = _make_segmented_video(
        tmp_path / "all_dark_tail.mp4",
        [("red", 1.2), ("black", 2.8)],
        audio_filter="sine=frequency=440:sample_rate=44100:duration=4.0",
    )
    fallback_uri = ref.extract_frame_data_uri(all_dark_tail, mode="tail")
    assert fallback_uri is not None
    r, g, b = _decode_rgb_mean(fallback_uri)
    assert r < 20 and g < 20 and b < 20


def test_spoken_shot_vad_late_speech_fallback_candidate_and_energy_degradation(tmp_path, monkeypatch):
    # 14s clip: 0-10.5s digital silence, 10.5-14.0s audible 440Hz tone.
    late_speech_clip = _make_segmented_video(
        tmp_path / "late_speech.mp4",
        [("red", 14.0)],
        audio_filter=(
            "aevalsrc=exprs='if(gte(t,10.5),0.4*sin(2*PI*440*t),0)':s=44100:d=14.0"
        ),
    )
    silent_clip = _make_segmented_video(
        tmp_path / "silent.mp4",
        [("green", 4.0)],
        audio_filter="anullsrc=r=44100:cl=mono",
    )
    seedance_cfg = _run_config("volcengine_seedance", family="seedance-2.0")
    plan1 = SimpleNamespace(index=1, narration="第一镜台词")
    plan2 = SimpleNamespace(index=2, narration="第二镜台词")
    plan3 = SimpleNamespace(index=3, narration="第三镜台词")

    # Case 1: VAD finds speech late in clip at 10.8-13.4s -> extracts from 10.6s (~3.4s), non-silent.
    monkeypatch.setattr(ref, "_detect_speech_segments", lambda _samples: [(10.8, 13.4)])
    session = ref.ReferenceSession(tmp_path / "refs-late")
    refs = session.build_for_shot(
        1,
        [(0, str(late_speech_clip), plan1)],
        run_config=seedance_cfg,
        current_plan=plan2,
    )
    assert refs is not None
    assert refs.audio_source_shot == 1
    assert refs.audio_role == "voice_and_music"
    assert 3.0 <= refs.audio_duration <= 3.7
    assert refs.audio_path and Path(refs.audio_path).is_file()

    # Case 2: First spoken shot has no speech, second spoken shot has speech -> picks shot 2.
    def vad_by_length(samples):
        dur = len(samples) / ref.VAD_SAMPLE_RATE
        return [] if dur < 6.0 else [(10.8, 13.4)]

    monkeypatch.setattr(ref, "_detect_speech_segments", vad_by_length)
    session2 = ref.ReferenceSession(tmp_path / "refs-candidate")
    refs2 = session2.build_for_shot(
        2,
        [(0, str(silent_clip), plan1), (1, str(late_speech_clip), plan2)],
        run_config=seedance_cfg,
        current_plan=plan3,
    )
    assert refs2 is not None
    assert refs2.audio_source_shot == 2

    # Case 3: Silero VAD unavailable (returns None) or no speech ([]) -> degrades to non-silent energy window.
    for vad_result in (None, []):
        monkeypatch.setattr(ref, "_detect_speech_segments", lambda _samples, r=vad_result: r)
        session_fb = ref.ReferenceSession(tmp_path / f"refs-fb-{vad_result}")
        refs_fb = session_fb.build_for_shot(
            1,
            [(0, str(late_speech_clip), plan1)],
            run_config=seedance_cfg,
            current_plan=plan2,
        )
        assert refs_fb is not None
        assert refs_fb.audio_source_shot == 1
        assert 2.0 <= refs_fb.audio_duration <= 10.2


def test_silent_shot_music_reference_whole_track_gap_cut_and_omit(tmp_path, monkeypatch):
    bgm_only_clip = _make_clip(tmp_path / "bgm_only.mp4", 4.0, color="red", frequency=330)
    spoken_with_tail_bgm = _make_clip(tmp_path / "spoken_tail_bgm.mp4", 15.0, color="green", frequency=440)
    spoken_full = _make_clip(tmp_path / "spoken_full.mp4", 6.0, color="blue", frequency=520)
    seedance_cfg = _run_config("volcengine_seedance", family="seedance-2.0")
    wan3_cfg = _run_config("wan3")
    silent_plan = SimpleNamespace(index=3, narration="—")
    spoken_plan = SimpleNamespace(index=1, narration="有台词的镜头")
    bgm_plan = SimpleNamespace(index=1, narration="")

    # Case 1: Whole-track speech-free prior clip is preferred over spoken clip.
    def vad_whole_vs_spoken(samples):
        dur = len(samples) / ref.VAD_SAMPLE_RATE
        return [] if dur < 5.0 else [(0.5, 10.0)]

    monkeypatch.setattr(ref, "_detect_speech_segments", vad_whole_vs_spoken)
    session1 = ref.ReferenceSession(tmp_path / "refs-silent-whole")
    refs_whole = session1.build_for_shot(
        2,
        [
            (0, str(bgm_only_clip), bgm_plan),
            (1, str(spoken_with_tail_bgm), SimpleNamespace(index=2, narration="第二镜旁白")),
        ],
        run_config=seedance_cfg,
        current_plan=silent_plan,
    )
    assert refs_whole is not None
    assert refs_whole.audio_source_shot == 1
    assert refs_whole.audio_role == "music_only"
    seedance_prompt = ref.augment_prompt_with_references("空镜画面", refs_whole, provider="volcengine_seedance")
    wan3_prompt = ref.augment_prompt_with_references("Empty scenic shot", refs_whole, provider="wan3")
    assert "@音频1" in seedance_prompt and "无台词" in seedance_prompt
    assert "Audio 1" in wan3_prompt and "NO spoken dialogue" in wan3_prompt

    # Case 2: No whole speech-free clip -> cut pure-BGM gap with 0.3s margin ([10.3s, 15.0s] ~4.7s).
    monkeypatch.setattr(ref, "_detect_speech_segments", lambda _samples: [(0.5, 10.0)])
    session2 = ref.ReferenceSession(tmp_path / "refs-silent-gap")
    refs_gap = session2.build_for_shot(
        1,
        [(0, str(spoken_with_tail_bgm), spoken_plan)],
        run_config=wan3_cfg,
        current_plan=SimpleNamespace(index=2, narration="-"),
    )
    assert refs_gap is not None
    assert refs_gap.audio_source_shot == 1
    assert refs_gap.audio_role == "music_only"
    assert 4.3 <= refs_gap.audio_duration <= 5.0

    # Case 3: Spoken prior clip has no >= min_seconds gap after 0.3s margin -> omit audio, keep visual.
    monkeypatch.setattr(ref, "_detect_speech_segments", lambda _samples: [(0.2, 5.0)])
    session3 = ref.ReferenceSession(tmp_path / "refs-silent-omit")
    refs_omit = session3.build_for_shot(
        1,
        [(0, str(spoken_full), spoken_plan)],
        run_config=seedance_cfg,
        current_plan=SimpleNamespace(index=2, narration=""),
    )
    assert refs_omit is not None
    assert len(refs_omit.image_data_uris) == 1
    assert refs_omit.audio_path is None and refs_omit.audio_data_uri is None
    omitted_prompt = ref.augment_prompt_with_references("空镜画面", refs_omit, provider="volcengine_seedance")
    assert "@图片1" in omitted_prompt and "@音频1" not in omitted_prompt

    # Case 4: VAD unavailable on prior spoken clip -> silent shot omits audio, keeps visual.
    monkeypatch.setattr(ref, "_detect_speech_segments", lambda _samples: None)
    session4 = ref.ReferenceSession(tmp_path / "refs-silent-vad-fail")
    refs_vad_fail = session4.build_for_shot(
        1,
        [(0, str(spoken_with_tail_bgm), spoken_plan)],
        run_config=seedance_cfg,
        current_plan=SimpleNamespace(index=2, narration="—"),
    )
    assert refs_vad_fail is not None
    assert len(refs_vad_fail.image_data_uris) == 1
    assert refs_vad_fail.audio_path is None and refs_vad_fail.audio_data_uri is None


def test_seedance_20_omits_audio_when_no_visual_reference(tmp_path, monkeypatch):
    clip1 = _make_clip(tmp_path / "s1.mp4", 4.0, color="red", frequency=440)
    seedance_cfg = _run_config("volcengine_seedance", family="seedance-2.0")
    monkeypatch.setattr(ref, "extract_frame_data_uri", lambda *_a, **_k: None)
    session = ref.ReferenceSession(tmp_path / "refs-no-visual")
    refs = session.build_for_shot(
        1,
        [(0, str(clip1), SimpleNamespace(index=1, narration="开场"))],
        run_config=seedance_cfg,
        current_plan=SimpleNamespace(index=2, narration="继续"),
    )
    assert refs is None


def test_vad_prewarm_matrix_single_init_failure_timeout_and_pause(tmp_path, monkeypatch):
    import threading
    import numpy as np

    assert ref.should_prewarm_vad(_run_config("wan3", generate_audio=True), 2) is True
    assert ref.should_prewarm_vad(_run_config("wan3", generate_audio=True), 1) is False
    assert ref.should_prewarm_vad(_run_config("wan3", generate_audio=False), 2) is False
    monkeypatch.setenv(ref.SERIAL_REFERENCE_ENV, "off")
    assert ref.should_prewarm_vad(_run_config("wan3", generate_audio=True), 2) is False
    monkeypatch.delenv(ref.SERIAL_REFERENCE_ENV, raising=False)

    def reset_state():
        with ref._vad_state_lock:
            ref._vad_warmed = False
            ref._vad_warmup_thread = None
            ref._vad_warmup_done.set()

    # 1. Single initialization reused in the same process.
    reset_state()
    load_calls = 0

    def fake_load():
        nonlocal load_calls
        load_calls += 1
        return object()

    monkeypatch.setattr(ref, "_load_vad_model", fake_load)
    thread = ref.prewarm_vad_async()
    assert thread is not None
    thread.join(timeout=2.0)
    assert ref._vad_warmed is True
    assert load_calls == 1
    assert ref.prewarm_vad_async() is None
    assert load_calls == 1

    # 2. Pause file prevents background prewarm from starting.
    reset_state()
    pause_file = tmp_path / "pause"
    pause_file.write_text("1", encoding="utf-8")
    monkeypatch.setenv("MPT_BATCH_PAUSE_FILE", str(pause_file))
    assert ref.prewarm_vad_async() is None
    assert ref._vad_warmed is False
    monkeypatch.delenv("MPT_BATCH_PAUSE_FILE", raising=False)

    # 3. Prewarm failure never raises and allows subsequent fallback.
    reset_state()
    monkeypatch.setattr(ref, "_load_vad_model", lambda: (_ for _ in ()).throw(RuntimeError("onnx missing")))
    failed_thread = ref.prewarm_vad_async()
    assert failed_thread is not None
    failed_thread.join(timeout=2.0)
    assert ref._vad_warmed is False
    assert ref._detect_speech_segments(np.zeros(1600, dtype=np.float32)) is None

    # 4. Prewarm timeout degrades cleanly without blocking reference selection.
    reset_state()
    blocker = threading.Event()
    entered = threading.Event()

    def slow_load():
        entered.set()
        blocker.wait(timeout=2.0)
        return object()

    monkeypatch.setattr(ref, "_load_vad_model", slow_load)
    slow_thread = ref.prewarm_vad_async()
    assert slow_thread is not None
    assert entered.wait(timeout=2.0)
    try:
        assert ref._detect_speech_segments(
            np.zeros(1600, dtype=np.float32),
            prewarm_wait_seconds=0.05,
        ) is None
    finally:
        blocker.set()
        slow_thread.join(timeout=2.0)
        reset_state()


def test_vad_prewarm_waits_for_wan3_submit_confirmation_and_skips_on_submit_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "storage_dir", lambda sub_dir="", create=False: str((tmp_path / sub_dir).resolve()))
    (tmp_path / "tasks").mkdir(parents=True, exist_ok=True)
    cache_dir = tmp_path / "cache_videos"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(material, "_persist_material_sources", lambda *args: None)
    monkeypatch.setattr(material, "_save_wan3_task_id", lambda *args: None)
    monkeypatch.setattr(ref.ReferenceSession, "build_for_shot", lambda self, *a, **k: None)

    clip1 = _make_clip(cache_dir / "wan-1.mp4", 4.0, color="red", frequency=440)
    clip2 = _make_clip(cache_dir / "wan-2.mp4", 4.0, color="blue", frequency=520)
    clips = [clip1, clip2]
    run_cfg = _run_config("wan3", generate_audio=True, concurrency=3)
    plans = [
        SimpleNamespace(index=1, prompt="Shot 1", request_seconds=4, required_source_seconds=4.0, target_playback_seconds=4.0),
        SimpleNamespace(index=2, prompt="Shot 2", request_seconds=4, required_source_seconds=4.0, target_playback_seconds=4.0),
    ]

    events = []
    monkeypatch.setattr(
        ref,
        "prewarm_vad_async",
        lambda *, stop_event=None: events.append("prewarm"),
    )

    shot_counter = 0

    def fake_wan3(search_term, minimum_duration, video_aspect, **kwargs):
        nonlocal shot_counter
        shot_counter += 1
        idx = shot_counter
        events.append(f"enter:{idx}")
        assert "prewarm" not in events if idx == 1 else True
        kwargs["on_task_created"](f"wan-remote-{idx}")
        events.append(f"after_created:{idx}")
        return [
            SimpleNamespace(
                provider="wan3",
                url=f"https://media.invalid/wan-{idx}.mp4",
                duration=4.0,
                source_info={"provider": "wan3", "asset_id": f"wan-remote-{idx}"},
            )
        ]

    monkeypatch.setattr(wan3, "generate_videos", fake_wan3)
    monkeypatch.setattr(
        material,
        "_save_generated_video_with_retry",
        lambda url, *_a, **_k: str(clips[0] if "wan-1" in url else clips[1]),
    )
    monkeypatch.setattr(material, "_measure_generated_video", lambda *_a, **_k: (4.0, 320, 320))

    paths = material._download_storyboard_wan3(
        task_id="wan3-prewarm-order",
        shot_plan=plans,
        video_aspect=VideoAspect.portrait,
        material_directory=str(cache_dir),
        video_run_config=run_cfg,
    )
    assert len(paths) == 2
    assert events == [
        "enter:1",
        "prewarm",
        "after_created:1",
        "enter:2",
        "after_created:2",
    ]

    # When shot 1 fails during submission before returning a task ID, prewarm never starts.
    events.clear()

    def failing_wan3(*_a, **_k):
        events.append("enter:fail")
        raise wan3.Wan3UnconfirmedTaskError("connection aborted")

    monkeypatch.setattr(wan3, "generate_videos", failing_wan3)
    with pytest.raises(wan3.Wan3UnconfirmedTaskError):
        material._download_storyboard_wan3(
            task_id="wan3-prewarm-fail",
            shot_plan=plans,
            video_aspect=VideoAspect.portrait,
            material_directory=str(cache_dir),
            video_run_config=run_cfg,
        )
    assert events == ["enter:fail"]


def test_vad_prewarm_waits_for_seedance_submit_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "storage_dir", lambda sub_dir="", create=False: str((tmp_path / sub_dir).resolve()))
    (tmp_path / "tasks").mkdir(parents=True, exist_ok=True)
    cache_dir = tmp_path / "cache_videos"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(material, "_persist_material_sources", lambda *args: None)
    monkeypatch.setattr(ref.ReferenceSession, "build_for_shot", lambda self, *a, **k: None)

    clip1 = _make_clip(cache_dir / "sd-1.mp4", 4.0, color="red", frequency=440)
    clip2 = _make_clip(cache_dir / "sd-2.mp4", 4.0, color="green", frequency=520)
    clips = [clip1, clip2]
    run_cfg = _run_config("volcengine_seedance", family="seedance-2.0", generate_audio=True, concurrency=3)
    plans = [
        SimpleNamespace(index=1, prompt="Shot 1", request_seconds=4, required_source_seconds=4.0, target_playback_seconds=4.0),
        SimpleNamespace(index=2, prompt="Shot 2", request_seconds=4, required_source_seconds=4.0, target_playback_seconds=4.0),
    ]

    events = []
    monkeypatch.setattr(
        ref,
        "prewarm_vad_async",
        lambda *, stop_event=None: events.append("prewarm"),
    )

    shot_counter = 0

    def fake_seedance(prompt, seconds, aspect, **kwargs):
        nonlocal shot_counter
        shot_counter += 1
        idx = shot_counter
        events.append(f"enter:{idx}")
        kwargs["on_task_created"](f"cgt-remote-{idx}")
        events.append(f"after_created:{idx}")
        return seedance._material(
            {"content": {"video_url": f"https://media.invalid/sd-{idx}.mp4"}},
            f"cgt-remote-{idx}",
            "volcengine_seedance",
            prompt,
            seconds,
            {"id": f"cgt-remote-{idx}"},
        )

    monkeypatch.setattr(seedance, "generate_coordinated_clip", fake_seedance)
    monkeypatch.setattr(
        material,
        "_save_generated_video_with_retry",
        lambda url, *_a, **_k: str(clips[0] if "sd-1" in url else clips[1]),
    )
    monkeypatch.setattr(material, "_measure_generated_video", lambda *_a, **_k: (4.0, 320, 320))

    paths = material._download_storyboard_seedance(
        task_id="seedance-prewarm-order",
        shot_plan=plans,
        video_aspect=VideoAspect.portrait,
        material_directory=str(cache_dir),
        video_run_config=run_cfg,
    )
    assert len(paths) == 2
    assert events == [
        "enter:1",
        "prewarm",
        "after_created:1",
        "enter:2",
        "after_created:2",
    ]

