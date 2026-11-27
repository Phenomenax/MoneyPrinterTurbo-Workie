from __future__ import annotations

import struct
import zlib
from pathlib import Path

import pytest

from app.models.schema import MaterialInfo, VideoAspect
from app.services import (
    material,
    storyboard,
    storyboard_native,
    storyboard_reference,
    storyboard_revision,
    video_run_config,
    volcengine_seedance,
    wan3,
)


def _minimal_png(width: int = 8, height: int = 8, rgb: tuple[int, int, int] = (200, 120, 60)) -> bytes:
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _write_storyboard(tmp_path: Path, ref_block: str, *, two_shots: bool = True) -> Path:
    assets = tmp_path / "assets"
    assets.mkdir(exist_ok=True)
    (assets / "img1.png").write_bytes(_minimal_png(16, 16, (200, 80, 40)))
    (assets / "img2.png").write_bytes(_minimal_png(16, 16, (40, 140, 220)))
    rows = [
        "| 0:00–0:10 | Medium | @img1 中的主角站在桌旁倒咖啡。 | 第一段旁白。 | 轻柔吉他。 |",
    ]
    if two_shots:
        rows.append(
            "| 0:10–0:20 | Close-up | 延续 @img1 的杯子特写，缓缓举杯。 | 第二段旁白。 | 轻柔吉他收尾。 |"
        )
    content = "\n".join([
        "# 🎬 Storyboard — 测试图生视频",
        "",
        "**Aspect:** 9:16",
        "**Resolution:** 720p",
        "",
        "## Beats (timed)",
        "",
        "| Time | Shot type | On-screen / B-roll | VO / on-camera line | Music / SFX |",
        "| --- | --- | --- | --- | --- |",
        *rows,
        "",
        "## Reference media",
        "",
        ref_block,
        "",
        "## Visual continuity",
        "",
        "暖色调写实风格。",
        "",
        "## Narration voice",
        "",
        "普通话温和女声。",
        "",
        "## Music mood",
        "",
        "轻柔吉他。",
    ])
    board_path = tmp_path / "storyboard.md"
    board_path.write_text(content, encoding="utf-8")
    return board_path


def _wan3_config() -> video_run_config.VideoRunConfig:
    env = {
        "MPT_WAN3_API_KEY": "sk-test-wan3",
        "MPT_WAN3_BASE_URL": "https://dashscope.aliyuncs.com",
        "MPT_WAN3_MODEL_NAME": "wan3.0-video",
    }
    resolved = video_run_config.resolve_video_run_config(env, "wan3", storyboard_resolution="720p")
    assert isinstance(resolved, video_run_config.VideoRunConfig)
    return storyboard_native.audio_run_config(resolved)


def _seedance_config(model: str = "doubao-seedance-2-0-260128") -> video_run_config.VideoRunConfig:
    env = {
        "MPT_SEEDANCE_API_KEY": "sk-test-seedance",
        "MPT_SEEDANCE_BASE_URL": "https://ark.cn-beijing.volces.com/api/v3",
        "MPT_SEEDANCE_MODEL_NAME": model,
    }
    resolved = video_run_config.resolve_video_run_config(
        env, "volcengine_seedance", storyboard_resolution="720p"
    )
    assert isinstance(resolved, video_run_config.VideoRunConfig)
    if resolved.model_family.startswith("seedance-1.0"):
        return resolved
    return storyboard_native.audio_run_config(resolved)


def test_parse_reference_media_first_frame_default_dual_anchor(tmp_path):
    board_path = _write_storyboard(
        tmp_path,
        "- `@img1` | role: first_frame | shots: 1 | path: assets/img1.png",
        two_shots=True,
    )
    board = storyboard.parse_native_storyboard(board_path)
    assert len(board.reference_media) == 1
    assert board.reference_media[0].shots == (1,)
    assert board.reference_media[0].anchor_shots == (2,)
    assert len(board.shots[0].reference_media) == 1
    assert board.shots[0].reference_media[0].role == "first_frame"
    assert not board.shots[0].reference_media[0].is_anchor
    assert len(board.shots[1].reference_media) == 1
    assert board.shots[1].reference_media[0].role == "reference_image"
    assert board.shots[1].reference_media[0].is_anchor


def test_parse_reference_media_opt_out_anchor_for_empty_shot(tmp_path):
    board_path = _write_storyboard(
        tmp_path,
        "- `@img1` | role: first_frame | shots: 1 | anchor: none | path: assets/img1.png",
        two_shots=True,
    )
    board = storyboard.parse_native_storyboard(board_path)
    assert board.reference_media[0].anchor_shots == ()
    assert len(board.shots[1].reference_media) == 0


def test_parse_reference_media_rejects_path_traversal(tmp_path):
    board_path = _write_storyboard(
        tmp_path,
        "- `@img1` | role: first_frame | shots: 1 | path: ../secret.png",
        two_shots=False,
    )
    with pytest.raises(ValueError, match="storyboard directory"):
        storyboard.parse_native_storyboard(board_path)


def test_wan3_preflight_rejects_mixing_first_frame_and_reference_image(tmp_path):
    board_path = _write_storyboard(
        tmp_path,
        "\n".join([
            "- `@img1` | role: first_frame | shots: 1 | path: assets/img1.png",
            "- `@img2` | role: reference_image | shots: 1 | path: assets/img2.png",
        ]),
        two_shots=False,
    )
    board = storyboard.parse_native_storyboard(board_path)
    with pytest.raises(storyboard_native.NativeStoryboardError, match="不允许在同一镜头内混用首尾帧"):
        storyboard_native.build_generation_plan(board, _wan3_config())


def test_seedance_1_0_pro_rejects_reference_image(tmp_path):
    board_path = _write_storyboard(
        tmp_path,
        "- `@img1` | role: reference_image | shots: 1 | path: assets/img1.png",
        two_shots=False,
    )
    board = storyboard.parse_native_storyboard(board_path)
    cfg = _seedance_config("doubao-seedance-1-0-pro-250528")
    with pytest.raises(storyboard_native.NativeStoryboardError, match="不支持参考图模式"):
        storyboard_native._validate_shot_media(board.shots[0], cfg, {})


def test_shot_1_last_frame_without_first_frame_rejected(tmp_path):
    board_path = _write_storyboard(
        tmp_path,
        "- `@img1` | role: last_frame | shots: 1 | path: assets/img1.png",
        two_shots=False,
    )
    board = storyboard.parse_native_storyboard(board_path)
    with pytest.raises(storyboard_native.NativeStoryboardError, match="必须同时指定首帧图片"):
        storyboard_native.build_generation_plan(board, _wan3_config())


def test_dual_anchor_replaces_shot1_anchor_and_translators_align_indices(tmp_path, monkeypatch):
    board_path = _write_storyboard(
        tmp_path,
        "- `@img1` | role: first_frame | shots: 1 | path: assets/img1.png",
        two_shots=True,
    )
    board = storyboard.parse_native_storyboard(board_path)
    cfg = _seedance_config()
    plans = storyboard_native.build_generation_plan(board, cfg)

    monkeypatch.setattr(
        storyboard_reference,
        "extract_frame_data_uri",
        lambda _p, *, mode: f"data:image/jpeg;base64,{mode}",
    )
    session = storyboard_reference.ReferenceSession(tmp_path / "refs")
    monkeypatch.setattr(session, "_select_audio_reference", lambda *a, **kw: None)

    # Shot 1: first_frame
    refs1 = session.build_for_shot(0, [], run_config=cfg, current_plan=plans[0], serial_enabled=True)
    assert refs1 is not None
    assert refs1.first_frame_uri and refs1.first_frame_uri.startswith("data:image/png;base64,")
    assert refs1.image_roles == ()
    prompt1 = storyboard_reference.augment_prompt_with_references(
        plans[0].prompt, refs1, provider="volcengine_seedance"
    )
    assert "首帧画面 中的主角" in prompt1
    assert "@img1" not in prompt1

    # Shot 2: [user_anchor (@图片1), previous_tail (@图片2)]
    refs2 = session.build_for_shot(
        1,
        [(0, str(tmp_path / "shot1.mp4"), plans[0])],
        run_config=cfg,
        current_plan=plans[1],
        serial_enabled=True,
    )
    assert refs2 is not None
    assert refs2.image_roles == ("user_anchor", "previous_tail")
    assert refs2.image_ref_ids == ("img1", None)
    prompt2 = storyboard_reference.augment_prompt_with_references(
        plans[1].prompt, refs2, provider="volcengine_seedance"
    )
    assert "延续 @图片1 的杯子特写" in prompt2
    assert "@图片1为用户提供的原始主体锚定图" in prompt2
    assert "@图片2为上一镜头的近尾画面" in prompt2


def test_wan3_hybrid_upload_inline_vs_oss_and_exclusivity(tmp_path, monkeypatch):
    board_path = _write_storyboard(
        tmp_path,
        "- `@img1` | role: first_frame | shots: 1 | path: assets/img1.png",
        two_shots=True,
    )
    board = storyboard.parse_native_storyboard(board_path)
    cfg = _wan3_config()
    plans = storyboard_native.build_generation_plan(board, cfg)

    # Force >4MB threshold to tiny value so img1 triggers OSS upload on Wan3
    monkeypatch.setattr(storyboard_reference, "WAN3_INLINE_IMAGE_MAX_BYTES", 10)
    monkeypatch.setattr(
        storyboard_reference,
        "extract_frame_data_uri",
        lambda _p, *, mode: "data:image/jpeg;base64,TAIL",
    )

    uploads: list[str] = []

    def fake_upload(file_path, *, run_config=None):
        uploads.append(str(file_path))
        return "oss://dashscope-instant/mock-img1.png"

    submitted_media: list[list[dict[str, str]]] = []

    def fake_generate_videos(
        search_term,
        minimum_duration=5,
        video_aspect=VideoAspect.portrait,
        *,
        on_task_created=None,
        before_submit=None,
        stop_event=None,
        run_config=None,
        reference_media=None,
    ):
        submitted_media.append(list(reference_media or []))
        if on_task_created:
            on_task_created(f"wan3-task-{len(submitted_media)}")
        return [
            MaterialInfo(
                provider="wan3",
                url="https://example.com/clip.mp4",
                duration=minimum_duration,
                source_info={"provider": "wan3", "asset_id": f"wan3-task-{len(submitted_media)}"},
            )
        ]

    monkeypatch.setattr(wan3, "upload_temporary_file", fake_upload)
    monkeypatch.setattr(wan3, "generate_videos", fake_generate_videos)
    monkeypatch.setattr(
        material,
        "_save_generated_video_with_retry",
        lambda _url, d, _p, **_kw: str(Path(d) / f"clip-{len(submitted_media)}.mp4"),
    )
    monkeypatch.setattr(material, "_get_downloaded_video_duration", lambda _p, **_kw: 10.0)
    monkeypatch.setattr(material, "_persist_material_sources", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        storyboard_reference.ReferenceSession, "_select_audio_reference", lambda *a, **kw: None
    )

    out_dir = tmp_path / "clips"
    out_dir.mkdir()
    material._download_storyboard_wan3(
        task_id="",
        shot_plan=plans,
        video_aspect=VideoAspect.portrait,
        material_directory=str(out_dir),
        video_run_config=cfg,
    )

    # Uploaded only once (cached across shots)
    assert len(uploads) == 1
    # Shot 1: pure first_frame (no reference_image / reference_audio mixed)
    assert submitted_media[0] == [
        {"type": "first_frame", "url": "oss://dashscope-instant/mock-img1.png"}
    ]
    # Shot 2: dual anchor [user original via oss://, previous tail inline]
    assert submitted_media[1] == [
        {"type": "reference_image", "url": "oss://dashscope-instant/mock-img1.png"},
        {"type": "reference_image", "url": "data:image/jpeg;base64,TAIL"},
    ]


def test_seedance_payload_supports_first_and_last_frame():
    payload = volcengine_seedance._video_payload(
        "smooth transition",
        5,
        VideoAspect.portrait,
        first_frame="data:image/png;base64,AAA",
        last_frame="data:image/png;base64,BBB",
        reference_images=("data:image/png;base64,CCC",),
    )
    roles = [(item["type"], item.get("role")) for item in payload["content"]]
    assert roles == [
        ("text", None),
        ("image_url", "first_frame"),
        ("image_url", "last_frame"),
        ("image_url", "reference_image"),
    ]


def test_revision_request_hash_changes_when_image_changes(tmp_path):
    board_path = _write_storyboard(
        tmp_path,
        "- `@img1` | role: first_frame | shots: 1 | path: assets/img1.png",
        two_shots=False,
    )
    cfg = _wan3_config()
    board1 = storyboard.parse_native_storyboard(board_path)
    plan1 = storyboard_native.build_generation_plan(board1, cfg)[0]
    h1 = storyboard_revision.request_hash(plan1, cfg, VideoAspect.portrait)

    (tmp_path / "assets" / "img1.png").write_bytes(_minimal_png(16, 16, (10, 20, 30)))
    board2 = storyboard.parse_native_storyboard(board_path)
    plan2 = storyboard_native.build_generation_plan(board2, cfg)[0]
    h2 = storyboard_revision.request_hash(plan2, cfg, VideoAspect.portrait)
    assert h1 != h2
