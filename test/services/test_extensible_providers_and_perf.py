"""Tests for the extensible video provider registry, V2V readiness, and hot-path optimizations."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.models.schema import VideoAspect
from app.services import (
    material,
    storyboard,
    storyboard_checkpoint,
    storyboard_native,
    storyboard_reference,
    storyboard_revision,
    video_run_config as vrc,
    volcengine_seedance,
    wan3,
)
from app.utils import utils


def _make_sample_clip(path: Path, *, color: str = "blue", duration: float = 1.0) -> Path:
    subprocess.run(
        [
            utils.get_ffmpeg_binary(),
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=160x90:d={duration}:r=24",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=44100:duration={duration}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
    )
    return path


def test_video_provider_registry_supports_custom_v2v_provider_and_dispatch():
    built_ins = {spec.name for spec in material.list_video_providers()}
    assert {"wan3", "volcengine_seedance"} <= built_ins
    assert "wan3" in {spec.name for spec in material.list_video_providers(mode="i2v")}

    dispatched: dict[str, object] = {}

    def fake_on_demand(**kwargs):
        dispatched["on_demand"] = kwargs
        return ["custom-v2v-clip.mp4"]

    def fake_storyboard(**kwargs):
        dispatched["storyboard"] = kwargs
        return ["custom-v2v-shot.mp4"]

    spec = material.VideoProviderSpec(
        name="custom_v2v_test",
        display_name="Custom V2V Test",
        modes=frozenset({"t2v", "i2v", "v2v"}),
        download_on_demand=fake_on_demand,
        download_storyboard=fake_storyboard,
        storyboard_options=lambda _cfg=None: {
            "minimum_clip_seconds": 2,
            "maximum_clip_seconds": 10,
            "provider_name": "Custom V2V Test",
        },
    )
    material.register_video_provider(spec)
    try:
        assert material.get_video_provider("custom_v2v_test") is spec
        v2v_names = {p.name for p in material.list_video_providers(mode="v2v")}
        assert "custom_v2v_test" in v2v_names

        out = material.download_videos(
            task_id="t-v2v",
            search_terms=["city rain"],
            source="custom_v2v_test",
            video_aspect=VideoAspect.landscape,
            audio_duration=5.0,
            max_clip_duration=5,
        )
        assert out == ["custom-v2v-clip.mp4"]
        assert dispatched["on_demand"]["task_id"] == "t-v2v"

        adapter, opts = material._storyboard_adapter("custom_v2v_test")
        assert opts["provider_name"] == "Custom V2V Test"
        assert adapter(shot_plan=[]) == ["custom-v2v-shot.mp4"]
    finally:
        material.unregister_video_provider("custom_v2v_test")

    assert material.get_video_provider("custom_v2v_test") is None


def test_video_run_config_and_storyboard_v2v_capabilities(tmp_path):
    cfg = vrc.resolve_video_run_config(
        {
            "MPT_WAN3_API_KEY": "secret-key",
            "MPT_WAN3_BASE_URL": "https://wan.example",
            "MPT_WAN3_MODEL_NAME": "wan3.0-video",
        },
        "wan3",
    )
    assert isinstance(cfg, vrc.VideoRunConfig)
    img_caps = cfg.image_capabilities()
    vid_caps = cfg.video_capabilities()
    assert img_caps["supports_first_frame"] is True
    assert vid_caps["supports_video_to_video"] is False
    assert vid_caps["max_reference_videos"] == 0

    src_vid = _make_sample_clip(tmp_path / "ref.mp4")
    board_path = tmp_path / "v2v_board.md"
    board_path.write_text(
        "\n".join([
            "# 🎬 Storyboard — V2V Demo",
            "",
            "**Aspect:** 16:9",
            "**Resolution:** 720p",
            "",
            "## Beats (timed)",
            "",
            "| Time | Shot type | On-screen / B-roll | VO / on-camera line | Music / SFX |",
            "| --- | --- | --- | --- | --- |",
            "| 0:00–0:05 | Wide | Restyle @vid1 into cinematic neon rain. | Hello world. | Gentle rain. |",
            "",
            "## Reference media",
            "",
            "- `@vid1` | role: source_video | shots: 1 | path: ref.mp4",
            "",
            "## Visual continuity",
            "",
            "Cinematic neon.",
            "",
            "## Narration voice",
            "",
            "Calm narrator.",
            "",
            "## Music mood",
            "",
            "Ambient rain.",
        ]),
        encoding="utf-8",
    )
    parsed = storyboard.parse_native_storyboard(board_path)
    assert len(parsed.shots) == 1
    media = parsed.reference_media
    assert len(media) == 1
    assert media[0].role == "source_video"
    assert media[0].ref_id == "vid1"
    assert Path(media[0].resolved_path).resolve() == src_vid.resolve()

    # Non-V2V model cleanly rejects reference video media in preflight
    with pytest.raises(ValueError, match="参考视频|video"):
        storyboard_native.build_generation_plan(parsed, cfg)

    # V2V-capable config accepts it
    v2v_cfg = vrc.VideoRunConfig(
        source=cfg.source,
        api_key=cfg.api_key,
        endpoint=cfg.endpoint,
        model=cfg.model,
        model_family=cfg.model_family,
        min_duration=cfg.min_duration,
        max_duration=cfg.max_duration,
        concurrency=cfg.concurrency,
        generate_audio=True,
        resolution=cfg.resolution,
        supports_video_to_video=True,
        max_reference_videos=1,
    )
    assert v2v_cfg.video_capabilities()["supports_video_to_video"] is True
    plan = storyboard_native.build_generation_plan(parsed, v2v_cfg)
    assert len(plan) == 1

    refs = storyboard_reference.ShotReferences(
        image_paths=(),
        image_data_uris=(),
        image_roles=(),
        video_paths=(str(src_vid),),
        video_roles=("source_video",),
        video_ref_ids=("@vid1",),
    )
    assert refs.video_paths == (str(src_vid),)
    assert refs.video_ref_ids == ("@vid1",)
    assert refs.has_media is True


def test_inspect_clip_fast_demux_and_cache_match_full_decode(tmp_path):
    clip = _make_sample_clip(tmp_path / "sample.mp4", color="red", duration=1.5)
    storyboard_native._INSPECT_CLIP_CACHE.clear()

    fast = storyboard_native.inspect_clip(clip)
    cached = storyboard_native.inspect_clip(clip)
    assert fast == cached

    full = storyboard_native._inspect_clip_full_decode(clip)
    assert fast["width"] == full["width"] == 160
    assert fast["height"] == full["height"] == 90
    assert fast["audio_samples"] == full["audio_samples"] > 0
    assert abs(fast["duration"] - full["duration"]) < 0.05
    assert abs(fast["video_offset"] - full["video_offset"]) < 0.05
    assert abs(fast["audio_offset"] - full["audio_offset"]) < 0.05


def test_is_dark_frame_y_plane_fast_path():
    import av
    import numpy as np

    black = av.VideoFrame.from_ndarray(
        np.zeros((64, 64, 3), dtype=np.uint8), format="rgb24"
    ).reformat(format="yuv420p")
    gradient = np.broadcast_to(
        np.linspace(80, 230, 64, dtype=np.uint8)[None, :, None], (64, 64, 3)
    ).copy()
    bright = av.VideoFrame.from_ndarray(gradient, format="rgb24").reformat(format="yuv420p")
    assert storyboard_reference._is_dark_frame(black) is True
    assert storyboard_reference._is_dark_frame(bright) is False


def test_checkpoint_digest_cache_and_revision_hardlink_copy(tmp_path):
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"deterministic-clip-payload-1234567890")
    d1 = storyboard_checkpoint.digest(src)
    d2 = storyboard_checkpoint.digest(src)
    assert d1 == d2

    dst = tmp_path / "copied.mp4"
    storyboard_revision.copy_clip(src, dst, d1)
    assert dst.read_bytes() == src.read_bytes()
    assert storyboard_checkpoint.digest(dst) == d1
    assert os.stat(src).st_ino == os.stat(dst).st_ino

    src2 = tmp_path / "mutable.mp4"
    src2.write_bytes(b"version-1")
    h1 = storyboard_checkpoint.digest(src2)
    src2.write_bytes(b"version-2-longer")
    h2 = storyboard_checkpoint.digest(src2)
    assert h1 != h2


def test_http_session_pooling_respects_monkeypatched_requests(monkeypatch):
    assert wan3._http_get().__self__ is wan3._http_session()
    assert volcengine_seedance._http_post().__self__ is volcengine_seedance._http_session()

    fake_get = lambda *_a, **_k: SimpleNamespace(status_code=200)  # noqa: E731
    fake_post = lambda *_a, **_k: SimpleNamespace(status_code=200)  # noqa: E731
    monkeypatch.setattr(wan3.requests, "get", fake_get)
    monkeypatch.setattr(volcengine_seedance.requests, "post", fake_post)
    assert wan3._http_get() is fake_get
    assert volcengine_seedance._http_post() is fake_post


def test_lazy_cold_imports_do_not_load_heavy_packages():
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys, cli, app.services.task, app.services.storyboard_native_subtitles, app.services.video;"
        "heavy = [m for m in ('moviepy', 'faster_whisper', 'PIL', 'numpy', 'redis', 'av') if m in sys.modules];"
        "assert not heavy, f'heavy modules eagerly imported: {heavy}'"
    )
    completed = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
