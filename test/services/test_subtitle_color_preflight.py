from unittest.mock import patch

import pytest
from PIL import Image, ImageDraw

from app.models.schema import VideoParams
from app.services import state as sm
from app.services import task, video


@pytest.mark.parametrize("field", ["text_fore_color", "stroke_color", "text_background_color"])
def test_pipeline_rejects_invalid_color_before_generation(field):
    params = VideoParams(video_subject="Coffee", **{field: "not-a-color"})
    with (
        patch.object(sm, "state", sm.MemoryState()),
        patch.object(task.llm, "generate_script", side_effect=RuntimeError("generation boundary reached")) as provider,
    ):
        task.start("bad-color", params)
        provider.assert_not_called()
        failure = sm.state.get_task("bad-color")
        assert failure["failed_stage"] == "preflight"
        assert field in failure["error"]


@pytest.mark.parametrize("colors", [
    {"text_fore_color": "RebeccaPurple", "stroke_color": "rgb(1, 2, 3)", "text_background_color": "hsl(0, 100%, 50%)"},
    {"text_fore_color": "#abcd", "stroke_color": "#12345678", "text_background_color": "rgba(1, 2, 3, 0)"},
    {"text_fore_color": None, "stroke_color": None, "text_background_color": False},
    {"text_background_color": True},
    {"stroke_width": 0, "stroke_color": "not-used"},
])
def test_validate_subtitle_colors_preserves_supported_pillow_colors_and_unused_stroke(colors):
    image = Image.new("RGBA", (32, 32))
    draw = ImageDraw.Draw(image)
    draw.text(
        (0, 0), "A",
        fill=colors.get("text_fore_color", "white"),
        stroke_width=int(colors.get("stroke_width", 1)),
        stroke_fill=colors.get("stroke_color", "black"),
    )
    background = colors.get("text_background_color", False)
    if isinstance(background, str):
        Image.new("RGBA", (1, 1), background)
    params = VideoParams(video_subject="Coffee", **colors)
    video.validate_subtitle_colors(params)


def test_validate_subtitle_colors_skips_when_subtitles_disabled():
    params = VideoParams(video_subject="Coffee", subtitle_enabled=False, text_fore_color="unused-color")
    video.validate_subtitle_colors(params)
