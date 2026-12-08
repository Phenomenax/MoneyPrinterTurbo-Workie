"""Read the fixed Workie storyboard Markdown format without an LLM."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re


_RANGE_SPLIT = re.compile(r"\s*(?:-|–|—)\s*")
_HMS = re.compile(r"^(\d+):([0-5]\d):([0-5]\d(?:\.\d+)?)$")
_MS = re.compile(r"^(\d+):([0-5]\d(?:\.\d+)?)$")
_SECONDS = re.compile(r"^(\d+(?:\.\d+)?)$")
_QUOTE_PAIRS = (
    ('"', '"'),
    ("'", "'"),
    ("“", "”"),
    ("‘", "’"),
    ("「", "」"),
    ("『", "』"),
)
_SILENCE_MARKERS = {"", "—", "–", "-"}


@dataclass(frozen=True)
class StoryboardShot:
    index: int
    prompt: str
    narration: str
    planned_start_seconds: float
    planned_end_seconds: float


@dataclass(frozen=True)
class Storyboard:
    video_script: str
    video_terms: list[str]
    aspect: str | None = None
    title: str = ""
    shots: tuple[StoryboardShot, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class StoryboardMediaRef:
    ref_id: str
    role: str
    path: str
    resolved_path: str
    shots: tuple[int, ...]
    anchor_shots: tuple[int, ...] = ()


@dataclass(frozen=True)
class ShotMediaBinding:
    ref_id: str
    role: str
    path: str
    is_anchor: bool = False


@dataclass(frozen=True)
class NativeStoryboardShot(StoryboardShot):
    music_sfx: str = ""
    reference_media: tuple[ShotMediaBinding, ...] = ()


@dataclass(frozen=True)
class NativeStoryboard(Storyboard):
    narration_voice: str = ""
    captions_guidance: str = ""
    music_mood: str = ""
    resolution: str | None = None
    visual_continuity: str = ""
    reference_media: tuple[StoryboardMediaRef, ...] = ()


def _section_match(text: str, name: str) -> re.Match[str]:
    match = re.search(
        r"^##[ \t]+" + name + r"[^\n]*\n(.*?)(?=^#{1,2}[ \t]|\Z)",
        text,
        re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    if not match:
        raise ValueError(f"storyboard is missing the {name} section")
    return match


def _section(text: str, name: str) -> str:
    return _section_match(text, name).group(1).strip()


def _cells(row: str) -> list[str]:
    row = row.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    cells, current = [], []
    index = 0
    while index < len(row):
        char = row[index]
        if char == "\\" and index + 1 < len(row) and row[index + 1] == "|":
            current.append("|")
            index += 2
            continue
        if char == "|":
            cells.append("".join(current).strip())
            current = []
        else:
            current.append(char)
        index += 1
    cells.append("".join(current).strip())
    return [re.sub(r"<br\s*/?>", "\n", cell, flags=re.IGNORECASE) for cell in cells]


def _require_filled(text: str, label: str) -> str:
    text = text.strip()
    if _is_unfilled(text):
        raise ValueError(f"storyboard {label} is empty or contains an unfilled placeholder")
    return text


def _is_unfilled(text: str) -> bool:
    text = text.strip()
    return (
        _is_silence_marker(text)
        or text in {"…", "..."}
        or re.search(r"<[^>]+>|\b(?:TODO|TBD|INSERT)\b", text, re.IGNORECASE) is not None
        or text.lower().startswith("just the spoken text")
    )


def _is_silence_marker(text: str) -> bool:
    return _strip_outer_quotes(text.strip()) in _SILENCE_MARKERS


def _parse_clock(token: str) -> float:
    token = token.strip()
    matched = _HMS.fullmatch(token)
    if matched:
        hours, minutes, seconds = matched.groups()
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    matched = _MS.fullmatch(token)
    if matched:
        minutes, seconds = matched.groups()
        return int(minutes) * 60 + float(seconds)
    matched = _SECONDS.fullmatch(token)
    if matched:
        return float(matched.group(1))
    raise ValueError(token)


def _parse_time_range(cell: str, line_no: int) -> tuple[float, float]:
    parts = [part for part in _RANGE_SPLIT.split(cell.strip()) if part.strip()]
    if len(parts) != 2:
        raise ValueError(
            f"storyboard shot timing at line {line_no} must be one start-end range: {cell.strip()}"
        )
    try:
        start = _parse_clock(parts[0])
        end = _parse_clock(parts[1])
    except ValueError as exc:
        raise ValueError(
            f"storyboard shot timing at line {line_no} is not a supported time: {cell.strip()}"
        ) from exc
    return start, end


def _strip_outer_quotes(text: str) -> str:
    changed = True
    while changed and len(text) >= 2:
        changed = False
        for left, right in _QUOTE_PAIRS:
            if (
                text.startswith(left)
                and text.endswith(right)
                and len(text) > len(left) + len(right) - 1
            ):
                text = text[len(left):-len(right)].strip()
                changed = True
                break
    return text


def _normalize_spoken(text: str) -> str:
    lines = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = re.sub(r"^\s*>\s?", "", line)
        lines.append(_strip_outer_quotes(line.strip()))
    compact = re.sub(r"\s+", "", "".join(lines))
    return _strip_outer_quotes(compact)


def _load_text(path: str | Path) -> tuple[str, int]:
    source = Path(path).expanduser()
    if not source.is_file():
        raise ValueError(f"storyboard does not exist or is not a file: {path}")
    try:
        raw = source.read_text(encoding="utf-8-sig")
    except UnicodeError as exc:
        raise ValueError("storyboard must be UTF-8 encoded") from exc
    if not raw.strip():
        raise ValueError("storyboard is empty")
    prefix = len(raw) - len(raw.lstrip())
    base_line = raw[:prefix].count("\n")
    text = raw.strip()
    if text.startswith("```markdown") and text.endswith("```"):
        newline = text.find("\n")
        if newline < 0:
            raise ValueError("storyboard is empty")
        inner = text[newline + 1:]
        fence = inner.rfind("```")
        if fence >= 0:
            inner = inner[:fence]
        inner_prefix = len(inner) - len(inner.lstrip())
        base_line += text[: newline + 1].count("\n") + inner[:inner_prefix].count("\n")
        text = inner.strip()
        if not text:
            raise ValueError("storyboard is empty")
    return text, base_line


def _line_number(text: str, base_line: int, pos: int) -> int:
    return base_line + text.count("\n", 0, pos) + 1


def _beat_rows(text: str, base_line: int) -> tuple[list[tuple[int, str]], int]:
    match = _section_match(text, r"Beats\s*\(timed\)")
    body = match.group(1)
    body_pos = match.start(1)
    rows: list[tuple[int, str]] = []
    cursor = body_pos
    for line in body.splitlines(keepends=True):
        rows.append((_line_number(text, base_line, cursor), line.rstrip("\r\n")))
        cursor += len(line)
    return rows, _line_number(text, base_line, match.start())


def _parse_shots(
    rows: list[tuple[int, str]],
    *,
    require_shot_timing: bool,
    native: bool = False,
) -> tuple[list[str], tuple[StoryboardShot, ...]]:
    header_index = next(
        (
            index
            for index, (_, line) in enumerate(rows)
            if line.strip().startswith("|")
            and "Shot type" in line
            and "On-screen / B-roll" in line
        ),
        None,
    )
    if header_index is None:
        raise ValueError("storyboard Beats table is missing the required columns")
    header_line, header_text = rows[header_index]
    headers = _cells(header_text)
    expected = ["Time", "Shot type", "On-screen / B-roll", "VO / on-camera line", "Music / SFX"]
    if headers != expected:
        raise ValueError("storyboard Beats table must use the standard five columns")
    remaining = rows[header_index + 1:]
    if not remaining or not all(re.fullmatch(r":?-{3,}:?", cell) for cell in _cells(remaining[0][1])):
        raise ValueError("storyboard Beats table is missing its header separator")

    prompts: list[str] = []
    shots: list[StoryboardShot] = []
    pending = ""
    pending_line = header_line
    for line_no, line in remaining[1:]:
        if not pending and not line.strip().startswith("|"):
            if prompts:
                break
            continue
        if not pending:
            pending_line = line_no
        pending = pending + "\n" + line if pending else line
        cells = _cells(pending)
        if len(cells) < len(expected):
            continue
        if len(cells) != len(expected):
            raise ValueError(
                "storyboard Beats row has an invalid column count at "
                f"line {pending_line}; escape literal pipes as \\|"
            )
        shot_type = _require_filled(cells[1], f"shot type at line {pending_line}")
        visual = _require_filled(cells[2], f"visual description at line {pending_line}")
        prompt = f"{shot_type}: {visual}"
        prompts.append(prompt)
        if require_shot_timing:
            start, end = _parse_time_range(cells[0], pending_line)
            if _is_silence_marker(cells[3]):
                narration = ""
            elif _is_unfilled(cells[3]):
                raise ValueError(
                    "storyboard narration at line "
                    f"{pending_line} is empty or contains an unfilled placeholder"
                )
            else:
                narration = cells[3].strip()
            _validate_shot_bounds(
                index=len(shots) + 1,
                line_no=pending_line,
                cell=cells[0],
                start=start,
                end=end,
                previous=shots[-1] if shots else None,
            )
            shot_class = NativeStoryboardShot if native else StoryboardShot
            music_sfx = ""
            if native and not _is_silence_marker(cells[4]):
                music_sfx = _require_filled(cells[4], f"Music / SFX at line {pending_line}")
            shots.append(
                shot_class(
                    index=len(shots) + 1,
                    prompt=prompt,
                    narration=narration,
                    planned_start_seconds=start,
                    planned_end_seconds=end,
                    **({"music_sfx": music_sfx} if native else {}),
                )
            )
        pending = ""
    if pending or not prompts:
        raise ValueError("storyboard Beats table has no complete shots")
    return prompts, tuple(shots)


def _milliseconds(seconds: float) -> int:
    return int(round(seconds * 1000))


def _validate_shot_bounds(
    *,
    index: int,
    line_no: int,
    cell: str,
    start: float,
    end: float,
    previous: StoryboardShot | None,
) -> None:
    label = cell.strip()
    start_ms = _milliseconds(start)
    end_ms = _milliseconds(end)
    if end_ms < start_ms:
        raise ValueError(f"storyboard shot timing is reversed at line {line_no}: {label}")
    if end_ms <= start_ms:
        raise ValueError(f"storyboard shot timing has zero length at line {line_no}: {label}")
    if index == 1:
        if abs(start_ms) > 1:
            raise ValueError(
                f"storyboard first shot must start at 0 at line {line_no}: {label}"
            )
        return
    assert previous is not None
    previous_end_ms = _milliseconds(previous.planned_end_seconds)
    previous_start_ms = _milliseconds(previous.planned_start_seconds)
    if start_ms + 1 < previous_start_ms:
        raise ValueError(f"storyboard shot timing is reversed at line {line_no}: {label}")
    if start_ms + 1 < previous_end_ms:
        raise ValueError(f"storyboard shot timing overlaps at line {line_no}: {label}")
    if start_ms > previous_end_ms + 1:
        raise ValueError(
            "storyboard shot timing has a gap at line "
            f"{line_no}: previous shot ends at {previous.planned_end_seconds:.3f}s "
            f"and this shot starts at {start:.3f}s"
        )


def _voiceover_script(
    text: str,
    base_line: int,
    shots: tuple[StoryboardShot, ...],
    *,
    require_shot_timing: bool,
) -> str:
    match = _section_match(text, r"Voiceover script\b")
    script_line = _line_number(text, base_line, match.start())
    script = "\n".join(
        re.sub(r"^\s*> ?", "", line).rstrip() for line in match.group(1).splitlines()
    ).strip()
    if not require_shot_timing:
        return _require_filled(script, "voiceover script")
    spoken = [shot.narration for shot in shots if shot.narration.strip()]
    if not spoken:
        if _normalize_spoken(script) == "" or _is_silence_marker(script):
            return ""
        raise ValueError(
            "storyboard voiceover script does not match the shot lines "
            f"near line {script_line}"
        )
    script = _require_filled(script, "voiceover script")
    if _normalize_spoken("\n".join(spoken)) != _normalize_spoken(script):
        raise ValueError(
            "storyboard voiceover script does not match the shot lines "
            f"near line {script_line}"
        )
    return script


def _parse_storyboard_text(
    text: str, base_line: int, *, require_shot_timing: bool, native: bool = False
) -> Storyboard:
    rows, _header_line = _beat_rows(text, base_line)
    prompts, shots = _parse_shots(rows, require_shot_timing=require_shot_timing, native=native)
    if native:
        # The shot table is the only source of speech in native mode. Keep a
        # derived full script for task records, ignoring legacy clean sections.
        script = "\n".join(shot.narration for shot in shots if shot.narration)
    else:
        script = _voiceover_script(
            text, base_line, shots, require_shot_timing=require_shot_timing
        )
    aspect_match = re.search(r"\*\*Aspect(?::\*\*|\*\*:)\s*([^\s*]+)", text, re.IGNORECASE)
    aspect = aspect_match.group(1).strip() if aspect_match else None
    if aspect is not None and aspect not in {"16:9", "9:16", "1:1"}:
        raise ValueError("storyboard Aspect must be 16:9, 9:16, or 1:1")
    title_match = re.search(r"^# +(?:🎬\s*)?(?:Storyboard\s*[—:-]\s*)?(.+)$", text, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else ""
    return Storyboard(
        video_script=script,
        video_terms=prompts,
        aspect=aspect,
        title=title,
        shots=shots,
    )


def parse_storyboard(path: str | Path, *, require_shot_timing: bool = False) -> Storyboard:
    text, base_line = _load_text(path)
    return _parse_storyboard_text(text, base_line, require_shot_timing=require_shot_timing)


_IMAGE_MEDIA_ROLES = frozenset({"first_frame", "last_frame", "reference_image"})
_VIDEO_MEDIA_ROLES = frozenset({"reference_video", "source_video"})
_VALID_MEDIA_ROLES = _IMAGE_MEDIA_ROLES | _VIDEO_MEDIA_ROLES
_MEDIA_REF_ID = re.compile(r"^`?@?((?:img|vid)[1-9]\d*)`?$", re.IGNORECASE)


def _parse_shot_selector(raw: str, total_shots: int, *, allow_none: bool = False) -> tuple[int, ...]:
    token = raw.strip().lower()
    if allow_none and token in {"none", "—", "–", "-", ""}:
        return ()
    if token == "all":
        return tuple(range(1, total_shots + 1))
    result: list[int] = []
    for part in re.split(r"[,，\s]+", token):
        if not part:
            continue
        if not re.fullmatch(r"\d+", part):
            raise ValueError(f"storyboard Reference media has invalid shot number: {part}")
        number = int(part)
        if not 1 <= number <= total_shots:
            raise ValueError(
                f"storyboard Reference media shot {number} is out of range 1..{total_shots}"
            )
        if number not in result:
            result.append(number)
    if not result and not allow_none:
        raise ValueError("storyboard Reference media requires at least one valid shot number")
    return tuple(result)


def _resolve_media_path(raw: str, board_dir: Path) -> tuple[str, str]:
    cleaned = raw.strip().strip("`").strip()
    if not cleaned or "\\" in cleaned:
        raise ValueError(f"storyboard Reference media path must be a relative POSIX path: {raw}")
    rel = Path(cleaned)
    if rel.is_absolute() or any(part in {"", ".", ".."} for part in rel.parts):
        raise ValueError(f"storyboard Reference media path must stay within the storyboard directory: {raw}")
    resolved = (board_dir / rel).resolve()
    if not resolved.is_relative_to(board_dir):
        raise ValueError(f"storyboard Reference media path escapes the storyboard directory: {raw}")
    return rel.as_posix(), str(resolved)


def _parse_reference_media(
    text: str, board_path: str | Path, total_shots: int
) -> tuple[StoryboardMediaRef, ...]:
    try:
        section = _section(text, "Reference media")
    except ValueError:
        return ()
    if _is_silence_marker(section):
        return ()
    board_dir = Path(board_path).expanduser().resolve().parent
    refs: list[StoryboardMediaRef] = []
    seen_ids: set[str] = set()
    for raw_line in section.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r"^[-*•]\s+", "", line)
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 4:
            raise ValueError(f"storyboard Reference media entry is malformed: {raw_line.strip()}")
        id_match = _MEDIA_REF_ID.fullmatch(parts[0])
        if not id_match:
            raise ValueError(f"storyboard Reference media has invalid ID: {parts[0]}")
        ref_id = id_match.group(1).lower()
        if ref_id in seen_ids:
            raise ValueError(f"storyboard Reference media has duplicate ID: {ref_id}")
        seen_ids.add(ref_id)

        fields: dict[str, str] = {}
        for part in parts[1:]:
            if ":" not in part:
                raise ValueError(f"storyboard Reference media field is missing ':': {part}")
            key, value = part.split(":", 1)
            key = key.strip().lower()
            if key in fields:
                raise ValueError(f"storyboard Reference media has duplicate field: {key}")
            fields[key] = value.strip()

        role = fields.get("role", "").strip().lower()
        if role not in _VALID_MEDIA_ROLES:
            raise ValueError(
                f"storyboard Reference media {ref_id} has unsupported role: {role!r}"
            )
        if "shots" not in fields:
            raise ValueError(f"storyboard Reference media {ref_id} is missing shots")
        shots = _parse_shot_selector(fields["shots"], total_shots)
        if "path" not in fields:
            raise ValueError(f"storyboard Reference media {ref_id} is missing path")
        rel_path, resolved_path = _resolve_media_path(fields["path"], board_dir)

        anchor_shots: tuple[int, ...] = ()
        if "anchor" in fields:
            anchor_shots = _parse_shot_selector(fields["anchor"], total_shots, allow_none=True)
            anchor_shots = tuple(s for s in anchor_shots if s not in shots)
        elif role == "first_frame" and total_shots > 1:
            # Default dual-anchor behavior: keep user's original image as the primary
            # subject anchor on subsequent shots unless explicitly opted out via `anchor: none`.
            first_max = max(shots)
            anchor_shots = tuple(s for s in range(first_max + 1, total_shots + 1) if s not in shots)

        refs.append(
            StoryboardMediaRef(
                ref_id=ref_id,
                role=role,
                path=rel_path,
                resolved_path=resolved_path,
                shots=shots,
                anchor_shots=anchor_shots,
            )
        )
    return tuple(refs)


def _bind_media_to_shots(
    shots: tuple[StoryboardShot, ...],
    media_refs: tuple[StoryboardMediaRef, ...],
) -> tuple[NativeStoryboardShot, ...]:
    if not media_refs:
        return shots  # type: ignore[return-value]
    bound: list[NativeStoryboardShot] = []
    for shot in shots:
        assert isinstance(shot, NativeStoryboardShot)
        items: list[ShotMediaBinding] = []
        for ref in media_refs:
            if shot.index in ref.shots:
                items.append(
                    ShotMediaBinding(
                        ref_id=ref.ref_id,
                        role=ref.role,
                        path=ref.resolved_path,
                        is_anchor=False,
                    )
                )
            elif shot.index in ref.anchor_shots:
                items.append(
                    ShotMediaBinding(
                        ref_id=ref.ref_id,
                        role="reference_image",
                        path=ref.resolved_path,
                        is_anchor=True,
                    )
                )
        bound.append(
            NativeStoryboardShot(
                index=shot.index,
                prompt=shot.prompt,
                narration=shot.narration,
                planned_start_seconds=shot.planned_start_seconds,
                planned_end_seconds=shot.planned_end_seconds,
                music_sfx=shot.music_sfx,
                reference_media=tuple(items),
            )
        )
    return tuple(bound)


def parse_native_storyboard(path: str | Path) -> NativeStoryboard:
    """Opt-in audio fields; the legacy parser and its serialized shape stay intact."""
    text, base_line = _load_text(path)
    board = _parse_storyboard_text(text, base_line, require_shot_timing=True, native=True)

    def guidance(name):
        try:
            value = _section(text, name)
        except ValueError:
            if board.video_script:
                raise
            return ""
        return _require_filled(value, name) if board.video_script else value

    try:
        music_mood = _section(text, "Music mood")
    except ValueError:
        music_mood = ""  # Older native storyboards contain only per-shot music.
    if _is_silence_marker(music_mood):
        music_mood = ""

    try:
        visual_continuity = _section(text, "Visual continuity")
    except ValueError:
        visual_continuity = ""
    if _is_silence_marker(visual_continuity):
        visual_continuity = ""

    header = re.split(r"^##[ \t]+", text, maxsplit=1, flags=re.MULTILINE)[0]
    resolutions = re.findall(
        r"\*\*Resolution(?::\*\*|\*\*:)[ \t]*([^\r\n]*?)(?=[ \t]+\*\*|\r?$)",
        header, flags=re.MULTILINE | re.IGNORECASE,
    )
    resolution = resolutions[0].strip().lower() if resolutions else None
    if resolutions and (len(resolutions) != 1 or resolution not in {"480p", "720p", "1080p"}):
        raise ValueError("storyboard Resolution must be a single 480p, 720p or 1080p value")

    try:
        captions_guidance = _section(text, "Captions guidance")
    except ValueError:
        captions_guidance = ""
    if _is_silence_marker(captions_guidance):
        captions_guidance = ""

    media_refs = _parse_reference_media(text, path, len(board.shots))
    shots = _bind_media_to_shots(board.shots, media_refs)

    return NativeStoryboard(
        resolution=resolution, video_script=board.video_script, video_terms=board.video_terms,
        aspect=board.aspect, title=board.title, shots=shots,
        narration_voice=guidance("Narration voice"),
        captions_guidance=captions_guidance,
        music_mood=music_mood,
        visual_continuity=visual_continuity,
        reference_media=media_refs,
    )
