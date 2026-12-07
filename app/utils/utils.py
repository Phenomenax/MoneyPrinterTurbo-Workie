import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import unicodedata
from pathlib import Path
from typing import Any
from uuid import uuid4

from loguru import logger

from app import paths
from app.models import const

_CLIP_SPEED_MIN = 0.5
_CLIP_SPEED_MAX = 2.0
_FFMPEG_INSTALL_HINT = (
    "Install FFmpeg on your system, or set app.ffmpeg_path in config.toml to "
    "the full path of an ffmpeg executable."
)


def to_json(obj):
    try:
        def serialize(o):
            if isinstance(o, (int, float, bool, str)) or o is None:
                return o
            if isinstance(o, bytes):
                return "*** binary data ***"
            if isinstance(o, dict):
                return {k: serialize(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [serialize(item) for item in o]
            if hasattr(o, "__dict__"):
                return serialize(o.__dict__)
            return None

        return json.dumps(serialize(obj), ensure_ascii=False, indent=4)
    except Exception as e:
        logger.error(f"failed to serialize object to json: {e}")
        return None


def get_uuid(remove_hyphen: bool = False):
    u = str(uuid4())
    return u.replace("-", "") if remove_hyphen else u


def normalize_clip_speed(value, default: float = 1.0) -> float:
    try:
        speed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(speed) or speed <= 0:
        return default
    return min(max(speed, _CLIP_SPEED_MIN), _CLIP_SPEED_MAX)


def root_dir():
    return str(paths.runtime_root())


def storage_dir(sub_dir: str = "", create: bool = False):
    d = os.path.join(root_dir(), "storage")
    if sub_dir:
        d = os.path.join(d, sub_dir)
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def resource_dir(sub_dir: str = ""):
    return str(paths.resource_directory(sub_dir))


def task_dir(sub_dir: str = ""):
    d = os.path.join(storage_dir(), "tasks")
    if sub_dir:
        d = os.path.join(d, sub_dir)
    os.makedirs(d, exist_ok=True)
    return d


def font_dir(sub_dir: str = ""):
    d = resource_dir("fonts")
    if sub_dir:
        d = os.path.join(d, sub_dir)
    os.makedirs(d, exist_ok=True)
    return d


def song_dir(sub_dir: str = ""):
    d = resource_dir("songs")
    if sub_dir:
        d = os.path.join(d, sub_dir)
    os.makedirs(d, exist_ok=True)
    return d


def public_dir(sub_dir: str = ""):
    d = resource_dir("public")
    if sub_dir:
        d = os.path.join(d, sub_dir)
    os.makedirs(d, exist_ok=True)
    return d


def get_ffmpeg_binary() -> str:
    configured = os.environ.get("IMAGEIO_FFMPEG_EXE")
    if configured:
        expanded = os.path.expanduser(os.path.expandvars(configured))
        if expanded != configured:
            os.environ["IMAGEIO_FFMPEG_EXE"] = expanded
        return expanded

    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled:
            return bundled
    except Exception as exc:
        logger.warning(f"failed to resolve bundled ffmpeg binary: {exc}")

    return "ffmpeg"


def check_ffmpeg_ready(timeout: int = 10) -> bool:
    ffmpeg_bin = get_ffmpeg_binary()
    try:
        completed = subprocess.run(
            [ffmpeg_bin, "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )
    except FileNotFoundError:
        logger.warning(f"no usable ffmpeg executable found (tried: {ffmpeg_bin}). {_FFMPEG_INSTALL_HINT}")
        return False
    except Exception as exc:
        logger.warning(f"failed to probe ffmpeg ({ffmpeg_bin}): {exc}. {_FFMPEG_INSTALL_HINT}")
        return False

    if completed.returncode != 0:
        logger.warning(f"ffmpeg ({ffmpeg_bin}) probe exited with status {completed.returncode}. {_FFMPEG_INSTALL_HINT}")
        return False

    logger.info(f"ffmpeg check passed, using: {ffmpeg_bin}")
    return True


def run_in_background(func, *args, **kwargs):
    def run():
        try:
            func(*args, **kwargs)
        except Exception as e:
            logger.error(f"run_in_background error: {e}", exc_info=True)

    thread = threading.Thread(target=run, daemon=False)
    thread.start()
    return thread


def time_convert_seconds_to_hmsm(seconds) -> str:
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def text_to_srt(idx: int, msg: str, start_time: float, end_time: float) -> str:
    return f"{idx}\n{time_convert_seconds_to_hmsm(start_time)} --> {time_convert_seconds_to_hmsm(end_time)}\n{msg}\n        "


def str_contains_punctuation(word):
    return any(p in word for p in const.PUNCTUATIONS)


_THAI_OR_LAO_LETTER = (
    r"[\u0E01-\u0E2E\u0E30-\u0E3A\u0E40-\u0E45\u0E47-\u0E4E"
    r"\u0E81-\u0EAE\u0EB0-\u0EBD\u0EC0-\u0EC4\u0EC8-\u0ECE\u0EDC-\u0EDF]"
)
_THAI_OR_LAO_SENTENCE_SPACE = re.compile(rf"(?<={_THAI_OR_LAO_LETTER})\s+(?={_THAI_OR_LAO_LETTER})")


def split_string_by_punctuations(s, *, split_thai_and_lao_sentences=True):
    result = []
    txt = ""
    if split_thai_and_lao_sentences:
        s = _THAI_OR_LAO_SENTENCE_SPACE.sub("\n", s)

    prev_c = ""
    next_c = ""
    length = len(s)
    for i, char in enumerate(s):
        if char == "\n":
            result.append(txt.strip())
            txt = ""
            continue
        prev_c = s[i - 1] if i > 0 else ""
        next_c = s[i + 1] if i < length - 1 else ""
        if char == "." and prev_c.isdigit() and next_c.isdigit():
            txt += char
            continue
        if (
            char == "."
            and prev_c.isalpha()
            and next_c.isalpha()
            and unicodedata.east_asian_width(prev_c) != "W"
            and unicodedata.east_asian_width(next_c) != "W"
        ):
            txt += char
            continue
        if (
            char == "."
            and prev_c.isalpha()
            and next_c.isdigit()
            and unicodedata.east_asian_width(prev_c) != "W"
        ):
            txt += char
            continue
        if char in (":", "：") and prev_c.isdigit() and next_c.isdigit():
            txt += char
            continue
        if char in (",", "，", "、") and prev_c.isdigit() and next_c.isdigit():
            txt += char
            continue
        if char not in const.PUNCTUATIONS:
            txt += char
        else:
            result.append(txt.strip())
            txt = ""
    result.append(txt.strip())
    return list(filter(None, result))


PAUSE_TAG_KEYWORDS = (
    r"pause|pausa|silence|silencio|silêncio|silenzio|stille|"
    r"пауза|тишина|停顿|暂停|静音|ポーズ|一時停止|無音|일시중지|정지"
)
PAUSE_TAG_PATTERN = re.compile(
    rf"[\[\(]\s*(?:{PAUSE_TAG_KEYWORDS})(?![^\W\d])(?:\s*[:：]?\s*([^\]\)]*?))?\s*[\]\)]",
    re.IGNORECASE,
)
MIN_PAUSE_DURATION_SECONDS = 0.1
MAX_PAUSE_DURATION_SECONDS = 10.0


def has_pause_tags(text: str) -> bool:
    return bool(text and PAUSE_TAG_PATTERN.search(text))


def remove_pause_tags(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"[ \t]+", " ", PAUSE_TAG_PATTERN.sub(" ", text)).strip()


def parse_script_with_pauses(text: str) -> list[tuple[str, Any]]:
    if not text:
        return []
    segments: list[tuple[str, Any]] = []
    last_idx = 0
    for match in PAUSE_TAG_PATTERN.finditer(text):
        start, end = match.span()
        if start > last_idx:
            speech = text[last_idx:start].strip()
            if speech:
                segments.append(("speech", speech))
        raw_arg = match.group(1)
        if raw_arg is None or not raw_arg.strip():
            duration = 1.0
        else:
            num_match = re.match(
                r"^([+-]?\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|ms|msec|msecs|秒|毫秒)?$",
                raw_arg.strip(),
                re.IGNORECASE,
            )
            if not num_match:
                last_idx = end
                continue
            val = float(num_match.group(1))
            unit = (num_match.group(2) or "s").lower()
            duration = val / 1000.0 if ("ms" in unit or "毫秒" in unit) else val
        if duration <= 0:
            last_idx = end
            continue
        duration = min(max(duration, MIN_PAUSE_DURATION_SECONDS), MAX_PAUSE_DURATION_SECONDS)
        if segments and segments[-1][0] == "pause":
            segments[-1] = ("pause", min(segments[-1][1] + duration, MAX_PAUSE_DURATION_SECONDS))
        else:
            segments.append(("pause", duration))
        last_idx = end
    if last_idx < len(text):
        speech = text[last_idx:].strip()
        if speech:
            segments.append(("speech", speech))
    return segments


_EMOJI_CHARACTERS = (
    r"\U0001F1E6-\U0001F1FF\U0001F300-\U0001F64F\U0001F680-\U0001F6FF\U0001F7E0-\U0001F7EB\U0001F7F0"
    r"\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF\U0001F004\U0001F0CF\U0001F18E\U0001F191-\U0001F19A"
    r"\U0001F201\U0001F21A\U0001F22F\U0001F232-\U0001F236\U0001F238-\U0001F23A\U0001F250\U0001F251"
    r"\u231A\u231B\u23E9-\u23EC\u23F0\u23F3\u25FD\u25FE\u2614\u2615\u2648-\u2653\u267F\u2693\u26A1"
    r"\u26AA\u26AB\u26BD\u26BE\u26C4\u26C5\u26CE\u26D4\u26EA\u26F2\u26F3\u26F5\u26FA\u26FD\u2705"
    r"\u270A\u270B\u2728\u274C\u274E\u2753-\u2755\u2757\u2795-\u2797\u27B0\u27BF\u2B1B\u2B1C\u2B50\u2B55"
)
_EMOJI = (
    rf"(?:[{_EMOJI_CHARACTERS}]|(?:[^\w\s#*]|\u2139)\uFE0F|[\u2600-\u27BF](?=[\u200D\U0001F3FB-\U0001F3FF]))"
    rf"(?:[{_EMOJI_CHARACTERS}\uFE0E\uFE0F\U000E0020-\U000E007F]|\u200D[^\w\s]\uFE0F?)*"
)
_EMOJI_PATTERN = re.compile(rf"([ \t]?)(?:{_EMOJI})+(?:[ \t]+(?:{_EMOJI})+)*([ \t]?)")
_EMOJI_KEYCAP_PATTERN = re.compile(r"([0-9#*])\uFE0F?\u20E3")
_OPENING_MARKS = "([{«¡¿（「『【《"
_CLOSING_MARKS = ".,!?;:)]}”’»…，。！？；：、）」』】》"
_QUOTE_MARKS = "\"'„“‚‘"
_QUOTE_MARK_PATTERN = re.compile(r"[\n\"„“‚‘]|(?<!\w)'(?!(?i:s|t|m|d|ll|re|ve)\b)|'(?!\w)")
_CLOSING_QUOTE = {'"': '"', "'": "'", "„": "“", "‚": "‘"}
_CHINESE_OR_JAPANESE = re.compile(r"[\u2E80-\u312F\u3190-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF\U00020000-\U0003FFFF]")


def _replace_keycap(match: re.Match) -> str:
    following = match.string[match.end() : match.end() + 1]
    if following.isalnum() and not _CHINESE_OR_JAPANESE.match(following):
        return match.group(1) + " "
    return match.group(1)


def _find_opening_quotes(text: str) -> set[int]:
    opening, awaited = set(), set()
    for match in _QUOTE_MARK_PATTERN.finditer(text):
        mark, idx = match.group(), match.start()
        if mark == "\n":
            awaited.clear()
        elif mark in awaited:
            awaited.remove(mark)
        elif mark == "'" and text[idx - 1 : idx].isalnum():
            continue
        else:
            opening.add(idx)
            if mark in _CLOSING_QUOTE:
                awaited.add(_CLOSING_QUOTE[mark])
    return opening


def _replace_emoji(match: re.Match, opening_quotes: set[int]) -> str:
    text = match.string
    previous = text[match.start() - 1] if match.start() else "\n"
    following = text[match.end()] if match.end() < len(text) else "\n"
    space_before, space_after = match.groups()
    if space_before and space_after:
        return space_after
    after_opening = previous.isspace() or previous in _OPENING_MARKS or match.start() - 1 in opening_quotes
    before_closing = (
        following.isspace()
        or following in _CLOSING_MARKS
        or (following in _QUOTE_MARKS and match.end() not in opening_quotes)
    )
    if space_before:
        return "" if before_closing else space_before
    if space_after:
        return "" if after_opening else space_after
    if after_opening or before_closing or _CHINESE_OR_JAPANESE.search(previous + following):
        return ""
    return " "


def remove_emoji(text: str) -> str:
    if not text:
        return ""
    text = _EMOJI_KEYCAP_PATTERN.sub(_replace_keycap, text)
    opening_quotes = _find_opening_quotes(text)
    return _EMOJI_PATTERN.sub(lambda m: _replace_emoji(m, opening_quotes), text)


def normalize_script_for_subtitle_matching(video_script: str) -> str:
    video_script = remove_emoji(remove_pause_tags(video_script or "")).replace("_", "")
    cleaned = [line.strip() for line in video_script.splitlines() if not (line.strip() and not re.sub(r"[_\W]+", "", line.strip()))]
    return "\n".join(cleaned).strip()


def md5(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def parse_extension(filename):
    return Path(filename).suffix.lower().lstrip(".")
