"""Local faster-whisper per-shot ASR and FFmpeg ASS burn-in for native storyboards."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from loguru import logger

from app.config import config
from app.models import const
from app.models.schema import VideoAspect
from app.services import storyboard_native as native
from app.utils import file_security, utils
from app.utils.subtitle_reader import file_to_subtitles
from app.utils.subtitle_writer import write_subtitle_file

_DEFAULT_FONT_NAME = "STHeitiMedium.ttc"
_DEFAULT_FFMPEG_TIMEOUT_SECONDS = 3600.0
_STRIP_TRAILING_PUNCTUATION = ",.，。、；;:："
_KEEP_TRAILING_PUNCTUATION = "?!？！…"
_SPLIT_PUNCTUATIONS = tuple(const.PUNCTUATIONS)
_NO_START_CHARS = set(",.，。、；;：:?!？！…)]】）》”’")
_SRT_RANGE_RE = re.compile(
    r"^\s*(\d+):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d+):(\d{2}):(\d{2})[,.](\d{3})\s*$"
)
_WHISPER_DOWNLOAD_PATTERNS = (
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
)
_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_HF_MIRROR_ENDPOINT = "https://hf-mirror.com"
_MAX_AUTO_BURN_THREADS = 8
_NATIVE_WHISPER_BEAM_SIZE = 2
_NATIVE_HALLUCINATION_SILENCE_THRESHOLD = 1.5
_MATCH_TOKEN_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]"
    r"|[^\W_\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+"
)
_KNOWN_CJK_HALLUCINATION_PATTERNS = (
    re.compile(r"请不吝点赞"),
    re.compile(r"明镜与点点"),
    re.compile(r"优优独播剧场"),
    re.compile(r"点赞.{0,4}订阅"),
    re.compile(r"订阅.{0,4}转发"),
    re.compile(r"打赏支持"),
    re.compile(r"字幕由.{0,12}(提供|制作|整理)"),
    re.compile(r"中文字幕(志愿者|制作|提供)"),
    re.compile(r"^(感谢|谢谢)(大家|各位)?(收看|观看|聆听|关注)$"),
    re.compile(r"^(请|欢迎)(点赞|订阅|关注)(并|和)?(订阅|关注|转发)?(我的|本)?频道$"),
)
_KNOWN_LATIN_HALLUCINATION_PATTERNS = (
    re.compile(r"\bamara\.org\b"),
    re.compile(r"^(subtitles|captions|transcribed)\s+by\b"),
    re.compile(r"^(thanks?|thank\s+you)\s+(so\s+much\s+)?for\s+(watching|listening)$"),
    re.compile(r"^please\s+(like|subscribe)\b.*\b(subscribe|channel)\b"),
)
_COLLAPSED_WORD_MIN_COUNT = 4
_COLLAPSED_WORD_DURATION_SECONDS = 0.01
_COLLAPSED_WORD_MIN_RATIO = 0.5
_COLLAPSED_UNITS_PER_SECOND = 12.0
_NARRATION_ANCHOR_MIN_OVERLAP = 0.35
_NARRATION_OUTSIDE_MIN_OVERLAP = 0.2
_NARRATION_INSIDE_COVERAGE_THRESHOLD = 0.85


@dataclass(frozen=True)
class SubtitleCue:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class _TranscriptClause:
    start: float
    end: float
    text: str
    words: tuple[object, ...] = ()


def _ffmpeg_timeout_seconds() -> float:
    configured = config.app.get(
        "ffmpeg_concat_timeout_seconds", _DEFAULT_FFMPEG_TIMEOUT_SECONDS
    )
    try:
        value = float(configured)
    except (TypeError, ValueError):
        return _DEFAULT_FFMPEG_TIMEOUT_SECONDS
    if isinstance(configured, bool) or not math.isfinite(value) or value <= 0:
        return _DEFAULT_FFMPEG_TIMEOUT_SECONDS
    return value


def resolve_subtitle_font_path(font_name: str | None) -> Path:
    selected = (font_name or "").strip() or _DEFAULT_FONT_NAME
    try:
        resolved = Path(
            file_security.resolve_path_within_directory(utils.font_dir(), selected)
        )
    except ValueError as exc:
        raise native.NativeStoryboardError(
            f"invalid subtitle font path: {selected}", stage="preflight"
        ) from exc
    if not resolved.is_file():
        raise native.NativeStoryboardError(
            f"subtitle font not found: {selected}", stage="preflight"
        )
    if resolved.suffix.lower() not in {".ttf", ".ttc"}:
        raise native.NativeStoryboardError(
            "subtitle font must use the .ttf or .ttc extension", stage="preflight"
        )
    return resolved


def extract_font_face(font_path: Path) -> tuple[str, bool]:
    try:
        from PIL import ImageFont

        family, style = ImageFont.truetype(str(font_path), 32).getname()
        family = (family or "").strip() or font_path.stem
        is_bold = "bold" in (style or "").lower()
        return family, is_bold
    except Exception:
        return font_path.stem, False


def has_spoken_shots(plans) -> bool:
    return any((getattr(plan, "narration", "") or "").strip() for plan in (plans or ()))


def _resolve_whisper_repo_id(size: str) -> str | None:
    cleaned = (size or "").strip()
    if not cleaned:
        return None
    try:
        from faster_whisper import utils as fw_utils

        models_map = getattr(fw_utils, "_MODELS", {}) or {}
    except Exception:
        models_map = {}
    if cleaned in models_map:
        return str(models_map[cleaned])
    if _HF_REPO_ID_RE.fullmatch(cleaned) and not Path(cleaned).expanduser().exists():
        return cleaned
    return None


def download_whisper_model(model_size: str, target_dir: Path) -> str:
    """Download CTranslate2 Whisper weights into target_dir, with mirror fallback."""
    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        raise RuntimeError(
            "HF_HUB_OFFLINE is enabled; automatic model download is disabled"
        )
    repo_id = _resolve_whisper_repo_id(model_size)
    if not repo_id:
        raise ValueError(
            f"unsupported Whisper model size or missing local path: '{model_size}'"
        )
    import huggingface_hub

    try:
        from faster_whisper.utils import disabled_tqdm
    except Exception:
        disabled_tqdm = None

    configured_endpoint = os.environ.get("HF_ENDPOINT", "").strip()
    endpoints: list[str | None] = (
        [configured_endpoint] if configured_endpoint else [None, _HF_MIRROR_ENDPOINT]
    )
    hf_constants = getattr(huggingface_hub, "constants", None)
    disable_xet_env = os.environ.get("HF_HUB_DISABLE_XET", "").strip().lower()
    force_disable_xet = disable_xet_env not in {"0", "false", "no"}
    previous_disable_xet = (
        getattr(hf_constants, "HF_HUB_DISABLE_XET", None)
        if hf_constants is not None
        else None
    )
    last_error: Exception | None = None
    try:
        if force_disable_xet and hf_constants is not None:
            hf_constants.HF_HUB_DISABLE_XET = True
        for index, endpoint in enumerate(endpoints):
            target_dir.mkdir(parents=True, exist_ok=True)
            source_label = f" via {endpoint}" if endpoint else ""
            logger.info(
                f"downloading CTranslate2 Whisper model '{model_size}' ({repo_id}) "
                f"to {target_dir}{source_label}"
            )
            kwargs: dict[str, object] = {
                "local_dir": str(target_dir),
                "allow_patterns": list(_WHISPER_DOWNLOAD_PATTERNS),
                "local_files_only": False,
            }
            if disabled_tqdm is not None:
                kwargs["tqdm_class"] = disabled_tqdm
            if endpoint is not None:
                kwargs["endpoint"] = endpoint
            try:
                downloaded = Path(huggingface_hub.snapshot_download(repo_id, **kwargs))
            except Exception as exc:
                last_error = exc
                if index + 1 < len(endpoints):
                    next_endpoint = endpoints[index + 1]
                    logger.warning(
                        f"Whisper model download failed ({exc}); retrying via {next_endpoint}"
                    )
                    continue
                raise
            if (downloaded / "model.bin").is_file():
                return str(downloaded)
            if (target_dir / "model.bin").is_file():
                return str(target_dir)
            raise RuntimeError(
                f"downloaded repository '{repo_id}' does not contain CTranslate2 model.bin"
            )
    finally:
        if (
            force_disable_xet
            and hf_constants is not None
            and previous_disable_xet is not None
        ):
            hf_constants.HF_HUB_DISABLE_XET = previous_disable_xet
    assert last_error is not None
    raise last_error


_FFMPEG_LIBASS_CACHE: dict[str, bool] = {}


def _check_ffmpeg_libass_if_present() -> None:
    """Fail at preflight if local ffmpeg exists but lacks the ``ass`` filter (libass)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return
    cached = _FFMPEG_LIBASS_CACHE.get(ffmpeg_bin)
    if cached is None:
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-hide_banner", "-filters"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
            )
            cached = (
                bool(re.search(r"(?m)^\s*[A-Z.]{3}\s+ass\s+", proc.stdout))
                if (proc.returncode == 0 and proc.stdout)
                else True
            )
        except Exception:
            cached = True
        _FFMPEG_LIBASS_CACHE[ffmpeg_bin] = cached
    if not cached:
        raise native.NativeStoryboardError(
            "local ffmpeg was built without libass ('ass' filter unavailable); "
            "install an ffmpeg build with libass or disable subtitles with --no-subtitle-enabled",
            stage="preflight",
        )


def ensure_native_whisper_ready(params=None, plans=None) -> str | None:
    """Fail before paid generation if native post-production subtitles cannot run locally."""
    if params is not None and not getattr(params, "subtitle_enabled", True):
        return None
    if plans is not None and not has_spoken_shots(plans):
        return None
    if params is not None:
        from app.services import video

        try:
            video.validate_subtitle_colors(params)
        except ValueError as exc:
            raise native.NativeStoryboardError(str(exc), stage="preflight") from exc
        resolve_subtitle_font_path(getattr(params, "font_name", None))
        _check_ffmpeg_libass_if_present()
    from app.services import subtitle as subtitle_service

    if subtitle_service.WhisperModel is None:
        raise native.NativeStoryboardError(
            "faster-whisper is not available in MPT; install faster-whisper "
            "or disable subtitles with --no-subtitle-enabled",
            stage="preflight",
        )
    if subtitle_service.model is not None:
        return "loaded"
    local_path = subtitle_service.find_local_model_path(subtitle_service.model_size)
    if not local_path:
        expected_dir = (
            Path(utils.root_dir()) / "models" / f"whisper-{subtitle_service.model_size}"
        )
        expected_dir.parent.mkdir(parents=True, exist_ok=True)
        lock_file = expected_dir.parent / f".whisper-{subtitle_service.model_size}.download.lock"
        try:
            from app.services.wan3_coordinator import file_lock

            with file_lock(lock_file):
                local_path = subtitle_service.find_local_model_path(subtitle_service.model_size)
                if not local_path:
                    local_path = download_whisper_model(
                        subtitle_service.model_size,
                        expected_dir,
                    )
        except Exception as exc:
            raise native.NativeStoryboardError(
                f"local Whisper model '{subtitle_service.model_size}' is missing "
                f"and automatic download failed ({exc}); "
                f"place the CTranslate2 model files (including model.bin) in {expected_dir} "
                "or disable subtitles with --no-subtitle-enabled",
                stage="preflight",
            ) from exc
    return local_path


def _char_units(char: str) -> float:
    if char.isspace():
        return 0.35
    if unicodedata.east_asian_width(char) in {"W", "F"}:
        return 1.0
    if char in ".,:;!?'\"()[]{}-":
        return 0.4
    return 0.55


def _text_units(text: str) -> float:
    return sum(_char_units(char) for char in text)


def _max_line_units(aspect: str, font_size: int) -> float:
    width, _ = VideoAspect(aspect).to_resolution()
    return max(6.0, (width * 0.86) / max(12, int(font_size or 60)))


def _tokenize_for_wrap(text: str) -> list[str]:
    tokens: list[str] = []
    buffer: list[str] = []
    for char in text:
        if char.isspace():
            if buffer:
                tokens.append("".join(buffer))
                buffer = []
            if tokens and not tokens[-1].endswith(" "):
                tokens.append(" ")
        elif unicodedata.east_asian_width(char) in {"W", "F"} or char in _NO_START_CHARS:
            if buffer:
                tokens.append("".join(buffer))
                buffer = []
            tokens.append(char)
        else:
            buffer.append(char)
    if buffer:
        tokens.append("".join(buffer))
    return tokens


def _clean_line(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text.replace("\ufffd", "")).strip()


def wrap_subtitle_text(
    text: str, *, aspect: str = "9:16", font_size: int = 60
) -> str:
    cleaned = _clean_line(text.replace("\r\n", " ").replace("\n", " "))
    if not cleaned:
        return ""
    max_units = _max_line_units(aspect, font_size)
    total_units = _text_units(cleaned)
    if total_units <= max_units:
        return cleaned

    tokens = _tokenize_for_wrap(cleaned)
    if total_units <= max_units * 1.9:
        target = total_units / 2.0
        best_split = None
        best_score = float("inf")
        for index in range(1, len(tokens)):
            next_token = tokens[index]
            if next_token in _NO_START_CHARS:
                continue
            left = _clean_line("".join(tokens[:index]))
            right = _clean_line("".join(tokens[index:]))
            if not left or not right:
                continue
            left_units = _text_units(left)
            right_units = _text_units(right)
            if left_units > max_units or right_units > max_units:
                continue
            score = abs(left_units - target)
            if left[-1] in _STRIP_TRAILING_PUNCTUATION + _KEEP_TRAILING_PUNCTUATION:
                score -= 1.2
            elif next_token == " " or tokens[index - 1] == " ":
                score -= 0.4
            if score < best_score:
                best_score = score
                best_split = (left, right)
        if best_split is not None:
            return f"{best_split[0]}\n{best_split[1]}"

    lines: list[str] = []
    current = ""
    current_units = 0.0
    for token in tokens:
        token_units = _text_units(token)
        if token == " " and not current:
            continue
        if (
            current
            and current_units + token_units > max_units
            and token not in _NO_START_CHARS
        ):
            lines.append(_clean_line(current))
            current = "" if token == " " else token
            current_units = 0.0 if token == " " else token_units
        else:
            current += token
            current_units += token_units
    if current.strip():
        lines.append(_clean_line(current))
    return "\n".join(line for line in lines if line)


def _clean_cue_text(text: str) -> str:
    cleaned = _clean_line(text)
    if not cleaned:
        return ""
    if cleaned[-1] in _KEEP_TRAILING_PUNCTUATION:
        return cleaned
    return cleaned.rstrip(_STRIP_TRAILING_PUNCTUATION).strip()


def _narration_match_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", _clean_line(text)).lower()
    return _MATCH_TOKEN_RE.findall(normalized)


def _narration_overlap_ratio(text: str, narration_tokens: list[str]) -> float:
    cue_tokens = _narration_match_tokens(text)
    if not cue_tokens or not narration_tokens:
        return 0.0
    matcher = SequenceMatcher(None, cue_tokens, narration_tokens, autojunk=False)
    matched_cue_indices: set[int] = set()
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            matched_cue_indices.add(block.a + offset)
    matched = len(matched_cue_indices)
    if matched < len(cue_tokens):
        long_ref_tokens = [tok for tok in narration_tokens if len(tok) >= 4]
        if long_ref_tokens:
            for idx, token in enumerate(cue_tokens):
                if idx in matched_cue_indices or len(token) < 4:
                    continue
                if any(
                    SequenceMatcher(None, token, ref, autojunk=False).ratio() >= 0.75
                    for ref in long_ref_tokens
                ):
                    matched += 1
    return matched / len(cue_tokens)


def _is_known_hallucination_text(text: str) -> bool:
    cleaned = _clean_cue_text(text)
    if not cleaned:
        return False
    normalized = unicodedata.normalize("NFKC", cleaned).lower()
    compact_cjk = re.sub(r"[\s\W_]+", "", normalized)
    if compact_cjk and any(
        pattern.search(compact_cjk) for pattern in _KNOWN_CJK_HALLUCINATION_PATTERNS
    ):
        return True
    compact_latin = re.sub(r"[^\w\s.']+", " ", normalized)
    compact_latin = re.sub(r"\s+", " ", compact_latin).strip()
    if compact_latin and any(
        pattern.search(compact_latin) for pattern in _KNOWN_LATIN_HALLUCINATION_PATTERNS
    ):
        return True
    return False


def _has_collapsed_word_timestamps(words: tuple[object, ...], text: str) -> bool:
    if len(words) < _COLLAPSED_WORD_MIN_COUNT:
        return False
    zero_duration_count = sum(
        1
        for word in words
        if (float(getattr(word, "end", 0.0)) - float(getattr(word, "start", 0.0)))
        <= _COLLAPSED_WORD_DURATION_SECONDS
    )
    if zero_duration_count / len(words) < _COLLAPSED_WORD_MIN_RATIO:
        return False
    span = max(
        0.0,
        float(getattr(words[-1], "end", 0.0)) - float(getattr(words[0], "start", 0.0)),
    )
    if span <= 0.05:
        return True
    return (_text_units(text) / span) >= _COLLAPSED_UNITS_PER_SECOND


def _extract_segment_clauses(segments) -> list[_TranscriptClause]:
    clauses: list[_TranscriptClause] = []

    def emit(
        start_time: float,
        end_time: float,
        text: str,
        clause_words: tuple[object, ...] = (),
    ) -> None:
        cleaned = _clean_cue_text(text)
        if cleaned:
            clauses.append(
                _TranscriptClause(
                    start=float(start_time),
                    end=float(end_time),
                    text=cleaned,
                    words=clause_words,
                )
            )

    for segment in segments:
        words = getattr(segment, "words", None)
        if not words:
            emit(segment.start, segment.end, getattr(segment, "text", ""))
            continue

        clause_start: float | None = None
        clause_end: float = 0.0
        buffer = ""
        clause_words: list[object] = []
        total_words = len(words)
        for word_index, word in enumerate(words):
            token = getattr(word, "word", "") or ""
            if not token:
                continue
            if clause_start is None:
                clause_start = float(word.start)
            clause_end = float(word.end)
            if (
                word_index == total_words - 1
                and getattr(segment, "end", word.end) > word.end
            ):
                clause_end = float(segment.end)
            buffer += token
            clause_words.append(word)
            if token.rstrip().endswith(_SPLIT_PUNCTUATIONS):
                emit(clause_start, clause_end, buffer, tuple(clause_words))
                clause_start = None
                buffer = ""
                clause_words = []
        if buffer.strip() and clause_start is not None:
            emit(clause_start, clause_end, buffer, tuple(clause_words))
    return clauses


def _filter_transcript_clauses(
    clauses: list[_TranscriptClause],
    *,
    narration: str | None = None,
) -> list[_TranscriptClause]:
    if not clauses:
        return []
    narration_tokens = _narration_match_tokens(narration) if narration else []

    survivors: list[tuple[_TranscriptClause, float]] = []
    for clause in clauses:
        overlap = (
            _narration_overlap_ratio(clause.text, narration_tokens)
            if narration_tokens
            else 0.0
        )
        if _is_known_hallucination_text(clause.text) and (
            not narration_tokens or overlap < 0.4
        ):
            logger.warning(
                "dropping Whisper hallucination cue: [{:.2f}s -> {:.2f}s] {!r}",
                clause.start,
                clause.end,
                clause.text,
            )
            continue
        if _has_collapsed_word_timestamps(clause.words, clause.text) and (
            not narration_tokens or overlap < 0.5
        ):
            logger.warning(
                "dropping collapsed-timestamp Whisper hallucination cue: "
                "[{:.2f}s -> {:.2f}s] {!r}",
                clause.start,
                clause.end,
                clause.text,
            )
            continue
        survivors.append((clause, overlap))

    if not narration_tokens or not survivors:
        return [clause for clause, _overlap in survivors]

    matched_indices = [
        idx
        for idx, (_clause, overlap) in enumerate(survivors)
        if overlap >= _NARRATION_ANCHOR_MIN_OVERLAP
    ]
    if not matched_indices:
        return [clause for clause, _overlap in survivors]

    first_matched = matched_indices[0]
    last_matched = matched_indices[-1]
    matched_tokens: list[str] = []
    for idx in matched_indices:
        matched_tokens.extend(_narration_match_tokens(survivors[idx][0].text))
    covered_tokens = sum(
        block.size
        for block in SequenceMatcher(
            None, matched_tokens, narration_tokens, autojunk=False
        ).get_matching_blocks()
    )
    narration_coverage = covered_tokens / len(narration_tokens)

    filtered: list[_TranscriptClause] = []
    for idx, (clause, overlap) in enumerate(survivors):
        if overlap >= _NARRATION_ANCHOR_MIN_OVERLAP:
            filtered.append(clause)
            continue
        is_outside_span = idx < first_matched or idx > last_matched
        if is_outside_span and overlap < _NARRATION_OUTSIDE_MIN_OVERLAP:
            logger.warning(
                "dropping off-script boundary ASR cue: [{:.2f}s -> {:.2f}s] {!r}",
                clause.start,
                clause.end,
                clause.text,
            )
            continue
        if (
            not is_outside_span
            and narration_coverage >= _NARRATION_INSIDE_COVERAGE_THRESHOLD
            and overlap == 0.0
        ):
            logger.warning(
                "dropping stray non-script ASR cue: [{:.2f}s -> {:.2f}s] {!r}",
                clause.start,
                clause.end,
                clause.text,
            )
            continue
        filtered.append(clause)
    return filtered


def _raw_cues_from_segments(
    segments,
    *,
    aspect: str,
    font_size: int,
    word_level: bool,
    narration: str | None = None,
) -> list[tuple[float, float, str]]:
    max_cue_units = _max_line_units(aspect, font_size) * 1.9
    clauses = _filter_transcript_clauses(
        _extract_segment_clauses(segments),
        narration=narration,
    )
    raw_cues: list[tuple[float, float, str]] = []

    def emit(start_time: float, end_time: float, text: str) -> None:
        cleaned = _clean_cue_text(text)
        if cleaned:
            raw_cues.append((float(start_time), float(end_time), cleaned))

    for clause in clauses:
        if not clause.words:
            emit(clause.start, clause.end, clause.text)
            continue
        if word_level:
            for word in clause.words:
                token = _clean_line(getattr(word, "word", "") or "")
                if token:
                    raw_cues.append((float(word.start), float(word.end), token))
            continue

        cue_start: float | None = None
        cue_end: float = 0.0
        buffer = ""
        total_words = len(clause.words)
        for word_index, word in enumerate(clause.words):
            token = getattr(word, "word", "") or ""
            if not token:
                continue
            candidate = buffer + token
            if (
                buffer.strip()
                and _text_units(_clean_line(candidate)) > max_cue_units
                and token.strip() not in _NO_START_CHARS
            ):
                emit(cue_start if cue_start is not None else word.start, cue_end, buffer)
                cue_start = None
                buffer = ""
            if cue_start is None:
                cue_start = float(word.start)
            cue_end = float(word.end)
            if word_index == total_words - 1 and clause.end > word.end:
                cue_end = float(clause.end)
            buffer += token
        if buffer.strip() and cue_start is not None:
            emit(cue_start, cue_end, buffer)
    return raw_cues


def segments_to_cues(
    segments,
    *,
    shot_start: float,
    shot_end: float,
    aspect: str = "9:16",
    font_size: int = 60,
    word_level: bool = False,
    min_start: float = 0.0,
    narration: str | None = None,
) -> list[SubtitleCue]:
    raw_cues = _raw_cues_from_segments(
        segments,
        aspect=aspect,
        font_size=font_size,
        word_level=word_level,
        narration=narration,
    )
    cues: list[SubtitleCue] = []
    cursor = max(shot_start, min_start)
    for local_start, local_end, text in raw_cues:
        abs_start = shot_start + max(0.0, local_start)
        abs_end = shot_start + max(0.0, local_end)
        abs_start = min(max(abs_start, cursor), shot_end)
        abs_end = min(max(abs_end, abs_start), shot_end)
        if abs_end - abs_start < 0.02:
            abs_end = min(shot_end, abs_start + 0.15)
        if abs_end <= abs_start:
            continue
        wrapped = (
            text
            if word_level
            else wrap_subtitle_text(text, aspect=aspect, font_size=font_size)
        )
        if not wrapped:
            continue
        cues.append(SubtitleCue(start=abs_start, end=abs_end, text=wrapped))
        cursor = abs_end
    return cues


def extract_shot_audio(
    video_file: str | Path,
    start_seconds: float,
    duration_seconds: float,
    output_wav: str | Path,
    *,
    shot_index: int | None = None,
    remote_id: str | None = None,
) -> str:
    command = [
        utils.get_ffmpeg_binary(),
        "-y",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, start_seconds):.6f}",
        "-i",
        str(video_file),
        "-t",
        f"{max(0.001, duration_seconds):.6f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=_ffmpeg_timeout_seconds(),
    )
    if completed.returncode != 0 or not Path(output_wav).is_file():
        raise native.NativeStoryboardError(
            "failed to extract shot audio for transcription: "
            + (completed.stderr or "").strip(),
            stage="subtitles",
            shot=shot_index,
            remote_id=remote_id,
        )
    return str(output_wav)


def format_srt(cues: list[SubtitleCue]) -> str:
    blocks = [
        utils.text_to_srt(index, cue.text, cue.start, cue.end).rstrip()
        for index, cue in enumerate(cues, start=1)
    ]
    return "\n\n".join(blocks) + "\n" if blocks else ""


def generate_native_subtitles(
    clean_video: str | Path,
    plans,
    frame_counts: list[int],
    subtitle_path: str | Path,
    *,
    params,
    fps: int = native.FPS,
) -> dict:
    """Extract audio per spoken shot, transcribe with local Whisper, and write subtitle.srt."""
    if len(plans) != len(frame_counts):
        raise native.NativeStoryboardError(
            "shot frame counts do not match storyboard shots", stage="subtitles"
        )
    spoken_plans = [
        (plan, frames)
        for plan, frames in zip(plans, frame_counts, strict=True)
        if (getattr(plan, "narration", "") or "").strip()
    ]
    if not spoken_plans:
        return {"subtitle_path": "", "cue_count": 0}

    aspect = getattr(params, "video_aspect", "9:16") or "9:16"
    font_size = int(getattr(params, "font_size", 60) or 60)
    word_level = getattr(params, "subtitle_display_mode", "sentence") in {"word_by_word", "word"}
    target_path = Path(subtitle_path).resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    asr_total_started = time.monotonic()
    all_cues: list[SubtitleCue] = []
    cursor_frames = 0
    previous_end = 0.0

    with tempfile.TemporaryDirectory(
        prefix="native-asr-", dir=target_path.parent
    ) as temporary:
        for plan, frames in zip(plans, frame_counts, strict=True):
            shot_start = cursor_frames / fps
            shot_duration = frames / fps
            shot_end = (cursor_frames + frames) / fps
            cursor_frames += frames

            narration = (getattr(plan, "narration", "") or "").strip()
            if not narration:
                continue

            shot_asr_started = time.monotonic()
            wav_path = Path(temporary) / f"shot-{plan.index:04d}.wav"
            extract_shot_audio(
                clean_video,
                shot_start,
                shot_duration,
                wav_path,
                shot_index=plan.index,
                remote_id=getattr(plan, "remote_task_id", None),
            )
            from app.services import subtitle as subtitle_service

            try:
                segments, _info = subtitle_service.transcribe_audio(
                    str(wav_path),
                    initial_prompt=narration,
                    beam_size=_NATIVE_WHISPER_BEAM_SIZE,
                    word_timestamps=True,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 300},
                    condition_on_previous_text=False,
                    hallucination_silence_threshold=_NATIVE_HALLUCINATION_SILENCE_THRESHOLD,
                    local_files_only=True,
                )
            except Exception as exc:
                logger.warning(
                    "pipeline timing: stage=subtitles_asr, shot={}, result=failed, elapsed_s={:.3f}",
                    plan.index,
                    time.monotonic() - shot_asr_started,
                )
                raise native.NativeStoryboardError(
                    f"speech transcription failed: {exc}",
                    stage="subtitles",
                    shot=plan.index,
                    remote_id=getattr(plan, "remote_task_id", None),
                ) from exc

            shot_cues = segments_to_cues(
                segments,
                shot_start=shot_start,
                shot_end=shot_end,
                aspect=aspect,
                font_size=font_size,
                word_level=word_level,
                min_start=previous_end,
                narration=narration,
            )
            logger.info(
                "pipeline timing: stage=subtitles_asr, shot={}, cues={}, result=ok, elapsed_s={:.3f}",
                plan.index,
                len(shot_cues),
                time.monotonic() - shot_asr_started,
            )
            if shot_cues:
                all_cues.extend(shot_cues)
                previous_end = shot_cues[-1].end

    if not all_cues:
        raise native.NativeStoryboardError(
            "Whisper recognized no speech cues from spoken shots; "
            "check the generated audio or disable subtitles with --no-subtitle-enabled",
            stage="subtitles",
        )

    srt_content = format_srt(all_cues)
    if not write_subtitle_file(str(target_path), srt_content):
        raise native.NativeStoryboardError(
            "failed to publish native subtitle file", stage="subtitles"
        )
    logger.info(
        "pipeline timing: stage=subtitles, cues={}, result=ok, elapsed_s={:.3f}",
        len(all_cues),
        time.monotonic() - asr_total_started,
    )
    logger.info(
        f"generated native subtitles: cues={len(all_cues)}, path={target_path}"
    )
    return {"subtitle_path": str(target_path), "cue_count": len(all_cues)}


def _parse_srt_time_range(timing: str) -> tuple[float, float] | None:
    matched = _SRT_RANGE_RE.match(timing)
    if not matched:
        return None
    sh, sm, ss, sms, eh, em, es, ems = (int(value) for value in matched.groups())
    start = sh * 3600 + sm * 60 + ss + sms / 1000.0
    end = eh * 3600 + em * 60 + es + ems / 1000.0
    return start, end


def _format_ass_time(seconds: float) -> str:
    total_cs = max(0, int(round(seconds * 100)))
    hours, remainder = divmod(total_cs, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    secs, centiseconds = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"


def hex_to_ass_color(color: str, alpha: int = 0) -> str:
    text = (color or "").strip()
    if len(text) == 7 and text[0] == "#":
        try:
            red, green, blue = int(text[1:3], 16), int(text[3:5], 16), int(text[5:7], 16)
        except ValueError:
            from PIL import ImageColor

            red, green, blue = ImageColor.getrgb(color)
    else:
        from PIL import ImageColor

        red, green, blue = ImageColor.getrgb(color)
    clamped_alpha = max(0, min(255, int(alpha)))
    return f"&H{clamped_alpha:02X}{blue:02X}{green:02X}{red:02X}"


def _escape_ass_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    escaped = (
        normalized.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", r"\N")
    )
    return escaped


def build_ass_content(
    cues: list[SubtitleCue],
    *,
    params,
    width: int,
    height: int,
    font_family: str,
    font_bold: bool,
) -> str:
    font_size = int(getattr(params, "font_size", 60) or 60)
    fore_color = getattr(params, "text_fore_color", None) or "#FFFFFF"
    stroke_color = getattr(params, "stroke_color", None) or "#000000"
    stroke_width = float(
        1.5 if getattr(params, "stroke_width", None) is None else params.stroke_width
    )
    bg_setting = getattr(params, "text_background_color", False)

    primary_ass = hex_to_ass_color(fore_color, alpha=0)
    if bg_setting:
        bg_color = bg_setting if isinstance(bg_setting, str) else "#000000"
        border_style = 3
        outline_ass = hex_to_ass_color(bg_color, alpha=0)
        back_ass = "&HFF000000"
        outline_size = max(8.0, round(font_size * 0.2, 2))
    else:
        border_style = 1
        outline_ass = hex_to_ass_color(stroke_color, alpha=0)
        back_ass = "&H80000000"
        outline_size = max(0.0, stroke_width)

    position = (getattr(params, "subtitle_position", None) or "bottom").strip().lower()
    margin_x = max(20, round(width * 0.06))
    margin_v = max(10, round(height * 0.05))
    override_prefix = ""
    if position == "top":
        alignment = 8
    elif position == "center":
        alignment = 5
        margin_v = 0
    elif position in {"two_thirds_bottom", "two_thirds", "2/3_bottom"}:
        alignment = 5
        margin_v = 0
        pos_y = round(height / 3.0)
        override_prefix = f"{{\\an5\\pos({width // 2},{pos_y})}}"
    elif position == "custom":
        alignment = 5
        margin_v = 0
        raw_pos = getattr(params, "custom_position", None)
        percent = 70.0 if raw_pos is None else float(raw_pos)
        min_y = max(10, font_size // 2 + 10)
        max_y = max(min_y, height - min_y)
        pos_y = max(min_y, min(max_y, round(height * (percent / 100.0))))
        override_prefix = f"{{\\an5\\pos({width // 2},{pos_y})}}"
    else:
        alignment = 2

    bold_flag = -1 if font_bold else 0
    header = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
        "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        (
            f"Style: Default,{font_family},{font_size},{primary_ass},{primary_ass},"
            f"{outline_ass},{back_ass},{bold_flag},0,0,0,100,100,0,0,"
            f"{border_style},{outline_size:g},0,{alignment},{margin_x},{margin_x},{margin_v},1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    events = [
        f"Dialogue: 0,{_format_ass_time(cue.start)},{_format_ass_time(cue.end)},"
        f"Default,,0,0,0,,{override_prefix}{_escape_ass_text(cue.text)}"
        for cue in cues
    ]
    return "\n".join(header + events) + "\n"


def load_srt_cues(subtitle_path: str | Path) -> list[SubtitleCue]:
    cues: list[SubtitleCue] = []
    for _idx, timing, text in file_to_subtitles(str(subtitle_path)):
        parsed = _parse_srt_time_range(timing)
        if parsed is None or not text.strip():
            continue
        cues.append(SubtitleCue(start=parsed[0], end=parsed[1], text=text.strip()))
    return cues


def _resolve_burn_threads(threads: int | None) -> int:
    cpu_count = os.cpu_count() or 2
    auto_threads = max(2, min(cpu_count, _MAX_AUTO_BURN_THREADS))
    if threads is None or threads <= 0:
        return auto_threads
    if threads <= 2 and cpu_count > 2:
        return auto_threads
    return min(int(threads), max(cpu_count, 1))


def _build_burn_video_codec_args(codec: str, burn_threads: int) -> list[str]:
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
    return [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-threads",
        str(burn_threads),
    ]


def burn_native_subtitles(
    clean_video: str | Path,
    subtitle_path: str | Path,
    output_file: str | Path,
    *,
    params,
    aspect: str,
    threads: int = 2,
) -> dict:
    """Render ASS subtitles onto the stitched native video while copying its audio stream."""
    from app.services import video

    cues = load_srt_cues(subtitle_path)
    if not cues:
        raise native.NativeStoryboardError(
            "subtitle file contains no timed cues to burn", stage="subtitles"
        )
    font_path = resolve_subtitle_font_path(getattr(params, "font_name", None))
    font_family, font_bold = extract_font_face(font_path)
    width, height = VideoAspect(aspect).to_resolution()
    ass_content = build_ass_content(
        cues,
        params=params,
        width=width,
        height=height,
        font_family=font_family,
        font_bold=font_bold,
    )

    clean_resolved = Path(clean_video).resolve()
    output_resolved = Path(output_file).resolve()
    output_resolved.parent.mkdir(parents=True, exist_ok=True)
    burn_threads = _resolve_burn_threads(threads)
    primary_codec = video._get_effective_video_codec()
    codec_attempts = [primary_codec]
    if primary_codec != "libx264":
        codec_attempts.append("libx264")

    burn_started = time.monotonic()
    used_codec = primary_codec
    with tempfile.TemporaryDirectory(
        prefix="native-sub-", dir=output_resolved.parent
    ) as temporary:
        temp_dir = Path(temporary)
        fonts_dir = temp_dir / "fonts"
        fonts_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(font_path, fonts_dir / font_path.name)
        ass_file = temp_dir / "sub.ass"
        ass_file.write_text(ass_content, encoding="utf-8-sig")
        staged = temp_dir / "final.mp4"
        last_stderr = ""
        for attempt_index, codec in enumerate(codec_attempts):
            if staged.exists():
                staged.unlink()
            attempt_started = time.monotonic()
            command = [
                utils.get_ffmpeg_binary(),
                "-y",
                "-v",
                "error",
                "-i",
                str(clean_resolved),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-vf",
                "ass=filename=sub.ass:fontsdir=fonts",
                *_build_burn_video_codec_args(codec, burn_threads),
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(staged),
            ]
            try:
                completed = subprocess.run(
                    command,
                    cwd=str(temp_dir),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                    timeout=_ffmpeg_timeout_seconds(),
                )
            except subprocess.TimeoutExpired as exc:
                logger.warning(
                    "pipeline timing: stage=subtitles_burn, codec={}, result=timeout, elapsed_s={:.3f}",
                    codec,
                    time.monotonic() - attempt_started,
                )
                raise native.NativeStoryboardError(
                    "FFmpeg subtitle burn-in timed out", stage="subtitles"
                ) from exc
            if completed.returncode == 0 and staged.is_file():
                used_codec = codec
                if attempt_index > 0:
                    video._disable_runtime_video_codec(primary_codec, last_stderr)
                logger.info(
                    "pipeline timing: stage=subtitles_burn, codec={}, fallback_from={}, "
                    "fallback_reason={}, attempt_s={:.3f}, elapsed_s={:.3f}, result=ok",
                    used_codec,
                    primary_codec if attempt_index > 0 else "none",
                    last_stderr[:200] if attempt_index > 0 else "",
                    time.monotonic() - attempt_started,
                    time.monotonic() - burn_started,
                )
                break
            last_stderr = (completed.stderr or "").strip()
            logger.warning(
                "pipeline timing: stage=subtitles_burn, codec={}, result=failed, elapsed_s={:.3f}",
                codec,
                time.monotonic() - attempt_started,
            )
            if attempt_index + 1 < len(codec_attempts):
                logger.warning(
                    f"subtitle burn-in with {codec} failed ({last_stderr}); retrying with libx264"
                )
                continue
            raise native.NativeStoryboardError(
                "FFmpeg subtitle burn-in failed: " + last_stderr,
                stage="subtitles",
            )
        final_info = native.inspect_clip(staged)
        os.replace(staged, output_resolved)
    return {
        "videos": [str(output_resolved)],
        "output_seconds": final_info["duration"],
    }
