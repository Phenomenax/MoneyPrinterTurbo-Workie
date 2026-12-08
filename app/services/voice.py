"""Voice synthesis (Edge TTS + no-voice silent audio) and subtitle timing alignment."""

from __future__ import annotations

import asyncio
import inspect
import itertools
import math
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unicodedata
import wave
from html import unescape
from typing import Any, Union

from loguru import logger

from app.config import config
from app.utils import utils
from app.utils.subtitle_reader import moviepy_subtitles
from app.utils.subtitle_writer import staged_subtitle_file

NO_VOICE_NAME = "no-voice"
_NO_VOICE_ALIASES = frozenset({NO_VOICE_NAME, "none", "mute", "silent"})
_DEFAULT_EDGE_TTS_TIMEOUT_SECONDS = 30.0
_DEFAULT_TTS_FFMPEG_TIMEOUT_SECONDS = 180.0
_ARABIC_DIACRITICS = re.compile("[\u0610-\u061A\u064B-\u065F\u0670\u0640\u06D6-\u06ED]")


def _edge_tts():
    import edge_tts

    return edge_tts


def mktimestamp(time_unit: float) -> str:
    hour = math.floor(time_unit / 10**7 / 3600)
    minute = math.floor((time_unit / 10**7 / 60) % 60)
    seconds = (time_unit / 10**7) % 60
    return f"{hour:02d}:{minute:02d}:{seconds:06.3f}"


def parse_voice_name(name: str) -> str:
    name = str(name or "").strip()
    if is_no_voice(name):
        return NO_VOICE_NAME
    if name.endswith(("-Female", "-Male")):
        return name.rsplit("-", 1)[0]
    return name


def is_no_voice(voice_name: str | None) -> bool:
    return str(voice_name or "").strip().lower() in _NO_VOICE_ALIASES


def is_azure_v1_voice(voice_name: str | None) -> bool:
    name = str(voice_name or "").strip()
    return bool(name) and not is_no_voice(name)


def estimate_no_voice_duration(text: str) -> float:
    normalized_text = (text or "").strip()
    if not normalized_text:
        return 3.0
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", normalized_text))
    ascii_words = re.findall(r"[A-Za-z0-9]+", normalized_text)
    words = len(ascii_words)
    ascii_word_chars = sum(len(word) for word in ascii_words)
    other_chars = sum(
        1 for char in normalized_text if unicodedata.category(char).startswith(("L", "N"))
    )
    other_chars = max(other_chars - cjk_chars - ascii_word_chars, 0)
    sentence_count = max(len(utils.split_string_by_punctuations(normalized_text)), 1)
    return max(
        3.0,
        cjk_chars / 4.2 + words / 2.7 + other_chars / 4.0 + max(sentence_count - 1, 0) * 0.35,
    )


def ensure_file_path_exists(file_path: str) -> None:
    dir_path = os.path.dirname(file_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)


def _run_tts_ffmpeg(command: list[str], stage: str):
    raw_timeout = config.app.get("ffmpeg_tts_timeout_seconds", _DEFAULT_TTS_FFMPEG_TIMEOUT_SECONDS)
    try:
        timeout = float(raw_timeout)
    except (TypeError, ValueError) as exc:
        raise ValueError("ffmpeg_tts_timeout_seconds must be positive") from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("ffmpeg_tts_timeout_seconds must be positive")
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        logger.error(f"FFmpeg {stage} timed out after {timeout:g} seconds")
    except OSError as exc:
        logger.error(f"failed to start FFmpeg {stage}: {exc}")
    return None


def _publish_tts_ffmpeg_output(command: list[str], output_file: str, stage: str) -> bool:
    output_dir = os.path.dirname(output_file) or "."
    with tempfile.TemporaryDirectory(prefix=".mpt-tts-audio-", dir=output_dir) as publish_temp:
        staged_output = os.path.join(
            publish_temp, f"narration{os.path.splitext(output_file)[1] or '.mp3'}"
        )
        result = _run_tts_ffmpeg([*command, staged_output], stage)
        if result is None or result.returncode != 0:
            if result is not None:
                logger.error(f"FFmpeg {stage} failed: {(result.stderr or result.stdout or '').strip()}")
            return False
        if not os.path.exists(staged_output) or os.path.getsize(staged_output) == 0:
            return False
        try:
            os.replace(staged_output, output_file)
        except OSError as exc:
            logger.error(f"failed to publish {stage} audio: {exc}")
            return False
        return True


def generate_silent_audio(duration_seconds: float, output_file: str) -> bool:
    ensure_file_path_exists(output_file)
    duration_seconds = max(float(duration_seconds or 0), utils.MIN_PAUSE_DURATION_SECONDS)
    if output_file.lower().endswith(".wav"):
        sample_rate = 24000
        num_samples = int(round(duration_seconds * sample_rate))
        with wave.open(output_file, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(b"\x00\x00" * num_samples)
        return os.path.exists(output_file) and os.path.getsize(output_file) > 0

    command = [
        utils.get_ffmpeg_binary(),
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=44100:cl=mono",
        "-t",
        f"{duration_seconds:.3f}",
        "-codec:a",
        "libmp3lame",
        "-q:a",
        "4",
    ]
    return _publish_tts_ffmpeg_output(command, output_file, "silent narration encode")


def apply_audio_volume(audio_file: str, output_file: str, volume: float) -> bool:
    if not math.isfinite(volume) or volume < 0:
        raise ValueError("audio export volume must be finite and nonnegative")
    ensure_file_path_exists(output_file)
    command = [
        utils.get_ffmpeg_binary(),
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        audio_file,
        "-vn",
        "-af",
        f"volume={volume}",
        "-codec:a",
        "libmp3lame",
        "-q:a",
        "4",
    ]
    return _publish_tts_ffmpeg_output(command, output_file, "audio export volume")


def _concat_audio_files(audio_files: list[str], output_file: str) -> bool:
    if not audio_files:
        return False
    ensure_file_path_exists(output_file)
    if len(audio_files) == 1:
        if audio_files[0] != output_file:
            shutil.copyfile(audio_files[0], output_file)
        return True

    target_sample_rate = 24000
    ffmpeg_binary = utils.get_ffmpeg_binary()
    with tempfile.TemporaryDirectory() as concat_temp:
        temp_combined_wav = os.path.join(concat_temp, "combined_master.wav")
        combined_frames = 0
        with wave.open(temp_combined_wav, "wb") as combined_wave:
            combined_wave.setnchannels(1)
            combined_wave.setsampwidth(2)
            combined_wave.setframerate(target_sample_rate)

            def append_pcm(reader):
                nonlocal combined_frames
                chunk_frames = 0
                while chunk := reader.readframes(8192):
                    if len(chunk) % 2:
                        raise ValueError("incomplete PCM sample in narration chunk")
                    combined_wave.writeframesraw(chunk)
                    chunk_frames += len(chunk) // 2
                if not chunk_frames or chunk_frames != reader.getnframes():
                    raise ValueError("empty or truncated narration chunk")
                combined_frames += chunk_frames

            for idx, f in enumerate(audio_files):
                if not os.path.exists(f) or os.path.getsize(f) == 0:
                    return False
                is_valid_pcm_wav = False
                if f.lower().endswith(".wav"):
                    try:
                        with wave.open(f, "rb") as wf:
                            if (
                                wf.getframerate() == target_sample_rate
                                and wf.getnchannels() == 1
                                and wf.getsampwidth() == 2
                            ):
                                is_valid_pcm_wav = True
                                append_pcm(wf)
                    except Exception:
                        if is_valid_pcm_wav:
                            return False
                        is_valid_pcm_wav = False
                if not is_valid_pcm_wav:
                    pcm_wav = os.path.join(concat_temp, f"chunk_{idx}.wav")
                    res = _run_tts_ffmpeg(
                        [
                            ffmpeg_binary,
                            "-nostdin",
                            "-v",
                            "error",
                            "-y",
                            "-i",
                            f,
                            "-vn",
                            "-ac",
                            "1",
                            "-ar",
                            str(target_sample_rate),
                            "-codec:a",
                            "pcm_s16le",
                            pcm_wav,
                        ],
                        "pause audio decode",
                    )
                    if res is None or res.returncode != 0 or not os.path.exists(pcm_wav):
                        return False
                    try:
                        with wave.open(pcm_wav, "rb") as wf:
                            append_pcm(wf)
                    except Exception:
                        return False

        if not combined_frames:
            return False
        if output_file.lower().endswith(".wav"):
            shutil.copyfile(temp_combined_wav, output_file)
            return True
        return _publish_tts_ffmpeg_output(
            [
                ffmpeg_binary,
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                temp_combined_wav,
                "-codec:a",
                "libmp3lame",
                "-q:a",
                "4",
            ],
            output_file,
            "pause audio encode",
        )


def convert_rate_to_percent(rate: float) -> str:
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 1.0
    if not math.isfinite(rate) or rate <= 0:
        rate = 1.0
    percent = round((rate - 1.0) * 100)
    return f"+{percent}%" if percent >= 0 else f"{percent}%"


def ensure_legacy_submaker_fields(sub_maker):
    if not hasattr(sub_maker, "subs"):
        sub_maker.subs = []
    if not hasattr(sub_maker, "offset"):
        sub_maker.offset = []
    return sub_maker


def populate_legacy_submaker_with_full_text(sub_maker, text: str, audio_duration_seconds: float):
    sub_maker = ensure_legacy_submaker_fields(sub_maker)
    sub_maker.subs = []
    sub_maker.offset = []
    normalized = utils.normalize_script_for_subtitle_matching(text or "").strip()
    if not normalized:
        return sub_maker
    audio_duration_100ns = max(int(audio_duration_seconds * 10000000), 1)
    sentences = utils.split_string_by_punctuations(normalized) or [normalized]
    total_chars = sum(len(s) for s in sentences)
    if total_chars <= 0:
        sub_maker.subs.append(normalized)
        sub_maker.offset.append((0, audio_duration_100ns))
        return sub_maker
    current_offset = 0
    for index, sentence in enumerate(sentences):
        cleaned = sentence.strip()
        if not cleaned:
            continue
        if index == len(sentences) - 1:
            end_offset = audio_duration_100ns
        else:
            dur = max(int(audio_duration_100ns * (len(cleaned) / total_chars)), 1)
            end_offset = min(current_offset + dur, audio_duration_100ns)
        sub_maker.subs.append(cleaned)
        sub_maker.offset.append((current_offset, end_offset))
        current_offset = end_offset
    return sub_maker


def get_edge_tts_timeout_seconds() -> Union[float, None]:
    raw_timeout = config.app.get("edge_tts_timeout", _DEFAULT_EDGE_TTS_TIMEOUT_SECONDS)
    try:
        timeout_seconds = float(raw_timeout)
    except (TypeError, ValueError):
        timeout_seconds = _DEFAULT_EDGE_TTS_TIMEOUT_SECONDS
    return timeout_seconds if timeout_seconds > 0 else None


def create_edge_tts_communicate(text: str, voice_name: str, rate_str: str):
    edge_tts = _edge_tts()
    kwargs: dict[str, Any] = {"rate": rate_str}
    if "boundary" in inspect.signature(edge_tts.Communicate).parameters:
        kwargs["boundary"] = "WordBoundary"
    return edge_tts.Communicate(text, voice_name, **kwargs)


def _stream_edge_tts_sync_with_timeout(communicate, on_chunk, timeout_seconds: float) -> None:
    stream_queue: queue.Queue = queue.Queue(maxsize=1)
    stopped = threading.Event()
    item_taken = asyncio.Event()
    producer_loop = None
    producer_task = None

    async def _put_async(item):
        while not stopped.is_set():
            item_taken.clear()
            try:
                stream_queue.put_nowait(item)
                return True
            except queue.Full:
                try:
                    await asyncio.wait_for(item_taken.wait(), timeout=0.05)
                except TimeoutError:
                    pass
        return False

    async def _produce_async():
        if stopped.is_set():
            return
        stream = communicate.stream()
        try:
            async for chunk in stream:
                if not await _put_async(("chunk", chunk)):
                    return
            await _put_async(("done", None))
        except Exception as error:
            await _put_async(("error", error))
        finally:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                await aclose()

    def _produce():
        nonlocal producer_loop, producer_task
        if callable(getattr(communicate, "stream", None)):
            producer_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(producer_loop)
            producer_task = producer_loop.create_task(_produce_async())
            if stopped.is_set():
                producer_task.cancel()
            try:
                producer_loop.run_until_complete(producer_task)
            except asyncio.CancelledError:
                pass
            finally:
                producer_loop.run_until_complete(producer_loop.shutdown_asyncgens())
                producer_loop.close()
            return
        try:
            for chunk in communicate.stream_sync():
                while not stopped.is_set():
                    try:
                        stream_queue.put(("chunk", chunk), timeout=0.05)
                        break
                    except queue.Full:
                        continue
            stream_queue.put(("done", None))
        except Exception as error:
            stream_queue.put(("error", error))

    threading.Thread(target=_produce, daemon=True).start()
    deadline = time.monotonic() + timeout_seconds
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"edge_tts stream timed out after {timeout_seconds:g}s")
            try:
                item_type, payload = stream_queue.get(timeout=min(0.5, remaining))
            except queue.Empty:
                continue
            if producer_loop is not None:
                try:
                    producer_loop.call_soon_threadsafe(item_taken.set)
                except RuntimeError:
                    pass
            if item_type == "chunk":
                on_chunk(payload)
            elif item_type == "error":
                raise payload
            elif item_type == "done":
                return
    finally:
        stopped.set()
        if producer_loop is not None and producer_task is not None:
            try:
                producer_loop.call_soon_threadsafe(producer_task.cancel)
            except RuntimeError:
                pass


def stream_edge_tts_chunks(communicate, on_chunk, timeout_seconds: Union[float, None] = None) -> None:
    if hasattr(communicate, "stream_sync"):
        if timeout_seconds:
            _stream_edge_tts_sync_with_timeout(communicate, on_chunk, timeout_seconds)
            return
        for chunk in communicate.stream_sync():
            on_chunk(chunk)
        return
    loop = asyncio.new_event_loop()
    try:
        async def _consume():
            async for chunk in communicate.stream():
                on_chunk(chunk)

        coro = _consume()
        loop.run_until_complete(asyncio.wait_for(coro, timeout=timeout_seconds) if timeout_seconds else coro)
    finally:
        loop.close()


def azure_tts_v1(text: str, voice_name: str, voice_rate: float, voice_file: str):
    edge_tts = _edge_tts()
    voice_name = parse_voice_name(voice_name)
    text = text.strip()
    rate_str = convert_rate_to_percent(voice_rate)
    for i in range(3):
        temp_path = None
        try:
            logger.info(f"start, voice name: {voice_name}, try: {i + 1}")
            ensure_file_path_exists(voice_file)
            communicate = create_edge_tts_communicate(text, voice_name, rate_str)
            sub_maker = edge_tts.SubMaker()
            timeout_seconds = get_edge_tts_timeout_seconds()
            descriptor, temp_path = tempfile.mkstemp(
                prefix=".edge-tts-",
                suffix=os.path.splitext(voice_file)[1] or ".mp3",
                dir=os.path.dirname(os.path.abspath(voice_file)),
            )
            with os.fdopen(descriptor, "wb") as file:
                def _handle_chunk(chunk):
                    if chunk["type"] == "audio":
                        file.write(chunk["data"])
                    elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                        sub_maker.feed(chunk)

                stream_edge_tts_chunks(communicate, _handle_chunk, timeout_seconds=timeout_seconds)
            if os.path.getsize(temp_path) == 0 or not sub_maker.get_srt():
                continue
            os.replace(temp_path, voice_file)
            temp_path = None
            return sub_maker
        except Exception as exc:
            logger.error(f"failed, error: {exc}")
        finally:
            if temp_path is not None:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
    return None


def _single_tts(text: str, voice_name: str, voice_rate: float, voice_file: str, voice_volume: float = 1.0):
    _ = voice_volume
    if is_no_voice(voice_name):
        duration_seconds = estimate_no_voice_duration(text)
        if not generate_silent_audio(duration_seconds, voice_file):
            return None
        sub_maker = ensure_legacy_submaker_fields(_edge_tts().SubMaker())
        return populate_legacy_submaker_with_full_text(sub_maker, text, duration_seconds)
    return azure_tts_v1(text, voice_name, voice_rate, voice_file)


def tts(
    text: str,
    voice_name: str,
    voice_rate: float,
    voice_file: str,
    voice_volume: float = 1.0,
    **_extra,
):
    narration = utils.remove_emoji(text)
    if narration != text and not narration.strip():
        return None
    clean_text = utils.remove_pause_tags(narration)
    return _single_tts(clean_text, voice_name, voice_rate, voice_file, voice_volume)


def _format_text(text: str) -> str:
    text = utils.remove_pause_tags(text or "")
    for ch in "[](){}":
        text = text.replace(ch, " ")
    return utils.normalize_script_for_subtitle_matching(text)


def _normalize_arabic(text: str) -> str:
    text = _ARABIC_DIACRITICS.sub("", text)
    for src, dst in (("أإآٱ", "ا"), ("ىئ", "ي"), ("ة", "ه"), ("ؤ", "و")):
        for ch in src:
            text = text.replace(ch, dst)
    return text


def _match_script_line(script_lines: list[str], current_text: str, sub_index: int) -> str:
    if len(script_lines) <= sub_index:
        return ""
    target_line = script_lines[sub_index]
    comp_target = unicodedata.normalize("NFC", target_line)
    comp_current = unicodedata.normalize("NFC", current_text)
    if comp_current == comp_target:
        return target_line.strip()
    if re.sub(r"[_\W]+", "", comp_current) == re.sub(r"[_\W]+", "", comp_target):
        return target_line.strip()
    cur_ar = re.sub(r"[_\W]+", "", _normalize_arabic(comp_current))
    tgt_ar = re.sub(r"[_\W]+", "", _normalize_arabic(comp_target))
    if cur_ar and cur_ar == tgt_ar:
        return target_line.strip()
    return ""


def _write_subtitle_items(sub_items: list[str], subtitle_file: str) -> bool:
    try:
        ensure_file_path_exists(subtitle_file)
        with staged_subtitle_file(subtitle_file) as staged:
            with open(staged, "w", encoding="utf-8") as file:
                file.write("\n".join(sub_items) + "\n")
            sbs = moviepy_subtitles(staged)
            if not sbs:
                raise ValueError("subtitle output contains no cues")
            os.replace(staged, subtitle_file)
        return True
    except Exception as exc:
        logger.error(f"failed, error: {exc}")
        return False


def _format_srt_item(idx: int, start_time: float, end_time: float, sub_text: str) -> str:
    return (
        f"{idx}\n"
        f"{mktimestamp(start_time).replace('.', ',')} --> {mktimestamp(end_time).replace('.', ',')}\n"
        f"{sub_text}\n"
    )


def _join_lines_split_inside_words(text: str, script_lines: list[str], words: list[str]) -> list[str]:
    def comparable(val: str) -> str:
        return re.sub(r"[_\W]+", "", unicodedata.normalize("NFC", val))

    word_texts = [comparable(unescape(w)) for w in words]
    line_texts = [comparable(line) for line in script_lines]
    if "".join(word_texts) != "".join(line_texts):
        return script_lines
    word_ends = set(itertools.accumulate(map(len, word_texts)))
    line_ends = itertools.accumulate(map(len, line_texts))
    joined, start, pos = [], None, 0
    for line, line_end in zip(script_lines, line_ends):
        line_start = text.find(line, pos)
        pos = line_start + len(line)
        if start is None:
            start = line_start
        if line_end in word_ends:
            joined.append(text[start:pos])
            start = None
    return joined


def create_subtitle(sub_maker, text: str, subtitle_file: str, word_level: bool = False):
    text = _format_text(text)
    try:
        has_cues = bool(getattr(sub_maker, "cues", None))
        if word_level:
            items: list[str] = []
            if has_cues:
                for cue in sub_maker.cues:
                    t = unescape(cue.content).strip()
                    if t:
                        items.append(
                            _format_srt_item(
                                len(items) + 1,
                                int(cue.start.total_seconds() * 10000000),
                                int(cue.end.total_seconds() * 10000000),
                                t,
                            )
                        )
            else:
                for (st, et), sub in zip(getattr(sub_maker, "offset", []), getattr(sub_maker, "subs", [])):
                    t = unescape(sub).strip()
                    if t:
                        items.append(_format_srt_item(len(items) + 1, st, et, t))
            if items:
                _write_subtitle_items(items, subtitle_file)
                return

        script_lines = [
            line
            for line in utils.split_string_by_punctuations(text)
            if re.sub(r"[_\W]+", "", line)
        ]
        items = []
        sub_index = 0
        if has_cues:
            script_lines = _join_lines_split_inside_words(
                text, script_lines, [c.content for c in sub_maker.cues]
            )
            cur_text, cur_start = "", None
            for cue in sub_maker.cues:
                if cur_start is None:
                    cur_start = int(cue.start.total_seconds() * 10000000)
                cur_end = int(cue.end.total_seconds() * 10000000)
                cur_text += unescape(cue.content)
                matched = _match_script_line(script_lines, cur_text, sub_index)
                if matched:
                    sub_index += 1
                    items.append(_format_srt_item(sub_index, cur_start, cur_end, matched))
                    cur_text, cur_start = "", None
        else:
            script_lines = _join_lines_split_inside_words(
                text, script_lines, getattr(sub_maker, "subs", [])
            )
            cur_text, cur_start = "", -1.0
            for (st, et), sub in zip(getattr(sub_maker, "offset", []), getattr(sub_maker, "subs", [])):
                if cur_start < 0:
                    cur_start = st
                cur_text += unescape(sub)
                matched = _match_script_line(script_lines, cur_text, sub_index)
                if matched:
                    sub_index += 1
                    items.append(_format_srt_item(sub_index, cur_start, et, matched))
                    cur_text, cur_start = "", -1.0

        if len(items) == len(script_lines) and items:
            _write_subtitle_items(items, subtitle_file)
    except Exception as exc:
        logger.error(f"failed, error: {exc}")


def _get_audio_duration_from_submaker(sub_maker) -> float:
    if getattr(sub_maker, "duration", 0) > 0:
        return float(sub_maker.duration)
    if getattr(sub_maker, "cues", None):
        return sub_maker.cues[-1].end.total_seconds()
    offsets = getattr(sub_maker, "offset", [])
    return (offsets[-1][1] / 10000000) if offsets else 0.0


def _get_audio_duration_from_file(audio_file: str) -> float:
    if not os.path.exists(audio_file):
        return 0.0
    if audio_file.lower().endswith(".wav"):
        try:
            with wave.open(audio_file, "rb") as wf:
                rate = wf.getframerate()
                if rate > 0:
                    return wf.getnframes() / float(rate)
        except Exception:
            pass
    try:
        import av

        with av.open(audio_file) as container:
            if container.streams.audio:
                stream = container.streams.audio[0]
                if stream.duration and stream.time_base:
                    val = float(stream.duration * stream.time_base)
                    if math.isfinite(val) and val > 0:
                        return val
            if container.duration:
                val = float(container.duration / av.time_base)
                if math.isfinite(val) and val > 0:
                    return val
            total = 0.0
            for frame in container.decode(audio=0):
                if frame.samples and frame.sample_rate:
                    total += frame.samples / frame.sample_rate
            return total
    except Exception as exc:
        logger.error(f"Failed to get audio duration from file: {exc}")
        return 0.0


def get_audio_duration(target) -> float:
    if isinstance(target, str):
        return _get_audio_duration_from_file(target)
    if hasattr(target, "get_srt") or hasattr(target, "cues") or hasattr(target, "offset"):
        return _get_audio_duration_from_submaker(target)
    return 0.0
