"""Minimal OpenAI-compatible LLM adapter for script and visual prompt generation."""

from __future__ import annotations

import json
import re
from typing import List

from loguru import logger

from app.config import config
from app.utils import utils

_MAX_RETRIES = 3
DEFAULT_SCRIPT_SYSTEM_PROMPT = (
    "You are a video script generator. Generate an engaging narration script "
    "without markdown headings, bullet lists, or stage directions. "
    "Return only the narration text."
)


def _strip_code_fence(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z0-9]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def _extract_embedded_json(text: str, opening: str):
    decoder = json.JSONDecoder()
    for index, character in enumerate(text or ""):
        if character != opening:
            continue
        try:
            value, _end = decoder.raw_decode(text[index:])
            return value
        except json.JSONDecodeError:
            continue
    raise ValueError("response contains no complete JSON value")


def _generate_response(prompt: str, app_config=None) -> str:
    from openai import OpenAI

    cfg = config.app if app_config is None else app_config
    provider = str(cfg.get("llm_provider", "openai") or "openai").strip().lower()
    api_key = str(cfg.get(f"{provider}_api_key", "") or cfg.get("openai_api_key", "") or "").strip()
    base_url = str(cfg.get(f"{provider}_base_url", "") or cfg.get("openai_base_url", "") or "").strip() or None
    model_name = str(cfg.get(f"{provider}_model_name", "") or cfg.get("openai_model_name", "") or "gpt-4o-mini").strip()
    if not api_key and provider != "ollama":
        return f"Error: {provider}_api_key is not configured"
    try:
        client = OpenAI(api_key=api_key or "ollama", base_url=base_url)
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content if response.choices else ""
        return (content or "").strip()
    except Exception as exc:
        return f"Error: {exc}"


def build_script_prompt(
    video_subject: str,
    language: str = "",
    paragraph_number: int = 1,
    video_script_prompt: str = "",
    custom_system_prompt: str = "",
) -> str:
    paragraphs = max(1, min(10, int(paragraph_number or 1)))
    prompt = (custom_system_prompt or DEFAULT_SCRIPT_SYSTEM_PROMPT).strip()
    prompt += f"\n\n# Initialization:\n- video subject: {video_subject}\n- number of paragraphs: {paragraphs}"
    if language:
        prompt += f"\n- language: {language}"
    if video_script_prompt:
        prompt += f"\n\n# Additional User Requirements:\n{video_script_prompt.strip()}"
    return prompt


def generate_script(
    video_subject: str,
    language: str = "",
    paragraph_number: int = 1,
    video_script_prompt: str = "",
    custom_system_prompt: str = "",
    app_config=None,
) -> str:
    prompt = build_script_prompt(
        video_subject=video_subject,
        language=language,
        paragraph_number=paragraph_number,
        video_script_prompt=video_script_prompt,
        custom_system_prompt=custom_system_prompt,
    )
    for _ in range(_MAX_RETRIES):
        response = _generate_response(prompt, app_config=app_config)
        if response.startswith("Error: "):
            logger.error(f"failed to generate script: {response}")
            return ""
        cleaned = re.sub(r"\[.*?\]|\(.*?\)", "", response.replace("*", "")).strip()
        if cleaned:
            return cleaned
    return ""


def generate_terms(
    video_subject: str,
    video_script: str,
    amount: int = 5,
    match_script_order: bool = False,
    app_config=None,
) -> List[str]:
    clean_script = utils.remove_pause_tags(video_script or "").strip()
    order_note = " in chronological script order" if match_script_order else ""
    prompt = (
        f"Generate a JSON array of {amount} concise English video search terms{order_note} "
        f"for subject '{video_subject}'. Return ONLY a JSON array of strings.\nScript:\n{clean_script}"
    )
    for _ in range(_MAX_RETRIES):
        response = _generate_response(prompt, app_config=app_config)
        if response.startswith("Error: "):
            return []
        try:
            parsed = json.loads(_strip_code_fence(response))
        except Exception:
            try:
                parsed = _extract_embedded_json(response, "[")
            except ValueError:
                continue
        if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
            terms = [item.strip() for item in parsed if item.strip()][:amount]
            if terms:
                return terms
    return []


def generate_video_prompts(
    video_subject: str,
    video_script: str,
    amount: int = 5,
    match_script_order: bool = True,
    app_config=None,
) -> List[str]:
    _ = match_script_order
    prompt = (
        f"Create exactly {amount} complete visual scene descriptions for text-to-video generation "
        f"following the narration chronologically. Return ONLY a JSON array of {amount} nonempty strings.\n"
        f"Subject: {video_subject}\nNarration: {utils.remove_pause_tags(video_script or '')}"
    )
    for _ in range(_MAX_RETRIES):
        response = _generate_response(prompt, app_config=app_config)
        if response.startswith("Error: "):
            return []
        try:
            parsed = json.loads(_strip_code_fence(response))
        except Exception:
            try:
                parsed = _extract_embedded_json(response, "[")
            except ValueError:
                continue
        if (
            isinstance(parsed, list)
            and len(parsed) == amount
            and all(isinstance(item, str) and item.strip() for item in parsed)
        ):
            return [item.strip() for item in parsed]
    return []
