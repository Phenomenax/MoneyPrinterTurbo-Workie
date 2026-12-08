#!/usr/bin/env python3
"""Cross-platform installation and video generation for the MoneyPrinterTurbo Skill."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ARCHIVE_URL = (
    "https://github.com/Phenomenax/MoneyPrinterTurbo-Workie/archive/refs/heads/main.zip"
)
DEFAULT_ROOT = Path.home() / "MoneyPrinterTurbo"
ENV_VIDEO_SOURCES = ("wan3", "volcengine_seedance")
VIDEO_RUN_CONFIG_PATH = Path("app") / "services" / "video_run_config.py"
REQUIRED_VIDEO_RUN_CONFIG_API = 1
VIDEO_CONFIG_OPTION = "--video-config-from-env"
DEFAULT_VOICE_NAME = "zh-CN-XiaoxiaoNeural-Female"
DEFAULT_UV_LOCK_TIMEOUT = "1200"
NEEDS_INPUT_EXIT_CODE = 10
SUPPORTED_SOURCES = {
    "wan3",
    "volcengine_seedance",
    "local",
}
VOLCENGINE_ARK_API_KEY_URL = (
    "https://console.volcengine.com/ark/region:ark+cn-beijing/apikey"
)

RECOMMENDED_LLM_PROVIDERS = {
    "moonshot": (
        "Kimi / Moonshot AI",
        "https://platform.kimi.com?track_id=track-6eec1e56a4494e52adcaebbcbbefce59&aff=moneyprinterturbo",
    ),
    "openai": ("OpenAI", "https://platform.openai.com/api-keys"),
    "gemini": ("Google Gemini", "https://aistudio.google.com/app/apikey"),
    "deepseek": ("DeepSeek", "https://platform.deepseek.com/api_keys"),
    "volcengine": (
        "ByteDance VolcEngine Ark / Doubao",
        "https://www.volcengine.com/activity/ai618?utm_source=MoneyPrinterTurbo",
    ),
    "minimax": ("MiniMax", "https://platform.minimax.io/"),
    "mimo": (
        "Xiaomi MiMo",
        "https://platform.xiaomimimo.com/docs/zh-CN/quick-start/first-api-call",
    ),
}
KEYLESS_LLM_PROVIDERS = {"ollama"}
CUSTOM_OPENAI_PROVIDER = "oneapi"
ADDITIONAL_REUSABLE_PROVIDERS = (CUSTOM_OPENAI_PROVIDER,)


class SkillError(RuntimeError):
    """An actionable Skill error that can be reported without a traceback."""

    def __init__(self, message: str, *, stage: str | None = None):
        super().__init__(message)
        self.stage = stage


def safe_feedback_text(value: object) -> str:
    text = str(value or "")
    text = re.sub(r"(https?://[^\s?]+)\?[^\s]+", r"\1?[redacted]", text)
    text = re.sub(r"(?i)(bearer\s+)[\w.~+/=-]+", r"\1[redacted]", text)
    text = re.sub(
        r"""(?i)(["']?[\w-]*(?:api[_-]?key|token|secret|password|authorization)[\w-]*["']?\s*[:=]\s*)(?:"[^"]*"|'[^']*'|[^\s,;}]+)""",
        r"\1[redacted]",
        text,
    )
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{10,}", "[redacted]", text)
    return text[:1000]


def emit_feedback(status: str, message: str, *, stage: str) -> None:
    payload = {
        "schema_version": 1,
        "status": status,
        "is_error": status == "failed",
        "message": safe_feedback_text(message),
        "execution": {"kind": "moneyprinterturbo", "stage": stage},
    }
    if status == "failed":
        payload["error"] = {"code": "mpt_failed", "safe_to_resubmit": False}
    print("MPT_FEEDBACK=" + json.dumps(payload, ensure_ascii=False), flush=True)


def log(message: str) -> None:
    print(f"[MoneyPrinterTurbo] {message}", file=sys.stderr, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install MoneyPrinterTurbo and generate a final video from a topic."
    )
    parser.add_argument("--subject", required=True, help="video topic")
    parser.add_argument(
        "--root", type=Path, default=DEFAULT_ROOT,
        help=f"MoneyPrinterTurbo installation directory (default: {DEFAULT_ROOT})",
    )
    parser.add_argument(
        "cli_args", nargs=argparse.REMAINDER,
        help="additional MoneyPrinterTurbo CLI arguments placed after --",
    )
    args = parser.parse_args(argv)
    args.subject = args.subject.strip()
    if not args.subject:
        parser.error("--subject cannot be empty")
    if args.cli_args and args.cli_args[0] == "--":
        args.cli_args = args.cli_args[1:]
    return args


def _safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    destination = destination.resolve()
    for member in archive.infolist():
        target = (destination / member.filename).resolve()
        if target != destination and destination not in target.parents:
            raise SkillError(f"project archive contains an unsafe path: {member.filename}")
    archive.extractall(destination)


def ensure_project(root: Path) -> None:
    root = root.expanduser().resolve()
    if (root / "cli.py").is_file() and (root / "config.example.toml").is_file():
        log(f"using existing project: {root}")
        return
    if root.exists() and any(root.iterdir()):
        raise SkillError(f"installation directory exists but is not a valid project: {root}")

    root.parent.mkdir(parents=True, exist_ok=True)
    log(f"first-time installation: downloading MoneyPrinterTurbo to {root}")
    with tempfile.TemporaryDirectory(prefix="mpt-install-") as temp_dir_value:
        temp_dir = Path(temp_dir_value)
        archive_path = temp_dir / "MoneyPrinterTurbo.zip"
        request = urllib.request.Request(
            PROJECT_ARCHIVE_URL, headers={"User-Agent": "MoneyPrinterTurbo-Agent-Skill"},
        )
        with urllib.request.urlopen(request, timeout=120) as response, archive_path.open("wb") as archive_file:
            shutil.copyfileobj(response, archive_file)
        with zipfile.ZipFile(archive_path) as archive:
            _safe_extract(archive, temp_dir)
        candidates = [p for p in temp_dir.iterdir() if p.is_dir() and (p / "cli.py").is_file()]
        if len(candidates) != 1:
            raise SkillError("download completed but no valid MoneyPrinterTurbo project was found")
        if root.exists():
            root.rmdir()
        shutil.move(str(candidates[0]), str(root))
    log("project download completed")


def ensure_config(root: Path, *, add_wan3_fields: bool = True) -> Path:
    config_path = root / "config.toml"
    if not config_path.exists():
        shutil.copy2(root / "config.example.toml", config_path)
        log(f"created configuration file: {config_path}")
    if not add_wan3_fields:
        return config_path
    text = config_path.read_text(encoding="utf-8")
    original = text
    for key, value in {
        "wan3_api_key": "",
        "wan3_base_url": "",
        "wan3_model_name": "wan3.0-video",
    }.items():
        text = _insert_app_config_value(text, key, value)
    if text != original:
        config_path.write_text(text, encoding="utf-8")
    return config_path


def _insert_app_config_value(text: str, key: str, value: object) -> str:
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise SkillError("configuration is not valid TOML") from exc
    settings = document.get("app", document)
    if not isinstance(settings, dict):
        raise SkillError("configuration app settings must be a TOML table")
    if key in settings:
        return text
    encoded = json.dumps(value, ensure_ascii=False)
    app_header = re.search(r"(?m)^\[app\][ \t]*(?:#.*)?$", text)
    if app_header:
        end = text.find("\n", app_header.end())
        if end < 0:
            return text + f"\n{key} = {encoded}\n"
        return text[: end + 1] + f"{key} = {encoded}\n" + text[end + 1 :]
    return f"{key} = {encoded}\n" + text


def _plain_config_value(text: str, key: str) -> str:
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise SkillError("configuration is not valid TOML") from exc
    settings = document.get("app", document)
    if not isinstance(settings, dict):
        raise SkillError("configuration app settings must be a TOML table")
    value = settings.get(key, "")
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _replace_config_value(text: str, key: str, value: object) -> str:
    pattern = re.compile(rf"(?m)^({re.escape(key)}\s*=\s*).*$")
    app_header = re.search(r"(?m)^\[app\][ \t]*(?:#.*)?$", text)
    start = app_header.end() if app_header else 0
    next_table = re.search(r"(?m)^\s*\[", text[start:])
    end = start + next_table.start() if next_table else len(text)
    match = pattern.search(text, start, end)
    if match is None:
        raise SkillError(f"configuration field not found in config.toml: {key}")
    value_start = match.start() + len(match.group(1))
    value_end = match.end()
    while True:
        try:
            tomllib.loads("replacement = " + text[value_start:value_end])
            break
        except tomllib.TOMLDecodeError as exc:
            next_line = text.find("\n", value_end + 1)
            if value_end == len(text):
                raise SkillError("configuration field is not valid TOML") from exc
            value_end = len(text) if next_line < 0 else next_line
    return text[:value_start] + json.dumps(value, ensure_ascii=False) + text[value_end:]


def _has_configured_value(value: str) -> bool:
    if not value:
        return False
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return bool(value.strip())
    if isinstance(parsed, list):
        return any(str(item).strip() for item in parsed)
    return bool(str(parsed).strip())


def apply_environment_config(config_path: Path, *, include_video: bool = True) -> None:
    provider = os.environ.get("MPT_LLM_PROVIDER", "").strip().lower()
    if provider == "openai_compatible":
        provider = CUSTOM_OPENAI_PROVIDER
    llm_key = os.environ.get("MPT_LLM_API_KEY", "").strip()
    base_url = os.environ.get("MPT_LLM_BASE_URL", "").strip()
    model_name = os.environ.get("MPT_LLM_MODEL_NAME", "").strip()
    seedance_key = os.environ.get("MPT_VOLCENGINE_ARK_API_KEY", "").strip() if include_video else ""
    wan3_values = (
        {
            "wan3_api_key": (
                os.environ.get("MPT_WAN3_API_KEY", "").strip()
                or os.environ.get("DASHSCOPE_API_KEY", "").strip()
            ),
            "wan3_base_url": os.environ.get("MPT_WAN3_BASE_URL", "").strip(),
            "wan3_model_name": os.environ.get("MPT_WAN3_MODEL_NAME", "").strip(),
        }
        if include_video
        else {}
    )
    if not any((provider, llm_key, base_url, model_name, seedance_key, *wan3_values.values())):
        return

    text = config_path.read_text(encoding="utf-8")
    current_provider = (_plain_config_value(text, "llm_provider") or "moonshot").lower()
    provider = provider or current_provider
    changes: list[str] = []
    if os.environ.get("MPT_LLM_PROVIDER", "").strip():
        text = _replace_config_value(text, "llm_provider", provider)
        changes.append("llm_provider")
    for env_val, field in (
        (llm_key, f"{provider}_api_key"),
        (base_url, f"{provider}_base_url"),
        (model_name, f"{provider}_model_name"),
    ):
        if env_val:
            text = _replace_config_value(text, field, env_val)
            changes.append(field)
    if seedance_key:
        text = _replace_config_value(text, "volcengine_seedance_api_key", seedance_key)
        changes.append("volcengine_seedance_api_key")
    for field, value in wan3_values.items():
        if value:
            text = _insert_app_config_value(text, field, value)
            text = _replace_config_value(text, field, value)
            changes.append(field)
    config_path.write_text(text, encoding="utf-8")
    log("updated configuration fields: " + ", ".join(changes))


def _provider_is_ready(text: str, provider: str) -> bool:
    if provider in KEYLESS_LLM_PROVIDERS:
        return True
    if not _has_configured_value(_plain_config_value(text, f"{provider}_api_key")):
        return False
    if provider == CUSTOM_OPENAI_PROVIDER:
        return all(
            _has_configured_value(_plain_config_value(text, f"{provider}_{suffix}"))
            for suffix in ("base_url", "model_name")
        )
    return True


def reuse_existing_llm_provider(config_path: Path) -> str:
    text = config_path.read_text(encoding="utf-8")
    current_provider = (_plain_config_value(text, "llm_provider") or "moonshot").lower()
    if _provider_is_ready(text, current_provider):
        return current_provider
    for provider in (*RECOMMENDED_LLM_PROVIDERS, *ADDITIONAL_REUSABLE_PROVIDERS):
        if _provider_is_ready(text, provider):
            text = _replace_config_value(text, "llm_provider", provider)
            config_path.write_text(text, encoding="utf-8")
            log(f"reusing configured LLM provider: {provider}")
            return provider
    return current_provider


def selected_video_source(cli_args: list[str]) -> str:
    source = ""
    for index, item in enumerate(cli_args):
        if item == "--video-source" and index + 1 < len(cli_args):
            source = cli_args[index + 1].strip().lower()
        elif item.startswith("--video-source="):
            source = item.split("=", 1)[1].strip().lower()
    return source


def has_cli_option(cli_args: list[str], option: str) -> bool:
    return any(item == option or item.startswith(f"{option}=") for item in cli_args)


def cli_option_value(cli_args: list[str], option: str) -> str:
    value = ""
    for index, item in enumerate(cli_args):
        if item == option:
            if index + 1 >= len(cli_args) or cli_args[index + 1].startswith("--"):
                raise SkillError(f"{option} requires a value")
            value = cli_args[index + 1]
        elif item.startswith(f"{option}="):
            value = item.split("=", 1)[1]
    return value


def prepare_storyboard(cli_args: list[str]) -> list[str]:
    if not has_cli_option(cli_args, "--storyboard"):
        return cli_args
    value = cli_option_value(cli_args, "--storyboard")
    path = Path(value).expanduser().resolve()
    if not value.strip() or not path.is_file():
        raise SkillError(f"storyboard file does not exist: {path}")
    result = list(cli_args)
    for index, item in enumerate(result):
        if item == "--storyboard":
            result[index + 1] = str(path)
        elif item.startswith("--storyboard="):
            result[index] = f"--storyboard={path}"
    return result


def needs_text_llm(cli_args: list[str]) -> bool:
    if has_cli_option(cli_args, "--storyboard"):
        return False
    script = cli_option_value(cli_args, "--video-script").strip()
    terms = cli_option_value(cli_args, "--video-terms").strip()
    return not script or (selected_video_source(cli_args) != "local" and not terms)


def uses_environment_video(cli_args: list[str]) -> bool:
    return selected_video_source(cli_args) in ("", *ENV_VIDEO_SOURCES)


def load_video_run_config(root: Path):
    path = root / VIDEO_RUN_CONFIG_PATH
    name = "_mpt_video_run_config_" + hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise SkillError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
    version = getattr(module, "VIDEO_RUN_CONFIG_API_VERSION", None)
    if type(version) is not int or version < REQUIRED_VIDEO_RUN_CONFIG_API:
        raise SkillError(f"unsupported video configuration API in {path}")
    return module


def verify_project_capabilities(root: Path, cli_args: list[str]):
    environment_video = uses_environment_video(cli_args)
    storyboard = has_cli_option(cli_args, "--storyboard")
    if not environment_video and not storyboard:
        return None
    required = ["--storyboard"] if storyboard else []
    if environment_video:
        required.append(VIDEO_CONFIG_OPTION)
    module = None
    try:
        tree = ast.parse((root / "cli.py").read_text(encoding="utf-8-sig"))
        sources = next(
            ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_CLI_VIDEO_SOURCES" for t in node.targets)
        )
        options = {
            item.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            for item in node.args
            if isinstance(item, ast.Constant)
        }
        needed_sources = set(ENV_VIDEO_SOURCES) if environment_video else {selected_video_source(cli_args)}
        supported = needed_sources <= set(sources) and set(required) <= options
        if supported and environment_video:
            module = load_video_run_config(root)
    except (OSError, SyntaxError, ValueError, TypeError, StopIteration, ImportError, SkillError):
        supported = False
    if not supported:
        needed = list(required)
        if environment_video:
            needed.append(f"{VIDEO_RUN_CONFIG_PATH.as_posix()} API {REQUIRED_VIDEO_RUN_CONFIG_API}")
        raise SkillError(
            f"MoneyPrinterTurbo at {root} does not support the required capabilities ({', '.join(needed)})."
        )
    return module


def select_environment_video(module, environment: dict[str, str], cli_args: list[str]):
    resolved = module.resolve_video_run_config(environment, selected_video_source(cli_args) or None)
    if isinstance(resolved, module.VideoInputRequired):
        return cli_args, environment, resolved
    result = [item for item in cli_args if item != VIDEO_CONFIG_OPTION]
    if not has_cli_option(result, "--video-source"):
        result = ["--video-source", resolved.source, *result]
    result.append(VIDEO_CONFIG_OPTION)
    if resolved.source == "volcengine_seedance" and not has_cli_option(result, "--confirm-seedance-charge"):
        result.append("--confirm-seedance-charge")
    log(f"video provider: {resolved.display_name}; model: {resolved.model}")
    return result, resolved.child_environment(environment), None


def missing_config(config_path: Path, cli_args: list[str]) -> tuple[str, list[str]]:
    text = config_path.read_text(encoding="utf-8")
    provider = (_plain_config_value(text, "llm_provider") or "moonshot").lower()
    missing: list[str] = []
    require_llm = needs_text_llm(cli_args)
    if require_llm and provider not in KEYLESS_LLM_PROVIDERS and not _has_configured_value(
        _plain_config_value(text, f"{provider}_api_key")
    ):
        missing.append(f"{provider}_api_key")
    if require_llm and provider == CUSTOM_OPENAI_PROVIDER:
        for suffix in ("base_url", "model_name"):
            field = f"{provider}_{suffix}"
            if not _has_configured_value(_plain_config_value(text, field)):
                missing.append(field)

    source = selected_video_source(cli_args)
    if uses_environment_video(cli_args):
        return provider, missing
    if source not in SUPPORTED_SOURCES:
        raise SkillError(f"unsupported video source: {source}")
    if source == "local" and not has_cli_option(cli_args, "--video-materials"):
        raise SkillError("Local video source requires --video-materials pointing to video files")
    return provider, missing


def report_missing_config(provider: str, missing: list[str]) -> int:
    print("MPT_NEEDS_INPUT")
    print(f"LLM_PROVIDER={provider}")
    for field in missing:
        print(f"MISSING={field}")
    if any(field.endswith("_api_key") and field not in {"volcengine_seedance_api_key", "wan3_api_key"} for field in missing):
        print("LLM_PROVIDER_OPTIONS_BEGIN")
        for provider_id, (label, url) in RECOMMENDED_LLM_PROVIDERS.items():
            print(f"LLM_PROVIDER_OPTION={provider_id}|{label}|{url}")
        print("LLM_PROVIDER_OPTION=oneapi|Other OpenAI-compatible provider|requires an API key, API base URL, and model name")
        print("LLM_PROVIDER_OPTIONS_END")
    if any(field.startswith(f"{CUSTOM_OPENAI_PROVIDER}_") for field in missing):
        print("OPENAI_COMPATIBLE_REQUIRED=API key, API base URL, model name")
    if any(field.startswith("wan3_") for field in missing):
        print("WAN3_API_KEY_ENV=MPT_WAN3_API_KEY (or DASHSCOPE_API_KEY)")
        print("WAN3_BASE_URL_ENV=MPT_WAN3_BASE_URL")
    if "volcengine_seedance_api_key" in missing:
        print(f"VOLCENGINE_ARK_API_KEY_URL={VOLCENGINE_ARK_API_KEY_URL}")
        print("VOLCENGINE_ARK_API_KEY_ENV=MPT_VOLCENGINE_ARK_API_KEY")
    if "confirm_seedance_charge" in missing:
        print("SEEDANCE_CHARGE_CONFIRMATION_REQUIRED=--confirm-seedance-charge")
    print("Request only the listed values, set the environment variables, and rerun the same command.")
    return NEEDS_INPUT_EXIT_CODE


def report_video_input(required) -> int:
    print("MPT_NEEDS_INPUT")
    for line in required.lines():
        print(line)
    print(
        "Choose a listed provider or set the listed environment variables for this helper process, "
        "then rerun the same storyboard. Do not paste secrets into chat."
    )
    return NEEDS_INPUT_EXIT_CODE


def result_manifest_path(root: Path) -> Path:
    return root / ".agent-logs" / "moneyprinterturbo-video" / "latest-result.json"


def write_result_manifest(root: Path, payload: dict[str, object]) -> Path:
    result_path = result_manifest_path(root)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    data = {"updated_at": datetime.now(timezone.utc).isoformat(), **payload}
    unique_suffix = str(uuid.uuid4()).replace("-", "")
    temp_path = result_path.with_name(f".{result_path.name}.{os.getpid()}.{unique_suffix}.tmp")
    temp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(result_path)
    return result_path.resolve()


def run_checked(command: list[str], *, cwd: Path) -> None:
    log("installing or verifying project dependencies with uv")
    sync_env = os.environ.copy()
    sync_env.setdefault("UV_LOCK_TIMEOUT", DEFAULT_UV_LOCK_TIMEOUT)
    result = subprocess.run(
        command, cwd=cwd, env=sync_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", check=False,
    )
    if result.returncode != 0:
        output_tail = (result.stdout or "").splitlines()[-30:]
        if output_tail:
            print("\n".join(output_tail), file=sys.stderr)
        output = (result.stdout or "").lower()
        if "lock" in output and ("timeout" in output or "timed out" in output):
            print(
                "uv timed out waiting for a cache lock. Wait for other uv installs to finish, "
                "then retry. If needed, increase UV_LOCK_TIMEOUT (requires uv 0.9.4 or newer).",
                file=sys.stderr,
            )
        raise SkillError(f"dependency installation failed with exit code {result.returncode}")


def generate_video(
    root: Path,
    subject: str,
    cli_args: list[str],
    env: dict[str, str] | None = None,
) -> tuple[list[Path], Path, Path, Path]:
    uv = shutil.which("uv")
    if not uv:
        raise SkillError("uv was not found; reopen the terminal or add uv to PATH")
    run_checked([uv, "sync", "--frozen"], cwd=root)

    task_id = str(uuid.uuid4())
    task_dir = root / "storage" / "tasks" / task_id
    log_dir = root / ".agent-logs" / "moneyprinterturbo-video"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"run-{task_id}.log"
    base_manifest = {
        "subject": subject,
        "task_id": task_id,
        "task_dir": str(task_dir.resolve()),
        "log_file": str(log_path.resolve()),
        "video_files": [],
    }
    write_result_manifest(root, {"status": "running", **base_manifest})

    voice_args = [] if has_cli_option(cli_args, "--voice-name") else ["--voice-name", DEFAULT_VOICE_NAME]
    command = [
        uv, "run", "python", "cli.py", *cli_args,
        "--video-subject", subject, "--task-id", task_id, *voice_args, "--stop-at", "video",
    ]
    log(f"starting video generation, task ID: {task_id}")
    log(f"full generation log: {log_path}")
    child_env = os.environ.copy() if env is None else dict(env)
    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            result = subprocess.run(
                command, cwd=root, env=child_env, stdout=subprocess.PIPE, stderr=log_file,
                text=True, encoding="utf-8", errors="replace", check=False,
            )
    except OSError as exc:
        error = f"video generation could not start: {exc}; log: {log_path}"
        write_result_manifest(root, {"status": "failed", **base_manifest, "error": error})
        raise SkillError(error) from exc

    cli_result = {}
    stdout = getattr(result, "stdout", "") or ""
    if stdout:
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write("\n" + stdout)
        for line in reversed(stdout.splitlines()):
            try:
                candidate = json.loads(line)
            except ValueError:
                continue
            if isinstance(candidate, dict) and candidate.get("task_id") == task_id and isinstance(candidate.get("result"), dict):
                cli_result = candidate["result"]
                break

    if result.returncode != 0 or cli_result.get("failed_stage"):
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        if tail:
            print(safe_feedback_text("\n".join(tail)), file=sys.stderr)
        error = str(cli_result.get("error") or f"video generation failed with exit code {result.returncode}; log: {log_path}")
        failure_stage = str(cli_result.get("failed_stage") or "generation")
        write_result_manifest(root, {"status": "failed", **base_manifest, "error": error})
        raise SkillError(safe_feedback_text(error), stage=failure_stage)

    videos = sorted(p.resolve() for p in task_dir.glob("final-*.mp4") if p.is_file() and p.stat().st_size > 0)
    if not videos:
        error = f"generation completed without a valid final MP4; log: {log_path}"
        write_result_manifest(root, {"status": "failed", **base_manifest, "error": error})
        raise SkillError(error)
    result_path = write_result_manifest(root, {"status": "completed", **base_manifest, "video_files": [str(v) for v in videos]})
    return videos, task_dir.resolve(), log_path.resolve(), result_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cli_args = list(args.cli_args)
    if (
        not has_cli_option(cli_args, "--match-materials-to-script")
        and not has_cli_option(cli_args, "--no-match-materials-to-script")
    ):
        cli_args.append("--match-materials-to-script")
    environment = os.environ.copy()
    child_env = environment
    root = args.root.expanduser().resolve()
    stage = "input_paths"
    try:
        cli_args = prepare_storyboard(cli_args)
        stage = "project"
        ensure_project(root)
        module = verify_project_capabilities(root, cli_args)
        stage = "configuration"
        config_path = ensure_config(root, add_wan3_fields=not uses_environment_video(cli_args))
        if uses_environment_video(cli_args):
            if module is None:
                raise SkillError("video configuration module was not loaded")
            cli_args, child_env, required = select_environment_video(module, environment, cli_args)
            if required is not None:
                emit_feedback("needs_input", "Video provider configuration is required", stage="configuration")
                write_result_manifest(
                    root,
                    {
                        "status": "needs_input",
                        "subject": args.subject,
                        "input_reason": required.reason,
                        "missing": list(required.missing),
                        "invalid": list(required.invalid),
                        "options": list(required.options),
                    },
                )
                return report_video_input(required)
        apply_environment_config(config_path, include_video=not uses_environment_video(cli_args))
        if needs_text_llm(cli_args):
            reuse_existing_llm_provider(config_path)
        provider, missing = missing_config(config_path, cli_args)
        if missing:
            emit_feedback("needs_input", "Missing configuration: " + ", ".join(missing), stage="configuration")
            write_result_manifest(root, {"status": "needs_input", "subject": args.subject, "missing": missing})
            return report_missing_config(provider, missing)
        stage = "generation"
        videos, task_dir, log_path, result_path = generate_video(root, args.subject, cli_args, env=child_env)
    except Exception as exc:
        failure_stage = getattr(exc, "stage", None) or stage
        emit_feedback("failed", str(exc), stage=failure_stage)
        print(f"MPT_ERROR_STAGE={failure_stage}", file=sys.stderr)
        print(f"MPT_ERROR={safe_feedback_text(exc)}", file=sys.stderr)
        return 1

    print("MPT_RESULT")
    for video in videos:
        print(f"VIDEO_FILE={video}")
    print(f"TASK_DIR={task_dir}")
    print(f"LOG_FILE={log_path}")
    print(f"RESULT_FILE={result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
