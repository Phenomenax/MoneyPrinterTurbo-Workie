import copy
import errno
import json
import os
import shutil
import socket
import tempfile
import threading
import tomllib
from contextlib import contextmanager

from loguru import logger

from app import __version__, paths

root_dir = str(paths.runtime_root())
config_file = f"{root_dir}/config.toml"
_config_save_lock = threading.RLock()
_diagnostics_update_lock = threading.Lock()
_pending_config_lock = threading.RLock()
_pending_config_updates = {}
_pending_config_save_requested = False
_pending_config_flush_scheduled = False
_MISSING = object()
_DELETE = object()
_UTF8_BOM = "\ufeff"


class _SynchronizedConfig(dict):
    """Dict subclass whose mutating operations serialize on _config_save_lock."""

    def __setitem__(self, key, value):
        current = super().get(key, _MISSING)
        if current is not _MISSING and current == value:
            return
        with _config_save_lock:
            super().__setitem__(key, value)

    def __delitem__(self, key):
        with _config_save_lock:
            super().__delitem__(key)

    def clear(self):
        if not self:
            return
        with _config_save_lock:
            super().clear()

    def pop(self, key, default=_MISSING):
        if key not in self:
            if default is _MISSING:
                raise KeyError(key)
            return default
        with _config_save_lock:
            return super().pop(key) if default is _MISSING else super().pop(key, default)

    def setdefault(self, key, default=None):
        current = super().get(key, _MISSING)
        if current is not _MISSING:
            return current
        with _config_save_lock:
            return super().setdefault(key, default)

    def update(self, *args, **kwargs):
        changes = dict(*args, **kwargs)
        if all(
            (current := dict.get(self, key, _MISSING)) is not _MISSING and current == value
            for key, value in changes.items()
        ):
            return
        with _config_save_lock:
            super().update(changes)


def update_config_values_nonblocking(config_section, changes):
    with _pending_config_lock:
        for key, value in changes.items():
            _pending_config_updates[(id(config_section), key)] = (
                config_section,
                key,
                copy.deepcopy(value),
            )

    if not _config_save_lock.acquire(blocking=False):
        _schedule_deferred_config_flush()
        return False
    try:
        _apply_pending_config_updates_locked()
        return all(config_section.get(key, _MISSING) == value for key, value in changes.items())
    finally:
        _config_save_lock.release()


def update_logging_options(level, log_requests):
    from app.utils.logging_utils import get_logging_options, set_logging_options

    with _diagnostics_update_lock:
        set_logging_options(level, log_requests)
        level, log_requests = get_logging_options()
        return update_config_values_nonblocking(
            diagnostics, {"log_level": level, "log_requests": log_requests}
        )


def _apply_pending_config_updates_locked():
    with _pending_config_lock:
        updates = list(_pending_config_updates.values())
        _pending_config_updates.clear()
        for config_section, key, value in updates:
            if value is _DELETE:
                config_section.pop(key, None)
            else:
                config_section[key] = value
    return bool(updates)


def _flush_pending_config_locked(*, suppress_save_errors):
    global _pending_config_save_requested

    updates_applied = _apply_pending_config_updates_locked()
    with _pending_config_lock:
        save_requested = _pending_config_save_requested
        _pending_config_save_requested = False

    if not updates_applied and not save_requested:
        return True

    try:
        save_config()
        return True
    except Exception as exc:
        with _pending_config_lock:
            _pending_config_save_requested = True
        if not suppress_save_errors:
            raise
        logger.exception(f"failed to save deferred runtime config: {exc}")
        return False


def _run_deferred_config_flush():
    global _pending_config_flush_scheduled

    while True:
        with _config_save_lock:
            flush_succeeded = _flush_pending_config_locked(suppress_save_errors=True)
        with _pending_config_lock:
            has_pending_work = bool(_pending_config_updates or _pending_config_save_requested)
            if not flush_succeeded or not has_pending_work:
                _pending_config_flush_scheduled = False
                return


def _schedule_deferred_config_flush():
    global _pending_config_flush_scheduled

    with _pending_config_lock:
        if _pending_config_flush_scheduled:
            return
        _pending_config_flush_scheduled = True
    try:
        threading.Thread(target=_run_deferred_config_flush, name="mpt-config-flush", daemon=True).start()
    except Exception:
        with _pending_config_lock:
            _pending_config_flush_scheduled = False
        raise


def try_save_config():
    global _pending_config_save_requested

    with _pending_config_lock:
        _pending_config_save_requested = True

    if not _config_save_lock.acquire(blocking=False):
        _schedule_deferred_config_flush()
        return False
    try:
        return _flush_pending_config_locked(suppress_save_errors=False)
    finally:
        _config_save_lock.release()


@contextmanager
def runtime_config_lock():
    with _config_save_lock:
        _flush_pending_config_locked(suppress_save_errors=True)
        try:
            yield
        finally:
            _flush_pending_config_locked(suppress_save_errors=True)


def _load_toml_config(config_path: str):
    try:
        with open(config_path, mode="r", encoding="utf-8-sig") as fp:
            content = fp.read().lstrip(_UTF8_BOM)
        return tomllib.loads(content)
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        logger.error(f"config file is not valid TOML: path={config_path}, error={type(exc).__name__}: {exc}")
        raise


def _initialize_config_from_example(example_file):
    fd, temp_path = tempfile.mkstemp(
        prefix=".config-init-", suffix=".toml.tmp",
        dir=os.path.dirname(os.path.abspath(config_file)),
    )
    try:
        with os.fdopen(fd, "wb") as destination, open(example_file, "rb") as source:
            shutil.copyfileobj(source, destination)
            destination.flush()
            os.fsync(destination.fileno())
        try:
            if os.name == "nt":
                os.rename(temp_path, config_file)
            else:
                os.link(temp_path, config_file)
        except FileExistsError:
            return False
        except OSError as exc:
            raise OSError(
                exc.errno,
                "cannot safely initialize config.toml; copy config.example.toml to config.toml first",
            ) from exc
        return True
    finally:
        try:
            os.unlink(temp_path)
        except FileNotFoundError:
            pass


def load_config():
    os.makedirs(root_dir, mode=0o700, exist_ok=True)
    if os.path.isdir(config_file):
        try:
            os.rmdir(config_file)
        except FileNotFoundError:
            pass
        except OSError as exc:
            if not (isinstance(exc, NotADirectoryError) and os.path.isfile(config_file)):
                raise IsADirectoryError(f"{config_file} is a directory and cannot be used as the config file") from exc

    if not os.path.isfile(config_file):
        example_file = f"{root_dir}/config.example.toml"
        if not os.path.isfile(example_file):
            example_file = str(paths.config_template())
        if os.path.isfile(example_file) and _initialize_config_from_example(example_file):
            logger.info("copy config.example.toml to config.toml")

    return _load_toml_config(config_file)


def save_config():
    import toml

    class _ConfigTomlEncoder(toml.TomlEncoder):
        def __init__(self):
            super().__init__()
            self.dump_funcs[str] = lambda v: json.dumps(str(v), ensure_ascii=False).replace("\x7f", "\\u007f")

    with _config_save_lock:
        config_to_save = dict(_cfg)
        config_to_save["app"] = dict(app)
        config_to_save["ui"] = dict(ui)
        config_to_save["diagnostics"] = dict(diagnostics)
        serialized = toml.dumps(config_to_save, encoder=_ConfigTomlEncoder())

        try:
            with open(config_file, mode="r", encoding="utf-8") as f:
                if f.read() == serialized:
                    _cfg.clear()
                    _cfg.update(config_to_save)
                    return
        except (OSError, UnicodeError):
            pass

        temp_path = ""
        try:
            fd, temp_path = tempfile.mkstemp(prefix=".config-", suffix=".toml.tmp", dir=root_dir)
            with os.fdopen(fd, mode="w", encoding="utf-8") as f:
                f.write(serialized)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.replace(temp_path, config_file)
            except OSError as exc:
                if exc.errno != errno.EBUSY:
                    raise
                with open(config_file, mode="w", encoding="utf-8") as f:
                    f.write(serialized)
                    f.flush()
                    os.fsync(f.fileno())
            _cfg.clear()
            _cfg.update(config_to_save)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)


_cfg = load_config()
diagnostics = _SynchronizedConfig(_cfg.get("diagnostics", {}))
app = _SynchronizedConfig(_cfg.get("app", {}))
whisper = _cfg.get("whisper", {})
proxy = _cfg.get("proxy", {})
ui = _SynchronizedConfig(_cfg.get("ui", {"hide_log": False}))

hostname = socket.gethostname()
log_level = _cfg.get("log_level", "DEBUG")
listen_host = _cfg.get("listen_host", "0.0.0.0")
listen_port = _cfg.get("listen_port", 8080)
project_name = _cfg.get("project_name", "MoneyPrinterTurbo")
project_version = _cfg.get("project_version", __version__)
reload_debug = False

app["redis_host"] = os.getenv(
    "MPT_APP_REDIS_HOST",
    os.getenv("REDIS_HOST", app.get("redis_host", "localhost")),
)

ffmpeg_path = app.get("ffmpeg_path", "")
if ffmpeg_path:
    ffmpeg_path = os.path.expanduser(os.path.expandvars(ffmpeg_path))
    if os.path.isfile(ffmpeg_path):
        os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg_path

_env_ffmpeg = os.environ.get("IMAGEIO_FFMPEG_EXE")
if _env_ffmpeg:
    os.environ["IMAGEIO_FFMPEG_EXE"] = os.path.expanduser(os.path.expandvars(_env_ffmpeg))
