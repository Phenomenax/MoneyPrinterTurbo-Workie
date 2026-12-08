import ast
import importlib.util
import io
import json
import os
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


SKILL_SCRIPT = Path(__file__).parent.parent.parent / "docs" / "skill" / "mpt_agent.py"
SPEC = importlib.util.spec_from_file_location("mpt_agent_skill", SKILL_SCRIPT)
mpt_agent = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(mpt_agent)


MINIMAL_CONFIG = """\
llm_provider = "moonshot"
moonshot_api_key = ""
deepseek_api_key = ""
volcengine_seedance_api_key = ""
oneapi_api_key = ""
oneapi_base_url = ""
oneapi_model_name = ""
"""


class TestMptAgentSkill(unittest.TestCase):
    def create_project(self, root: Path) -> None:
        root.mkdir()
        (root / "cli.py").write_text("", encoding="utf-8")
        (root / "config.example.toml").write_text(MINIMAL_CONFIG, encoding="utf-8")

    def test_supported_sources_match_the_cli_video_source_list(self):
        tree = ast.parse((SKILL_SCRIPT.parents[2] / "cli.py").read_text(encoding="utf-8"))
        cli_sources = None
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if any(isinstance(t, ast.Name) and t.id == "_CLI_VIDEO_SOURCES" for t in node.targets):
                cli_sources = set(ast.literal_eval(node.value))
                break

        self.assertIsNotNone(cli_sources)
        self.assertEqual(set(mpt_agent.SUPPORTED_SOURCES), cli_sources)

    def test_repeated_source_options_follow_the_actual_cli_last_value(self):
        import cli

        for last_source in ("local", "wan3"):
            first_source = "wan3" if last_source == "local" else "local"
            for first_equals in (False, True):
                for last_equals in (False, True):
                    with self.subTest(last_source=last_source, first_equals=first_equals, last_equals=last_equals):
                        forwarded = [f"--video-source={first_source}"] if first_equals else ["--video-source", first_source]
                        forwarded += [f"--video-source={last_source}"] if last_equals else ["--video-source", last_source]
                        if last_source == "local":
                            forwarded += ["--video-materials", "./owned.mp4"]
                        actual = cli.parse_args(["--video-subject", "owned topic", *forwarded])
                        parsed = mpt_agent.parse_args(["--subject", "owned topic", "--", *forwarded])
                        self.assertEqual(parsed.cli_args, forwarded)
                        self.assertEqual(mpt_agent.selected_video_source(parsed.cli_args), actual.video_source)

    def test_source_option_default_and_single_value_controls(self):
        import cli

        for forwarded in ([], ["--video-source", "wan3"], ["--video-source=wan3"],
                          ["--video-source", "local", "--video-materials", "./owned.mp4"]):
            with self.subTest(forwarded=forwarded):
                actual = cli.parse_args(["--video-subject", "owned topic", *forwarded])
                explicit = any(item == "--video-source" or str(item).startswith("--video-source=") for item in forwarded)
                if explicit:
                    self.assertEqual(mpt_agent.selected_video_source(forwarded), actual.video_source)
                else:
                    self.assertEqual(mpt_agent.selected_video_source(forwarded), "")
                    self.assertEqual(actual.video_source, "wan3")

    def test_config_reader_uses_app_table_and_hides_invalid_toml(self):
        text = "[other]\nllm_provider = 'moonshot'\n[app]\nllm_provider = 'ollama'\n"
        self.assertEqual(mpt_agent._plain_config_value(text, "llm_provider"), "ollama")
        with self.assertRaises(mpt_agent.SkillError) as error:
            mpt_agent._plain_config_value("[app]\nllm_provider = 'fixture\n", "llm_provider")
        self.assertNotIn("fixture", str(error.exception))
        self.assertIn("TOML", str(error.exception))

    def test_environment_keys_are_written_without_being_logged(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(MINIMAL_CONFIG, encoding="utf-8")
            output = io.StringIO()
            llm_key = "secret-llm-key"
            seedance_key = "secret-ark-key"

            with patch.dict(
                os.environ,
                {
                    "MPT_LLM_PROVIDER": "deepseek",
                    "MPT_LLM_API_KEY": llm_key,
                    "MPT_VOLCENGINE_ARK_API_KEY": seedance_key,
                },
                clear=True,
            ), redirect_stdout(output):
                mpt_agent.apply_environment_config(config_path)

            config = config_path.read_text(encoding="utf-8")
            self.assertIn('llm_provider = "deepseek"', config)
            self.assertIn(f'deepseek_api_key = "{llm_key}"', config)
            self.assertIn(f'volcengine_seedance_api_key = "{seedance_key}"', config)
            self.assertNotIn(llm_key, output.getvalue())
            self.assertNotIn(seedance_key, output.getvalue())

    def test_local_video_source_requires_video_materials(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(
                MINIMAL_CONFIG.replace('moonshot_api_key = ""', 'moonshot_api_key = "configured"'),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(mpt_agent.SkillError, "--video-materials"):
                mpt_agent.missing_config(config_path, ["--video-source", "local"])
            _, missing = mpt_agent.missing_config(config_path, ["--video-source", "local", "--video-materials", "./clips"])
            self.assertEqual(missing, [])

    def test_existing_provider_key_is_reused_without_asking_user(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.toml"
            secret = "already-configured-deepseek-key"
            config_path.write_text(
                MINIMAL_CONFIG.replace('deepseek_api_key = ""', f'deepseek_api_key = "{secret}"'),
                encoding="utf-8",
            )
            output = io.StringIO()
            with redirect_stdout(output):
                provider = mpt_agent.reuse_existing_llm_provider(config_path)
            self.assertEqual(provider, "deepseek")
            self.assertIn('llm_provider = "deepseek"', config_path.read_text(encoding="utf-8"))
            self.assertNotIn(secret, output.getvalue())

    def test_custom_openai_compatible_environment_is_mapped_to_oneapi(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(MINIMAL_CONFIG, encoding="utf-8")
            with patch.dict(
                os.environ,
                {
                    "MPT_LLM_PROVIDER": "openai_compatible",
                    "MPT_LLM_API_KEY": "custom-key",
                    "MPT_LLM_BASE_URL": "https://llm.example.com/v1",
                    "MPT_LLM_MODEL_NAME": "example-model",
                },
                clear=True,
            ):
                mpt_agent.apply_environment_config(config_path)
            config = config_path.read_text(encoding="utf-8")
            self.assertIn('llm_provider = "oneapi"', config)
            self.assertIn('oneapi_api_key = "custom-key"', config)
            self.assertIn('oneapi_base_url = "https://llm.example.com/v1"', config)
            self.assertIn('oneapi_model_name = "example-model"', config)

    def test_zip_extraction_rejects_parent_directory_escape(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            archive_path = Path(temp_dir) / "unsafe.zip"
            destination = Path(temp_dir) / "extract"
            destination.mkdir()
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("../outside.txt", "unsafe")
            with zipfile.ZipFile(archive_path) as archive, self.assertRaises(mpt_agent.SkillError):
                mpt_agent._safe_extract(archive, destination)

    def test_generation_returns_only_non_empty_final_video(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "12345678-1234-1234-1234-123456789abc"

            def finish_cli(command, **kwargs):
                task_dir = root / "storage" / "tasks" / task_id
                task_dir.mkdir(parents=True)
                (task_dir / "final-1.mp4").write_bytes(b"video")
                return SimpleNamespace(returncode=0)

            with (
                patch.object(mpt_agent.shutil, "which", return_value="uv"),
                patch.object(mpt_agent, "run_checked"),
                patch.object(mpt_agent.uuid, "uuid4", return_value=task_id),
                patch.object(mpt_agent.subprocess, "run", side_effect=finish_cli) as run_mock,
            ):
                videos, task_dir, log_path, result_path = mpt_agent.generate_video(
                    root, "测试主题", ["--video-aspect", "16:9", "--stop-at", "script"],
                )

            self.assertEqual(videos, [(task_dir / "final-1.mp4").resolve()])
            self.assertTrue(log_path.name.startswith("run-"))
            result = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "completed")
            command = run_mock.call_args.args[0]
            self.assertEqual(command[command.index("--voice-name") + 1], mpt_agent.DEFAULT_VOICE_NAME)
            self.assertEqual(command[-2:], ["--stop-at", "video"])

    def test_generation_failure_prints_original_model_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "12345678-1234-1234-1234-123456789abc"
            model_error = "provider error: model is unavailable for this account"
            stderr = io.StringIO()

            def reject_model(command, **kwargs):
                kwargs["stderr"].write(model_error + "\n")
                return SimpleNamespace(returncode=1)

            with (
                patch.object(mpt_agent.shutil, "which", return_value="uv"),
                patch.object(mpt_agent, "run_checked"),
                patch.object(mpt_agent.uuid, "uuid4", return_value=task_id),
                patch.object(mpt_agent.subprocess, "run", side_effect=reject_model),
                redirect_stderr(stderr),
                self.assertRaises(mpt_agent.SkillError),
            ):
                mpt_agent.generate_video(root, "测试主题", [])
            self.assertIn(model_error, stderr.getvalue())

    def test_dependency_sync_lock_timeout_and_utf8(self):
        with patch.object(
            mpt_agent.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=""),
        ) as run_mock:
            mpt_agent.run_checked(["uv", "sync", "--frozen"], cwd=Path.cwd())
        kwargs = run_mock.call_args.kwargs
        self.assertEqual(kwargs.get("encoding"), "utf-8")
        self.assertEqual(kwargs["env"]["UV_LOCK_TIMEOUT"], "1200")

        stderr = io.StringIO()
        with (
            patch.object(
                mpt_agent.subprocess, "run",
                return_value=SimpleNamespace(returncode=1, stdout="Timed out waiting for cache lock"),
            ),
            redirect_stderr(stderr),
            self.assertRaises(mpt_agent.SkillError),
        ):
            mpt_agent.run_checked(["uv", "sync", "--frozen"], cwd=Path.cwd())
        self.assertIn("UV_LOCK_TIMEOUT", stderr.getvalue())

    def _environment_project(self, root: Path) -> str:
        root.mkdir()
        (root / "cli.py").write_text(
            "_CLI_VIDEO_SOURCES = ('wan3', 'volcengine_seedance', 'local')\n"
            "parser.add_argument('--storyboard')\n"
            "parser.add_argument('--video-config-from-env')\n",
            encoding="utf-8",
        )
        (root / "config.example.toml").write_text(MINIMAL_CONFIG, encoding="utf-8")
        services = root / "app" / "services"
        services.mkdir(parents=True)
        source = Path(__file__).resolve().parents[2] / "app" / "services" / "video_run_config.py"
        (services / "video_run_config.py").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        config = (
            '[app]\nllm_provider = "ollama"\n'
            'wan3_api_key = "old-config-secret"\n'
            'wan3_base_url = "https://old.example"\n'
            'wan3_model_name = "old-model"\n'
            'volcengine_seedance_api_key = "old-seedance-secret"\n'
        )
        (root / "config.toml").write_text(config, encoding="utf-8")
        return config

    def test_environment_video_questions_leave_config_and_do_not_start(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "mpt"
            original = self._environment_project(root)
            for environ, marker in (
                ({}, "INPUT_REASON=no_video_key"),
                (
                    {
                        "MPT_WAN3_API_KEY": "wan-secret",
                        "MPT_WAN3_BASE_URL": "https://wan.example",
                        "MPT_WAN3_MODEL_NAME": "wan3.0-video",
                        "MPT_SEEDANCE_API_KEY": "only-a-key",
                    },
                    "INPUT_REASON=multiple_video_keys",
                ),
                ({"MPT_WAN3_API_KEY": "wan-secret"}, "MISSING=MPT_WAN3_BASE_URL"),
            ):
                with self.subTest(marker=marker):
                    output = io.StringIO()
                    with (
                        patch.dict(os.environ, environ, clear=True),
                        redirect_stdout(output),
                        patch.object(mpt_agent, "generate_video", side_effect=AssertionError("started")),
                    ):
                        status = mpt_agent.main(["--subject", "topic", "--root", str(root)])
                    text = output.getvalue()
                    self.assertEqual(status, 10)
                    self.assertIn("MPT_NEEDS_INPUT", text)
                    self.assertIn(marker, text)
                    self.assertNotIn("wan-secret", text)
                    self.assertNotIn("old-config-secret", text)
                    self.assertEqual((root / "config.toml").read_text(encoding="utf-8"), original)

    def test_single_environment_provider_freezes_child_env_without_writing_config(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "mpt"
            original = self._environment_project(root)
            captured = {}

            def generate(_root, _subject, cli_args, env=None):
                captured["cli"] = list(cli_args)
                captured["env"] = dict(env or {})
                video = root / "final-1.mp4"
                video.write_bytes(b"video")
                return [video], root, root / "run.log", root / "result.json"

            output = io.StringIO()
            with (
                patch.dict(
                    os.environ,
                    {
                        "MPT_SEEDANCE_API_KEY": "",
                        "MPT_VOLCENGINE_ARK_API_KEY": "gateway-secret",
                        "VOLCENGINE_ARK_API_KEY": "stale-alias",
                        "MPT_SEEDANCE_BASE_URL": "https://gateway.example/api/v3/",
                        "MPT_SEEDANCE_MODEL_NAME": "Doubao-Seedance-2-0-Fast-260128",
                    },
                    clear=True,
                ),
                redirect_stdout(output),
                patch.object(mpt_agent, "generate_video", side_effect=generate),
            ):
                status = mpt_agent.main(["--subject", "topic", "--root", str(root)])
            self.assertEqual(status, 0)
            self.assertEqual(captured["cli"][:2], ["--video-source", "volcengine_seedance"])
            self.assertIn("--video-config-from-env", captured["cli"])
            self.assertIn("--confirm-seedance-charge", captured["cli"])
            self.assertEqual(captured["env"]["MPT_SEEDANCE_API_KEY"], "gateway-secret")
            self.assertEqual(captured["env"]["VOLCENGINE_ARK_API_KEY"], "gateway-secret")
            self.assertNotIn("gateway-secret", output.getvalue())
            self.assertNotIn("stale-alias", output.getvalue())
            self.assertEqual((root / "config.toml").read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
