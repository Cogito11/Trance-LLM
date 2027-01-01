"""The Windows desktop build: how the packaged app finds its folders, the build script's helpers, and the release workflow.

Nothing here needs Windows. The build and verify scripts are exercised end to end on Linux with stand-in engine and DLL files
(see tools/build_windows.py, TRANCE_BUILD_ANY_OS); these tests pin down the logic those runs rely on and keep the workflow
consistent with the scripts it calls.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))

from gui import bootstrap, runtime  # noqa: E402
import build_windows  # noqa: E402

try:
    import yaml
except ImportError:                                           # the workflow checks are skipped where PyYAML is not installed
    yaml = None

WORKFLOWS = ROOT / ".github/workflows"


class PortableProjectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.folder = Path(self.tmp.name).resolve()
        self.exe = self.folder / "TranceLLM.exe"; self.exe.write_bytes(b"")

    def tearDown(self):
        self.tmp.cleanup()

    def test_portable_suggests_a_single_home_beside_the_executable(self):
        from gui.home import default_home
        with patch("gui.home.install_kind", return_value="frozen"), patch.object(bootstrap.sys, "executable", str(self.exe)):
            self.assertEqual(default_home(), self.folder / "TranceLLM")
            self.assertFalse(default_home().exists())


class OutputFileTests(unittest.TestCase):
    def test_windows_offscreen_uses_system_fonts_and_respects_a_custom_font_directory(self):
        with patch.object(sys, "platform", "win32"), patch.dict(os.environ, {"WINDIR": str(ROOT)}, clear=True):
            bootstrap._configure_offscreen_fonts()
            self.assertNotIn("QT_QPA_FONTDIR", os.environ)
            os.environ["QT_QPA_PLATFORM"] = "offscreen"
            bootstrap._configure_offscreen_fonts()
            self.assertEqual(Path(os.environ["QT_QPA_FONTDIR"]), ROOT / "Fonts")
            os.environ["QT_QPA_FONTDIR"] = "custom"
            bootstrap._configure_offscreen_fonts()
            self.assertEqual(os.environ["QT_QPA_FONTDIR"], "custom")

    def test_failed_document_check_reports_the_format_and_reason_without_a_console(self):
        import verify_windows
        child = """
import sys
from unittest.mock import patch
from gui import bootstrap
sys.stdout = None
with patch("gui.document_writer.create", return_value=b"pdf"), patch("gui.document_formats.extract", side_effect=ValueError("No readable text found")):
    raise SystemExit(bootstrap.main())
"""
        command = [sys.executable, "-c", child, "--project", str(ROOT), "--diagnostics", "--verify-documents"]
        env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
        with self.assertRaises(SystemExit), patch.object(sys, "stderr") as stderr:
            verify_windows.run_json(command, env, timeout=15, cwd=ROOT)
        message = "".join(call.args[0] for call in stderr.write.call_args_list)
        self.assertIn("exit code 1", message)
        self.assertIn("reading check.pdf", message)
        self.assertIn("No readable text found", message)
        self.assertNotIn("Traceback", message)

    def test_a_program_without_a_console_still_gets_its_answer_out_through_the_file(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "out.txt"
            with patch.object(bootstrap.sys, "stdout", None), patch.dict(os.environ, {"TRANCE_OUTPUT_FILE": str(target)}):
                bootstrap.say('{"a": 1}'); bootstrap.say('{"b": 2}')                        # windowed Windows programs have no stdout at all
            self.assertEqual(target.read_text().splitlines(), ['{"a": 1}', '{"b": 2}'])

    def test_without_the_file_it_is_an_ordinary_print_and_never_fails(self):
        with patch.object(bootstrap.sys, "stdout", None), patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TRANCE_OUTPUT_FILE", None); bootstrap.say("nobody is listening")    # no console, no file: nothing happens, nothing breaks


class ExternalEnvironmentTests(unittest.TestCase):
    def test_on_windows_the_bundles_folders_are_dropped_from_path_but_the_users_stay(self):
        with tempfile.TemporaryDirectory() as d:
            bundle = Path(d) / "_internal"; (bundle / "engine").mkdir(parents=True); mine, theirs = str(bundle / "engine"), str(Path(d) / "tools")
            with patch.object(runtime, "FROZEN", True), patch.object(runtime, "BUNDLE", bundle), patch.object(runtime, "library_path_variables", lambda: ("PATH",)):
                env = runtime.external_environment({"PATH": os.pathsep.join([mine, theirs, str(bundle)]), "KEEP": "1"})
            self.assertEqual(env["PATH"], theirs); self.assertEqual(env["KEEP"], "1")

    def test_path_is_never_removed_even_when_every_entry_was_ours(self):
        with tempfile.TemporaryDirectory() as d:
            bundle = Path(d) / "_internal"; bundle.mkdir()
            with patch.object(runtime, "FROZEN", True), patch.object(runtime, "BUNDLE", bundle), patch.object(runtime, "library_path_variables", lambda: ("PATH", "LD_LIBRARY_PATH")):
                env = runtime.external_environment({"PATH": str(bundle), "LD_LIBRARY_PATH": str(bundle)})
        self.assertIn("PATH", env); self.assertNotIn("LD_LIBRARY_PATH", env)                  # the library variables go; PATH is only trimmed

    def test_a_path_on_another_drive_is_simply_not_inside_the_bundle(self):
        with patch.object(runtime.os.path, "commonpath", side_effect=ValueError("Paths don't have the same drive")):
            self.assertFalse(runtime._inside("C:\\app\\_internal", "D:\\tools"))

    def test_path_is_only_a_library_variable_on_windows(self):
        with patch.object(runtime.os, "name", "nt"): self.assertIn("PATH", runtime.library_path_variables())
        with patch.object(runtime.os, "name", "posix"): self.assertNotIn("PATH", runtime.library_path_variables())


class BuildScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def dll(self, *parts):
        path = self.root.joinpath(*parts); path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"dll"); return path

    def test_cublas_is_found_where_toolkits_put_it_and_an_override_wins(self):
        env = {"CUDA_PATH": str(self.root / "cuda")}
        wanted = self.dll("cuda", "bin", "cublas64_12.dll")
        self.assertEqual(build_windows.find_cublas("cublas64_12.dll", env), wanted)
        newer = self.dll("cuda", "bin", "x64", "cublasLt64_12.dll"); self.assertEqual(build_windows.find_cublas("cublasLt64_12.dll", env), newer)     # CUDA 13 layout
        buried = self.dll("cuda", "lib", "deep", "other", "cusparse64_12.dll"); self.assertEqual(build_windows.find_cublas("cusparse64_12.dll", env), buried)   # anywhere under the toolkit
        override = self.dll("mine", "cublas64_12.dll")
        self.assertEqual(build_windows.find_cublas("cublas64_12.dll", {**env, "TRANCE_CUBLAS_DIR": str(override.parent)}), override)
        self.assertIsNone(build_windows.find_cublas("cublas64_12.dll", {"CUDA_PATH": str(self.root / "empty")}))

    def test_toolkit_roots_come_from_every_variable_the_installer_sets_without_repeats(self):
        env = {"CUDA_PATH": "/a", "CUDA_PATH_V12_6": "/b", "CUDA_PATH_V12_4": "/c", "CUDA_HOME": "/a", "ProgramFiles": str(self.root)}
        self.assertEqual([str(p) for p in build_windows.cuda_roots(env)], ["/a", "/c", "/b"])

    def test_the_license_text_is_found_and_its_absence_is_reported_as_empty(self):
        env = {"CUDA_PATH": str(self.root / "cuda")}
        self.assertEqual(build_windows.find_cuda_licenses(env), [])
        eula = self.dll("cuda", "EULA.txt")
        self.assertEqual(build_windows.find_cuda_licenses(env), [("cuda-EULA.txt", eula)])

    def test_the_pyinstaller_command_makes_a_windowed_folder_with_the_engine_and_assets(self):
        engine_dir = self.root / "engine"
        command = build_windows.pyinstaller_command("python", entry=ROOT / "packaging/entrypoint.py", engine_dir=engine_dir, icon=self.root / "x.ico")
        self.assertIn("--onedir", command); self.assertIn("--windowed", command); self.assertNotIn("--onefile", command)
        self.assertEqual(command[command.index("--name") + 1], "TranceLLM")
        data = [command[i + 1] for i, arg in enumerate(command) if arg == "--add-data"]
        self.assertIn(f"{engine_dir}{os.pathsep}engine", data)                                         # the engine and the DLLs beside it
        self.assertTrue(any(d.endswith(f"{os.pathsep}gui/assets") for d in data) and any(d.endswith(f"{os.pathsep}gui/articles") for d in data))
        self.assertEqual(command[command.index("--icon") + 1], str(self.root / "x.ico")); self.assertNotIn("--icon", build_windows.pyinstaller_command("python", entry=Path("e.py"), engine_dir=engine_dir))
        self.assertEqual(command[-1], str(ROOT / "packaging/entrypoint.py"))

    def test_the_script_refuses_to_run_off_windows_unless_asked_for_testing(self):
        env = {k: v for k, v in os.environ.items() if k != "TRANCE_BUILD_ANY_OS"}
        run = subprocess.run([sys.executable, str(ROOT / "tools/build_windows.py")], env=env, capture_output=True, text=True, cwd=ROOT)
        if os.name != "nt": self.assertIn("targets Windows", run.stderr + run.stdout); self.assertNotEqual(run.returncode, 0)

    def test_reading_a_programs_answer_does_not_wait_for_the_worker_it_left_running(self):
        # The packaged app starts a detached training worker and exits. The worker inherits the app's standard handles, and
        # on Windows reading a pipe waits until every holder has closed it: the verifier then sat there until the worker had
        # finished, and found it complete instead of running. The answer must be read without pipes.
        import time
        import verify_windows
        child = ("import json, os, subprocess, sys\n"
                 "open(os.environ['TRANCE_OUTPUT_FILE'], 'a').write(json.dumps({'run_dir': 'x'}) + '\\n')\n"
                 "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(8)'])\n")          # inherits stdout and stderr, outlives its parent
        started = time.monotonic()
        answer = verify_windows.run_json([sys.executable, "-c", child], dict(os.environ), timeout=30)
        self.assertEqual(answer, {"run_dir": "x"}); self.assertLess(time.monotonic() - started, 4, "waited for the leftover worker")

    def test_a_status_file_caught_mid_rewrite_is_read_again_instead_of_failing_the_check(self):
        import threading, time, verify_windows
        (self.root / "status.json").write_text('{"status": "runn')                                      # half written: what a reader can meet on Windows
        threading.Thread(target=lambda: (time.sleep(.3), (self.root / "status.json").write_text('{"status": "running"}'))).start()
        self.assertEqual(verify_windows.read_status(self.root), {"status": "running"})
        with self.assertRaises(FileNotFoundError): verify_windows.read_status(self.root / "nowhere", attempts=2)   # a real problem is still reported

    def test_a_failing_program_shows_everything_it_said(self):
        import verify_windows
        with self.assertRaises(SystemExit) as caught, patch.object(sys, "stderr") as stderr:
            verify_windows.run_json([sys.executable, "-c", "import sys; print('about to fail'); sys.stderr.write('the reason\\n'); sys.exit(3)"], dict(os.environ))
        written = "".join(call.args[0] for call in stderr.write.call_args_list)
        self.assertIn("exit code 3", written); self.assertIn("about to fail", written); self.assertIn("the reason", written)
        self.assertNotEqual(caught.exception.code, 0)

    def test_the_icon_is_a_real_windows_icon(self):
        icon = build_windows.make_icon(self.root / "trance.ico")
        if icon is None: self.skipTest("this Qt cannot write ICO files")
        self.assertEqual(icon.read_bytes()[:4], b"\x00\x00\x01\x00")                                   # the ICO file signature

    def test_the_mock_engine_is_a_cmd_launcher_on_windows_and_a_script_elsewhere(self):
        import verify_windows
        with patch.object(verify_windows.os, "name", "nt"):
            launcher = verify_windows.write_mock_engine(self.root)
        self.assertEqual(launcher.name, "mock-engine.cmd"); text = launcher.read_text()
        self.assertIn(sys.executable, text); self.assertIn("mock_engine.py", text); self.assertIn("%*", text)    # passes every argument on to the script
        self.assertIn("argparse", (self.root / "mock_engine.py").read_text())
        other = self.root / "posix"; other.mkdir()
        with patch.object(verify_windows.os, "name", "posix"): script = verify_windows.write_mock_engine(other)
        self.assertEqual(script.name, "mock_engine.py"); self.assertTrue(os.access(script, os.X_OK)); self.assertTrue(script.read_text().startswith("#!"))


@unittest.skipUnless(yaml, "PyYAML is not installed")
class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = yaml.safe_load((WORKFLOWS / "build.yml").read_text())
        cls.steps = {step["name"]: step for step in cls.build["jobs"]["build"]["steps"] if "name" in step}
        cls.order = [step.get("name") for step in cls.build["jobs"]["build"]["steps"]]

    def test_every_workflow_file_is_valid_yaml_with_jobs(self):
        for path in WORKFLOWS.glob("*.yml"): self.assertIn("jobs", yaml.safe_load(path.read_text()), path.name)

    def test_rolling_release_is_manual_and_only_main_publishes(self):
        # BaseLoader keeps the GitHub Actions key "on" as a string.
        workflow = yaml.load((WORKFLOWS / "rolling-release.yml").read_text(), Loader=yaml.BaseLoader)
        self.assertEqual(set(workflow["on"]), {"workflow_dispatch"})
        self.assertEqual(workflow["jobs"]["publish"]["if"], "github.ref == 'refs/heads/main'")

    def test_the_matrix_still_builds_both_platforms_with_the_same_artifact_names(self):
        include = {e["platform"]: e for e in self.build["jobs"]["build"]["strategy"]["matrix"]["include"]}
        self.assertEqual(sorted(include), ["linux-x86_64", "windows-x86_64"])
        self.assertEqual((include["windows-x86_64"]["os"], include["windows-x86_64"]["output_name"]), ("windows-2022", "trance.exe"))
        self.assertEqual(self.steps["Upload build artifact"]["with"]["retention-days"], 1)
        self.assertEqual(self.steps["Upload build artifact"]["with"]["name"], "trance-${{ matrix.platform }}")

    def test_windows_builds_and_verifies_the_desktop_app_before_packaging_just_as_linux_does(self):
        windows = ("Set up Python (Windows)", "Check CUDA runtime files (Windows)", "Build desktop app (Windows)")
        for name in windows: self.assertEqual(self.steps[name]["if"], "runner.os == 'Windows'", name)
        self.assertEqual(self.steps["Build AppImage (Linux)"]["if"], "runner.os == 'Linux'")                     # Linux is untouched
        run = self.steps["Build desktop app (Windows)"]["run"]
        self.assertLess(run.index("tools/build_windows.py"), run.index("tools/verify_windows.py"))               # built, then the same folder is checked
        self.assertIn("--engine trance.exe", run); self.assertIn("-r packaging/requirements.txt", run)
        for earlier in ("Build", *windows): self.assertLess(self.order.index(earlier), self.order.index("Package release zip"))
        self.assertLess(self.order.index("Build"), self.order.index("Build desktop app (Windows)"))               # the engine exists first
        self.assertEqual(self.steps["Set up Python (Windows)"]["with"]["python-version"], "3.12")

    def test_the_packaging_step_puts_the_app_the_engine_the_dlls_and_the_three_folders_in_one_folder(self):
        run = self.steps["Package release zip"]["run"]
        self.assertIn(f"dist/{build_windows.OUTPUT_NAME}", run); self.assertIn("TranceLLM.exe", run)           # names agree with the build script
        self.assertIn('cp -r "$app/." "$pkg/"', run)
        for dll in build_windows.CUBLAS_DLLS: self.assertIn(dll, run)                                          # the command-line engine's DLLs are still copied
        self.assertNotIn('"$pkg/configs"', run); self.assertIn("AppImage", run)  # and Linux still ships its AppImage
        self.assertLess(run.index("TranceLLM.exe"), run.index("cublas64_12.dll"))

    def test_every_bash_step_is_valid_bash(self):
        for name, step in self.steps.items():
            if step.get("shell") != "bash" or "run" not in step: continue
            script = re.sub(r"\$\{\{[^}]*\}\}", "x", step["run"])
            result = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, f"{name}: {result.stderr}")

    def test_both_release_notes_describe_the_windows_app(self):
        for name in ("rolling-release.yml", "tagged-release.yml"):
            text = (WORKFLOWS / name).read_text()
            self.assertIn("TranceLLM.exe", text, name); self.assertIn("_internal", text, name); self.assertIn("trance.exe", text, name)

    def test_the_readme_describes_the_same_package(self):
        text = (ROOT / "README.md").read_text()
        self.assertIn("TranceLLM.exe", text); self.assertIn("tools/build_windows.py", text); self.assertIn("tools/verify_windows.py", text)


if __name__ == "__main__":
    unittest.main()
