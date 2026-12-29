"""Review checks are tested without executing any risky or destructive examples."""
import os
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from unittest.mock import patch

from gui import agent_tools, terminal
from gui.workspace import Workspace, WorkspaceError


class TerminalTests(unittest.TestCase):
    def setUp(self):
        self.ws = Workspace(self.enterContext(tempfile.TemporaryDirectory()), "demo")
        self.cancel = threading.Event()

    def request(self, command, **options):
        return terminal.prepare(self.ws, command, "Run a test", "Check result", terminal.Options(**options))

    def test_input_rejected_or_disabled_without_spawning(self):
        with patch("gui.terminal.subprocess.Popen") as spawn:
            for command in ("", "  ", "a" * 2049, "x\u202erun", "x\x00", 2):
                with self.assertRaises(WorkspaceError): self.request(command)
            for action, reason in (("", "test"), ("test", "  "), ("a" * 301, "test"), ("test", "one\ntwo")):
                with self.assertRaises(WorkspaceError): terminal.prepare(self.ws, "pwd", action, reason)
            disabled = agent_tools.prepare("terminal_command", '{"command":"pwd"}', set(), lambda: self.ws)
            self.assertEqual(disabled.status, "error")
            spawn.assert_not_called()

    def test_protections_are_independent_and_warn_when_off(self):
        examples = dict(destructive="Remove-Item data", elevation="sudo ls", system="chmod 600 data",
                        chaining="echo hi && echo bye", redirection="echo hi > data", inline="python -c pass",
                        shells="bash example.sh", network="Invoke-WebRequest example.org", packages="pip install example")
        for key, command in examples.items():
            with self.subTest(key=key):
                with self.assertRaises(WorkspaceError): terminal.validate(command, terminal.Options())
                options = terminal.Options.load({"terminal_protections": {key: False}})
                self.assertEqual(terminal.validate(command, options).risks, (key,))
        options = terminal.Options.load({"terminal_protections": {"chaining": False}})
        with self.assertRaises(WorkspaceError): terminal.validate("echo ok; rm data", options)
        self.assertEqual(terminal.Options.load(dict(terminal_output=True, terminal_timeout=-1,
                         terminal_protections={"destructive": 0})), terminal.Options())

    def test_validation_and_script_recognition(self):
        for command in ("pwd | sh", "echo hi\nexit", "runas foo", "powershell -enc abc", "git clean -f",
                        "git reset --hard", "start process", "command rm file", "curl.exe example.org",
                        "git fetch origin", "python -m pip install demo", "npm install", "echo a | python"):
            with self.subTest(command=command), self.assertRaises(WorkspaceError):
                terminal.validate(command, terminal.Options())
        for command in ("git status --short", "ls | sort", "Get-ChildItem -File", "python -m unittest discover", "make"):
            self.assertFalse(terminal.validate(command, terminal.Options()).scripts)
        review = terminal.validate('python3 -u "my files/report.py" | sort', terminal.Options())
        self.assertEqual(review.scripts, ("my files/report.py",))

    def test_review_rejects_links_outside_scripts_changes_or_different_workspace(self):
        self.ws.apply(self.ws.plan_create("report.py", "print(1)"))
        for name in ("../outside.py", ".hidden.py"):
            with self.assertRaises(WorkspaceError): terminal.script_preview(self.ws.root, [name])
        with patch.object(terminal, "unavailable", return_value=""), patch.object(terminal, "_collect") as run:
            _, checked = terminal.script_preview(self.ws.root, ["report.py"])
            request = replace(self.request("python report.py"), reviewed=checked)
            with self.assertRaises(WorkspaceError):
                terminal.run(request, Workspace(self.ws.root.parent, "other"), self.cancel)
            (self.ws.root / "report.py").write_text("print(2)")
            with self.assertRaisesRegex(WorkspaceError, "changed after review"):
                terminal.run(request, self.ws, self.cancel)
            os.link(self.ws.root / "report.py", self.ws.root / "linked.py")
            with self.assertRaises(WorkspaceError): terminal.script_preview(self.ws.root, ["linked.py"])
            run.assert_not_called()

    def test_filtered_environment_and_explicit_opt_out(self):
        with patch.dict(os.environ, TEST_SECRET="private"):
            self.assertNotIn("TEST_SECRET", terminal._environment(terminal.Options()))
            options = terminal.Options.load({"terminal_protections": {"environment": False}})
            self.assertEqual(terminal._environment(options)["TEST_SECRET"], "private")

    def test_windows_paths_and_policy_are_checked_before_launch(self):
        with patch.object(sys, "platform", "win32"):
            options = terminal.Options()
            self.assertEqual(options.shell, "Windows PowerShell")
            review = terminal.validate(r'python ".\my scripts\report.py"', options)
            self.assertEqual(review.scripts, (r".\my scripts\report.py",))
            for command in ("Remove-Item notes.txt", "Start-Process app -Verb RunAs", "Invoke-WebRequest example.org"):
                with self.assertRaises(WorkspaceError): terminal.validate(command, options)

    @unittest.skipUnless(sys.platform == "linux", "Linux permissions")
    def test_root_cannot_run_even_with_all_checks_off(self):
        with patch.object(os, "geteuid", return_value=0), self.assertRaisesRegex(WorkspaceError, "root"):
            self.request("pwd", protections=frozenset())

    @unittest.skipUnless(sys.platform == "linux", "Linux terminal")
    def test_real_folder_and_clean_environment_without_scanning_workspace(self):
        if problem := terminal.unavailable(): self.skipTest(problem)
        self.ws.apply(self.ws.plan_create("report.py",
            "import os, pathlib\nprint(os.getcwd(), os.getenv('TEST_SECRET'))\npathlib.Path('out').write_text('done')"))
        with patch.dict(os.environ, TEST_SECRET="private"), patch.object(self.ws, "scan") as scan:
            ok, result = terminal.run(self.request("python3 report.py"), self.ws, self.cancel)
            self.assertTrue(ok, result)
            self.assertIn(str(self.ws.root), result)
            self.assertNotIn("private", result)
            self.assertEqual(self.ws.read("out"), "done")
            scan.assert_not_called()

    @unittest.skipUnless(sys.platform == "linux", "Linux process controls")
    def test_timeout_stop_and_output_limit(self):
        if problem := terminal.unavailable(): self.skipTest(problem)
        ok, result = terminal.run(self.request("yes", output=1100), self.ws, self.cancel)
        self.assertFalse(ok)
        self.assertIn("output limit", result)
        self.assertLess(len(result), 1200)
        with self.assertRaisesRegex(WorkspaceError, "stopped"):
            terminal.run(self.request("sleep 8 | cat", timeout=1), self.ws, self.cancel)
        timer = threading.Timer(.15, self.cancel.set)
        timer.start()
        self.addCleanup(timer.cancel)
        with self.assertRaisesRegex(WorkspaceError, "cancelled"):
            terminal.run(self.request("sleep 8"), self.ws, self.cancel)
