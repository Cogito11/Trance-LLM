"""Check PowerShell and terminal permissions on Windows."""
import os
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from gui import terminal
from gui.workspace import Workspace, WorkspaceError


@unittest.skipUnless(sys.platform == "win32", "Requires Windows process and file permissions")
class WindowsTerminalTests(unittest.TestCase):
    def setUp(self):
        self.ws = Workspace(self.enterContext(tempfile.TemporaryDirectory()), "Demo project")
        self.cancel = threading.Event()

    def execute(self, command, timeout=30):
        request = terminal.prepare(self.ws, command, "Run a test", "Verify command handling", terminal.Options(timeout))
        return terminal.run(request, self.ws, self.cancel)

    def test_powershell_uses_real_workspace_and_filtered_environment_or_refuses_elevation(self):
        from gui import windows_terminal
        if windows_terminal._token_flag(-1, 20):
            with self.assertRaisesRegex(WorkspaceError, "administrator"):
                self.execute("Get-Location")
            return
        with patch.dict(os.environ, TRANCE_TEST_SECRET="private-test-value"):
            ok, text = self.execute("Get-ChildItem Env:")
            self.assertTrue(ok, text)
            self.assertNotIn("private-test-value", text)
        ok, text = self.execute("Set-Content -Path result.txt -Value success")
        self.assertTrue(ok, text)
        self.assertEqual(self.ws.read("result.txt").strip(), "success")
        with self.assertRaisesRegex(WorkspaceError, "stopped"):
            self.execute("Start-Sleep -Seconds 10", 1)
