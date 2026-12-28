"""The memory estimates behind the fit hints, including the platforms that need their own way of asking."""
from __future__ import annotations

import subprocess
import threading
import time
import types
import unittest
from unittest.mock import patch

from gui import hardware

GB = 1 << 30


class MemoryTests(unittest.TestCase):
    def fresh(self):
        for name, value in (("_result", None), ("_thread", None)): p = patch.object(hardware, name, value); p.start(); self.addCleanup(p.stop)

    def test_windows_total_memory_comes_from_the_system_call(self):
        def answer(reference):
            reference._obj.total_physical = 16 * GB; return 1
        fake = types.SimpleNamespace(kernel32=types.SimpleNamespace(GlobalMemoryStatusEx=answer))
        with patch.object(hardware, "_WINDOWS", True), patch.object(hardware.ctypes, "windll", fake, create=True):
            self.assertEqual(hardware._ram(), 16 * GB)

    def test_windows_without_an_answer_means_unknown_not_a_crash(self):
        fake = types.SimpleNamespace(kernel32=types.SimpleNamespace(GlobalMemoryStatusEx=lambda reference: 0))
        with patch.object(hardware, "_WINDOWS", True), patch.object(hardware.ctypes, "windll", fake, create=True):
            self.assertEqual(hardware._ram(), 0)
        with patch.object(hardware, "_WINDOWS", True):                       # no windll at all (this is Linux)
            if hasattr(hardware.ctypes, "windll"): self.skipTest("this is Windows")
            self.assertEqual(hardware._ram(), 0)

    def test_every_nvidia_card_counts(self):
        done = subprocess.CompletedProcess([], 0, stdout="RTX A, 580.95, 8.6, 12288\nRTX B, 580.95, 8.6, 12288\n")
        with patch.object(hardware.shutil, "which", return_value="/usr/bin/nvidia-smi"), patch.object(hardware.subprocess, "run", return_value=done):
            self.assertEqual(hardware._gpu_memory(), 24576 * (1 << 20))

    def test_no_card_or_a_silent_tool_is_zero(self):
        with patch.object(hardware.shutil, "which", return_value=None): self.assertEqual(hardware._gpu_memory(), 0)
        with patch.object(hardware.shutil, "which", return_value="x"), patch.object(hardware.subprocess, "run", side_effect=subprocess.TimeoutExpired("x", 5)):
            self.assertEqual(hardware._gpu_memory(), 0)

    def test_apple_silicon_gives_the_gpu_part_of_the_shared_memory(self):
        with patch.object(hardware.sys, "platform", "darwin"), patch.object(hardware.platform, "machine", return_value="arm64"):
            self.assertEqual(hardware._unified_gpu_memory(16 * GB), int(16 * GB * 0.66))
            self.assertEqual(hardware._unified_gpu_memory(64 * GB), int(64 * GB * 0.75))
            self.assertEqual(hardware._unified_gpu_memory(0), 0)
        with patch.object(hardware.sys, "platform", "darwin"), patch.object(hardware.platform, "machine", return_value="x86_64"):
            self.assertEqual(hardware._unified_gpu_memory(16 * GB), 0)         # an Intel Mac has a separate (or no) GPU
        with patch.object(hardware.sys, "platform", "linux"): self.assertEqual(hardware._unified_gpu_memory(16 * GB), 0)

    def test_a_probe_that_blows_up_still_leaves_an_answer(self):
        self.fresh()
        with patch.object(hardware, "_ram", side_effect=RuntimeError("boom")):
            hardware.start(); hardware._thread.join(5)
        self.assertTrue(hardware.ready()); self.assertEqual(hardware.memory(), (0, 0))

    def test_a_pending_probe_never_makes_the_caller_wait(self):
        self.fresh(); release = threading.Event()
        def slow(): release.wait(10); return 8 * GB
        with patch.object(hardware, "_gpu_memory", slow), patch.object(hardware, "_ram", return_value=16 * GB):
            hardware.start(); started = time.monotonic()
            self.assertEqual(hardware.memory(), (0, 0)); self.assertLess(time.monotonic() - started, 1)
            hardware.start()                                                   # starting again does not start a second probe
            release.set(); hardware._thread.join(5)
        self.assertEqual(hardware.memory(), (8 * GB, 16 * GB))

    def test_fit_words(self):
        self.assertEqual(hardware.fit(4 * GB, 8 * GB, 16 * GB)[0], "gpu")
        self.assertEqual(hardware.fit(10 * GB, 8 * GB, 16 * GB)[0], "ram")
        self.assertEqual(hardware.fit(40 * GB, 8 * GB, 16 * GB)[0], "no")
        self.assertEqual(hardware.fit(4 * GB, 0, 0), ("", ""))


if __name__ == "__main__":
    unittest.main()
