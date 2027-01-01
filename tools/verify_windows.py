#!/usr/bin/env python3
"""CPU-only checks of the actual Windows build in dist/TranceLLM-windows-x86_64: startup, layout, folder discovery, independent worker.

The Windows counterpart of ``verify_appimage.py``. No native CUDA commands are executed. The worker test uses an isolated
project and a mock engine that only emits JSON events. The packaged program has no console, so what it would print is read
from the file named by TRANCE_OUTPUT_FILE (see ``say`` in gui/bootstrap.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from verify_appimage import MOCK_ENGINE_SOURCE, run_checked  # noqa: E402
from build_windows import CUBLAS_DLLS, ENGINE_NAME, EXE_NAME, OUTPUT_NAME  # noqa: E402

APP_DIR = ROOT / "dist" / OUTPUT_NAME
APP = APP_DIR / EXE_NAME


def run_json(command, env, *, timeout=90, cwd=None) -> dict:
    """Run the program and return the JSON line it said, read from the output file because a windowed program has no stdout.

    What the program prints goes to a file, not to pipes. The program may start a detached worker (that is what some of these
    checks are about), and the worker inherits the program's standard handles. On Windows, reading a pipe waits until every
    process that holds it has closed it, so a pipe would make this wait for the worker, which outlives the program on purpose,
    and the check would then find it finished instead of running. A file is only ever read after the program itself has exited.
    """
    with tempfile.TemporaryDirectory(prefix="trance-out-", ignore_cleanup_errors=True) as temp:
        answer, log = Path(temp) / "out.txt", Path(temp) / "log.txt"
        with log.open("wb") as sink:
            try:
                result = subprocess.run(command, env={**env, "TRANCE_OUTPUT_FILE": str(answer)}, cwd=cwd, stdin=subprocess.DEVNULL,
                                        stdout=sink, stderr=subprocess.STDOUT, timeout=timeout)
            except subprocess.TimeoutExpired:
                sink.flush(); sys.stderr.write(f"Timed out after {timeout}s: {' '.join(map(str, command))}\n--- output ---\n{log.read_text(errors='replace')}\n")
                raise SystemExit(1)
        reported = answer.read_text(encoding="utf-8", errors="replace") if answer.is_file() else ""
        if result.returncode != 0:
            sys.stderr.write(f"Command failed with exit code {result.returncode}: {' '.join(map(str, command))}\n--- output ---\n{log.read_text(errors='replace')}\n")
            if reported: sys.stderr.write(reported)
            raise SystemExit(1)
        for line in reversed(reported.splitlines()):
            try: return json.loads(line)
            except ValueError: pass
    raise ValueError("The program printed no JSON answer to " + " ".join(map(str, command)))


def read_status(directory: Path, *, attempts: int = 60) -> dict:
    """The worker's status file. The worker rewrites it as it goes, and on Windows a reader can meet the file at the moment it is
    being replaced (in use, or not yet complete), so a failed read is retried for a few seconds before it counts as an error."""
    for _ in range(attempts):
        try: return json.loads((directory / "status.json").read_text())
        except (OSError, ValueError): time.sleep(.05)
    return json.loads((directory / "status.json").read_text())


def write_mock_engine(project: Path) -> Path:
    """A program that speaks the engine's JSON event protocol. Windows cannot run a script by its first line, so there it is
    a small .cmd file that starts Python on the script; elsewhere the script is the program."""
    script = project / "mock_engine.py"
    script.write_text(MOCK_ENGINE_SOURCE)
    if os.name != "nt":
        script.write_text("#!" + sys.executable + "\n" + MOCK_ENGINE_SOURCE); script.chmod(0o755)
        return script
    launcher = project / "mock-engine.cmd"
    launcher.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n')
    return launcher


def main():
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    assert APP.is_file(), f"{APP} was not built: run tools/build_windows.py first"
    # Exercise real Windows permissions in temporary workspaces during the existing build check.
    if sys.platform == "win32":
        subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_windows_terminal.py"],
                       cwd=ROOT, env=env, check=True, timeout=90)
    command = [str(APP)]
    metadata = run_json([*command, "--project", str(ROOT), "--diagnostics", "--verify-documents"], env)
    assert metadata["frozen"] and metadata["engine_exists"], metadata
    assert metadata["project"] == str(ROOT)
    assert metadata["documentation_articles"] >= 19
    # The engine must find its cuBLAS DLLs without any PATH setting: Windows looks beside the program first.
    engine_dir = Path(metadata["engine"]).parent
    assert engine_dir == APP_DIR / "_internal" / "engine" and Path(metadata["engine"]).name == ENGINE_NAME, metadata["engine"]
    missing = [name for name in CUBLAS_DLLS if not (engine_dir / name).is_file()]
    assert not missing, f"missing beside the engine: {missing}"
    assert not any((APP_DIR / "_internal" / name).exists() for name in CUBLAS_DLLS), "a second copy of the DLLs was left in _internal"
    for page, suffix in ((None, ""), ("configs", "configs-"), ("docs", "docs-")):
        capture = ROOT / "dist" / f"TranceLLM-windows-{suffix}preview.png"
        extra = ["--page", page] if page else []
        run_checked([*command, "--project", str(ROOT), *extra, "--screenshot", str(capture)], env=env, timeout=90)
        assert capture.is_file() and capture.read_bytes().startswith(b"\x89PNG"), capture
    # A shortcut working directory must not affect the suggested home. Diagnostics never creates it.
    with tempfile.TemporaryDirectory(prefix="trance-cwd-", ignore_cleanup_errors=True) as elsewhere:
        found = run_json([*command, "--diagnostics"], env, cwd=elsewhere)
    assert Path(found["project"]) == APP_DIR.resolve() / "TranceLLM", found["project"]
    with tempfile.TemporaryDirectory(prefix="trance-windows-proof-", ignore_cleanup_errors=True) as temp:   # Windows may still hold a file for a moment after the worker exits
        project = Path(temp)
        for name in ("Configs", "Models", "Datasets"): (project / name).mkdir()
        data = project / "Datasets/train.txt"; data.write_text("CPU-only packaging fixture\n")
        mock = write_mock_engine(project)
        config = {"vocab_size": 259, "context_length": 32, "embedding_dim": 16, "layers": 1, "attention_heads": 2,
                  "feed_forward_dim": 64, "batch_size": 1, "training_steps": 200, "eval_interval": 25, "checkpoint_interval": 0,
                  "learning_rate": .001, "gradient_clip": 1, "seed": 4, "train_data": str(data), "validation_data": "",
                  "output_model": str(project / "Models/mock.bin")}
        path = project / "Configs/test.json"; path.write_text(json.dumps(config))
        probe_env = {**env, "TRANCE_ENGINE_BINARY": str(mock)}
        directory = Path(run_json([*command, "--project", str(project), "--verify-detached-worker", str(path)], probe_env)["run_dir"])
        # The program that started the worker has exited now. The separately launched worker must still run to the stop request.
        status: dict = {}; deadline = time.monotonic() + 90
        try:
            while time.monotonic() < deadline:
                status = read_status(directory)
                if status.get("status") == "failed": raise AssertionError(status)
                if status.get("native_ready"): break
                time.sleep(.1)
            assert status.get("status") == "running" and status.get("native_ready"), status
            assert status["engine_pid"] != os.getpid()
            (directory / "stop.request").touch()
            while time.monotonic() < deadline:
                status = read_status(directory)
                if status.get("status") not in ("running", "starting"): break
                time.sleep(.1)
            assert status["status"] == "stopped", status
            assert status["end_step"] == 200 and status["step"] < 200
            assert Path(status["checkpoint"]).is_file()
        finally:
            (directory / "stop.request").touch()
    manifest = json.loads((ROOT / "dist" / f"{OUTPUT_NAME}.json").read_text())
    assert hashlib.sha256(APP.read_bytes()).hexdigest() == manifest["executable_sha256"]
    report = {"artifact": OUTPUT_NAME, "executable_sha256": manifest["executable_sha256"], "startup": True, "layout_capture": True,
              "folders_found_beside_the_program": True, "cuda_dlls_beside_the_engine": True,
              "detached_worker_survives_parent_exit": True, "checkpointed_stop_protocol": True,
              "offline_documentation_articles": metadata["documentation_articles"], "gpu_execution_performed": False,
              "training_job_untouched": True}
    (ROOT / "dist/Windows-verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
