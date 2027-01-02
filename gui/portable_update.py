"""Update the Windows ZIP alongside its current home, without replacing the enclosing folder."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile

ARCHIVE = "trance-windows-x86_64.zip"
ROOT = ARCHIVE[:-4]
# Only the entries put in the ZIP by build.yml belong to the application.
FILES = ("TranceLLM.exe", "_internal", "trance.exe", "cublas64_12.dll", "cublasLt64_12.dll", "LICENSE")
REQUIRED = set(FILES) - {"_internal"} | {"_internal/engine/trance.exe", "_internal/engine/cublas64_12.dll",
                                        "_internal/engine/cublasLt64_12.dll"}


def _invalid_part(part):
    return (not part or part.endswith((".", " ")) or re.search(r'[<>:"|?*\x00-\x1f]', part)
            or re.fullmatch(r"(?:con|prn|aux|nul|conin\$|conout\$|com[1-9¹²³]|lpt[1-9¹²³])", part.split(".")[0].rstrip(), re.I))


def validate_archive(path: Path, root: Path):
    """Check the Windows destination names and space needed before asking the user to close."""
    seen, files, size = set(), set(), 0
    try:
        with zipfile.ZipFile(path) as archive:
            for entry in archive.infolist():
                name = entry.filename.removesuffix("/")
                parts = name.split("/")
                # zipfile turns "\\" into "/" on Windows, so check the name as stored.
                if (parts[0] != ROOT or "\\" in entry.orig_filename or entry.flag_bits & 1
                        or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                        or stat.S_ISLNK(entry.external_attr >> 16)
                        or any(_invalid_part(p) for p in parts)
                        or name.casefold() in seen):
                    raise ValueError("Unexpected path or duplicate in the portable update.")
                seen.add(name.casefold())
                if len(parts) == 1 and entry.is_dir(): continue
                if len(parts) < 2 or parts[1] not in FILES or (parts[1] != "_internal" and
                        (len(parts) != 2 or entry.is_dir())) or (parts[1:] == ["_internal"] and not entry.is_dir()):
                    raise ValueError("The portable update contains unexpected program files.")
                size += entry.file_size
                if size > 8 << 30 or len(seen) > 50000:
                    raise ValueError("The portable update is too large to unpack.")
                if entry.file_size and not entry.is_dir(): files.add("/".join(parts[1:]))
    except zipfile.BadZipFile as error:
        raise ValueError("The portable update is not a valid ZIP file.") from error
    if not REQUIRED <= files:
        raise ValueError("The portable update is missing required program files.")
    # Windows os.access can report success even when the directory ACL denies creation.
    try:
        with tempfile.TemporaryDirectory(prefix=".trance-check-", dir=root):
            pass
    except OSError as error:
        raise ValueError("The portable app folder is not writable. Move it to a writable folder and try again.") from error
    if shutil.disk_usage(root).free < size + (64 << 20):
        raise ValueError("Not enough space beside the portable app to unpack the update.")


# Windows holds the EXE and loaded DLLs open until the process exits. Use a
# detached system helper. Pass paths as data, never as PowerShell source.
_HELPER = r"""
$ErrorActionPreference = 'Stop'
$root = $env:TRANCE_INSTALL_ROOT
$zip = $env:TRANCE_INSTALL_ZIP
$log = $env:TRANCE_INSTALL_LOG
$pidToWait = [int]$env:TRANCE_INSTALL_PID
$exe = Join-Path $root 'TranceLLM.exe'
$names = $env:TRANCE_INSTALL_FILES.Split('|')
$work = Join-Path $root ('.trance-update-' + [guid]::NewGuid().ToString('N'))
$old = Join-Path $work 'previous'
$new = Join-Path $work $env:TRANCE_INSTALL_PREFIX
$saved = @()
$placed = @()
function Start-App {
    $start = New-Object System.Diagnostics.ProcessStartInfo
    $start.FileName = $exe
    $start.WorkingDirectory = $root
    $start.UseShellExecute = $false
    $start.Arguments = [string]$env:TRANCE_INSTALL_ARGS
    $start.CreateNoWindow = $true
    return [Diagnostics.Process]::Start($start)
}
function Move-Entry($from, $to, $name) {
    $source = Join-Path $from $name
    $target = Join-Path $to $name
    if ($name -eq '_internal') { [IO.Directory]::Move($source, $target) }
    else { [IO.File]::Move($source, $target) }
}
$parent = Get-Process -Id $pidToWait -ErrorAction SilentlyContinue
if ($parent -and -not $parent.WaitForExit(60000)) {
    'The application did not exit in time.' | Out-File -LiteralPath $log
    exit 1
}
try {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Directory]::CreateDirectory($old) | Out-Null
    $stream = [IO.File]::OpenRead($zip)
    try {
        if ((Get-FileHash -InputStream $stream -Algorithm SHA256).Hash -ne $env:TRANCE_INSTALL_HASH) {
            throw 'The portable update changed after download.'
        }
        [IO.Compression.ZipFile]::ExtractToDirectory($zip, $work)
    } finally { $stream.Dispose() }
    foreach ($name in $names) {
        if (Test-Path -LiteralPath (Join-Path $root $name)) {
            Move-Entry $root $old $name
            $saved += $name
        }
        Move-Entry $new $root $name
        $placed += $name
    }
    $child = Start-App
    if ($child.WaitForExit(5000) -and $child.ExitCode -ne 0) { throw 'Updated program failed to start.' }
} catch {
    $why = $_.Exception.Message
    try {
        foreach ($name in $placed) { Move-Entry $root $new $name }
        foreach ($name in $saved) { Move-Entry $old $root $name }
        $restored = Start-App
        $restored.WaitForExit(1000) | Out-Null
    } catch {
        ($why + '. Could not restore all files. Backup ' + $old + '. ' + $_.Exception.Message) | Out-File -LiteralPath $log
        exit 1
    }
    $why | Out-File -LiteralPath $log
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
    exit 1
}
Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
"""


def launch(root, staged, digest, pid, log, env, args=()):
    shell = powershell()
    if not shell: raise OSError("Windows PowerShell is unavailable.")
    env = dict(env, TRANCE_INSTALL_ROOT=str(root), TRANCE_INSTALL_ZIP=str(staged),
               TRANCE_INSTALL_HASH=digest, TRANCE_INSTALL_PID=str(pid), TRANCE_INSTALL_LOG=str(log),
               TRANCE_INSTALL_FILES="|".join(FILES), TRANCE_INSTALL_PREFIX=ROOT,
               TRANCE_INSTALL_ARGS=subprocess.list2cmdline(args))
    return subprocess.Popen([str(shell), "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", _HELPER],
                            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            cwd=root, env=env, close_fds=True)


def powershell():
    shell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    return shell if shell.is_file() else None
