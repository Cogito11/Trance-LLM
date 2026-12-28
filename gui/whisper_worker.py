"""Isolated transcribe.cpp worker. One microphone WAV in, one UTF-8 transcript out."""
from __future__ import annotations

import ctypes as c
import io
import os
from pathlib import Path
import sys
import wave
from array import array


def samples(wav):
    """Convert a 16-bit microphone recording to mono float PCM at 16 kHz."""
    with wave.open(io.BytesIO(wav)) as src:
        rate, channels = src.getframerate(), src.getnchannels()
        if src.getsampwidth() != 2 or channels not in (1, 2) or not rate:
            raise ValueError("Expected a 16-bit mono or stereo microphone recording.")
        raw = array("h", src.readframes(src.getnframes()))
    if sys.byteorder != "little": raw.byteswap()
    if channels == 2:
        raw = array("h", ((a + b) // 2 for a, b in zip(raw[::2], raw[1::2])))
    count = len(raw) * 16000 // rate
    if not count: raise ValueError("The recording was empty.")
    if rate == 16000:
        return array("f", (v / 32768 for v in raw))
    # Average each input interval on downsampling. Fractional boundaries
    # keep the duration exact for devices such as 44.1 kHz microphones.
    out = array("f")
    for i in range(count):
        start = i * rate // 16000
        end = max(start + 1, (i + 1) * rate // 16000)
        out.append(sum(raw[start:end]) / ((end - start) * 32768))
    return out


class RunParams(c.Structure):
    """transcribe.cpp 0.6.0 transcribe_run_params, initialized by the library."""
    _fields_ = [
        ("struct_size", c.c_uint64), ("task", c.c_int), ("timestamps", c.c_int),
        ("pnc", c.c_int), ("itn", c.c_int), ("diarize", c.c_int),
        ("language", c.c_char_p), ("target_language", c.c_char_p),
        ("keep_special_tags", c.c_bool), ("family", c.c_void_p),
        ("spec_k_drafts", c.c_int32), ("vocabulary", c.c_void_p),
        ("n_vocabulary", c.c_int32), ("prompt", c.c_char_p), ("prefix", c.c_char_p),
        ("transcript_style", c.c_int),
    ]


def transcribe(library: Path, model: Path, wav: bytes, language="") -> str:
    pcm = samples(wav)
    # Keep VRAM available for chat, and avoid registering graphics drivers in this process.
    os.environ["TRANSCRIBE_BACKENDS"] = "cpu"
    lib = c.CDLL(str(library))
    ptr, string, integer = c.c_void_p, c.c_char_p, c.c_int

    def bind(name, result, *args):
        fn = getattr(lib, "transcribe_" + name)
        fn.restype, fn.argtypes = result, args
        return fn

    status = bind("status_string", string, integer)
    def check(code):
        if code: raise RuntimeError(status(code).decode("utf-8", "replace"))

    init = bind("init_backends", integer, string)
    start = bind("open", integer, string, ptr, ptr, c.POINTER(ptr))
    run = bind("run", integer, ptr, ptr, integer, ptr)
    text = bind("full_text", string, ptr)
    close = bind("session_free", None, ptr)
    params = None
    if language:
        run_params_id = 2  # TRANSCRIBE_ABI_RUN_PARAMS
        if (bind("abi_struct_size", c.c_size_t, integer)(run_params_id) != c.sizeof(RunParams)
                or bind("abi_struct_align", c.c_size_t, integer)(run_params_id) != c.alignment(RunParams)):
            raise RuntimeError("This Whisper runtime does not support language selection. Try Auto-detect.")
        params = RunParams()
        bind("run_params_init", None, ptr)(c.byref(params))
        params.language = language.encode("ascii")
    check(init(str(library.parent).encode()))
    session = ptr()
    check(start(str(model).encode(), None, None, c.byref(session)))
    try:
        check(run(session, pcm.buffer_info()[0], len(pcm), c.byref(params) if params is not None else None))
        return (text(session) or b"").decode("utf-8").strip()
    finally:
        close(session)


def _pipe(stream, handle, mode):
    if stream is not None: return stream.buffer
    # Windowed PyInstaller builds have no Python console streams. Qt still
    # supplies redirected Windows handles for these pipes.
    import msvcrt
    get_handle = c.windll.kernel32.GetStdHandle
    get_handle.restype = c.c_void_p
    flags = os.O_BINARY | (os.O_RDONLY if mode == "rb" else os.O_WRONLY)
    return os.fdopen(msvcrt.open_osfhandle(get_handle(handle), flags), mode)


def main(library, model, language=""):
    try:
        wav = _pipe(sys.stdin, -10, "rb").read()
        result = transcribe(Path(library), Path(model), wav, language)
        output = _pipe(sys.stdout, -11, "wb")
        output.write(result.encode())
        output.flush()
        return 0
    except (OSError, RuntimeError, ValueError, AttributeError, wave.Error, EOFError) as exc:
        if sys.stderr: print(str(exc), file=sys.stderr)
        return 1
