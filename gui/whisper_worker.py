"""Isolated transcribe.cpp worker. Whisper WAV transcription and Moonshine live PCM."""
from __future__ import annotations

import ctypes as c
import io
import json
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import time
import wave
from array import array


def samples(wav):
    """Convert a 16-bit microphone recording to mono float PCM at 16 kHz."""
    with wave.open(io.BytesIO(wav)) as src:
        rate, channels = src.getframerate(), src.getnchannels()
        if src.getsampwidth() != 2 or channels not in (1, 2) or not rate:
            raise ValueError("Expected a 16-bit mono or stereo microphone recording.")
        return pcm_samples(src.readframes(src.getnframes()), rate, channels)


def pcm_samples(data, rate, channels):
    raw = array("h", data)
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


class StreamText(c.Structure):
    _fields_ = [
        ("struct_size", c.c_uint64), ("full_text", c.c_char_p), ("full_text_bytes", c.c_uint64),
        ("committed_text", c.c_char_p), ("committed_text_bytes", c.c_uint64),
        ("tentative_text", c.c_char_p), ("tentative_text_bytes", c.c_uint64),
        ("raw_tentative_start_bytes", c.c_uint64),
    ]


@contextmanager
def session_for(library, model):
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
    close = bind("session_free", None, ptr)
    check(init(str(library.parent).encode()))
    session = ptr()
    check(start(str(model).encode(), None, None, c.byref(session)))
    try:
        yield session, bind, check
    finally:
        close(session)


def checked_struct(bind, kind, struct_type):
    if (bind("abi_struct_size", c.c_size_t, c.c_int)(kind) != c.sizeof(struct_type)
            or bind("abi_struct_align", c.c_size_t, c.c_int)(kind) != c.alignment(struct_type)):
        raise RuntimeError("Incompatible transcribe.cpp runtime. Reinstall it in More → Runtimes.")
    return struct_type()


def transcribe(library: Path, model: Path, wav: bytes, language="") -> str:
    pcm = samples(wav)
    with session_for(library, model) as (session, bind, check):
        ptr = c.c_void_p
        params = None
        if language:
            params = checked_struct(bind, 2, RunParams)
            bind("run_params_init", None, ptr)(c.byref(params))
            params.language = language.encode("ascii")
        run = bind("run", c.c_int, ptr, ptr, c.c_int, ptr)
        check(run(session, pcm.buffer_info()[0], len(pcm), c.byref(params) if params is not None else None))
        return (bind("full_text", c.c_char_p, ptr)(session) or b"").decode("utf-8").strip()


def stream(library, model, source, output, rate, channels):
    """Feed 16-bit PCM until EOF. Each JSON line replaces the previous hypothesis."""
    if not 8000 <= rate <= 384000 or channels not in (1, 2):
        raise ValueError("Unsupported microphone format.")
    with session_for(library, model) as (session, bind, check):
        ptr = c.c_void_p
        view = checked_struct(bind, 10, StreamText)
        bind("stream_text_init", None, ptr)(c.byref(view))
        read_text = bind("stream_get_text", c.c_int, ptr, ptr)
        feed = bind("stream_feed", c.c_int, ptr, ptr, c.c_int, ptr)
        finalize = bind("stream_finalize", c.c_int, ptr, ptr)
        check(bind("stream_begin", c.c_int, ptr, ptr, ptr)(session, None, None))
        previous = None
        # As a phrase grows the decoder may need more time. Group pending audio
        # into larger feeds instead of queuing ever more stale hypotheses.
        interval = 0.25
        while True:
            chunk = source.read(round(rate * interval) * channels * 2)
            # A final fragment shorter than one resampled frame has no audio to feed.
            if len(chunk) * 16000 < 2 * channels * rate: chunk = b""
            if chunk:
                pcm = pcm_samples(chunk, rate, channels)
                started = time.monotonic()
                check(feed(session, pcm.buffer_info()[0], len(pcm), None))
                interval = max(0.25, min(3.0, 1.2 * (time.monotonic() - started)))
            else:
                check(finalize(session, None))
            check(read_text(session, c.byref(view)))
            full = (view.full_text or b"").decode()
            committed = (view.committed_text or b"").decode()
            # Only mark words stable while the raw hypothesis still agrees.
            if not full.startswith(committed): committed = os.path.commonprefix([full, committed])
            if not chunk or (full, committed) != previous:
                output.write((json.dumps([full, committed, not chunk]) + "\n").encode())
                output.flush()
                previous = full, committed
            if not chunk: return


def _pipe(stream, handle, mode):
    if stream is not None: return stream.buffer
    # Windowed PyInstaller builds have no Python console streams. Qt still
    # supplies redirected Windows handles for these pipes.
    import msvcrt
    get_handle = c.windll.kernel32.GetStdHandle
    get_handle.restype = c.c_void_p
    flags = os.O_BINARY | (os.O_RDONLY if mode == "rb" else os.O_WRONLY)
    return os.fdopen(msvcrt.open_osfhandle(get_handle(handle), flags), mode)


def main(library, model, language="", live_pcm=None):
    try:
        source = _pipe(sys.stdin, -10, "rb")
        output = _pipe(sys.stdout, -11, "wb")
        if live_pcm:
            stream(Path(library), Path(model), source, output, *live_pcm)
            return 0
        result = transcribe(Path(library), Path(model), source.read(), language)
        output.write(result.encode())
        output.flush()
        return 0
    except (OSError, RuntimeError, ValueError, AttributeError, wave.Error, EOFError) as exc:
        if sys.stderr: print(str(exc), file=sys.stderr)
        return 1
