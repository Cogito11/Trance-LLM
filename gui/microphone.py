"""Short, local microphone recordings. Discard samples on cancellation or error."""
from __future__ import annotations

import io
import math
import sys
import wave

from PySide6.QtCore import QBuffer, QIODevice, QObject, QTimer, Signal

from .audio import DeviceProbe

MAX_SECONDS = 60
NO_INPUT = "No microphone is available. Check your input device and microphone permissions."


def pcm_wav(samples, rate, channels):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(samples)
    return stream.getvalue()


def input_format(device):
    from PySide6.QtMultimedia import QAudioFormat
    fmt = QAudioFormat()
    fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
    for channels in (1, 2):
        fmt.setChannelCount(channels)
        for rate in (16000, device.preferredFormat().sampleRate(), 48000, 44100):
            fmt.setSampleRate(rate)
            if device.isFormatSupported(fmt): return fmt
    return None


class Microphone(QObject):
    started = Signal()
    elapsed = Signal(int)
    level = Signal(float)
    recorded = Signal(bytes)
    stream_started = Signal(int, int)
    chunk = Signal(bytes)
    failed = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self._source = self._probe = self._buffer = None
        self._streaming = False
        self._meter = QTimer(self)
        self._meter.timeout.connect(self._measure_level)
        self._chunks = QTimer(self)
        self._chunks.setInterval(100)
        self._chunks.timeout.connect(self._flush_pcm)
        self._limit = QTimer(self)
        self._limit.setSingleShot(True)
        self._limit.timeout.connect(self.finish)
        self._clock = QTimer(self)
        self._clock.timeout.connect(self._tick)

    def _tick(self):
        if self._source is not None:
            self.elapsed.emit(self._source.elapsedUSecs() // 1_000_000)

    def start(self, *, streaming=False):
        self._streaming = streaming
        try:
            from PySide6.QtMultimedia import QAudioSource
        except ImportError:
            self.failed.emit("Recording needs PySide6-Addons for microphone access.")
            return
        if sys.platform.startswith("linux"):
            self._probe = DeviceProbe(self, microphone=True)
            self._probe.checked.connect(self._checked)
            self._probe.start()
        else:
            self._open()

    def _checked(self, ok):
        if self.sender() is not self._probe: return
        self._probe.deleteLater()
        self._probe = None
        if ok: self._open()
        else: self.failed.emit(NO_INPUT)

    def _open(self):
        from PySide6.QtMultimedia import QAudioSource, QMediaDevices, QtAudio
        device = QMediaDevices.defaultAudioInput()
        if device.isNull():
            self.failed.emit(NO_INPUT)
            return
        fmt = input_format(device)
        if fmt is None:
            self.failed.emit("The microphone has no compatible 16-bit recording format.")
            return
        self._buffer = QBuffer(self)
        self._buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        self._source = QAudioSource(device, fmt, self)
        self._source.start(self._buffer)
        if self._source.error() != QtAudio.Error.NoError or self._source.state() == QtAudio.State.StoppedState:
            self.cancel()
            self.failed.emit(NO_INPUT)
            return
        self._source.stateChanged.connect(self._state_changed)
        self._clock.start(500)
        self._meter_cursor = 0
        self._level = 0.
        self._meter.start(50)
        self._limit.start(MAX_SECONDS * 1000)
        if self._streaming:
            self._sent = 0
            self._frame_bytes = fmt.bytesPerFrame()
            self._chunks.start()
            self.stream_started.emit(fmt.sampleRate(), fmt.channelCount())
        self.started.emit()

    def _measure_level(self):
        # Sample a bounded slice of recent Int16 audio without moving either recording cursor.
        if self._buffer is None: return
        data = self._buffer.buffer()
        end = len(data) & ~1
        start = max(self._meter_cursor, end - 9600)
        self._meter_cursor = end
        samples = memoryview(bytes(data[start:end])).cast("h")
        rms = math.sqrt(sum(x * x for x in samples) / len(samples)) if samples else 0.
        db = 20 * math.log10(max(1., rms) / 32768)
        # Speech spans a wide range. Rise immediately, then decay smoothly between syllables.
        level = max(self._level * .65, min(1., (db + 54) / 48))
        self._level = level if level > .015 else 0.
        self.level.emit(self._level)

    def _flush_pcm(self):
        if self._buffer is not None:
            self._send_pcm(self._buffer.buffer())

    def _send_pcm(self, buffer):
        # Copy just the new, whole PCM frames and leave the recording cursor untouched.
        end = len(buffer) - len(buffer) % self._frame_bytes
        if end > self._sent:
            chunk = bytes(buffer[self._sent:end])
            self._sent = end
            self.chunk.emit(chunk)

    def _state_changed(self, state):
        from PySide6.QtMultimedia import QtAudio
        if self.sender() is self._source and state == QtAudio.State.StoppedState:
            self.cancel()
            self.failed.emit(NO_INPUT)

    def finish(self):
        if self._source is None: return
        fmt = self._source.format()
        samples = self._stop()
        if len(samples) < fmt.bytesForDuration(200_000):
            self.failed.emit("The recording was too short. Try speaking for a little longer.")
            return
        if self._streaming:
            self._send_pcm(samples)
            self.recorded.emit(b"")
        else:
            self.recorded.emit(pcm_wav(samples, fmt.sampleRate(), fmt.channelCount()))

    def _stop(self):
        self._meter.stop()
        self.level.emit(0.)
        self._chunks.stop()
        self._clock.stop()
        self._limit.stop()
        source, self._source = self._source, None
        source.stop()
        source.deleteLater()
        buffer, self._buffer = self._buffer, None
        buffer.close()
        buffer.deleteLater()
        return buffer.data()

    def cancel(self):
        if self._probe is not None:
            probe, self._probe = self._probe, None
            probe.finished.connect(probe.deleteLater)
            probe.kill()
        if self._source is not None: self._stop()
