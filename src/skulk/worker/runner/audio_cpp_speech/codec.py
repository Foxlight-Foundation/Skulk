"""Audio conversion at the boundary of the audio.cpp speech server.

The server reads and writes WAV and raw PCM only. Skulk's speech API accepts
uploads in any common container and returns MP3, FLAC, Ogg or Opus on request,
and the bundled reference voices are MP3. This module converts between the
two: WAV and PCM are handled in process, and every other format goes through
an ``ffmpeg`` executable.
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import subprocess
import sys
import threading
import wave
from pathlib import Path
from typing import Final, cast

import numpy as np

from skulk.shared.models.model_cards import AudioResponseFormat

_FFMPEG_SECONDS: Final = 120.0
_MAX_DIAGNOSTIC_BYTES: Final = 64 * 1024
MAX_CONVERTED_BYTES: Final = 240 * 1024 * 1024
"""Most audio one conversion may produce.

Kept under the size the speech server accepts in one request, so a recording
that passes here is not then refused there. At 16 kHz mono 16-bit it is a
little over two hours.
"""
_FFMPEG_CODEC_ARGUMENTS: Final[dict[AudioResponseFormat, tuple[str, ...]]] = {
    AudioResponseFormat.Mp3: ("-f", "mp3"),
    AudioResponseFormat.Flac: ("-f", "flac"),
    AudioResponseFormat.Ogg: ("-c:a", "libvorbis", "-f", "ogg"),
    AudioResponseFormat.Opus: ("-c:a", "libopus", "-f", "opus"),
}


def ffmpeg_executable() -> Path:
    """Return an ``ffmpeg`` to convert with.

    The system executable on ``PATH`` is preferred; otherwise the one the
    ``imageio-ffmpeg`` package ships.

    Raises:
        RuntimeError: Neither is available. The message names the remedy.
    """
    system = shutil.which("ffmpeg")
    if system is not None:
        return Path(system)
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        bundled = Path(str(get_ffmpeg_exe()))
    except (ImportError, RuntimeError) as error:
        raise RuntimeError(
            "This speech request needs ffmpeg to convert audio, and none was "
            "found; install ffmpeg on this node, or send and request WAV or PCM"
        ) from error
    is_usable = (
        bundled.is_file() and bundled.suffix.lower() == ".exe"
        if sys.platform == "win32"
        else bundled.is_file() and os.access(bundled, os.X_OK)
    )
    if not is_usable:
        raise RuntimeError(
            "Skulk's bundled ffmpeg is not executable; install ffmpeg on this node"
        )
    return bundled


def _run_ffmpeg(arguments: list[str], data: bytes) -> bytes:
    """Pipe ``data`` through ffmpeg and return what it writes to standard output.

    The output is read as it is produced and counted against
    ``MAX_CONVERTED_BYTES``, so a small compressed upload that decodes to
    hours of audio is refused when it crosses the limit instead of being
    held in memory whole.

    Raises:
        ValueError: The audio could not be converted, or decodes to more
            than the limit.
        RuntimeError: ffmpeg is unavailable or did not finish in time.
    """
    command = [
        str(ffmpeg_executable()),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        *arguments,
    ]
    process = subprocess.Popen(  # noqa: S603 - resolved ffmpeg, fixed arguments
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    assert process.stdout is not None
    assert process.stderr is not None
    standard_input, standard_output, standard_error = (
        process.stdin,
        process.stdout,
        process.stderr,
    )
    diagnostics = bytearray()
    timed_out = threading.Event()

    def feed() -> None:
        # ffmpeg may stop reading early (bad input, or killed at the limit).
        with contextlib.suppress(OSError, ValueError):
            standard_input.write(data)
        with contextlib.suppress(OSError, ValueError):
            standard_input.close()

    def collect_diagnostics() -> None:
        with contextlib.suppress(OSError, ValueError):
            while block := standard_error.read(4096):
                if len(diagnostics) < _MAX_DIAGNOSTIC_BYTES:
                    diagnostics.extend(block)

    def expire() -> None:
        timed_out.set()
        with contextlib.suppress(OSError):
            process.kill()

    helpers = [
        threading.Thread(target=feed, daemon=True),
        threading.Thread(target=collect_diagnostics, daemon=True),
    ]
    for helper in helpers:
        helper.start()
    timer = threading.Timer(_FFMPEG_SECONDS, expire)
    timer.daemon = True
    timer.start()
    output = bytearray()
    too_long = False
    finished = False
    try:
        while block := standard_output.read(1024 * 1024):
            output.extend(block)
            if len(output) > MAX_CONVERTED_BYTES:
                too_long = True
                break
        if not too_long:
            # End of output is not yet the end of the process: ffmpeg closes
            # its output a moment before it exits. Wait for the exit, with
            # the timer still armed, so a finished conversion is never killed
            # and reported as a failure.
            process.wait()
            finished = True
    finally:
        timer.cancel()
        if not finished:
            with contextlib.suppress(OSError):
                process.kill()
            process.wait()
        for helper in helpers:
            helper.join(timeout=5)
        for stream in (standard_output, standard_error):
            with contextlib.suppress(OSError, ValueError):
                stream.close()
    if too_long:
        raise ValueError(
            "the audio is too long for this speech engine: it decodes to more "
            f"than {MAX_CONVERTED_BYTES // (1024 * 1024)} MiB"
        )
    if timed_out.is_set():
        raise RuntimeError("ffmpeg did not finish converting the audio in time")
    if process.returncode != 0 or not output:
        detail = bytes(diagnostics).decode("utf-8", errors="replace").strip()[-300:]
        raise ValueError(f"audio could not be converted: {detail or 'no output'}")
    return bytes(output)


def is_wav(data: bytes) -> bool:
    """Whether the bytes begin with a RIFF/WAVE header."""
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def _is_plain_pcm16_wav(data: bytes) -> bool:
    """Whether the bytes are a WAV with a complete header and 16-bit samples."""
    if not is_wav(data):
        return False
    try:
        with wave.open(io.BytesIO(data), "rb") as reader:
            declared = reader.getnframes() * reader.getnchannels() * reader.getsampwidth()
            return reader.getsampwidth() == 2 and 0 < declared <= len(data)
    except (wave.Error, EOFError):
        return False


def _streamed_wav_to_wav(data: bytes) -> bytes:
    """Rewrite a WAV that was written to a pipe so its header states real sizes.

    ffmpeg cannot seek back on a pipe, so the WAV it writes there declares an
    unknown length (and carries an extra ``LIST`` chunk). The audio.cpp server
    reads the declared length and fails. The samples are everything after the
    ``data`` chunk's header, whatever length that header claims.

    Raises:
        ValueError: The bytes have no ``fmt`` or ``data`` chunk, or are not
            mono 16-bit PCM.
    """
    if not is_wav(data):
        raise ValueError("audio conversion did not produce a WAV")
    offset = 12
    sample_rate: int | None = None
    while offset + 8 <= len(data):
        chunk = data[offset : offset + 4]
        size = int.from_bytes(data[offset + 4 : offset + 8], "little")
        body = offset + 8
        if chunk == b"fmt " and body + 16 <= len(data):
            channels = int.from_bytes(data[body + 2 : body + 4], "little")
            bits = int.from_bytes(data[body + 14 : body + 16], "little")
            if channels != 1 or bits != 16:
                raise ValueError("audio conversion did not produce mono 16-bit PCM")
            sample_rate = int.from_bytes(data[body + 4 : body + 8], "little")
        elif chunk == b"data":
            if sample_rate is None:
                break
            pcm = data[body:]
            return pcm16_to_wav(pcm[: len(pcm) - len(pcm) % 2], sample_rate)
        # A chunk is padded to an even length.
        offset = body + size + (size % 2)
    raise ValueError("audio conversion produced a WAV with no samples")


def to_wav(
    data: bytes,
    *,
    sample_rate: int | None = None,
    converted_rate: int | None = None,
) -> bytes:
    """Return the audio as a 16-bit WAV the audio.cpp server can read.

    A complete 16-bit WAV is returned unchanged when no rate is asked for.
    Anything else (another container, another sample format, a WAV with an
    incomplete header) is converted to mono 16-bit PCM.

    Args:
        data: Encoded audio in any container ffmpeg reads.
        sample_rate: Always resample to this rate, WAV or not.
        converted_rate: Rate to use only when the audio has to be converted
            anyway; a complete WAV still passes through at its own rate.
            ``None`` keeps the source rate.

    Raises:
        ValueError: The audio cannot be converted, or decodes to more than
            ``MAX_CONVERTED_BYTES``.
    """
    if sample_rate is None and _is_plain_pcm16_wav(data):
        return data
    arguments = ["-i", "pipe:0", "-ac", "1", "-c:a", "pcm_s16le"]
    rate = sample_rate if sample_rate is not None else converted_rate
    if rate is not None:
        arguments += ["-ar", str(rate)]
    return _streamed_wav_to_wav(_run_ffmpeg([*arguments, "-f", "wav", "pipe:1"], data))


def wav_to_pcm16(data: bytes) -> tuple[bytes, int]:
    """Return a WAV's samples as mono little-endian PCM16, and its sample rate.

    Raises:
        ValueError: The bytes are not a 16-bit PCM WAV.
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as reader:
            channels = reader.getnchannels()
            width = reader.getsampwidth()
            rate = reader.getframerate()
            frames = reader.readframes(reader.getnframes())
    except (wave.Error, EOFError) as error:
        raise ValueError("the speech server returned audio that is not WAV") from error
    if width != 2 or channels < 1:
        raise ValueError("the speech server returned WAV that is not 16-bit PCM")
    if channels > 1:
        samples = np.frombuffer(frames, dtype="<i2").reshape(-1, channels)
        mixed = cast("np.ndarray", samples.astype(np.float64).mean(axis=1))
        frames = mixed.astype("<i2").tobytes()
    return frames, rate


def pcm16_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    """Wrap mono little-endian PCM16 in a WAV container."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm)
    return buffer.getvalue()


def silence_pcm16(seconds: float, sample_rate: int) -> bytes:
    """Return this much silence as mono PCM16."""
    return b"\x00\x00" * max(0, int(seconds * sample_rate))


def append_silence(wav: bytes, seconds: float) -> bytes:
    """Return a mono 16-bit WAV with silence added at its end."""
    pcm, rate = wav_to_pcm16(wav)
    return pcm16_to_wav(pcm + silence_pcm16(seconds, rate), rate)


def encode_pcm16(
    pcm: bytes, sample_rate: int, response_format: AudioResponseFormat
) -> bytes:
    """Encode mono PCM16 into the response format a caller asked for.

    Raises:
        ValueError: The format has no encoder here.
        RuntimeError: The format needs ffmpeg and none is available.
    """
    if response_format == AudioResponseFormat.Pcm:
        return pcm
    if response_format == AudioResponseFormat.Wav:
        return pcm16_to_wav(pcm, sample_rate)
    codec = _FFMPEG_CODEC_ARGUMENTS.get(response_format)
    if codec is None:
        raise ValueError(
            f"the audio.cpp speech engine cannot encode {response_format.value}"
        )
    return _run_ffmpeg(
        [
            "-f",
            "s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            *codec,
            "pipe:1",
        ],
        pcm,
    )


def float_to_pcm16(samples: np.ndarray) -> bytes:
    """Convert mono float samples in ``[-1, 1]`` to little-endian PCM16."""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()
