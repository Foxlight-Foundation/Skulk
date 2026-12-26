# pyright: reportAny=false, reportMissingTypeStubs=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false
"""Single-node speech runner backed by upstream ``mlx_audio``.

The task loop and the output contract live in
:mod:`skulk.worker.runner.speech.shell`. This module is the ``mlx_audio`` half:
loading a staged model and calling it for synthesis and transcription.
"""

import base64
import binascii
import contextlib
import hashlib
import inspect
import io
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np

from skulk.shared.constants import SKULK_CACHE_HOME
from skulk.shared.models.model_cards import AudioCardKind, AudioResponseFormat
from skulk.shared.models.reference_voices import bundled_reference_voice_profile
from skulk.shared.types.audio import (
    AudioTranscriptionTaskParams,
    RealtimeAudioInputFrame,
    RealtimeAudioTranscriptionTaskParams,
)
from skulk.shared.types.common import ModelId
from skulk.shared.types.events import Event
from skulk.shared.types.tasks import (
    AudioTranscription,
    LoadModel,
    SpeechSynthesis,
    Task,
    TaskId,
)
from skulk.shared.types.worker.instances import BoundInstance
from skulk.shared.types.worker.runners import RunnerLoading, RunnerReady
from skulk.utils.channels import MpReceiver, MpSender
from skulk.worker.runner.bootstrap import logger
from skulk.worker.runner.speech.shell import (
    RealtimeSession,
    SpeechRunnerShell,
)
from skulk.worker.runner.speech.shell import (
    audio_upload_suffix as _audio_upload_suffix,
)
from skulk.worker.runner.speech.shell import (
    emit_partial_transcription_chunk as _emit_partial_transcription_chunk,
)
from skulk.worker.runner.speech.shell import (
    emit_streaming_audio_chunks as _emit_streaming_audio_chunks,
)
from skulk.worker.runner.speech.shell import (
    emit_streaming_terminal_audio_chunk as _emit_streaming_terminal_audio_chunk,
)

_DEFAULT_STAGED_TTS_VOICE = "af_heart"
_DEFAULT_TTS_MAX_TOKENS = 4096
_CANARY_MASK_COMPAT_MARKER = "_skulk_mask_dtype_compat"
_FFMPEG_AUDIO_RESPONSE_FORMATS = frozenset(
    {
        AudioResponseFormat.Mp3,
        AudioResponseFormat.Flac,
        AudioResponseFormat.Ogg,
        AudioResponseFormat.Opus,
    }
)


@dataclass(frozen=True)
class _CallableParameters:
    """Parameter support discovered from a model-specific callable."""

    params: frozenset[str]
    accepts_var_kwargs: bool


def _callable_parameters(fn: Callable[..., Any]) -> _CallableParameters | None:
    """Return accepted parameter names for ``fn`` when introspection works."""
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    params = set[str]()
    has_var_kwargs = False
    for name, parameter in signature.parameters.items():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kwargs = True
        else:
            params.add(name)
    return _CallableParameters(
        params=frozenset(params), accepts_var_kwargs=has_var_kwargs
    )


def _filter_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop ``None`` and parameters unsupported by a model-specific callable."""
    accepted = _callable_parameters(fn)
    if accepted is None or accepted.accepts_var_kwargs:
        return {k: v for k, v in kwargs.items() if v is not None}
    return {k: v for k, v in kwargs.items() if v is not None and k in accepted.params}


def _tts_max_tokens(fn: Callable[..., Any], requested: int | None) -> int | None:
    """Resolve a safe omitted TTS budget only for models declaring the control.

    Upstream TTS defaults are not a stable serving contract. Fish S2's 1024-token
    default, for example, hard-cuts an ordinary seven-word utterance at roughly
    five seconds. Keep explicit caller limits intact and avoid injecting an
    unknown keyword into models that expose only loose ``**kwargs``.
    """

    if requested is not None:
        return requested
    accepted = _callable_parameters(fn)
    if accepted is None or "max_tokens" not in accepted.params:
        return None
    return _DEFAULT_TTS_MAX_TOKENS


def _seed_tts_sampling(seed: int | None) -> None:
    """Reset MLX sampling for one speech request when the caller supplies a seed.

    Speech runners execute synthesis tasks serially, so resetting the process-global
    MLX generator immediately before ``model.generate`` cannot race another TTS task.
    Omitted seeds deliberately preserve the upstream generator's advancing state.

    Args:
        seed: Unsigned 32-bit sampling seed, or ``None`` to retain upstream behavior.
    """

    if seed is None:
        return
    import mlx.core as mx

    mx.random.seed(seed)


def _load_tts_reference_audio(audio_path: str, sample_rate: int) -> Any:
    """Decode reference audio as the waveform expected by MLX TTS models.

    Skulk calls ``model.generate`` directly rather than the upstream
    ``generate_audio`` convenience layer. That layer normally performs this
    decode and resample step before dispatching to model-family adapters; doing
    the same here keeps adapters that accept only MLX arrays compatible with
    the managed reference-audio path.

    Args:
        audio_path: Request-scoped local file containing the uploaded audio.
        sample_rate: Model input sample rate in hertz.

    Returns:
        The decoded mono MLX waveform returned by ``mlx_audio``.

    Side effects:
        Reads the request-scoped file and may allocate a resampled waveform.
    """

    from mlx_audio.utils import load_audio

    with _decodable_audio(str(audio_path)) as decodable_path:
        return load_audio(decodable_path, sample_rate=sample_rate)


def _install_attention_mask_dtype_compat(attention_type: type[Any]) -> None:
    """Cast additive masks to the attention input dtype for one upstream class."""

    if getattr(attention_type, _CANARY_MASK_COMPAT_MARKER, False):
        return
    original_call = cast(Callable[..., Any], attention_type.__call__)

    def _compatible_call(
        self: Any,
        x: Any,
        mask: Any | None = None,
        cache: Any | None = None,
    ) -> Any:
        projection_dtype = self.q_proj.weight.dtype
        if mask is not None and mask.dtype != projection_dtype:
            mask = mask.astype(projection_dtype)
        return original_call(self, x, mask=mask, cache=cache)

    attention_type.__call__ = _compatible_call
    setattr(attention_type, _CANARY_MASK_COMPAT_MARKER, True)


def _install_canary_compatibility() -> None:
    """Install runtime compatibility required by upstream bfloat16 Canary."""

    import mlx.core as mx
    from mlx_audio.stt.models.canary.decoder import (
        MultiHeadCrossAttention,
        MultiHeadSelfAttention,
    )

    _install_attention_mask_dtype_compat(MultiHeadSelfAttention)
    if getattr(MultiHeadCrossAttention, _CANARY_MASK_COMPAT_MARKER, False):
        return

    def _compatible_cross_attention(
        self: Any,
        x: Any,
        encoder_output: Any,
        encoder_mask: Any | None = None,
        cache: Any | None = None,
    ) -> Any:
        batch_size, target_length, _ = x.shape
        query = self.q_proj(x).reshape(
            batch_size, target_length, self.n_heads, self.head_dim
        )
        query = query.transpose(0, 2, 1, 3)
        if cache is not None:
            key, value = cache
        else:
            source_length = encoder_output.shape[1]
            key = self.k_proj(encoder_output).reshape(
                batch_size, source_length, self.n_heads, self.head_dim
            )
            value = self.v_proj(encoder_output).reshape(
                batch_size, source_length, self.n_heads, self.head_dim
            )
            key = key.transpose(0, 2, 1, 3)
            value = value.transpose(0, 2, 1, 3)
        attention_mask = None
        if encoder_mask is not None:
            attention_mask = encoder_mask[:, None, None, :].astype(query.dtype)
            attention_mask = mx.where(
                attention_mask == 0,
                mx.array(-1e9, dtype=query.dtype),
                mx.array(0.0, dtype=query.dtype),
            )
        output = cast(Any, mx).fast.scaled_dot_product_attention(
            query,
            key,
            value,
            scale=self.scale,
            mask=attention_mask,
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch_size, target_length, -1)
        return self.out_proj(output), (key, value)

    MultiHeadCrossAttention.__call__ = _compatible_cross_attention
    setattr(MultiHeadCrossAttention, _CANARY_MASK_COMPAT_MARKER, True)


def _first_non_empty_text(*values: str | None) -> str | None:
    """Return the first non-empty text value from OpenAI-style STT aliases."""
    for value in values:
        if value:
            return value
    return None


def _stt_generate_kwargs(
    fn: Callable[..., Any], params: AudioTranscriptionTaskParams
) -> dict[str, Any]:
    """Build model-aware STT generation kwargs from the shared task params."""
    accepted = _callable_parameters(fn)
    if accepted is not None and "initial_prompt" in accepted.params:
        granularities = {
            granularity.lower() for granularity in params.timestamp_granularities
        }
        word_timestamps = params.word_timestamps or "word" in granularities
        return_timestamps = bool(granularities) if granularities else None
        return {
            "language": params.language,
            "task": "translate" if params.translate_to_english else None,
            "initial_prompt": _first_non_empty_text(
                params.prompt, params.context, params.text
            ),
            "temperature": params.temperature,
            "sample_len": params.max_tokens,
            "chunk_duration": params.chunk_duration,
            "stream": params.stream,
            "return_timestamps": return_timestamps,
            "word_timestamps": word_timestamps,
            "verbose": True,
        }
    return {
        # Canary treats ``language`` as both source and target, so emitting the
        # generic alias here would overwrite the explicit English target.
        "language": None if params.translate_to_english else params.language,
        "task": "translate" if params.translate_to_english else None,
        "source_lang": params.language,
        "target_lang": "en" if params.translate_to_english else params.language,
        "source_language": params.language,
        "target_language": "en" if params.translate_to_english else None,
        "use_pnc": True if params.translate_to_english else None,
        "no_repeat_ngram_size": 3 if params.translate_to_english else None,
        "prompt": params.prompt,
        "temperature": params.temperature,
        "max_tokens": params.max_tokens,
        "chunk_duration": params.chunk_duration,
        "frame_threshold": params.frame_threshold,
        "stream": params.stream,
        "context": params.context,
        "prefill_step_size": params.prefill_step_size,
        "text": params.text or params.prompt,
        "word_timestamps": params.word_timestamps,
        "timestamp_granularities": list(params.timestamp_granularities)
        if params.timestamp_granularities
        else None,
        "verbose": True,
    }


def _to_numpy_audio(audio: Any) -> np.ndarray:
    """Normalize model-emitted audio arrays to numpy for ``mlx_audio`` encoding."""
    if isinstance(audio, np.ndarray):
        return audio
    return np.array(audio)


def _result_audio_and_sample_rate(result: Any) -> tuple[Any | None, int | None]:
    """Extract audio payload and sample rate from common mlx-audio result shapes."""
    if isinstance(result, dict):
        audio = result.get("audio")
        sample_rate = result.get("sample_rate")
    elif isinstance(result, tuple) and len(result) >= 2:
        audio, sample_rate = result[0], result[1]
    elif isinstance(result, np.ndarray):
        audio = result
        sample_rate = None
    else:
        audio = getattr(result, "audio", None)
        sample_rate = getattr(result, "sample_rate", None)
    return audio, sample_rate if isinstance(sample_rate, int) else None


def _bundled_ffmpeg_executable() -> Path:
    """Return the executable supplied by Skulk's hard encoder dependency."""
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as exc:
        raise RuntimeError(
            "Skulk's bundled FFmpeg encoder is unavailable; reinstall Skulk "
            "to restore encoded speech output"
        ) from exc

    try:
        executable = Path(get_ffmpeg_exe()).resolve()
    except RuntimeError as exc:
        raise RuntimeError(
            "Skulk's bundled FFmpeg encoder could not be resolved; reinstall "
            "Skulk to restore encoded speech output"
        ) from exc
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise RuntimeError(
            "Skulk's bundled FFmpeg encoder is not executable; reinstall Skulk "
            "to restore encoded speech output"
        )
    return executable


_cached_ffmpeg_key: tuple[str, str] | None = None
_cached_ffmpeg_executable: Path | None = None
_cached_bundled_ref_audio: dict[tuple[str, int], Any] = {}


def _load_bundled_tts_reference_audio(audio_path: str, sample_rate: int) -> Any:
    """Cache decoded bundled reference voice waveforms across TTS requests."""
    key = (audio_path, sample_rate)
    cached = _cached_bundled_ref_audio.get(key)
    if cached is not None:
        return cached
    waveform = _load_tts_reference_audio(audio_path, sample_rate)
    if len(_cached_bundled_ref_audio) >= 8:
        _cached_bundled_ref_audio.pop(next(iter(_cached_bundled_ref_audio)))
    _cached_bundled_ref_audio[key] = waveform
    return waveform


def _ensure_ffmpeg_available() -> Path:
    """Expose a bundled encoder to ``mlx_audio`` when none is on ``PATH``."""
    global _cached_ffmpeg_key, _cached_ffmpeg_executable  # noqa: PLW0603
    cache_key = (os.environ.get("PATH", ""), os.fspath(SKULK_CACHE_HOME))
    if (
        _cached_ffmpeg_key == cache_key
        and _cached_ffmpeg_executable is not None
        and _cached_ffmpeg_executable.is_file()
        and os.access(_cached_ffmpeg_executable, os.X_OK)
    ):
        return _cached_ffmpeg_executable
    system_executable = shutil.which("ffmpeg")
    if system_executable is not None:
        _cached_ffmpeg_key = cache_key
        _cached_ffmpeg_executable = Path(system_executable)
        return _cached_ffmpeg_executable

    bundled_executable = _bundled_ffmpeg_executable()
    shim_directory = SKULK_CACHE_HOME / "bin"
    shim_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    shim_directory.chmod(0o700)
    ffmpeg_shim = shim_directory / "ffmpeg"
    temporary_shim = shim_directory / f".ffmpeg-{os.getpid()}-{time.monotonic_ns()}"
    try:
        temporary_shim.symlink_to(bundled_executable)
        os.replace(temporary_shim, ffmpeg_shim)
    finally:
        temporary_shim.unlink(missing_ok=True)

    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    shim_directory_text = os.fspath(shim_directory)
    if shim_directory_text not in path_entries:
        os.environ["PATH"] = os.pathsep.join(
            (shim_directory_text, *filter(None, path_entries))
        )

    resolved_executable = shutil.which("ffmpeg")
    if resolved_executable is None:
        raise RuntimeError(
            "Skulk prepared its bundled FFmpeg encoder but mlx-audio cannot "
            "discover it on PATH"
        )
    _cached_ffmpeg_key = (os.environ.get("PATH", ""), os.fspath(SKULK_CACHE_HOME))
    _cached_ffmpeg_executable = Path(resolved_executable)
    return _cached_ffmpeg_executable


# Formats mlx-audio decodes itself (through miniaudio). Every other upload, the
# MP4 or WebM a browser records included, is decoded through ffmpeg.
_NATIVELY_DECODED_AUDIO_SUFFIXES: Final = frozenset({".wav", ".mp3", ".flac"})


def _is_natively_decoded(audio_path: str) -> bool:
    """Whether mlx-audio decodes this file itself, judged by name and content.

    The name alone is not trusted: an upload called ``recording.wav`` can hold
    MP4. Only a WAV, MP3 or FLAC name whose first bytes match that format
    passes through unconverted.
    """
    suffix = Path(audio_path).suffix.lower()
    if suffix not in _NATIVELY_DECODED_AUDIO_SUFFIXES:
        return False
    try:
        with open(audio_path, "rb") as audio_file:
            head = audio_file.read(12)
    except OSError:
        return False
    if suffix == ".wav":
        return head[:4] == b"RIFF" and head[8:12] == b"WAVE"
    if suffix == ".flac":
        return head[:4] == b"fLaC"
    # MP3: an ID3 tag, or an MPEG audio frame sync.
    return head[:3] == b"ID3" or (
        len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0
    )


# Bound on converting one upload to WAV; generous for minutes-long recordings.
_UPLOAD_CONVERSION_SECONDS: Final = 120.0


@contextlib.contextmanager
def _decodable_audio(audio_path: str) -> Iterator[str]:
    """Yield a path mlx-audio can decode without system audio tools.

    mlx-audio decodes browser recordings (MP4 from Safari, WebM from Chrome)
    and other compressed formats by running both ``ffmpeg`` and ``ffprobe``
    from ``PATH``. A Mac without Homebrew's ffmpeg, which is most of them, has
    neither, and Skulk's bundled ffmpeg comes without ffprobe, so dashboard
    voice input failed with "ffmpeg not found". Such a file is converted here
    to a WAV beside it with whichever ffmpeg is available (the system's, else
    the bundled one), and mlx-audio decodes that itself. WAV, MP3 and FLAC
    pass through untouched.

    Args:
        audio_path: Request-scoped local file about to be decoded.

    Yields:
        The path to decode: the original, or a temporary WAV removed on exit.

    Raises:
        RuntimeError: ffmpeg is unavailable, failed, or did not finish in time.
    """
    if _is_natively_decoded(audio_path):
        yield audio_path
        return
    ffmpeg = _ensure_ffmpeg_available()
    converted = f"{audio_path}.decoded.wav"
    # Recorded speech is private: create the file owner-only before ffmpeg
    # overwrites it, since ffmpeg would create it with the default umask and
    # the temporary directory can be shared between accounts on Linux.
    os.close(os.open(converted, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    try:
        try:
            completed = subprocess.run(
                [
                    os.fspath(ffmpeg),
                    "-nostdin",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    audio_path,
                    "-vn",
                    "-f",
                    "wav",
                    converted,
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=_UPLOAD_CONVERSION_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                "Converting the uploaded audio for transcription timed out"
            ) from error
        if completed.returncode != 0:
            detail = completed.stderr.decode("utf-8", "replace").strip()[-500:]
            raise RuntimeError(f"Could not decode the uploaded audio: {detail}")
        yield converted
    finally:
        with contextlib.suppress(OSError):
            os.unlink(converted)


def _encode_audio(
    audio: np.ndarray, sample_rate: int, response_format: AudioResponseFormat
) -> bytes:
    """Encode PCM audio into the requested response format."""
    if response_format == AudioResponseFormat.Pcm:
        normalized = np.squeeze(np.asarray(audio, dtype=np.float32))
        if normalized.ndim != 1:
            raise ValueError(
                "Raw PCM speech output must be mono; multi-channel audio is unsupported"
            )
        clipped = np.clip(normalized, -1.0, 1.0)
        return (clipped * 32767.0).astype("<i2").tobytes()

    if response_format in _FFMPEG_AUDIO_RESPONSE_FORMATS:
        _ensure_ffmpeg_available()

    from mlx_audio.audio_io import write as audio_write

    buffer = io.BytesIO()
    audio_write(buffer, audio, sample_rate, format=response_format.value)
    return buffer.getvalue()


def _load_speech_model(local_path: Path, audio_kind: AudioCardKind | None) -> Any:
    """Load a staged ``mlx_audio`` model using the card-declared speech kind.

    The generic upstream loader infers the category from repo/config names. That
    breaks for some staged Skulk paths because ``owner--repo`` normalization can
    bias the inference toward a TTS package before the STT family token is tried.
    The card already declares the serving kind, so prefer the category-specific
    loader and keep the generic path only for legacy cards without ``[audio]``.
    """
    if audio_kind == AudioCardKind.SpeechToText:
        from mlx_audio.stt.utils import load_model

        return load_model(local_path)
    if audio_kind == AudioCardKind.TextToSpeech:
        from mlx_audio.tts.utils import load_model

        return load_model(local_path)

    from mlx_audio.utils import load_model

    return load_model(str(local_path))


def _resolve_staged_voice_path(
    local_model_path: Path | None, requested_voice: str | None
) -> str | None:
    """Resolve named Kokoro voices to staged ``voices/*.safetensors`` assets."""
    if local_model_path is None:
        return requested_voice
    voices_dir = local_model_path / "voices"
    if not voices_dir.is_dir():
        return requested_voice
    voice = requested_voice or _DEFAULT_STAGED_TTS_VOICE
    if Path(voice).name != voice:
        raise ValueError("Staged TTS voice names must not include path components")
    staged_voice_path = voices_dir / (
        voice if voice.endswith(".safetensors") else f"{voice}.safetensors"
    )
    resolved_model_path = local_model_path.resolve(strict=True)
    resolved_voices_dir = voices_dir.resolve(strict=True)
    try:
        resolved_voices_dir.relative_to(resolved_model_path)
        resolved_voice_path = staged_voice_path.resolve(strict=True)
        resolved_voice_path.relative_to(resolved_voices_dir)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Staged TTS voice {voice!r} was not found as a regular voice file"
        ) from exc
    except ValueError as exc:
        raise ValueError(
            "Staged TTS voice files and voices directory must stay under voices/"
        ) from exc
    if resolved_voice_path.is_file():
        return str(resolved_voice_path)
    raise FileNotFoundError(
        f"Staged TTS voice {voice!r} was not found as a regular voice file"
    )


def _transcription_text(result: Any) -> str:
    """Extract transcript text from common ``mlx_audio`` STT result shapes."""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        text = result.get("text") or result.get("transcript")
        return text if isinstance(text, str) else ""
    text = getattr(result, "text", None)
    if isinstance(text, str):
        return text
    transcript = getattr(result, "transcript", None)
    return transcript if isinstance(transcript, str) else ""


def _transcription_language(result: Any) -> str | None:
    """Extract detected/requested language from a model result when present."""
    if isinstance(result, dict):
        language = result.get("language")
    else:
        language = getattr(result, "language", None)
    return language if isinstance(language, str) else None


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    return None


def _segment_value(
    value: Any,
) -> str | int | float | bool | None:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _normalize_segment(
    raw_segment: Any,
    fallback_index: int,
) -> dict[str, str | int | float | bool | None]:
    """Normalize dict/object segment metadata without depending on one STT schema."""
    if isinstance(raw_segment, dict):
        raw_mapping = cast(dict[str, object], raw_segment)

        def get_value(name: str, default: object | None = None) -> object | None:
            return raw_mapping.get(name, default)
    else:

        def get_value(name: str, default: object | None = None) -> object | None:
            return getattr(raw_segment, name, default)

    segment_id = _coerce_int(
        get_value("id", get_value("segment_index", fallback_index))
    )
    text = get_value("text", "")
    start = _coerce_float(get_value("start", get_value("start_time")))
    end = _coerce_float(get_value("end", get_value("end_time")))
    language = get_value("language")
    segment: dict[str, str | int | float | bool | None] = {
        "id": segment_id if segment_id is not None else fallback_index,
        "text": text if isinstance(text, str) else "",
        "start": start,
        "end": end,
    }
    if isinstance(language, str):
        segment["language"] = language
    for key in ("confidence", "is_final"):
        value = get_value(key)
        if value is not None:
            segment[key] = _segment_value(value)
    return segment


def _extract_segments(
    result: Any,
    start_index: int,
) -> list[dict[str, str | int | float | bool | None]]:
    """Extract any segment list, or synthesize one from chunk timestamps."""
    if isinstance(result, dict):
        segments = result.get("segments")
        has_direct_timestamps = "start_time" in result or "start" in result
    else:
        segments = getattr(result, "segments", None)
        has_direct_timestamps = any(
            hasattr(result, name) for name in ("start_time", "start", "end_time", "end")
        )
    if isinstance(segments, Iterable) and not isinstance(segments, (str, bytes, dict)):
        return [
            _normalize_segment(segment, start_index + index)
            for index, segment in enumerate(segments)
        ]
    if has_direct_timestamps:
        return [_normalize_segment(result, start_index)]
    return []


def _iter_result_chunks(result: Any) -> Iterable[Any]:
    """Treat generator-style STT output as chunks without splitting strings/dicts."""
    if isinstance(result, (str, bytes, dict)):
        return (result,)
    if isinstance(result, Iterable):
        return result
    return (result,)


def _normalize_transcription_result(
    result: Any,
) -> tuple[str, str | None, list[dict[str, str | int | float | bool | None]]]:
    """Normalize STT result text, language, and segments for API formatting."""
    text_parts: list[str] = []
    segments: list[dict[str, str | int | float | bool | None]] = []
    language: str | None = None
    for chunk in _iter_result_chunks(result):
        chunk_text = _transcription_text(chunk)
        if chunk_text:
            text_parts.append(chunk_text)
        if language is None:
            language = _transcription_language(chunk)
        segments.extend(_extract_segments(chunk, len(segments)))

    text = "".join(text_parts).strip()
    if not text and segments:
        text = " ".join(
            segment_text
            for segment in segments
            if isinstance((segment_text := segment.get("text")), str)
        ).strip()
    return text, language, segments


class Runner(SpeechRunnerShell):
    """Runner process for single-node ``mlx_audio`` speech models."""

    realtime_unavailable_message = (
        "mounted STT model does not expose create_streaming_session"
    )

    def __init__(
        self,
        bound_instance: BoundInstance,
        event_sender: MpSender[Event],
        task_receiver: MpReceiver[Task],
        cancel_receiver: MpReceiver[TaskId],
        realtime_audio_receiver: MpReceiver[RealtimeAudioInputFrame] | None = None,
    ) -> None:
        self.model: Any = None
        self.local_model_path: Path | None = None
        super().__init__(
            bound_instance,
            event_sender,
            task_receiver,
            cancel_receiver,
            realtime_audio_receiver,
        )

    def _release_model(self) -> None:
        """Drop the in-process model so its memory can be reclaimed."""
        self.model = None

    def _require_loaded(self) -> None:
        """Refuse inference before ``LoadModel`` has produced a model."""
        assert self.model is not None

    def _load_model(self, task: LoadModel) -> None:
        """Load the local staged ``mlx_audio`` model."""
        logger.info("speech runner loading")
        self.update_status(RunnerLoading())
        self.acknowledge_task(task)

        model_id = self.shard_metadata.model_card.model_id
        from skulk.download.download_utils import build_model_path
        from skulk.shared.types.common import ModelId

        local_path = build_model_path(
            ModelId(model_id),
            self.shard_metadata.model_card.source_revision,
            (
                self.shard_metadata.model_card.artifact_bundle.root
                if self.shard_metadata.model_card.artifact_bundle is not None
                else None
            ),
        )
        self.local_model_path = local_path
        logger.info(f"loading speech model from local path: {local_path}")
        audio_config = self.shard_metadata.model_card.audio
        audio_kind = audio_config.kind if audio_config is not None else None
        self.model = _load_speech_model(local_path, audio_kind)
        try:
            from skulk.worker.engines.mlx.utils_mlx import limit_mlx_buffer_cache

            limit_mlx_buffer_cache()
        except Exception:  # noqa: BLE001 - best-effort Metal cache cap on speech runners
            pass
        if self.shard_metadata.model_card.family == "canary":
            _install_canary_compatibility()
        self.current_status = RunnerReady()
        logger.info(
            f"speech runner ready in {time.time() - self.setup_start_time:.1f}s"
        )

    def _open_realtime_session(
        self, params: RealtimeAudioTranscriptionTaskParams
    ) -> Callable[[], RealtimeSession] | None:
        """Bind the model's upstream incremental session to this call's settings."""
        create_session = getattr(self.model, "create_streaming_session", None)
        if not callable(create_session):
            return None
        session_kwargs = _filter_kwargs(
            create_session,
            {
                "temperature": params.temperature,
                "transcription_delay_ms": params.transcription_delay_ms,
            },
        )
        return lambda: cast(RealtimeSession, create_session(**session_kwargs))

    def _run_stt(
        self, task: AudioTranscription
    ) -> tuple[str, str | None, list[dict[str, str | int | float | bool | None]]]:
        """Write uploaded audio to a temp file and call the STT model."""
        assert self.model is not None
        params = task.task_params
        if params.audio_data is None:
            raise ValueError("No audio payload received")
        try:
            audio_bytes = base64.b64decode(
                params.audio_data.encode("ascii"), validate=True
            )
        except binascii.Error as exc:
            raise ValueError("Invalid base64 audio payload") from exc

        actual_sha256 = hashlib.sha256(audio_bytes).hexdigest()
        if actual_sha256 != params.audio_sha256:
            raise ValueError("Audio payload checksum mismatch")

        tmp_path: str | None = None
        try:
            suffix = _audio_upload_suffix(params.filename, params.content_type)
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
                tmp_file.write(audio_bytes)
                tmp_path = tmp_file.name

            generate = self.model.generate
            generate_kwargs = _stt_generate_kwargs(generate, params)
            filtered_kwargs = _filter_kwargs(generate, generate_kwargs)
            # A model may return a generator that reads the file only while it
            # is consumed, so normalize before the converted copy is removed.
            with _decodable_audio(tmp_path) as decodable_path:
                result = generate(decodable_path, **filtered_kwargs)
                return _normalize_transcription_result(result)
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    logger.warning(
                        f"Failed to remove temporary speech upload {tmp_path}"
                    )

    def _stream_stt(self, task: AudioTranscription) -> None:
        """Emit true model-provided deltas for one uploaded audio request."""

        assert self.model is not None
        params = task.task_params
        if params.audio_data is None:
            raise ValueError("No audio payload received")
        try:
            audio_bytes = base64.b64decode(
                params.audio_data.encode("ascii"), validate=True
            )
        except binascii.Error as exc:
            raise ValueError("Invalid base64 audio payload") from exc
        if hashlib.sha256(audio_bytes).hexdigest() != params.audio_sha256:
            raise ValueError("Audio payload checksum mismatch")

        tmp_path: str | None = None
        try:
            suffix = _audio_upload_suffix(params.filename, params.content_type)
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
                tmp_file.write(audio_bytes)
                tmp_path = tmp_file.name
            generate = self.model.generate
            # The model reads the file while the iterator runs, so the
            # converted copy lives until the stream ends.
            with _decodable_audio(tmp_path) as decodable_path:
                generated = generate(
                    decodable_path,
                    **_filter_kwargs(generate, _stt_generate_kwargs(generate, params)),
                )
                if isinstance(generated, (str, bytes, dict)) or not isinstance(
                    generated, Iterable
                ):
                    raise RuntimeError(
                        "mounted STT model did not return a streaming transcript iterator"
                    )
                for result in generated:
                    if self._is_cancelled(task.task_id):
                        return
                    delta = _transcription_text(result)
                    if not delta:
                        continue
                    _emit_partial_transcription_chunk(
                        event_sender=self.event_sender,
                        command_id=task.command_id,
                        model_id=self.shard_metadata.model_card.model_id,
                        text=delta,
                    )
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)

    def _iter_tts_results(
        self, task: SpeechSynthesis, *, stream: bool
    ) -> Iterable[Any]:
        """Call the TTS model and normalize its result into an iterable."""
        assert self.model is not None
        params = task.task_params
        bundled_profile = (
            bundled_reference_voice_profile(params.reference_voice_profile)
            if params.reference_voice_profile is not None
            else None
        )
        reference_path: str | None = None
        try:
            if params.reference_audio_data is not None:
                suffix = _audio_upload_suffix(
                    params.reference_audio_filename,
                    params.reference_audio_content_type,
                )
                with tempfile.NamedTemporaryFile(
                    suffix=suffix,
                    delete=False,
                ) as reference_file:
                    reference_file.write(params.reference_audio_data)
                    reference_path = reference_file.name
            generate = self.model.generate
            sample_rate = int(getattr(self.model, "sample_rate", 24000))
            if reference_path is not None:
                reference_audio = _load_tts_reference_audio(reference_path, sample_rate)
            elif params.reference_audio is not None:
                reference_audio = _load_tts_reference_audio(
                    params.reference_audio, sample_rate
                )
            elif bundled_profile is not None:
                reference_audio = _load_bundled_tts_reference_audio(
                    str(bundled_profile.audio_path), sample_rate
                )
            else:
                reference_audio = None
            reference_text = (
                bundled_profile.transcript
                if bundled_profile is not None
                else params.reference_text
            )
            generate_kwargs = {
                "voice": (
                    None
                    if bundled_profile is not None
                    else _resolve_staged_voice_path(self.local_model_path, params.voice)
                ),
                "speed": params.speed,
                "instruct": params.instruct,
                "lang_code": params.lang_code,
                "ref_audio": reference_audio,
                "ref_text": reference_text,
                "guidance_method": (
                    "apg"
                    if reference_audio is not None
                    and getattr(self.shard_metadata.model_card, "family", None)
                    == "longcat_audiodit"
                    else None
                ),
                "temperature": params.temperature,
                "top_p": params.top_p,
                "top_k": params.top_k,
                "repetition_penalty": params.repetition_penalty,
                "stream": stream,
                "streaming_interval": params.streaming_interval if stream else None,
                "max_tokens": _tts_max_tokens(generate, params.max_tokens),
            }
            filtered_kwargs = _filter_kwargs(generate, generate_kwargs)

            _seed_tts_sampling(params.seed)
            generated = generate(params.input_text, **filtered_kwargs)
            if isinstance(
                generated, (str, bytes, dict, tuple, np.ndarray)
            ) or not isinstance(generated, Iterable):
                generated = (generated,)
            yield from generated
        finally:
            if reference_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(reference_path)

    def _run_tts(self, task: SpeechSynthesis) -> tuple[bytes, int]:
        """Generate and encode the complete TTS response."""
        assert self.model is not None
        params = task.task_params

        audio_chunks: list[np.ndarray] = []
        sample_rate: int | None = None
        for result in self._iter_tts_results(task, stream=False):
            if self._is_cancelled(task.task_id):
                break
            result_audio, result_sample_rate = _result_audio_and_sample_rate(result)
            if result_audio is None:
                continue
            if result_sample_rate is None:
                model_sample_rate = getattr(self.model, "sample_rate", None)
                result_sample_rate = (
                    model_sample_rate if isinstance(model_sample_rate, int) else None
                )
            if result_sample_rate is None:
                raise ValueError("No audio sample rate returned")
            audio_chunks.append(_to_numpy_audio(result_audio))
            if sample_rate is None:
                sample_rate = result_sample_rate

        if self._is_cancelled(task.task_id):
            return b"", sample_rate or 1
        if not audio_chunks or sample_rate is None:
            raise ValueError("No audio generated")
        audio = (
            audio_chunks[0] if len(audio_chunks) == 1 else np.concatenate(audio_chunks)
        )
        return _encode_audio(audio, sample_rate, params.response_format), sample_rate

    def _stream_tts(self, task: SpeechSynthesis, model_id: ModelId) -> None:
        """Generate streaming TTS chunks and emit each encoded segment promptly."""
        assert self.model is not None
        params = task.task_params
        chunk_index = 0
        sample_rate: int | None = None

        for result in self._iter_tts_results(task, stream=True):
            if self._is_cancelled(task.task_id):
                return
            result_audio, result_sample_rate = _result_audio_and_sample_rate(result)
            if result_audio is None:
                continue
            if result_sample_rate is None:
                model_sample_rate = getattr(self.model, "sample_rate", None)
                result_sample_rate = (
                    model_sample_rate if isinstance(model_sample_rate, int) else None
                )
            if result_sample_rate is None:
                raise ValueError("No audio sample rate returned")

            encoded_audio = _encode_audio(
                _to_numpy_audio(result_audio),
                result_sample_rate,
                params.response_format,
            )
            chunk_index = _emit_streaming_audio_chunks(
                event_sender=self.event_sender,
                command_id=task.command_id,
                model_id=model_id,
                encoded_audio=encoded_audio,
                response_format=params.response_format,
                sample_rate=result_sample_rate,
                chunk_index=chunk_index,
                is_final=False,
            )
            sample_rate = result_sample_rate

        if self._is_cancelled(task.task_id):
            return
        if chunk_index == 0 or sample_rate is None:
            raise ValueError("No audio generated")
        _emit_streaming_terminal_audio_chunk(
            event_sender=self.event_sender,
            command_id=task.command_id,
            model_id=model_id,
            response_format=params.response_format,
            sample_rate=sample_rate,
            chunk_index=chunk_index,
        )
