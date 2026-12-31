"""Audio through the gateway: speech to text (``/v1/audio/transcriptions``) and text to speech
(``/v1/audio/speech``), in OpenAI's API shape, called through LiteLLM.

The caller names the model the way LiteLLM does: ``whisper-1``, ``gpt-4o-transcribe``, ``tts-1``,
``gpt-4o-mini-tts`` (OpenAI), or ``groq/whisper-large-v3`` and other ``<provider>/<model>`` ids. The
provider's key comes from the gateway's environment, as for any other call. The profile's
``policy.providers`` must list that provider. Each call is traced like a chat call (tags, profile,
latency, the cost LiteLLM reports) and, with content tracing on, the transcript or the spoken text.
The audio itself is never stored.

``local/whisper-<size>`` (``tiny``, ``base``, ``small``, ``medium``, ``large-v3``, ``turbo``, ...) transcribes
on this machine with faster-whisper (``llmswitchboard[whisper]``): free, offline, no key, allowed by every
policy. Each size is downloaded once (Hugging Face cache, or ``LLMSWITCHBOARD_WHISPER_DIR``) and kept loaded.
``LLMSWITCHBOARD_WHISPER_DEVICE`` (``auto``, ``cpu``, ``cuda``) and ``LLMSWITCHBOARD_WHISPER_COMPUTE`` (``auto``,
``int8``, ``float16``, ...) tune it.
"""

from __future__ import annotations

import io
import logging
import os
import threading
from typing import Any

from llmswitchboard.catalog import Offer
from llmswitchboard.client import TransportResult, split_subscription_providers

log = logging.getLogger("llmswitchboard.audio")
LOCAL = "local"
LOCAL_PREFIX = "local/whisper-"
MAX_UPLOAD = 25 * 1024 * 1024  # OpenAI's limit for one transcription upload
TRANSCRIPTION_FORMATS = {"json", "text", "srt", "verbose_json", "vtt"}
SPEECH_FORMATS = {"mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac", "flac": "audio/flac",
                  "wav": "audio/wav", "pcm": "audio/pcm"}


class AudioError(ValueError):
    """A request the gateway refuses before calling the provider."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def provider_of(model: str) -> str:
    """The LiteLLM provider of an audio model id (``whisper-1`` -> openai, ``groq/...`` -> groq)."""

    if model.startswith(LOCAL_PREFIX):
        size = model.removeprefix(LOCAL_PREFIX)
        if size not in local_sizes():
            raise AudioError(f"Unknown local Whisper size {size!r}: use one of {', '.join(local_sizes())}")
        return LOCAL
    import litellm

    try:
        return litellm.get_llm_provider(model)[1]
    except Exception as exc:  # noqa: BLE001 - LiteLLM raises several types for unknown ids
        raise AudioError(f"Unknown audio model {model!r}: use a LiteLLM id such as whisper-1 or groq/whisper-large-v3") from exc


def refusal(client: Any, provider: str) -> str | None:
    """Why this profile's policy refuses ``provider``, or None. Subscriptions offer no audio."""

    providers = getattr(getattr(getattr(client, "selector", None), "policy", None), "providers", None)
    if providers is None or provider == LOCAL:  # local Whisper: nothing leaves this machine, nothing is billed
        return None
    _, paid = split_subscription_providers(providers)
    if paid is None or provider in paid:
        return None
    return f"this gateway profile does not allow {provider} (add {provider} to policy.providers)"


def route(model: str, provider: str) -> Offer:
    """A direct route for the trace. Prices are left at 0: audio is billed by second or character,
    so the trace uses the cost LiteLLM reports instead of a per-token estimate."""

    name = model.split("/", 1)[1] if model.startswith(f"{provider}/") else model
    return Offer(route="direct", provider=provider, model_id=name, litellm_model=model, key=name,
                 input_cost_per_token=0.0, output_cost_per_token=0.0,
                 api_key_env=f"{provider.upper()}_API_KEY")


def _cost(response: Any, model: str, call_type: str, prompt: str = "") -> float | None:
    hidden = getattr(response, "_hidden_params", None) or {}
    cost = hidden.get("response_cost") if isinstance(hidden, dict) else None
    if cost is None:
        try:
            import litellm

            cost = litellm.completion_cost(completion_response=response, model=model, call_type=call_type,
                                           prompt=prompt)
        except Exception:  # noqa: BLE001 - unpriced model: the trace shows no cost
            cost = None
    return float(cost) if cost is not None else None


def _size(n: int) -> str:
    return f"{n / 1024:.0f} KB" if n < 1024 * 1024 else f"{n / 1024 / 1024:.1f} MB"


def transcription_prompt(filename: str, size: int, prompt: str | None) -> list[dict[str, Any]]:
    """What the trace shows as the request: the file's name and size, not its bytes."""

    text = f"[audio file] {filename} ({_size(size)})" + (f"\n{prompt}" if prompt else "")
    return [{"role": "user", "content": text}]


def speech_prompt(text: str, instructions: str | None) -> list[dict[str, Any]]:
    items = [{"role": "system", "content": instructions}] if instructions else []
    return items + [{"role": "user", "content": text}]


class Transcribe:
    """Transport for ``client.complete``: one transcription call. ``reply`` holds the response body."""

    def __init__(self, filename: str, data: bytes, content_type: str | None, options: dict[str, Any]) -> None:
        self.file = (filename, data, content_type) if content_type else (filename, data)
        self.options = options
        self.reply: Any = None

    def __call__(self, offer: Offer, messages: Any, params: dict[str, Any]) -> TransportResult:  # noqa: ARG002
        import litellm

        response = litellm.transcription(model=offer.litellm_model, file=self.file, **self.options)
        text = getattr(response, "text", None) or ""
        if self.options.get("response_format") == "verbose_json" and hasattr(response, "model_dump"):
            self.reply = {k: v for k, v in response.model_dump().items() if not k.startswith("_")}
        else:
            self.reply = text
        return TransportResult(content=text, reported_cost=_cost(response, offer.litellm_model, "transcription"))


class Speak:
    """Transport for ``client.complete``: one speech call. ``audio`` holds the generated bytes."""

    def __init__(self, text: str, options: dict[str, Any]) -> None:
        self.text = text
        self.options = options
        self.audio = b""

    def __call__(self, offer: Offer, messages: Any, params: dict[str, Any]) -> TransportResult:  # noqa: ARG002
        import litellm

        response = litellm.speech(model=offer.litellm_model, input=self.text, **self.options)
        self.audio = response.content if hasattr(response, "content") else bytes(response.read())
        fmt = self.options.get("response_format") or "mp3"
        return TransportResult(content=f"[audio] {fmt}, {_size(len(self.audio))}",
                               reported_cost=_cost(response, offer.litellm_model, "speech", self.text))


def local_sizes() -> list[str]:
    try:
        from faster_whisper import available_models
    except ImportError as exc:
        raise AudioError("Local Whisper needs faster-whisper: install llmswitchboard[whisper]", 501) from exc
    return list(available_models())


_local_models: dict[str, Any] = {}
_local_lock = threading.Lock()


def local_model(size: str) -> Any:
    """The loaded faster-whisper model for ``size``; the first call downloads and loads it."""

    with _local_lock:
        if size not in _local_models:
            from faster_whisper import WhisperModel

            log.info("loading local Whisper %s (downloaded on first use)", size)
            _local_models[size] = WhisperModel(
                size, device=os.environ.get("LLMSWITCHBOARD_WHISPER_DEVICE") or "auto",
                compute_type=os.environ.get("LLMSWITCHBOARD_WHISPER_COMPUTE") or "auto",
                download_root=os.environ.get("LLMSWITCHBOARD_WHISPER_DIR") or None)
        return _local_models[size]


def decode(data: bytes, rate: int = 16000) -> Any:
    """Any audio file PyAV reads (mp3, wav, m4a, ogg, webm, ...) as 16 kHz mono float32 samples, what Whisper
    takes. Done here rather than by faster-whisper, whose decoder passes an option newer PyAV releases removed."""

    import av
    import numpy as np

    chunks = []
    resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
    with av.open(io.BytesIO(data), mode="r") as container:
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush what the resampler still holds
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise AudioError("The file has no audio")
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _stamp(seconds: float, separator: str) -> str:
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{separator}{ms:03d}"


def subtitles(segments: list[dict[str, Any]], fmt: str) -> str:
    """Segments as SRT or WebVTT."""

    sep = "," if fmt == "srt" else "."
    cues = [f"{_stamp(s['start'], sep)} --> {_stamp(s['end'], sep)}\n{s['text'].strip()}\n" for s in segments]
    if fmt == "srt":
        return "\n".join(f"{i}\n{cue}" for i, cue in enumerate(cues, start=1))
    return "WEBVTT\n\n" + "\n".join(cues)


class LocalTranscribe:
    """Transport for ``client.complete``: one transcription with local Whisper. Free, so its cost is 0."""

    def __init__(self, filename: str, data: bytes, content_type: str | None, options: dict[str, Any]) -> None:
        self.data, self.options = data, options
        self.reply: Any = None

    def __call__(self, offer: Offer, messages: Any, params: dict[str, Any]) -> TransportResult:  # noqa: ARG002
        model = local_model(offer.litellm_model.removeprefix(LOCAL_PREFIX))
        words = "word" in (self.options.get("timestamp_granularities") or [])
        kwargs: dict[str, Any] = {"language": self.options.get("language"),
                                  "initial_prompt": self.options.get("prompt"), "word_timestamps": words}
        if self.options.get("temperature") is not None:
            kwargs["temperature"] = self.options["temperature"]
        try:
            samples = decode(self.data)
        except AudioError:
            raise
        except Exception as exc:  # noqa: BLE001 - PyAV cannot read it: the caller sent something that isn't audio
            raise AudioError("Could not decode the audio file") from exc
        found, info = model.transcribe(samples, **kwargs)
        segments = [{"id": i, "start": s.start, "end": s.end, "text": s.text,
                     **({"words": [{"word": w.word, "start": w.start, "end": w.end} for w in s.words or []]}
                        if words else {})}
                    for i, s in enumerate(found)]
        text = "".join(s["text"] for s in segments).strip()
        fmt = self.options.get("response_format") or "json"
        if fmt == "verbose_json":
            self.reply = {"task": "transcribe", "language": info.language, "duration": info.duration,
                          "text": text, "segments": segments}
        elif fmt in {"srt", "vtt"}:
            self.reply = subtitles(segments, fmt)
        else:
            self.reply = text
        return TransportResult(content=text, reported_cost=0.0)


def transcriber(provider: str, filename: str, data: bytes, content_type: str | None,
                options: dict[str, Any]) -> Transcribe | LocalTranscribe:
    kind = LocalTranscribe if provider == LOCAL else Transcribe
    return kind(filename, data, content_type, options)


def provider_status(exc: Exception) -> tuple[int, str]:
    """The status and message to give the caller for a failed provider call."""

    if isinstance(exc, AudioError):
        return exc.status, str(exc)
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and 400 <= status < 500:
        return status, str(getattr(exc, "message", None) or exc)[:500]
    return 502, "Audio provider request failed"
