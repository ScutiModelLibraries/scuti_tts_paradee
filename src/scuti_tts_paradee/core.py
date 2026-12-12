"""Paradee text-to-speech library.

Runs the Paradee v1.2 CPU model (one 8.5 MB ONNX file, four voices) in this process
and turns text into 16-bit mono WAV audio. No web server: call :func:`download` once
to fetch the weights, then :meth:`Paradee.load` to use them.
"""

from __future__ import annotations

import asyncio
import os
import struct
from pathlib import Path
from typing import Any

BUILDS = ("int8",)
DEFAULT_BUILD = "int8"

_HF_URL = "https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.2/resolve/v1.2"

_MODEL_FILE = "onnx/paradee_int8.onnx"
_CONFIG_FILE = "config.json"

_DEFAULT_VOICE = "af_heart"

_MIN_TEXT = 1
_MAX_TEXT = 5000
_MIN_SPEED = 0.5
_MAX_SPEED = 2.0


async def download(
    folder: str | os.PathLike[str],
    build: str = DEFAULT_BUILD,
    *,
    client: Any = None,
) -> Path:
    """Download Paradee v1.2 weights into *folder*.

    Streams ``onnx/paradee_int8.onnx`` and ``config.json`` from Hugging Face, writing
    each to a ``.part`` file in chunks (off the event loop) and renaming it into place.
    Files that already exist are skipped. Returns ``Path(folder)``.
    """
    if build not in BUILDS:
        raise ValueError(f"build must be one of {', '.join(BUILDS)}, not {build!r}")

    import httpx

    root = Path(folder)
    names = [_MODEL_FILE, _CONFIG_FILE]
    created = client is None
    client = client or httpx.AsyncClient()
    timeout = httpx.Timeout(connect=30.0, read=300.0, write=300.0, pool=30.0)
    try:
        for name in names:
            target = root / name
            if target.is_file():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = root / f"{name}.part"
            url = f"{_HF_URL}/{name}"
            try:
                async with client.stream(
                    "GET", url, follow_redirects=True, timeout=timeout
                ) as response:
                    response.raise_for_status()
                    handle = await asyncio.to_thread(part.open, "wb")
                    try:
                        async for chunk in response.aiter_bytes():
                            await asyncio.to_thread(handle.write, chunk)
                    finally:
                        await asyncio.to_thread(handle.close)
            except httpx.HTTPError as error:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"failed to download {name}") from error
            except BaseException:
                part.unlink(missing_ok=True)
                raise
            os.replace(part, target)
    finally:
        if created:
            await client.aclose()
    return root


class Paradee:
    """A loaded Paradee model that turns text into 16-bit mono WAV audio."""

    def __init__(
        self,
        *,
        model: Any,
        voices: tuple[str, ...],
        sample_rate: int,
    ) -> None:
        self._model = model
        self._voices = voices
        self._sample_rate = sample_rate
        self._lock = asyncio.Lock()

    @classmethod
    async def load(
        cls,
        folder: str | os.PathLike[str],
        build: str = DEFAULT_BUILD,
    ) -> "Paradee":
        """Load the Paradee model from *folder* (weights fetched with :func:`download`)."""
        if build not in BUILDS:
            raise ValueError(f"build must be one of {', '.join(BUILDS)}, not {build!r}")
        root = Path(folder)
        model_path = root / _MODEL_FILE
        config_path = root / _CONFIG_FILE
        if not model_path.is_file() or not config_path.is_file():
            raise FileNotFoundError("Paradee weights or config are missing")

        def build_model() -> Any:
            from paradee import Paradee as _UpstreamParadee
            from paradee import SAMPLE_RATE

            tts = _UpstreamParadee(
                version="1.2",
                model_path=str(model_path),
                config_path=str(config_path),
                threads=1,
            )
            return tts, SAMPLE_RATE

        try:
            tts, sample_rate = await asyncio.to_thread(build_model)
        except FileNotFoundError:
            raise
        except Exception as error:
            raise RuntimeError("Paradee failed to load") from error

        voices = tuple(tts.voices)
        return cls(model=tts, voices=voices, sample_rate=sample_rate)

    @property
    def voices(self) -> tuple[str, ...]:
        """The voices this loaded model speaks."""
        return self._voices

    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> bytes:
        """Turn *text* into 16-bit mono WAV audio on the CPU."""
        if (
            not isinstance(text, str)
            or not _MIN_TEXT <= len(text) <= _MAX_TEXT
            or not text.strip()
        ):
            raise ValueError("text must contain 1 to 5000 characters and not be blank")
        name = _DEFAULT_VOICE if voice is None else voice
        if name not in self._voices:
            raise ValueError(
                f"unknown voice {name!r}; the voices are {', '.join(self._voices)}"
            )
        if (
            isinstance(speed, bool)
            or not isinstance(speed, (int, float))
            or not _MIN_SPEED <= speed <= _MAX_SPEED
        ):
            raise ValueError("speed must be a number between 0.5 and 2")

        import numpy as np

        async with self._lock:
            try:
                audio = await asyncio.to_thread(
                    self._model, text, voice=name, speed=float(speed)
                )
            except Exception as error:
                raise RuntimeError("Paradee could not synthesize speech") from error
        if not getattr(audio, "size", 0):
            raise ValueError("no speech could be made from that text")
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
        return _wav_bytes(pcm.tobytes(), self._sample_rate)


def _wav_bytes(pcm: bytes, rate: int) -> bytes:
    """16-bit mono WAV bytes for *pcm* at *rate* Hz."""
    return (
        struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + len(pcm),
            b"WAVE",
            b"fmt ",
            16,
            1,
            1,
            rate,
            rate * 2,
            2,
            16,
            b"data",
            len(pcm),
        )
        + pcm
    )
