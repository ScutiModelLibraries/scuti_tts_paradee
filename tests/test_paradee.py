import asyncio
import sys
import types

import httpx
import pytest


def _handler(request):
    if request.url.host != "cdn.test":
        return httpx.Response(302, headers={"location": "https://cdn.test" + request.url.path})
    return httpx.Response(200, content=b"weights")


@pytest.fixture
def hub(monkeypatch):
    """Every AsyncClient, the library's own or the caller's, talks to the fake hub."""
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda *a, **kw: real(*a, transport=httpx.MockTransport(_handler), **kw))


def check_download(download, build, expected, folder):
    async def go():
        await download(folder / "own", build)
        async with httpx.AsyncClient() as client:
            await download(folder / "passed", build, client=client)

    asyncio.run(go())
    for root in ("own", "passed"):
        for name in expected:
            assert (folder / root / name).read_bytes() == b"weights"
    assert not list(folder.rglob("*.part"))
    with pytest.raises(ValueError):
        asyncio.run(download(folder, "../nope"))

import numpy as np

from scuti_tts_paradee import Paradee, download


def test_download(hub, tmp_path):
    check_download(download, "int8", ["onnx/paradee_int8.onnx", "config.json"], tmp_path)


def test_synthesize_and_limits(monkeypatch, hub, tmp_path):
    class Upstream:
        voices = ("af_heart", "am_puck")

        def __init__(self, **kw):
            pass

        def __call__(self, text, voice, speed):
            return np.zeros(0 if text == "silent" else 4, dtype="float32")

    monkeypatch.setitem(sys.modules, "paradee", types.SimpleNamespace(Paradee=Upstream, SAMPLE_RATE=24000))

    async def go():
        with pytest.raises(FileNotFoundError):
            await Paradee.load(tmp_path)
        await download(tmp_path)
        tts = await Paradee.load(tmp_path)
        wav = await tts.synthesize("hello")
        assert wav[:4] == b"RIFF" and len(wav) == 44 + 8
        for kwargs in ({"text": ""}, {"text": "a", "speed": 0.1}, {"text": "a", "voice": "x"}, {"text": "silent"}):
            with pytest.raises(ValueError):
                await tts.synthesize(kwargs.pop("text"), **kwargs)

    asyncio.run(go())
