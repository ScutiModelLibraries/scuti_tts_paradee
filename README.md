# scuti_tts_paradee

Paradee text-to-speech library. An 8M-parameter model distilled from Kokoro-82M (Apache 2.0),
run on the CPU from local v1.2 weights: one 8.5 MB ONNX file speaks four voices
(`af_heart`, `bf_isabella`, `am_puck`, `bm_fable`).

`import scuti_tts_paradee` — no web server, admin page, tokens, settings or Docker.

## Install

```bash
uv add "scuti-tts-paradee @ git+https://github.com/ScutiModelLibraries/scuti_tts_paradee.git"
```

## Example

```python
import asyncio
from pathlib import Path

import scuti_tts_paradee as tts


async def main() -> None:
    weights = Path("models/paradee")
    await tts.download(weights)  # fetch onnx + config once
    model = await tts.Paradee.load(weights)
    print("voices:", model.voices)
    wav = await model.synthesize("Hello, world.", voice="af_heart", speed=1.0)
    Path("hello.wav").write_bytes(wav)


asyncio.run(main())
```

`download(folder, build, *, client)` fetches `onnx/paradee_int8.onnx` and `config.json`
from Hugging Face. `Paradee.load(folder, build)` loads the model, and
`synthesize(text, *, voice, speed)` returns 16-bit mono WAV bytes at 24 kHz.

- `voice` defaults to `"af_heart"`; `text` must be 1–5000 characters and not blank;
  `speed` must be 0.5–2 (booleans refused).
- An unknown voice, or text that yields no audio, raises `ValueError`.
