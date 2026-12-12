# scuti_tts_paradee

Paradee text-to-speech library: CPU speech from local v1.2 weights. `import scuti_tts_paradee`.

## Layout
- `pyproject.toml`: hatchling, `requires-python = ">=3.12"`, version `0.1.0`, src layout.
- `src/scuti_tts_paradee/`: the package. `__init__.py` exports the public names (`__all__`).
- `README.md`: what it does, how to install with `uv add`, and one runnable `asyncio` example.
- `AGENTS.md` and `CLAUDE.md`: exactly `@AGENTS.md`.
- `CHANGELOG.md`: one `0.1.0` entry saying the service became a library; the service is at git tag `service-final`.

## Rules (from AI/ModelLibraries/_RULES.md)
- A library loads and runs one model. No web server, admin page, tokens, settings files or Docker.
- Public calls that load, infer or download are `async`. Blocking work runs with `asyncio.to_thread`.
- An instance holding a model guards inference with one `asyncio.Lock`.
- Import heavy model packages inside functions, so importing the package stays fast.
- Errors: `ValueError` bad input, `FileNotFoundError` missing weights or model, `RuntimeError` engine failure.
- No shared base package and no imports from LocalRouter.
- The folder name is the import name (`src/scuti_tts_paradee/`); the project name is `scuti-tts-paradee`.
- Git tags and the remote keep the old service's name; do not change them.
