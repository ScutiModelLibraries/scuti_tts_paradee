# Changelog

## 0.1.0

The Paradee service became a library (`scuti_tts_paradee`): `import scuti_tts_paradee`,
`download(folder, build, *, client)` and `Paradee.load(folder, build)` /
`Paradee.synthesize(text, *, voice, speed)`. The HTTP service, admin page, tokens and
settings are gone; the service is at git tag `service-final`.
