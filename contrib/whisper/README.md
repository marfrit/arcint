# `whisper.cpp` on `arcint`'s `ggml` (`arcint-stt`)

Recipe and patches for building `whisper.cpp`'s `whisper-server` (packaged as `arcint-whisper` in `contrib/packaging/arcint-stt`) against `arcint`'s patched `ggml` OpenCL backend.

## Build

```bash
contrib/whisper/build-whisper.sh <whisper-src> <llama-tree> <build-dir>
```

Builds `whisper-server` OpenCL-only against the patched `llama.cpp` tree (`74e7f44`) and verifies kernel symbols and the `/props` build string.

## Serving Contract

- Runs with `--inference-path /v1/audio/transcriptions` to expose OpenAI-compatible multipart transcription (`file`, `model`, `language`, `response_format=json|text`).
- Loads whisper.cpp's `.bin` model format (`--model ggml-large-v3-turbo.bin`, staged locally outside the repo).
- **`server-props.patch`:** adds `GET /health` and `GET /props` (model file, readiness, language, threads, beam/best-of, GPU/FA flags, active ggml GPU device, build string) and disables upstream's `POST /load` (returns `404`), since upstream `/load` allowed arbitrary host path reads and crashed on invalid files.
