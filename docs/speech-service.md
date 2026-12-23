# Voice & Vision Services — Units, Routes, and Enrolment

Vision input (`--mmproj`), text-to-speech (`--tts`), and speech-to-text (`arcint-whisper`) run as on-demand B60 units (`Conflicts=` with language and image units).

## Units

| Unit | Binary | Port | Models | Routes |
|---|---|---:|---|---|
| `arcint-vlm.service` | `arcint` | 8083 | Qwen2.5-VL-7B-Instruct Q4_K_M + Q8_0 mmproj | `POST /v1/chat/completions` (`image_url`) |
| `arcint-tts.service` | `arcint` | 8084 | Qwen3-TTS-12Hz-1.7B-Base Q8_0 + Q8_0 `codeheadf16` mmproj (`--tts-gen-device cpu`) | `POST /v1/audio/speech`, `GET /v1/audio/voices` |
| `arcint-stt.service` | `arcint-whisper` (`arcint-stt`) | 8091 | `ggml-large-v3-turbo.bin` | `POST /v1/audio/transcriptions` |

**TTS placement (`--tts-gen-device cpu`):** keeps the backbone on the B60 and runs the audio-generation mmproj (speaker encoder, code predictor, acoustic decoder) on CPU. Using the Q8_0 mmproj with `gen.code.head`/`gen.code.embd` kept at f16 gives **0.0264 corpus round-trip WER** and **1.13–1.16x real-time factor** on the 46-sentence German set (`tools/tts_sentences_de.json`). Startup fails if `cpu` placement lands any clip graph on the GPU (`tools/tts_placement_check.sh`).

## Routes

- **`POST /v1/chat/completions` (`--mmproj`)**: accepts OpenAI `image_url` parts with `data:image/...;base64,...` URIs only (remote URLs and file paths return 400). Limits: <= 8 images per request, <= 16.8M pixels (4096x4096) each, checked from headers before decode; context overflow returns 400 `context_length_exceeded`. Multimodal requests clear lane KV and skip prefix cache/checkpoints/drafters.
- **`POST /v1/audio/speech` (`--tts`)**: `{model, input, voice, response_format: "wav", speed?, temperature?, top_p?, top_k?, seed?}` -> WAV bytes. Only server-enrolled `voice` names are accepted; any client-supplied reference audio field (`reference_audio`, `speaker_file`, `audio`, etc.) is refused with 400. A `--tts` unit refuses chat/completion routes with 400.
- **`GET /v1/audio/voices`**: returns enrolled voice names only (never file paths or audio bytes).
- **`POST /v1/audio/transcriptions`** (`arcint-whisper`): OpenAI multipart `{file, model, language, response_format: json|text}` -> `{"text": ...}`. Upstream `/load` is disabled (404).
- **`GET /health`, `GET /props`**: `arcint` reports `multimodal` capabilities, `tts` flag, and enrolled voice count; `arcint-whisper` reports model, flags, GPU device, and build string.

## Voice Enrolment Rules

1. **Server-enrolled voices only:** reference audio is never accepted over HTTP.
2. **Profiles live outside the repo:** `<profiles>/<name>/{reference.wav,reference.txt,profile.json}` under an operator-local directory passed to `--tts-profiles`.
3. **Enrolment command:**
   ```bash
   python3 tools/tts_enrol.py --name NAME --audio ref.wav --text ref.txt --profiles <dir> [--language de] [--force]
   ```
   Validates WAV duration (10–30 s target; warns < 8 s, refuses > 35 s). Restart `arcint-tts.service` to load newly enrolled profiles.

## Quality Gates & Tools

- **Vision:** `tools/vlm_gate.py` (9/9 content check).
- **STT:** `tools/stt_gate.py` against local 12-clip German FLEURS set (floor: WER <= 0.08, within +0.005 of CPU; measured 0.055).
- **TTS:** `tools/tts_gate.py` against `tools/tts_sentences_de.json` (46 Tatoeba German sentences, CC-BY 2.0 FR; floor: corpus WER <= 0.10, max sentence <= 0.5, RTF >= 1.0).
