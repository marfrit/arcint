# Example `systemd` User Units

Example user units for multi-model single-card serving on Intel Arc Pro B60/B70 hosts (with operator-local paths and secrets scrubbed). Every flag is literal in `ExecStart` so unit managers and logs can read the port, served model name, and context directly.

Units sharing a card list each other in `Conflicts=` and `After=` so only one model holds a card's VRAM at a time.

| Unit | Binary | Model | Port | Notes |
|---|---|---|---:|---|
| `arcint-agent.service` | `arcint` | Qwen3.8-27B Q4_K_M | 8087 | B60, 245,760 ctx, `q8_0:q4_0` KV, MTP 5 |
| `arcint-writer.service` | `arcint` | Cydonia 24B v4.3 Q4_K_M | 8088 | B60 on demand, 98,304 ctx, `q8_0` KV |
| `arcint-flashnext.service` | `arcint` | Qwen3.8-Flash-Next IQ3_S/IQ3_XXS | 8089 | B70/B60 + host RAM expert cache, CPU misses, MTP 3 |
| `arcint-coder.service` | `arcint` | Qwen3.6-27B-A3B Coder | 8080 | 16 GB+ card example, 98,304 ctx, `q8_0:q4_0` KV, MTP 4 |
| `arcint-imggen.service` | `arcint-sd-server` | Z-Image Turbo Q8_0 | 8085 | B60 on demand, 1024², 8 steps |
| `arcint-imggen-qwen.service` | `arcint-sd-server` | Qwen-Image Q4_K_M + ESRGAN 4x | 8081 | B60 on demand, 1024², 20 steps |
| `arcint-imggen-flux.service` | `arcint-sd-server` | FLUX.2 klein 4B Q8_0 + ESRGAN 4x | 8082 | B60 on demand, 1024², 4 steps + `/v1/images/edits` |
| `arcint-vlm.service` | `arcint` | Qwen2.5-VL-7B Q4_K_M + Q8_0 mmproj | 8083 | B60 on demand, 32,768 ctx, `image_url` |
| `arcint-tts.service` | `arcint` | Qwen3-TTS-12Hz-1.7B Q8_0 + `codeheadf16` mmproj | 8084 | B60 on demand, `--tts --tts-gen-device cpu`, enrolled voices |
| `arcint-stt.service` | `arcint-whisper` | Whisper large-v3-turbo (`.bin`) | 8091 | B60 on demand, `/v1/audio/transcriptions` |
| `arcint-dory2.service` | `arcint` | Dory 2.0 4B BF16 (template, TQ #465) | 8092 | B60, dynamic loops 1-4 (`--llama-dory-loops/-kv`); quantized arms via `tools/quantize_dory2.sh`; measured numbers TBD until the card window |
| `arcint-neutrino2.service` | `arcint` | Neutrino-2-FV51 (template, TQ #465) | 8093 | B70, FV51 trellis quant; EAGLE-3 drafter flags TBD until TQ #459; measured numbers TBD until the card window |

For the minimal package template installed by `.deb`, see `contrib/packaging/arcint/`.
