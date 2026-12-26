# `feyntalk`: Token Mode, End to End

`feyntalk` lets `arcint`, a gateway (`llm-proxy`), and a client exchange **exact token IDs and span marks** (reasoning, answer, tool call) instead of re-parsing rendered text.

| Piece | Role |
|---|---|
| `arcint` | Generates tokens and streams `arcint:token` SSE events with span boundaries |
| `feyntalk-render` | Python renderer matching `arcint`'s vendored `minja`, hashes prompts, detokenizes spans |
| `llm-proxy` | Renders prompts via `feyntalk-render`, calls `arcint` in token mode, translates back to OpenAI events |

## How a Turn Runs

1. The gateway fetches renderer material once from `GET /v1/responses/renderer` (vocabulary, chat template, special tokens, `renderer_hash`; protected by `--api-key`) and caches it by hash. `/props` reports `token_mode: "ready"` when supported (non-`--tts` units on `optimized for`/`verified` tiers).
2. For each turn, the gateway renders locally and sends an Open Responses request with `stream: true` and `arcint: {v: 1, token_mode: true, renderer_hash, render: {prompt_sha256}}`.
3. `arcint` renders the same request and verifies `renderer_hash` and `prompt_sha256`. Any mismatch returns **HTTP 409**, and the gateway retries once in text mode (and drops stale material on `renderer_hash` mismatch).
4. `arcint` streams `arcint:token` events; the gateway detokenizes spans directly without text-level marker parsing.

Token mode is stream-only and text-only (images, `n > 1`, or stop sequences fall back to text mode).

## Thinking Replay (`preserve_thinking`) & Template Defaults

- `chat_template_kwargs.preserve_thinking` (Chat) and `arcint.preserve_thinking` (Responses) are strictly boolean; `/props` reports `chat_template_caps.supports_preserve_thinking`.
- Other `chat_template_kwargs` keys pass through unchanged (reserved context keys and Jinja builtins return 400).
- **Gateway hash parity:** a gateway rendering locally must apply `/props` `chat_template_kwargs_default` (including `enable_thinking`) and apply any `reasoning_effort` default as a top-level `reasoning_effort` (through the template's level mapping, not as a raw kwarg), otherwise `prompt_sha256` will 409.

## Continuations (`previous_response_id`)

Stored Responses turns retain both prompt and emitted token IDs. A continuing turn splices those IDs directly and tokenizes only the newly appended suffix, preserving the KV prefix cache even across non-canonical token splits. It falls back to full re-tokenization (logged once per reason) if a stop sequence truncated a token, `truncation: "auto"` dropped reasoning, or the new render diverges from the stored prefix.

Pass `arcint: {v: 1, return_output_ids: true}` to include `arcint.output_ids` and `arcint.output_ids_stored` on the terminal response object.

## Gateway Setup

Expose token mode in `llm-proxy` either per backend (`"feyntalk": "tokens"` in `local-backends.json`) or via a side-by-side alias in `model-aliases.json` (recommended, e.g. `"<model>-ft": {"model": "<model>", "feyntalk": "tokens"}`). Any unsupported request shape or 409 falls back automatically to text mode.
