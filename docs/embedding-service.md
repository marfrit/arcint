# The embeddings service — routes, pooling, the norm

arcint serves embeddings through its own surface: `POST /v1/embeddings` in the
OpenAI shape and `POST /embeddings` in llama.cpp's own. Both are off unless the
process was started with `--embedding`; a unit that does not serve them says so
with llama.cpp server's own refusal rather than answering a vector it did not
compute. The parsing, the refusal strings and the response objects are ports of
llama.cpp server's `handle_embeddings_impl`
(`tools/server/server-context.cpp`), its `format_embeddings_response_oaicompat`
(`tools/server/server-common.cpp`) and its `common_embd_normalize`
(`common/common.cpp`) at the pinned commit; the places arcint deliberately
differs are listed at the end.

**State:** the device-free suites are green (`tests/test_embeddings_oai.cpp`
and `tests/test_lane_guard.cpp` in `arcint-test`, the embeddings section of
`tests/roundtrip.sh` against the stub), and the served vector is measured
against llama.cpp server's on a real artifact, on the CPU path
(`measured-here`, 2026-12-14): Qwen3-Embedding-0.6B (Q8_0, 1024 floats,
pooling `last`, norm 2), one batch of 20 inputs of 0 to 2000 characters
(514 tokens together), **20 of 20 rows at cosine 1.00000000** against the
reference built from the same pinned tree, min = mean = max = 1.0 with the
gate at 0.999, and the largest deviation of an answered vector's norm from 1
is 5.01e-08 (PASS). The reference had to run `-np 1 --no-kv-unified`: the same
tree with a unified KV pool answers a different hidden state from token 0 on
for a single 3-token sequence (a third build agrees with this unit at cos
0.9998, the unified-pool reference at 0.0787), which is why `--embedding`
refuses named lanes here (below). Not measured: a run on a card, `mean` or
`cls` pooling against the reference (this artifact pools `last`), any input
longer than one micro-batch (the whole batch was 514 tokens, and the unit then
ran micro-batches of 512), a model with non-causal attention (refused below),
and a serving unit or package -- none ships the mode yet.

## Starting a unit

    arcint --gguf model.gguf --embedding --pooling last --embd-normalize 2

| flag | meaning |
|---|---|
| `--embedding` (also `--embeddings`) | serve the two routes. Without it both answer 501 with llama.cpp server's string. |
| `--pooling {none,mean,cls,last}` | how a served vector is pooled out of the decoded tokens. Default: the artifact's own metadata, which is where llama.cpp lands when a GGUF carries no pooling key — for an artifact with none that is `none`, and `/v1/embeddings` refuses `none`. An embedding unit therefore names its pooling. A pooling other than `none` makes the unit a vector unit (see *A pooled unit is a vector unit* below). |
| `--embd-normalize N` | the norm a pooled vector carries out: `-1` none, `0` max-abs scaled to an int16 range, `1` taxicab, `2` euclidean (default), `N > 2` the p-norm. A request may override it per call with its own `embd_normalize` field. |

The pooling and the norm are properties of the context the mode creates, so
they are load-time decisions, not per-request ones; `--pooling` and
`--embd-normalize` without `--embedding` are a start error, not a silently
ignored flag, because `/props` would otherwise publish a configuration the unit
does not have.

### A CPU start

    arcint --gguf model.gguf --device CPU --embedding --pooling last --n-ctx 8192

`--device CPU` (any case) names llama.cpp's CPU backend instead of a card: no
OpenCL enumeration, no card pick, and the model's device list is empty, so no
layer lands on a device — the load log says so (`--device CPU: N GPU devices
registered, none in the model's device list (no layer on a device)`). An
inherited `GGML_OPENCL_DEVICES` is unset for such a start rather than left for
ggml's OpenCL backend to read, so the process runs what its flags say. The flags
that place something on a card are refused together with it, at the start and by
name: `--llama-expert-cache*`, `--llama-dory*`, `--llama-mtp` and
`--llama-dflash-gguf`, `--tts*` (its projector graphs are the card's);
`--llama-kv-resident*` is refused too, by the KV stream rule itself (the page
stream never reaches the CPU). This is the arm
the measurement above runs on, and the reference it is compared with is CPU-only
too, so scope, kernels and rounding are the same on both sides.

## The routes

`POST /v1/embeddings` answers the OpenAI list object:

```json
{"object": "list",
 "model": "<the served name, or the lane that served it>",
 "data": [{"object": "embedding", "index": 0, "embedding": [ … ]}],
 "usage": {"prompt_tokens": 12, "total_tokens": 12}}
```

`usage.prompt_tokens` is the **sum** of the inputs' token counts, one count per
row, as upstream sums `tokens_evaluated` over the results.

`POST /embeddings` answers llama.cpp's own shape: a bare array of
`{"index", "embedding"}`, where `embedding` is itself an array of vectors — one
for a pooled context, **one per token** with pooling `none`. A request that
sends `content` instead of `input` is downgraded to this shape, as upstream
downgrades it (`content` is not OpenAI's field).

Both routes run through the lane and admission machinery of the generation
routes: the `model` field picks a lane on a unit with named lanes, one slot is
taken for the whole batch, and a busy lane answers the same numbered 503 the
other routes answer. A unit that serves embeddings has ONE context, though:
`--embedding` with named lanes (`--served-model-name A,B --lane-ctx CA,CB`) is
refused at the start. Named lanes are llama.cpp's `kv_unified` -- one KV pool
the lanes share -- and a single sequence's pooled row answered out of a shared
pool is not the row a lane of its own answers; the measurement above is the
numbers. The embedding surface needs no lanes for its own sake: its batch is
one slot on one sequence.

The lane count stays at one for a second reason: an embedding request holds the
context from its first chunk to its pooled row, and the language path takes the
same lock once per decode step, so with `--parallel 2` or more every other
lane's token would wait behind the whole embedding request. `--embedding
--parallel 2` is therefore a start error that names the flag; a unit that has to
decode while vectors are made is two units, and the CPU one (`--device CPU`)
costs no card.

### A pooled unit is a vector unit

The context's embeddings output is set **once**, at the load, and never toggled
per request: `llama_set_embeddings` marks llama.cpp's scheduler for a re-reserve
whenever the value changes (`src/llama-context.cpp`, `set_embeddings`), and a
re-reserve inside a request is a graph and buffer rebuild the request pays for a
flag that never had to change. What that costs is the pooled modes' LM head: a
context that outputs embeddings with a pooling other than `none` skips the LM
head in every graph it builds (`src/llama-graph.cpp`, `build_logits` drops
`t_logits`), so:

| pooling | what the unit serves |
|---|---|
| `mean`, `cls`, `last` | the embedding routes only. `/v1/chat/completions`, `/v1/completions`, `/v1/responses` and `/v1/audio/speech` answer a 400 naming the pooling — they would read logits the graph never computes. |
| `none` | both: the LM head stays in the graph, so the language routes are served beside `/embeddings` (per-token rows; `/v1/embeddings` refuses `none` as not OAI compatible). |

A unit that must answer chat **and** serve pooled vectors is two units, which is
the same answer the lane-count refusal gives. The vectors' own numbers do not
change with the flag's lifetime: it was on for the whole of every embedding
decode before, and it is on for the unit now.

### Input shapes

The four shapes upstream's own error string names, and nothing else:

| `input` | read as |
|---|---|
| a string | one input |
| an array with no integer in it | one input per element (each a string, an id list, a mixed list or a content object) |
| an array with an integer in it | **one** input of token ids |
| an object with a `content` array | the OpenAI content list: its `text` parts concatenated |

A mixed list of ids and strings is concatenated as upstream's `tokenize_mixed`
does. An id is checked against the vocabulary wherever it sits — the id list and
the mixed list alike: a negative id, one at or past the vocabulary's size, and a
64-bit value that does not fit an int are a 400 with `param: input`, naming the
id. Upstream reads the number into an int (a 64-bit value into 32 bits) and
decodes what it got, which reaches the model as some other token than the one
the client sent. A `content` part that is not `text` — an image, audio or video part — is
refused naming the multimodal projector: this route does not run it, and
embedding the text around a picture it dropped would answer a vector for a
different input than the one sent. An empty array, an empty string and an input
whose token list comes out empty are each refused with upstream's own string.

### `encoding_format`

`float` (the default) answers the numbers; `base64` answers the same buffer
base64-encoded — the raw little-endian float32 bytes, `4 * n_embd` of them —
and carries its own `"encoding_format": "base64"` in the item, as upstream's
builder does. The two arms are bit-identical, not approximately equal: the
encoder writes the bytes the float arm prints. Anything else is a 400.

## The norm

`--embd-normalize` (or a request's `embd_normalize`, which takes `-1` or any
`>= 0`; anything lower is a 400, where upstream would reach the p-norm with a
negative exponent) is applied to a **pooled**
row and only to a pooled row: with pooling `none` the per-token vectors go out
as the model produced them, which is what upstream's `send_embedding` does. The
arithmetic is upstream's `common_embd_normalize` expression for expression,
including its precisions — the products and the p-norm terms are computed in
float and only the accumulation is the double upstream accumulates into — so a
vector arcint serves and the same vector llama.cpp server serves are
bit-comparable. Checked at `-O0` and `-O2` against a verbatim copy of the
upstream function on a 4097-dimensional vector, for the norms -1, 0, 1, 2, 3
and 5: identical bytes in every arm, and a zero vector comes out all-zero
rather than NaN (`measured-here`, 2026-12-13; the comparison program is not
part of the suite).

## Pooling and the micro-batch

A `mean`- or `cls`-pooled row is written per micro-batch — the context copies
the pooled row into its per-sequence store on every decode
(`src/llama-context.cpp:2021-2051`), so the read after a split prompt returns
the **last** chunk's pool alone. llama.cpp server guards this at start by
clamping `n_batch` down to `n_ubatch` (`tools/server/server.cpp:121-128`, whose
comment is that embeddings require all tokens in a single ubatch), which keeps
a prompt up to the micro-batch correct and leaves a longer one split anyway.
Under `--embedding` arcint makes the micro-batch **the whole batch**
(`n_ubatch = n_batch`, as the expert cache does for its own reason), so an
input up to `--prefill-chunk` tokens — 2048 unless that flag is given — is one
decode. A longer input on a `mean`- or `cls`-pooled unit is refused, and the
refusal names the flag that really raises the limit:

    an input of 4096 tokens does not fit the 2048-token micro-batch this
    mean-pooled context needs it in: under --embedding the micro-batch is the
    whole batch, so raise --prefill-chunk (2048 tokens unless it is given) and
    keep --prefill-ubatch from cutting it -- or serve this model with --pooling
    last

That is a **400** with `"param": "input"`: the input is the client's, as it is
for one over the lane (which answers `context_length_exceeded` with
`prompt_tokens`, `n_ctx` and `overflow`). An input past the lane is a 400 the
chat route's overflow body would answer with advice about a history an
embedding request does not have, so the embedding route answers its own text.

`last` pools the sequence's last token, which a chunked decode gives exactly —
and `none` reads each token's row off the micro-batch that produced it — **for a
causal model**, because a later chunk attends to the earlier ones through the
lane's cells. A model whose attention is not causal (a BERT-style encoder,
`<arch>.attention.causal = false`, which the context reports as
`llama_get_causal_attn`) reads each chunk on its own: llama.cpp asserts
`n_ubatch >= n_tokens` for it, and a chunked decode would pool a chunk, not the
input. Such a model is not chunked at all here — an input over the micro-batch
is refused with that reason, and `--prefill-chunk` is the flag.

One decode per input, one lane sequence per slot, and the lane is cleared on
entry and on **every exit** of the request — the ordinary return, a refusal, a
throw — by one guard (`exec/lane_guard.h`): its cells, the tokens its prefix
cache records, its checkpoints and (with a drafter) the drafter's state of that
sequence. Both halves matter. Clearing only on entry leaves a finished request's
cells behind with an empty token list, and the language path's prefill trims a
lane only when its own token list is longer than the prefix it still matches
(`src/exec/backend_llama.cpp`, `generate`), so the next prompt on that lane would
decode at position 0 onto occupied cells; clearing only on exit would leave the
first decode of a request on a lane nobody cleared. Upstream's rule is the same
in spirit — an embedding task is stateless, "embedding and rerank tasks always
process their whole prompt, their state is never reused"
(`tools/server/server-task.h:348-351`).

## Published state

`GET /props` carries `embedding.enabled` and `embedding.normalize`, and the
model block's `n_embd` and `pooling` (`pooling` is null on a unit that serves
no embeddings, so a reader cannot mistake an unpublished pooling for a served
one). `GET /v1/models` carries `n_embd` and `pooling` per served name, beside
the context. Both routes are on `/props`' endpoint list whether or not the unit
serves them: a route that refuses is still a route this build has.

## The stub

`--stub --embedding` serves the whole surface without a model or a card: the
vectors are a deterministic hash of the input's token ids, at the stub's own
width, pooled or per-token exactly as the flags say. That makes the contract —
the shapes, the summed usage, the base64 arm, the refusals, the norm — testable
on any host, and it is what the device-free suites run against. Two properties of
the real backend it does model, because a route test can see them: an input over
the lane is the same 400, and an embedding request leaves its lane with no cells
(`GET /slots` shows `n_cache` 0 afterwards, as it does on a real one). It says
nothing about a model: a stub vector is not an embedding of anything.

## Deviations from llama.cpp server

1. **Two type errors are 400s, not 500s.** An `encoding_format` that is not a
   string and an `embd_normalize` that is not an integer are read into typed
   values upstream, where the JSON type error surfaces as a 500; arcint checks
   the type and answers a 400 naming the field. The client's mistake stays a
   client error.
2. **The `model` field is not echoed.** Upstream's builder answers with the
   request's own `model` when it sent one. arcint answers with what served: the
   lane's name on a unit with named lanes, else the served name — the rule of
   every other route here, where the field selects and the answer names. Echoing
   a name the unit does not serve would answer with a model it does not have.
3. **The micro-batch refusal** above, where upstream clamps `n_batch` at start
   and serves a longer input's last chunk. Two things differ inside it: the
   micro-batch is the whole batch here (`n_ubatch = n_batch` under
   `--embedding`, so `--prefill-chunk` is the flag that lifts the limit), and
   the refusal is a 400 with `param: input`, where upstream's clamp answers the
   last chunk's pool with a 200.
4. **`dimensions` is refused, not ignored** (a JSON `null` is the field absent,
   and a value that is not an integer is a 400 with its own text). OpenAI's field asks for a
   shortened vector (a Matryoshka prefix). llama.cpp server does not read it —
   `handle_embeddings_impl` has no `dimensions` — so a client that asked for 8
   floats is answered the artifact's full width with a 200. arcint answers a
   400 naming the field, unless the width asked for is the width this unit
   serves, which is a no-op and is served: a field that would change the result
   is refused by name here rather than accepted and dropped.

5. **`--embedding` with named lanes is refused at the start.** On a unit with
   named lanes every lane's cells live in one shared pool (llama.cpp's
   `kv_unified`), and a single sequence's pooled row answered out of a shared
   pool is not the row a context of its own answers — the measurement above is
   those numbers. A unit that serves embeddings therefore keeps one context
   (`--n-ctx`); the refusal names that.
6. **A model with non-causal attention is not chunked.** Everything above about
   a split prompt holds for a causal model, whose later chunks attend to the
   earlier ones through the lane's cells. A BERT-style encoder's rows see their
   own chunk alone, so an input over the micro-batch is refused there instead of
   answered with a chunk's pool.

Not served: `POST /v1/rerank` (upstream's reranking route needs pooling `rank`,
which `--pooling` does not take) and any embedding of an image, audio or video
part.
