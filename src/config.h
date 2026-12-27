#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <optional>
#include <vector>

namespace lgc {

struct SamplerDefaults;  // core/sampling.h

struct Config {
    // What gets served: the GGUF (--gguf), or the device-free stub (--stub).
    std::string gguf_path;   // --gguf: the file as published; the first shard of a split file
    // --mmproj FILE: the multimodal projector of the model (libmtmd, docs/
    // milestone-1.2.0.md). With it loaded, /v1/chat/completions accepts the
    // OpenAI `image_url` content parts; without it the text-only refusal
    // stands. The vision/backbone pair must come from the same family.
    std::string mmproj_path;
    // --chat-template-file PATH: the jinja text that replaces the GGUF's embedded
    // chat template (llama.cpp's flag of the same name). parse_args reads the file
    // (and refuses a missing, unreadable, empty or unparsable one, so a unit does
    // not start on a template it cannot use); the text is what the llama backend
    // renders, detects capabilities from and publishes, as template source "file".
    std::string chat_template_file;   // the path as given (empty: the model's own)
    std::string chat_template_text;   // its content, set by parse_args
    // --tts: serve the audio-generation endpoints (docs/milestone-1.2.0.md
    // D4, D5; GET /v1/audio/voices, POST /v1/audio/speech). It sets the llama
    // context's embeddings=1, which llama_get_embeddings_ith needs for the
    // backbone-to-codec pipeline. Needs --mmproj whose gen half supports
    // audio generation; without one the speech routes refuse.
    bool tts = false;
    // --tts-profiles DIR (or $ARCINT_TTS_PROFILES): the server-side speaker
    // profile directory, one <dir>/<name>/ per enrolled voice with
    // reference.wav and profile.json (tools/tts_enrol.py, docs/
    // speech-service.md D5). Operator-local, outside the repository; the API
    // serves the enabled names only, never a path or audio bytes.
    std::string tts_profiles;
    // --tts-lang LANG: the language of the synthesised text, one of the
    // codec_language codes the backbone carries (default de, the 1.2.0
    // German-first mandate). A voice's own profile language wins when set.
    std::string tts_lang = "de";
    // --tts-gen-device cpu|gpu: where the audio-generation mmproj's own clip
    // graphs run -- the speaker encoder, the code predictor and the code2wav
    // decoder. "gpu" (default) puts them on the card with the backbone; "cpu"
    // is the hybrid placement (backbone on the card, the mmproj graphs on the
    // CPU, the best measured arm for the TTS real-time campaign). An mmproj
    // context takes one backend, so the flag selects the whole mmproj; the TTS
    // mmproj carries no vision half.
    std::string tts_gen_device = "gpu";
    // --embedding (llama.cpp server's --embedding/--embeddings): serve the
    // embeddings surface, POST /v1/embeddings in the OpenAI shape and POST
    // /embeddings in llama.cpp's own. Without the flag both routes answer the
    // refusal llama.cpp server answers (501, "This server does not support
    // embeddings"). The pooling below is a context property, so this is a
    // load-time decision, not a per-request one; docs/embedding-service.md.
    bool embedding = false;
    // --pooling none|mean|cls|last: how the served vector is pooled out of the
    // decoded tokens. Empty (the default) leaves it to the artifact's own
    // metadata, which llama.cpp falls back to `none` when the GGUF carries no
    // pooling key -- and `none` is not OpenAI-compatible, so /v1/embeddings
    // refuses it. An embedding model whose file does not name its pooling needs
    // the flag (`last` for the Qwen3 embedding family). llama.cpp's `rank` is
    // not accepted: it is the reranking endpoint's pooling, which arcint does
    // not serve.
    std::string pooling;
    // --embd-normalize N: the norm a pooled vector carries out -- -1 none,
    // 0 max-abs (an int16 range), 1 taxicab, 2 euclidean (the default, as in
    // llama.cpp's common_params), N > 2 the p-norm. A request may override it
    // per call with its own `embd_normalize` field (llama.cpp server's
    // extension to the OpenAI shape).
    int  embd_normalize     = 2;
    bool embd_normalize_set = false;   // the flag was given (its default is not a choice)
    // --engine: "llama" (ggml's OpenCL backend through libllama; the model is
    // --gguf) is the only engine. The flag is kept for the units' sake;
    // "ov" is refused with a pointer to the tag openvino-history.
    std::string engine;
    // --llama-cpu-moe N: on the libllama engine, the experts of the first N
    // layers stay in host memory (memory-mapped from the GGUF) and llama.cpp's
    // CPU backend computes them -- a model whose experts exceed VRAM.
    // --llama-threads N: that backend's threads (0: half the hardware threads,
    // the physical cores on SMT hosts).
    // --llama-mtp N: up to N tokens drafted per verify by the GGUF's own MTP
    // head (llama.cpp's draft-mtp); 0 off. A verify of N + 1 rows.
    int llama_cpu_moe = 0;
    int llama_threads = 0;
    int llama_mtp     = 0;
    // --llama-mtp-vocab FILE: the token ids the MTP head may draft (int32,
    // or a JSON list); the draft steps then read those rows of the output
    // head instead of all of them
    std::string llama_mtp_vocab;
    // --llama-mtp-gguf FILE: the MTP layer from a separate MTP-only GGUF
    // (llama.cpp's converter --mtp: the MTP block, the embeddings and the
    // LM head) instead of the model's own file
    std::string llama_mtp_gguf;
    // --llama-mtp-min-p P: a draft step continues while its token's
    // probability under the MTP head is at least P, and a draft below P is
    // not verified (Strata's --spec-min-p); 0 drafts --llama-mtp tokens always
    double llama_mtp_min_p = 0.0;
    // --llama-mtp-depth-max N: past N tokens of a slot's context (prompt plus
    // generated) the slot decodes one token a round without drafting
    // (src/exec/spec_depth.h; the reference's --spec-draft-depth-max); 0 never
    // stops (default, today's behaviour). The depth is the round's, so a later
    // shorter request on the slot drafts again. Greedy picks are the same token
    // either way; under sampling the text may differ by design (operator,
    // 2026-11-02).
    int llama_mtp_depth_max = 0;
    // --llama-mtp-policy off|cost: cost hands the chain to Strata's cost-aware
    // window rule (src/exec/draft_policy.h, campaign research-mtp-width-policy
    // 5.2) instead of the fixed --llama-mtp ceiling; off (default) is the fixed
    // width. One lane only: named lanes run it off. The min-p floor above stays
    // a floor over the policy's choice.
    bool llama_mtp_policy = false;
    // --llama-mtp-cost-seed "T1,T2,..;T1,..;T1,..": the round ms per width, one
    // list a context bucket (<6K, <24K, longer), as Strata's
    // STRATA_SPEC_COST_TABLE (generate.cpp:16495-16511), counted as weight 6
    // rounds (draft_policy.cpp:66-74). Needs --llama-mtp-policy cost.
    std::string llama_mtp_cost_seed;
    // --llama-dflash-gguf FILE: a DFlash2 drafter (llama.cpp's `dflash`
    // architecture, converted with --target-model-dir) drafts a block a
    // verify instead of the MTP head, conditioned on the target's hidden
    // states (llama.cpp's draft-dflash; docs/campaigns/dflash2-agent.md).
    // --llama-dflash N: drafts a verify, 1 to 7 (the drafter decodes a block
    // of N + 1 every cycle); 0 here means unset, and parse_args makes it 7
    // when a drafter is given. --llama-dflash-min-p P: the selector's stop
    // (llama.cpp's p_min on the softmax over a position's candidate scores);
    // 0 drafts N always. One drafter a context: refused with --llama-mtp and
    // under --llama-layer-split.
    // --llama-dflash-ubatch N: the draft context's ubatch (llama.cpp's
    // --spec-draft-n-ubatch, "use a smaller value to spare VRAM"). llama.cpp
    // reserves the drafter's compute buffer for a token ubatch of this size,
    // its logits n x the vocabulary in f32 (512: 485 MiB at 248,320 tokens);
    // drafts are a block a lane and injections are cut into chunks of it.
    // At least a block a lane (the drafter raises it). 0: unset, 64.
    std::string llama_dflash_gguf;
    int         llama_dflash        = 0;
    double      llama_dflash_min_p  = 0.0;
    int         llama_dflash_ubatch = 0;
    std::string llama_dflash_kv_k   = "f16";   // --llama-dflash-kv: the drafter context's K/V (f16 as trained)
    std::string llama_dflash_kv_v   = "f16";
    int         llama_dflash_shortlist = 0;  // --llama-dflash-shortlist K: the DSpark chain over each row's base top-K (0: off;
                                             // absent: the DSpark drafter's 512, applied at the load where the kind is known)
    bool        llama_dflash_shortlist_given = false;  // --llama-dflash-shortlist was given (then 0 is off, not the default);
                                                       // a DFlash2 drafter refuses an explicit nonzero one at the load
    std::string llama_dflash_shortlist_probe;  // --llama-dflash-shortlist-probe FILE: a line a verified DSpark draft (0243; empty: off)
    bool        llama_dflash_on() const { return !llama_dflash_gguf.empty(); }
    // --llama-copy-lookup N: lossless CPU N-gram copy-lookup drafter (0: off,
    // 1..96 max verbatim tokens verified per step; zero VRAM). Works standalone
    // on any model or as a fast-path overlay ahead of --llama-dflash-gguf /
    // --llama-mtp during verbatim code edits (nanowire.sh, 2026-12-25).
    int         llama_copy_lookup       = 0;
    int         llama_copy_lookup_ngram = 4;
    int         llama_copy_lookup_min   = 0;   // 0 = auto (4 when overlaying another drafter, 1 standalone)
    bool        llama_copy_lookup_min_given = false;
    // --llama-reserve-cells N: the compute buffers are reserved for a prompt
    // ubatch at N cache cells instead of the whole context, and a prompt chunk
    // deeper in the cache takes smaller ubatches to stay inside them (contrib
    // llama.cpp 0052): the full-context reservation's VRAM goes to the expert
    // slots. 0: reserve for the whole context
    uint32_t llama_reserve_cells = 0;
    // --llama-kv K[:V]: the libllama engine's attention cache types, f16,
    // q8_0 or q8_0:q4_0 (V defaults to K). Quantized K/V run on the Intel
    // attention kernels of contrib/llama.cpp 0015.
    std::string llama_kv_k = "f16";
    std::string llama_kv_v = "f16";
    // --llama-swa-window: size the sliding-window (SWA) KV layers to the model's
    // window plus a ubatch (llama_context_params.swa_full = false) instead of the
    // library default, which gives them the whole context. On a model with 20 SWA
    // blocks of 24 and window 1,024 this drops the SWA cache from n_ctx cells to
    // n_swa + n_ubatch (measured: 8k cells 1,536 -> 496 MiB, 131k 24,576 ->
    // 4,336 MiB at f16). The cache then cannot be trimmed to an arbitrary prefix;
    // the context checkpoints carry the SWA window, and a cut whose retained
    // history starts above the next query's window resumes from one (core/
    // swa_window.h). Default: the model's own (core/swa_window.h); this bool is true only for the
    // flag itself.
    bool llama_swa_window = false;
    // --llama-swa-window as three state: -1 neither flag (the model's own default decides,
    // src/core/swa_window.h), 1 --llama-swa-window, 0 --no-llama-swa-window. The bool above is true
    // only for the flag itself; the load line resolves this state through swa_window_effective, so
    // the unset case follows the model's default.
    int llama_swa_window_state = -1;
    // --llama-allow-spill GiB: a start whose device demand plus the
    // request-growth margin does not fit the card's driver figure is allowed only when both
    // hold: what it misses the card by is at most this budget, and the host can cover the
    // budget (core/spill_guard.h, spill_host_allows: MemAvailable minus the budget must leave
    // the floor), with a WARN that names every part; the budget is the largest spill the
    // operator accepts. 0: off, such a start is refused at load (the default: no silent
    // fallback).
    size_t llama_allow_spill_gib = 0;
    // --llama-checkpoints N / --llama-checkpoint-step T: per lane, up to N
    // snapshots of the state llama.cpp cannot roll back (a recurrent or
    // hybrid model's recurrent layers, or a window-sized SWA cache), taken
    // where llama.cpp's server takes its context checkpoints (near the
    // prompt's end, at the last user message, at earlier user messages T
    // apart; 32 a slot, 8192), so a request sharing
    // a prefix with an earlier one resumes from the newest snapshot inside it
    // instead of prefilling from token 0. 0 off.
    int llama_checkpoints     = 32;
    bool llama_checkpoints_asked = false;   // the flag was given with a count above 0
    // --llama-expert-cache MIB / --llama-expert-profile FILE: a per-expert GPU
    // cache of this many MiB for the MoE layers whose experts --llama-cpu-moe
    // keeps in host memory, ranked by a Strata STRP profile (empty: round
    // robin); the other experts in a bank in pinned host memory the card reads
    // over the link, hot ones swapped in during decode (contrib/llama.cpp
    // patch 0021). 0 off.
    // Under a layer split, --llama-expert-cache A,B: a cache per card, in
    // --device order (patch 0024); 0 keeps none on that card. One value is
    // the one card's. llama_expert_cache_mib is the first entry.
    int         llama_expert_cache_mib = 0;
    // KV streaming (0119-0122, docs/campaigns/kv-streaming-design.md): MiB of resident KV
    // pages; 0 = off. The decode budget is parsed and refused while phase resizing is not built.
    int         llama_kv_resident_mib         = 0;
    int         llama_kv_resident_decode_mib  = 0;
    std::vector<int> llama_expert_cache_mib_dev;
    std::string llama_expert_profile;
    // --llama-expert-cache-save F: at teardown, write the cache's learned STRP
    // ranking to F from its cumulative routing counts (raw heat, one a routed
    // pair, counted in count()), with the loaded profile as the prior (Strata's
    // --expert-profile-save). Needs --llama-expert-cache; F must differ from
    // llama_expert_profile, which the save would overwrite. A layer split has a
    // cache a card; one path cannot name both, so nothing is saved there. Empty:
    // off, one getenv and nothing else.
    std::string llama_expert_cache_save;
    // --llama-expert-cache-save-rule: xe (default, Strata's SYCL/xe save with
    // the prior mass by rank) or cu (Strata's rank_learned_profile, residents
    // first). Empty means xe.
    std::string llama_expert_cache_save_rule;
    // --llama-expert-route-trace DIR: an opt-in, binary record of every
    // expert the cache routed, a file per process, rotated at a size cap (each
    // file replays alone), never deleted by arcint. Empty: off, one getenv and
    // nothing else. A trace with token ids is the prompt and the answer in
    // another form: whoever turns it on stores every request's content on the
    // serving host.
    std::string llama_expert_route_trace;
    // --device GPU.0,GPU.1 with --engine llama: the cards of a layer split,
    // in layer order (filled from --device by parse_args; one entry for one
    // card). --llama-layer-split K: layers [0, K) on the first card, [K,
    // n_layer) and the output head (and the MTP layer) on the second
    // (llama.cpp's LLAMA_SPLIT_MODE_LAYER over two OpenCL platforms, patch
    // 0023). Two cards need K: there is no automatic split.
    std::vector<std::string> llama_devices;
    int llama_layer_split = 0;
    // Dory (looped nGPT 'dory' and hybrid GDP 'dory2'; core/dory.h): --llama-dory-loops N
    // runs the recurrent blocks N times (1 to 4) and --llama-dory-kv per_loop|last_loop
    // picks the recurrent blocks' KV layout. 0 and empty serve the GGUF's own values;
    // either one is reported at load and in /props with where it came from.
    int         llama_dory_loops = 0;
    std::string llama_dory_kv;
    // --llama-dory-max-loops N (contrib/llama.cpp 0118, extended to dory2 by 0615): a request may run
    // 1 to N loops, chosen by its
    // reasoning effort (core/dory.h dory_loops_for_effort); --llama-dory-loops stays the count of a request
    // that names none (or the unit's default effort's). 0: off, every request runs the unit's
    // count. Needs the last_loop recurrent KV (--llama-dory-kv, or the file's own).
    int         llama_dory_max_loops = 0;
    // --llama-dory-loop-draft N (Dory 2.0 self-speculative loop decoding, TQ #454):
    // draft N tokens (1..8; 0 = off, default) at --llama-dory-loop-draft-loops D
    // (default 1) on a scratch sequence and verify in one batched pass at the lane's
    // target loop count (2..4), rolling back rejected KV + GDP state via rs_replay.
    int         llama_dory_loop_draft             = 0;
    int         llama_dory_loop_draft_loops       = 1;
    bool        llama_dory_loop_draft_loops_given = false;
    double      llama_dory_loop_draft_min_p       = 0.0;
    // --llama-qwen35-loop-passes N (the looped 27B, arch 'qwen35_loop'; the loop series 0414-0422): run the
    // trunk's core blocks N times per token, the pass count of the whole context (1 to 4 served; the
    // engine's own maximum and reserved count are read at the load, exec/backend_llama.cpp). 0: the file's
    // own loop.count, which a context reads as T = 1 until something sets it (0408: a fresh context reports
    // one pass). The count also sets the loader's RESERVE (LLAMA_QWEN35_LOOP_PASSES), so it decides how much
    // state the model carries, not only what it runs: without the flag the shipped file reserves the rows of
    // its 8 passes. A change re-prefills the slot (0419). The shape is --llama-dory-loops (0108).
    int         llama_qwen35_loop_passes = 0;
    // --llama-mtp-card N: the card (index into llama_devices) that runs the
    // --llama-mtp-gguf model under the split; it reads only the last
    // layer's rows, through host memory. -1: unset, the first card.
    int llama_mtp_card = -1;
    bool llama_kv_stream_on() const { return llama_kv_resident_mib > 0; }

    bool llama_expert_cache_on() const {
        for (int m : llama_expert_cache_mib_dev)
            if (m > 0) return true;
        return llama_expert_cache_mib > 0;
    }
    int llama_checkpoint_step = 8192;
    // --llama-slot-loan MIB / --llama-loan-chunk N: the prefill-slot-loan
    // (docs/campaigns/prefill-slot-loan.md): up to MIB of the expert cache's
    // tail layers' slots are lent to a prompt, the tail slot buffer and its
    // lend bank set up at load, and a prompt longer than the resident chunk
    // borrows them while the compute buffers are reserved at the prompt's
    // chunk (contrib/llama.cpp 0068). 0 off. --llama-loan-chunk is the chunk a
    // loan may ask for (0: --prefill-chunk); the buffer without a loan stays
    // reserved for the resident chunk (min of the two, 2048).
    int  llama_slot_loan_mib = 0;
    int  llama_loan_chunk    = 0;
    bool        stub = false;
    // --metrics: serve GET /metrics in the Prometheus text format and record
    // the per-route request counters and the generation stats behind it. Off
    // by default: without the flag the route does not exist and the default
    // surface is unchanged.
    bool metrics = false;

    // --slots: serve GET /slots, the slot STATE view (one entry per slot: id,
    // lane, n_ctx, is_processing, the cells its sequence holds, and while it
    // serves, the request id). State only - never a prompt, a generated text,
    // a token list or sampling parameters, which is what llama-server's own
    // /slots carries (code, the llama.cpp tree arcint builds against,
    // tools/server/server-context.cpp:733-763).
    // Off by default: without the flag the route does not exist and the default
    // surface is unchanged. The name is llama-server's (`--slots` /
    // `--no-slots`, code, common/arg.cpp:3626-3633 in that tree; llama-server's
    // own default there is ON, arcint's is OFF); nothing in arcint's own option
    // set uses it (the slot count is --parallel).
    bool slots = false;

    // The name this endpoint answers to on /v1/models and /props. Empty means
    // the GGUF's file name (the stub: "stub"). DESIGN.md §4.2.
    std::string served_model_name;
    // Named lanes (DESIGN.md §4.2, amended 2026-10-07;
    // docs/campaigns/lanes-agent-subagent.md): --served-model-name A,B with
    // --lane-ctx CA,CB, paired by index. A lane's name picks it, and its cap
    // is its context. lane_names is empty unless the name list has two or
    // more entries; served_model_name is then the first (the agent lane, where
    // a request without a name goes). parallel is set to the lane count.
    // (The stub too, for the device-free suites.)
    std::vector<std::string> lane_names;
    std::vector<int>         lane_ctx;
    bool named_lanes() const { return !lane_ctx.empty(); }

    // --device: the N-th GPU in OpenCL enumeration (GPU.N) or a device-name
    // substring; two cards, GPU.0,GPU.1, for --llama-layer-split.
    std::string device = "GPU.0";
    // whether --device was given: the multi-GPU start refusal fires only
    // when the operator chose no card (the default pick is not a choice).
    bool device_given = false;

    std::string host = "127.0.0.1";
    int         port = 8090;

    // --api-key (tests) / --api-key-file PATH: a bearer key read once at boot.
    // When set, every route but /health needs `Authorization: Bearer <key>`,
    // compared as sha256 digests. The key (and its file) is never logged and
    // never appears on /props; api_key is cleared once api_key_sha256 is set.
    std::string api_key;
    std::string api_key_file;
    std::string api_key_sha256;   // derived at boot, the only form the server keeps
    // --tls-cert/--tls-key: HTTPS through httplib's OpenSSL server. Only a
    // build with -DARCINT_TLS=ON accepts the flags; the default build refuses
    // them and does not link OpenSSL.
    std::string tls_cert;
    std::string tls_key;

    int  n_ctx          = 0;      // 0: min(the model's trained context, 32768)
    // True only when --n-ctx was actually passed (any value, including 0);
    // named lanes refuse it, their contexts are --lane-ctx.
    bool n_ctx_explicit = false;
    int parallel = 1;  // lanes (DESIGN.md §4 /health reports free/total)
    bool parallel_explicit = false;  // --parallel was given (named lanes refuse a disagreeing one)

    // How long a request waits for a lane before it is refused with a 503
    // that carries the lane's free count (DESIGN.md §4.3). Zero refuses
    // immediately, which is the default because a lane count is a *memory*
    // reservation: with N lanes, an N+1st concurrent sequence has nowhere to
    // live, and a client that waits behind a 30k-context session cannot tell a
    // queue from a hang. A non-zero value restores queueing for deployments
    // that prefer it, and /health reports the queue depth either way.
    double queue_timeout_s = 0.0;
    // The Responses store (docs/campaigns/feyntalk.md State): per-lane entries,
    // retained bytes and TTL, in seconds. entries == 0 disables retention
    // entirely (review R4); 0 bytes disables the byte bound.
    int responses_store_entries = 32;
    int responses_store_bytes   = 16 * 1024 * 1024;
    int responses_store_ttl_s   = 24 * 60 * 60;
    // --responses-dir DIR: optional directory for persisting pinned /v1/responses
    // snapshots across restarts (metadata JSON + optional KV blob). Empty: in-memory only.
    std::string responses_dir;

    // Prefill chunk in tokens (llama.cpp's n_batch), 0 = the default 2048.
    // Bounding the chunk bounds activation memory, which is how deep context
    // is served. Chunk boundaries are not bit-exact (DESIGN.md §3.2); 2048
    // keeps ordinary prompts in a single chunk.
    int prefill_chunk = 2048;

    // Prefill micro-batch in tokens (llama.cpp's n_ubatch), at most the chunk;
    // 0 = 512, or the whole chunk with the expert cache. 1024 on the A770 coder:
    // prefill-41k +15 %, the same answers, +219 MiB VRAM (measured-here).
    int prefill_ubatch = 0;

    // Operator serving defaults — the layer between the artifact and the
    // request (sampler-defaults order, 2026-09-01). Each flag overrides only
    // its own field of the artifact's sampler defaults; a request field still
    // wins over everything. Setting any of them turns the served provenance
    // string to "operator", so /props keeps telling the truth about where the
    // regime came from. Unset means "the artifact decides", exactly as before.
    std::optional<float> temp;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<int>   top_k;
    std::optional<float> repetition_penalty;
    std::optional<float> presence_penalty;

    // llava: the answer row, used for tokens drawn after the think block has
    // closed in a thinking turn (--answer-temp/--answer-top-p/--answer-top-k/
    // --answer-min-p). Unset fields keep the thinking row's value; no field set
    // keeps today's behaviour exactly. A request may set the same fields
    // (answer_temperature, answer_top_p, ...) for an A/B in one process.
    std::optional<float> answer_temperature;
    std::optional<float> answer_top_p;
    std::optional<int>   answer_top_k;
    std::optional<float> answer_min_p;
    // llava: the answer row's presence/frequency penalties. Unset keeps the
    // thinking row's value; set, the penalty counts only tokens drawn after
    // the closer (Sampler::observe), not the reasoning.
    std::optional<float> answer_presence_penalty;
    std::optional<float> answer_frequency_penalty;
    // The non-thinking row: --nothink-temp/-top-p/-top-k/-min-p/
    // -presence-penalty. A request that resolves to thinking off starts from
    // these instead of the row above; unset fields fall back to the normal
    // row. No flag at all keeps every request on the normal row, exactly as
    // before.
    std::optional<float> nothink_temp;
    std::optional<float> nothink_top_p;
    std::optional<int>   nothink_top_k;
    std::optional<float> nothink_min_p;
    std::optional<float> nothink_presence_penalty;

    // --chat-template-kwarg enable_thinking=BOOL: the default a request gets
    // when it sends neither chat_template_kwargs.enable_thinking nor
    // reasoning_effort. It keeps its typed meaning (the render path and the
    // sampler row read it), so it is not in the list below.
    std::optional<bool> think_default;
    // --chat-template-kwarg KEY=VALUE for every other key, in the order given:
    // (key, the value as canonical JSON text). A request that carries no such
    // key in its chat_template_kwargs gets the default (core/chat.h
    // apply_template_kwarg_defaults). Text, not nlohmann::json, so this header
    // stays free of the JSON include.
    std::vector<std::pair<std::string, std::string>> chat_template_kwarg_defaults;

    // clean-turns: turn on the think-block mask for every request. While a
    // think block is open the turn-ending token is not offered, so a turn
    // cannot end with no answer inside an unfinished block. Off by default:
    // it changes what the sampler may pick, so it is the operator's call.
    bool think_eog_mask = false;

    // clean-turns step 2: constrain a tool call to the declared schemas with a
    // GBNF grammar, so an unterminated call block is unreachable. Off by
    // default; a no-op when the request declared no tools.
    bool tool_grammar = false;

    // --tool-call-cut item|text (DESIGN.md §3.7): at a turn's end, a call block cut
    // after its function name is the last call, incomplete (item, the default),
    // or the markup stays answer text (text, the behaviour before the switch).
    // /props reports it; prepare_from_chat carries it as tool_call_cut_item.
    std::string tool_call_cut = "item";

    // loop-guard: off|detect|nudge|slap|door|ladder|ladder-nodoor (--loop-guard),
    // and the ladder's
    // thresholds. Off by default: no detector, no forced token, no new finish
    // reason. A request may set its own rung with loop_guard, for that request.
    std::string loop_guard = "off";
    // --loop-guard-match exact|near: how a line counts as a repeat. Near is
    // the default (a counting loop whose lines differ only in a number word);
    // set_match says the flag was given, so off's defaults stay untouched.
    std::string loop_guard_match     = "near";
    bool        loop_guard_match_set = false;
    int         loop_guard_window    = 200;
    float       loop_guard_threshold = 0.8f;
    int         loop_guard_grace     = 40;
    int         loop_guard_door_grace = 20;

    // feyntalk W3.4: the context guard's reserve in tokens (--think-ctx-reserve).
    // 0 (default) is off: no budget at request start, no forced closer,
    // byte-identical to before. N > 0 reserves N tokens of the lane's n_ctx
    // for what is left after the thought: the sampler forces the think block's
    // closer once n_ctx - prompt_tokens - N emitted reasoning tokens have gone.
    int         think_ctx_reserve = 0;
    // The thinking budget in tokens a turn (--think-budget), 0 off: at the budget
    // the think block's closer is forced and the model goes on to answer.
    int         think_budget = 0;

    // Stub-only: milliseconds of artificial latency per emitted token. Exists
    // so the cancellation path (§3.7) can be demonstrated against a backend
    // that would otherwise finish before a client could disconnect.
    int stub_delay_ms = 0;

    int http_threads = 0;  // 0: httplib default
    int verbosity    = 0;  // -v, -vv

    bool show_help    = false;
    bool show_version = false;
    // --check-levers: the lever check mode's report on stdout, then exit (TQ
    // #302). Read-only and device-free: no model, no card, no default changed.
    bool check_levers = false;
};

struct ArgParse {
    bool        ok = true;
    std::string error;
};

ArgParse    parse_args(int argc, char** argv, Config& cfg);
std::string usage_text();

// The --llama-kv pair as /props reports it: "K" when both sides are one type,
// "K:V" otherwise ("f16", "q8_0", "q8_0:q4_0"). The llama backend publishes this
// as the KV precision it serves.
std::string llama_kv_dtype(const Config& cfg);

// The names of options the retired engine had and 0.8.0 removed. parse_args
// refuses each by name ("<flag> was retired with the OpenVINO engine in 0.8.0
// (see docs/history.md)") rather than as an unknown option.
bool is_retired_flag(const std::string& flag);

// The operator serving-defaults layer: applies the --temp/--top-p/--top-k/
// --repetition-penalty/--presence-penalty flags (only those that were set) to
// the artifact's sampler defaults and marks their provenance "operator".
// Returns the same refusal a request would get for an out-of-range value.
std::optional<std::string> apply_operator_defaults(const Config& cfg, SamplerDefaults& d);

}  // namespace lgc
