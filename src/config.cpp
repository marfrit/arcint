#include "config.h"
#include "exec/dory_loop_draft_plan.h"

#include "core/chat.h"
#include "core/sampling.h"
#include "exec/opencl_card_select.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>

#include "util/log.h"

namespace lgc {
namespace {

bool parse_int(std::string_view s, int& out) {
    if (s.empty()) return false;

    // The string must outlive `end`: strtol's out-pointer addresses the buffer
    // it parsed, so handing it a temporary's c_str() leaves it dangling.
    const std::string text(s);
    char*             end = nullptr;
    errno                 = 0;
    const long long   value = std::strtoll(text.c_str(), &end, 10);

    if (end == text.c_str() || end == nullptr || *end != '\0') return false;
    if (errno == ERANGE || value < INT32_MIN || value > INT32_MAX) return false;
    out = static_cast<int>(value);
    return true;
}

// "A,B,...": comma-separated items, none empty
bool split_list(std::string_view s, std::vector<std::string>& out) {
    out.clear();
    for (size_t at = 0;;) {
        const size_t comma = s.find(',', at);
        out.emplace_back(s.substr(at, comma == std::string_view::npos ? std::string_view::npos : comma - at));
        if (out.back().empty()) return false;
        if (comma == std::string_view::npos) return true;
        at = comma + 1;
    }
}

bool parse_double(std::string_view s, double& out) {
    if (s.empty()) return false;

    const std::string text(s);
    char*             end = nullptr;
    errno                 = 0;
    const double      value = std::strtod(text.c_str(), &end);

    if (end == text.c_str() || end == nullptr || *end != '\0') return false;
    // NaN and infinity both have to go: an infinite duration handed to
    // condition_variable::wait_for is undefined, and in practice saturates into
    // the past, which would silently turn "wait forever" into "do not wait" —
    // the exact ambiguity the bounded admission exists to remove.
    if (errno == ERANGE || !std::isfinite(value)) return false;
    out = value;
    return true;
}

}  // namespace

bool is_retired_flag(const std::string& flag) {
    static const char* const kRetired[] = {
    "--model",
    "--model-id",
    "--quant",
    "--paged-kv",
    "--offload-ratio",
    "--moe-cpu-tier",
    "--moe-cpu-tier-threads",
    "--moe-per-expert-dispatch",
    "--dflash",
    "--dflash-device",
    "--dflash-block",
    "--dflash-select",
    "--dflash-lambda",
    "--dflash-topk",
    "--mtp",
    "--mtp-layer",
    "--mtp-device",
    "--emb-device",
    "--draft",
    "--draft-ngram",
    "--gguf-mode",
    "--gguf-native",
    "--gguf-mins",
    "--gguf-q6k",
    "--gguf-embed",
    "--gguf-check",
    "--ngram-gguf",
    "--flash-next-ngram",
    "--prefix-cache-mib",
    "--prefix-cache-reserve",
    "--cache-grid",
    "--cache-host-mib",
    "--cache-dir",
    "--fit-margin-mib",
    "--fit-ledger-dir",
    "--kv-block-size",
    "--kv-dtype",
    "--kv-pool-pages",
    "--no-paged",
    "--no-logits-slice",
    "--custom-kernels",
    "--pin-dispatch",
    "--gate-pad",
    "--dyn-quant",
    "--vision",
    "--inspect-artifact",
    "--flash-next-offload-plan",
    "--gdn-checkpoint-budget",
    "--paged-attention-max-partitions"
    };
    for (const char* r : kRetired)
        if (flag == r) return true;
    return false;
}

std::string llama_kv_dtype(const Config& cfg) {
    return cfg.llama_kv_k == cfg.llama_kv_v ? cfg.llama_kv_k : cfg.llama_kv_k + ":" + cfg.llama_kv_v;
}

std::string usage_text() {
    return
        "usage: arcint [options]\n"
        "\n"
        "model\n"
        "  --gguf FILE               serve this GGUF (the first shard of a split file) on\n"
        "                            the libllama engine: ggml's OpenCL backend. The\n"
        "                            tokenizer and the chat template come from the file\n"
        "  --mmproj FILE             the multimodal projector (libmtmd, docs/\n"
        "                            milestone-1.2.0.md): with it loaded the chat\n"
        "                            endpoint takes OpenAI image_url parts, and the\n"
        "                            audio endpoints its TTS/ASR counterparts\n"
        "  --engine llama            the executor; llama is the only value, kept for the\n"
        "                            units' sake (a bare --gguf selects it). The OpenVINO\n"
        "                            engine was retired in 0.8.0: docs/history.md, tag\n"
        "                            openvino-history\n"
        "  --tts                     serve the audio-generation endpoints: the enrolled\n"
        "                            voices' profile list (GET /v1/audio/voices) and\n"
        "                            speech synthesis (POST /v1/audio/speech). Needs\n"
        "                            --mmproj with an audio-generation gen half; it sets\n"
        "                            the context's embeddings=1 for the pipeline\n"
        "  --tts-profiles DIR        the server-side speaker profiles (one <DIR>/<name>/\n"
        "                            with reference.wav and profile.json, written by\n"
        "                            tools/tts_enrol.py). Operator-local, outside this\n"
        "                            repository (D5); default $ARCINT_TTS_PROFILES\n"
        "  --tts-lang LANG           the synthesised text's language, zh en de it pt es\n"
        "                            ja ko fr or ru (default de)\n"
        "  --tts-gen-device DEV      where the audio-generation mmproj's clip graphs\n"
        "                            run: gpu (default, on the card with the backbone)\n"
        "                            or cpu (the hybrid: backbone on the card, the\n"
        "                            speaker encoder, code predictor and code2wav on\n"
        "                            the CPU; the best measured TTS arm)\n"
        "  --embedding               serve the embeddings surface: POST /v1/embeddings\n"
        "                            (OpenAI shape) and POST /embeddings (llama.cpp's\n"
        "                            own). Without it both answer 501. Use it with a\n"
        "                            dedicated embedding model\n"
        "  --pooling TYPE            how a served vector is pooled out of the decoded\n"
        "                            tokens: none, mean, cls or last. Default: the\n"
        "                            artifact's own metadata, which llama.cpp falls\n"
        "                            back to none -- and none is not OpenAI-compatible,\n"
        "                            so /v1/embeddings refuses it. Needs --embedding\n"
        "  --embd-normalize N        the norm a pooled vector carries out: -1 none,\n"
        "                            0 max-abs (int16 range), 1 taxicab, 2 euclidean\n"
        "                            (default), N > 2 the p-norm. Needs --embedding; a\n"
        "                            request may override it with its own\n"
        "                            embd_normalize field\n"
        "  --stub                    serve the stub backend (no model, no GPU): the whole\n"
        "                            HTTP surface for the device-free suites\n"
        "  --stub-delay-ms N         stub only: artificial latency per token\n"
        "  --device DEV              the N-th GPU over every OpenCL platform in\n"
        "                            enumeration order (GPU.N, GPU = GPU.0;\n"
        "                            non-GPU devices skipped), or a\n"
        "                            device-name substring that exactly one GPU\n"
        "                            must match (B70); two cards: GPU.0,GPU.1 for\n"
        "                            --llama-layer-split. A host with more than one\n"
        "                            GPU refuses a start without one; GPU.0 is the\n"
        "                            default only on a single-GPU host. CPU (any\n"
        "                            case) picks no card: llama.cpp runs on its CPU\n"
        "                            backend, and a card that is not there still\n"
        "                            refuses rather than falling back to the CPU\n"
        "\n"
        "server\n"
        "  --host ADDR               bind address (default: 127.0.0.1)\n"
        "  --port N                  bind port (default: 8090)\n"
        "  --served-model-name NAME  the name this endpoint reports on /v1/models and\n"
        "                            /props (default: the GGUF file's name; the stub:\n"
        "                            stub). There is no allowlist: the file is admitted\n"
        "                            by its architecture\n"
        "                            A,B (with --lane-ctx): named lanes, one per name;\n"
        "                            the request's model field picks the lane (empty:\n"
        "                            the first; unknown: 404)\n"
        "  --lane-ctx CA,CB          each named lane's context, paired with\n"
        "                            --served-model-name A,B by index; multiples of\n"
        "                            256, at most 4 lanes. The lanes would share one KV\n"
        "                            pool of their sum (llama.cpp's kv_unified). REFUSED\n"
        "                            at the start, except with --stub: the mode\n"
        "                            produces wrong output on every prompt (the release\n"
        "                            record's known issue; patch 0119's slot collision)\n"
        "  --parallel N              number of lanes (default: 1)\n"
        "  --queue-timeout S         seconds a request waits for a lane before a 503\n"
        "                            with the lane's free count (default: 0, refuse at\n"
        "                            once)\n"
        "  --chat-template-file PATH replace the GGUF's embedded chat template with the\n"
        "                            jinja text of PATH (llama.cpp's flag); a missing,\n"
        "                            empty or unparsable file stops the start, with no\n"
        "                            fallback to the embedded one. /props\n"
        "                            chat_template_caps.template_source reads \"file\"\n"
        "  --http-threads N          HTTP worker threads (default: library default)\n"
        "  --api-key KEY             require `Authorization: Bearer KEY` on every\n"
        "                            route but /health (a CORS preflight is exempt).\n"
        "                            VISIBLE to every local user in ps and\n"
        "                            /proc/<pid>/cmdline, so test use only --\n"
        "                            deployments use --api-key-file. Never logged,\n"
        "                            never on /props; the server keeps only the\n"
        "                            key's sha256 digest in its long-lived state\n"
        "  --api-key-file PATH       read the bearer key from PATH once at boot (one\n"
        "                            trailing newline stripped). An empty key, a\n"
        "                            control character, or a leading/trailing space\n"
        "                            is refused; a group/world-readable file warns.\n"
        "                            Give this or --api-key\n"

        "  --tls-cert FILE           serve HTTPS with this PEM certificate; needs\n"
        "                            --tls-key FILE and a build configured with\n"
        "                            -DARCINT_TLS=ON (the default build has no TLS\n"
        "                            and does not link OpenSSL)\n"
        "  --tls-key FILE            the certificate's private key\n"
        "  --metrics                 serve GET /metrics (Prometheus text format)\n"
        "                            with the request/token/prefill/decode/spec\n"
        "                            counters and the lane gauges. Off by default:\n"
        "                            without it the route does not exist\n"
        "  --slots                   serve GET /slots: what each slot is doing right\n"
        "                            now (id, lane, n_ctx, is_processing, the KV cells\n"
        "                            its sequence holds, and the request id a busy\n"
        "                            slot serves). State only - no prompt, no\n"
        "                            generated text, no tokens, no sampling\n"
        "                            parameters. Off by default, and behind --api-key\n"
        "                            like every other route\n"
        "\n"
        "responses store\n"
        "  --responses-store-entries N  retained responses per lane (default: 32;\n"
        "                            0 disables retention entirely)\n"
        "  --responses-store-bytes B    retained bytes per lane (default: 16777216);\n"
        "                            0 disables the byte bound\n"
        "  --responses-store-ttl S      entry TTL in seconds (default: 86400)\n"
        "  --responses-dir DIR          directory for persisted /v1/responses snapshots\n"
        "                               (optional; empty keeps snapshots in memory only)\n"
        "\n"
        "memory\n"
        "  --n-ctx N                 context length (default: the model's trained\n"
        "                            context, at most 32768). There is no auto-fit: the\n"
        "                            value is configuration, and whether it fits the\n"
        "                            card is measured at the deepest admitted prompt\n"
        "                            (DESIGN 3.3)\n"
        "  --prefill-chunk N         prefill chunk in tokens (llama.cpp's n_batch;\n"
        "                            default: 2048, 0 the same). Bounds activation\n"
        "                            memory; chunk boundaries are not bit-exact\n"
        "  --prefill-ubatch N        prefill micro-batch in tokens (llama.cpp's\n"
        "                            n_ubatch, at most the chunk; default 0: 512, or\n"
        "                            the chunk with --llama-expert-cache). Larger is\n"
        "                            faster and takes more VRAM for the compute buffer\n"
        "\n"
        "serving defaults (the operator layer: request > these > the GGUF's own;\n"
        "any of them flips the served sampler provenance to 'operator')\n"
        "  --temp X                  default temperature (0 = greedy)\n"
        "  --top-p X                 default nucleus mass\n"
        "  --top-k N                 default top-k (0 disables)\n"
        "  --min-p X                 default min-p: keep p >= X * p_max, before\n"
        "                            temperature, as llama.cpp (0 disables)\n"
        "  --repetition-penalty X    default repetition penalty\n"
        "  --presence-penalty X      default presence penalty\n"
        "  --answer-temp X           the answer row: temperature for tokens drawn\n"
        "                            after the think block closes in a thinking turn\n"
        "                            (--answer-top-p/--answer-top-k/--answer-min-p\n"
        "                            likewise; an unset field keeps the thinking row's\n"
        "                            value, none set keeps today's behaviour)\n"
        "  --answer-top-p X          the answer row: nucleus mass\n"
        "  --answer-top-k N          the answer row: top-k (0 disables)\n"
        "  --answer-min-p X          the answer row: min-p (0 disables)\n"
        "  --answer-presence-penalty X\n"
        "                            the answer row: presence penalty, counted over\n"
        "                            the tokens drawn after the closer only\n"
        "  --answer-frequency-penalty X\n"
        "                            the answer row: frequency penalty, same history\n"
        "  --nothink-temp X          the row a request gets when it resolves to\n"
        "                            thinking off (same range as --temp)\n"
        "  --nothink-top-p X         non-thinking row: default nucleus mass\n"
        "  --nothink-top-k N         non-thinking row: default top-k (0 disables)\n"
        "  --nothink-min-p X         non-thinking row: default min-p (0 disables)\n"
        "  --nothink-presence-penalty X\n"
        "                            non-thinking row: default presence penalty\n"
        "                            (unset nothink fields fall back to the row\n"
        "                            above; no --nothink-* flag leaves every\n"
        "                            request on the normal row)\n"
        "  --think-eog-mask          while a think block is open, do not offer the\n"
        "                            turn-ending token: a turn cannot then end with no\n"
        "                            answer inside an unfinished block. Off keeps the\n"
        "                            behaviour of every build up to this one; a request\n"
        "                            may set the same thing as think_eog_mask\n"
        "  --tool-grammar            constrain a tool call to the declared schemas\n"
        "  --think-budget N          at most N reasoning tokens a turn (default 0: off);\n"
        "                            at N the think-block's closer is forced and the\n"
        "                            model answers. The request field think_budget\n"
        "                            overrides it.\n"
        "  --think-ctx-reserve N     tokens of the lane's context reserved for what\n"
        "                            is left after the thought (default 0: off). The\n"
        "                            sampler forces the think-block's closer once\n"
        "                            n_ctx - prompt_tokens - N reasoning tokens have\n"
        "                            been emitted, through the loop guard's forced-\n"
        "                            closer seam; a prompt already inside the reserve\n"
        "                            forces it at the first thinking token. With a\n"
        "                            loop-guard nudge in flight the closer waits for\n"
        "                            the sentence's remaining ids: add that length to\n"
        "                            the reserve\n"
        "                            with a GBNF grammar: a call the model starts is\n"
        "                            one it finishes, so an unterminated call block is\n"
        "                            unreachable. A no-op when the request declared no\n"
        "                            tools; a request may set the same thing as\n"
        "                            tool_grammar\n"
        "  --tool-call-cut MODE      item|text (default item): what a turn does with\n"
        "                            a tool-call block the end of generation cuts\n"
        "                            after its function name. item: the call is the\n"
        "                            turn's last tool call, flagged incomplete,\n"
        "                            its arguments the bytes generated to the\n"
        "                            cut; text: the block stays in the answer\n"
        "                            text, the pre-switch behaviour\n"
        "  --loop-guard MODE         off|detect|nudge|slap|door|ladder|ladder-nodoor:\n"
        "                            a reasoning loop detector inside the think block.\n"
        "                            detect counts only; door masks the multi-newline\n"
        "                            tokens so the model can close by its own draw;\n"
        "                            nudge injects a fixed sentence once; slap forces\n"
        "                            the think-block's closer at the detection moment;\n"
        "                            ladder opens the door, nudges after the door grace\n"
        "                            if the loop persists, then slaps after the grace,\n"
        "                            then ends the turn if the answer loops;\n"
        "                            ladder-nodoor is the ladder before the door.\n"
        "                            off (default) is today's behaviour exactly; a\n"
        "                            request may set loop_guard for itself\n"
        "  --loop-guard-match RULE   exact|near (default near): near also counts a\n"
        "                            line whose character-3-gram set is Jaccard >=\n"
        "                            0.8 with one of the last 400 distinct counted\n"
        "                            lines; exact counts identical text only\n"
        "  --loop-guard-window N     recent reasoning lines whose repeat share is\n"
        "                            tested (default 200; only lines > 20 chars)\n"
        "  --loop-guard-threshold T  share of the window that trips the detector\n"
        "                            (default 0.8)\n"
        "  --loop-guard-grace K      more reasoning lines after a nudge before the\n"
        "                            ladder's slap (default 40)\n"
        "  --loop-guard-door-grace K more counted lines after detection before the\n"
        "                            ladder's nudge, while the door is open (default\n"
        "                            20)\n"
        "  --chat-template-kwarg KEY=VALUE\n"
        "                            unit default of one chat_template_kwargs key; repeat\n"
        "                            for more. VALUE is JSON when it parses as JSON (true,\n"
        "                            3, \"text\"), else the bare text is a string; null is\n"
        "                            refused, as are the engine's own context names\n"
        "                            (messages, tools, bos_token, ...) and a repeated key.\n"
        "                            reasoning_effort=LEVEL (none, off, minimal, low,\n"
        "                            medium, high, xhigh) is the level a request gets that\n"
        "                            states none, by its top-level reasoning_effort, its\n"
        "                            Responses reasoning.effort or its kwargs; it goes\n"
        "                            through the mapping a request's level gets, and it\n"
        "                            also sets the thinking switch (none or off: off, any\n"
        "                            other level: on), so it must agree with\n"
        "                            enable_thinking=BOOL when both are given.\n"
        "                            A request that carries the key keeps its own value\n"
        "                            (false included). enable_thinking=BOOL keeps its\n"
        "                            meaning: the default when the request sends neither\n"
        "                            chat_template_kwargs.enable_thinking nor\n"
        "                            reasoning_effort. preserve_thinking must be BOOL.\n"
        "                            force_nonempty_content must be true or false (the JSON\n"
        "                            booleans; 1, yes, True stop the start): true makes a\n"
        "                            turn whose answer is empty answer with its reasoning\n"
        "                            (also as a request's chat_template_kwargs; see docs).\n"
        "\n"
        "misc\n"
        "  -v, -vv                   raise console verbosity\n"
        "  --version                 print version and exit\n"
        "  --check-levers            print the tracked levers' resolved settings\n"
        "                            (the lever check mode: value and the door that\n"
        "                            set it, default/env/cli) and exit; read-only,\n"
        "                            changes no lever default (ARCINT_CHECK_LEVERS=1\n"
        "                            logs the same report at boot)\n"
        "  -h, --help                print this help and exit\n"
        "\n"
        "libllama engine\n"
        "  --llama-cpu-moe N         the first N layers' experts stay in host memory,\n"
        "                            computed by the CPU (experts beyond VRAM)\n"
        "  --llama-threads N         CPU threads (default: half the hardware threads)\n"
        "  --llama-mtp N             draft up to N tokens a step with the GGUF's MTP\n"
        "                            head, verified in one pass (0-7; 0 off). Works for\n"
        "                            sampled requests as well as greedy ones\n"
        "  --llama-mtp-vocab FILE    the token ids the MTP head may draft (int32, or a\n"
        "                            JSON list): a draft step reads only those rows of\n"
        "                            the output head\n"
        "  --llama-mtp-gguf FILE     the MTP layer from this MTP-only GGUF (llama.cpp's\n"
        "                            converter --mtp) instead of the model's own file\n"
        "                            A file without output.weight needs --llama-mtp-vocab\n"
        "  --llama-mtp-min-p P       stop drafting at a token the MTP head gives less\n"
        "                            than P, and leave it out of the verify (0-1; 0 off:\n"
        "                            always --llama-mtp drafts)\n"
        "  --llama-mtp-depth-max N   past N tokens of a slot's context (prompt plus\n"
        "                            generated) the slot decodes one token a round\n"
        "                            without drafting (0: never, the default); the\n"
        "                            depth is read every round, so a later shorter\n"
        "                            request on the slot drafts again\n"
        "  --llama-mtp-policy off|cost\n"
        "                            cost: Strata's cost-aware window rule picks the\n"
        "                            kept drafts and the verify's rows from the measured\n"
        "                            per-width round time (default off: the fixed\n"
        "                            --llama-mtp width; one lane only)\n"
        "  --llama-mtp-cost-seed LIST the round ms per width, one list a context\n"
        "                            bucket: \"T1,T2,..;T1,..;T1,..\" (needs\n"
        "                            --llama-mtp-policy cost)\n"
        "  --llama-dflash-gguf FILE  draft with this DFlash2 or Inkling 2 DSpark drafter\n"
        "                            (llama.cpp's 'dflash' GGUF for the served model;\n"
        "                            DSpark: tools/inkling2_dspark_to_gguf.py) instead\n"
        "                            of an MTP head: one drafter pass proposes a block,\n"
        "                            verified in one pass (not with --llama-mtp, not\n"
        "                            under --llama-layer-split)\n"
        "  --llama-dflash N          drafts a verify with the DFlash2 or DSpark drafter\n"
        "                            (1-7, default 7)\n"
        "  --llama-dflash-min-p P    stop the DFlash2 block at a position whose pick\n"
        "                            has less than P of its candidates' softmax (0-1;\n"
        "                            0 off: always --llama-dflash drafts; DSpark: 0)\n"
        "  --llama-dflash-kv K[:V]   the DSpark drafter context's K/V: f16 (default, as\n"
        "                            trained), q8_0 or q8_0:q4_0 (DFlash2: f16 only)\n"
        "  --llama-dflash-ubatch N   the DFlash2 drafter's ubatch, 8-512 (default 64):\n"
        "                            its compute buffer holds N rows of logits\n"
        "  --llama-dflash-shortlist K the DSpark chain over each row's K best base\n"
        "                            logits, the drafted ids out of the graph (0-1024;\n"
        "                            0: off, the full chain; absent: 512, the DSpark\n"
        "                            drafter's default). A drafter the shortlist does\n"
        "                            not serve (a confidence head, d2t, a markov_w2\n"
        "                            LoRA, rnn off): absent falls back to the full\n"
        "                            chain (one log line); a given K > 0 drafts\n"
        "                            nothing there: give 0\n"
        "  --llama-slot-loan MIB     lend the expert cache's tail layers' slots to a\n"
        "                            prompt of more than the resident chunk (2048) and\n"
        "                            reserve the compute buffers at the prompt's chunk\n"
        "                            (default 0, off; contrib/llama.cpp 0068)\n"
        "  --llama-loan-chunk N      the chunk a slot loan may ask for (0: the\n"
        "                            prefill chunk)\n"
        "  --llama-reserve-cells N   reserve the compute buffers for a prompt ubatch at N\n"
        "                            cache cells, not the whole context; deeper prompt\n"
        "                            chunks take smaller ubatches (0: the whole context)\n"
        "  --llama-checkpoints N     per lane, up to N snapshots of a recurrent or\n"
        "                            hybrid model's recurrent state, or of a window-\n"
        "                            sized SWA cache (near the prompt's end, at user\n"
        "                            messages), so a follow-up or an edited message\n"
        "                            resumes instead of re-prefilling (default 32; 0\n"
        "                            off; a model with neither refuses the flag)\n"
        "  --llama-checkpoint-step T the least spacing of snapshots at earlier user\n"
        "                            messages (default 8192)\n"
        "  --llama-expert-cache MIB  MIB of expert slots on the card for the MoE layers\n"
        "                            --llama-cpu-moe keeps in host memory; the other\n"
        "                            experts in a bank in host memory (pinned) read by\n"
        "                            the card over the link; hot experts swapped in\n"
        "                            during decode. The card also holds a Q8_0 down\n"
        "                            projection's bank and a gather mirror beyond MIB\n"
        "                            (default 0, off; contrib/llama.cpp 0021). Two cards:\n"
        "                            A,B, a cache per card for its own layers, in\n"
        "                            --device order (0: none on that card; 0024)\n"
        "  --llama-layer-split K     two cards (--device GPU.0,GPU.1): layers [0, K) on\n"
        "                            the first, the rest, the output head and the MTP\n"
        "                            layer on the second (contrib/llama.cpp 0023)\n"
        "  --llama-mtp-card N        two cards: the card running the --llama-mtp-gguf\n"
        "                            model (default 0, the first)\n"
        "  --llama-dory-loops N      a Dory model (dory 1.0 looped nGPT: the 40 recurrent\n"
        "                            blocks; dory2 2.0 hybrid GDP: the 24 recurrent blocks):\n"
        "                            run them N times, 1 to 4 (default: the GGUF's own; the\n"
        "                            value and its source are in the load log and /props)\n"
        "  --llama-dory-kv MODE      a Dory model: per_loop (a KV a loop and layer) or\n"
        "                            last_loop (one a layer, each loop overwriting the\n"
        "                            last; default: the GGUF's own, per_loop). On dory2 the\n"
        "                            GDP state stays per-loop in both modes\n"
        "  --llama-dory-max-loops N  a Dory model: let a request choose 1 to N loops by its\n"
        "                            reasoning effort (dory1: none/off/minimal/low 1,\n"
        "                            medium 2, high/xhigh 4; dory2: low is 2 when the\n"
        "                            unit's count >= 2, else 1; capped at N; exact lower-\n"
        "                            case names, any other effort is a 400; an empty typed\n"
        "                            effort or a null kwarg reads as unset). dory2 also takes\n"
        "                            an explicit vllm_xargs.num_loops or\n"
        "                            chat_template_kwargs.num_loops (1..N, wins over effort).\n"
        "                            A request without an effort runs the count of this\n"
        "                            unit's --chat-template-kwarg reasoning_effort default\n"
        "                            when one is set, else --llama-dory-loops;\n"
        "                            /v1/completions has no effort and runs\n"
        "                            --llama-dory-loops. Needs the last_loop recurrent KV\n"
        "                            on dory1 (--llama-dory-kv, or the file's own; dory2\n"
        "                            serves per_loop too) and N >= --llama-dory-loops; a\n"
        "                            change of count re-prefills the slot. Default 0, off\n"
        "                            (contrib/llama.cpp 0118)\n"
        "  --llama-dory-loop-draft N Dory 2.0 self-speculative loop decoding: draft N\n"
        "                            tokens (1 to 8, default 0 = off) at fewer loops on a\n"
        "                            scratch sequence, verify 1 + N at target loops (2..4)\n"
        "                            with hybrid KV + GDP rs_replay rollback (patch 0622)\n"
        "  --llama-dory-loop-draft-loops D\n"
        "                            loop count for Dory 2.0 self-speculation drafting\n"
        "                            (1 to 3, default 1; must be < target loops)\n"
        "  --llama-dory-loop-draft-min-p P\n"
        "                            stop Dory 2.0 self-speculation chain when top-1\n"
        "                            draft prob < P in [0, 1) (default 0: off)\n"
        "  --llama-qwen35-loop-passes N\n"
        "                            a looped 27B (architecture 'qwen35_loop'): run the\n"
        "                            trunk's core blocks N times per token, 1 to 4 (the artifact's own\n"
        "                            count is 4 of 8; 0, the default, keeps the file's count, which a\n"
        "                            context reads as 1 pass until it is set). N is the count of the\n"
        "                            whole context: a change re-prefills every slot, and it also sets\n"
        "                            the reserve the loader installs, so N decides how much recurrent\n"
        "                            state the model carries, not only what it runs. What the file can\n"
        "                            serve is read back at the load. Opt-in, off by default\n"
        "                            (contrib/llama.cpp 0414-0422)\n"
        "  --llama-expert-profile F  the expert ranking that fills the cache (Strata's\n"
        "                            STRP profile; default round robin)\n"
        "  --llama-expert-cache-save F\n"
        "                            save the learned STRP ranking to F at teardown,\n"
        "                            from this cache's cumulative routing counts\n"
        "                            (Strata's --expert-profile-save); needs\n"
        "                            --llama-expert-cache. A layer split has a cache a\n"
        "                            card and one path cannot name both: nothing is\n"
        "                            saved there (give a path a card). F must differ\n"
        "                            from --llama-expert-profile (the save would\n"
        "                            overwrite the file it points at). OFF by\n"
        "                            default: only this flag turns it on\n"
        "  --llama-expert-cache-save-rule R\n"
        "                            the save's ranking rule: xe (default, Strata's\n"
        "                            SYCL/xe save: prior mass by rank mixed with the\n"
        "                            counts, STRATA_PROFILE_PRIOR_ENTRIES, 800,000 by\n"
        "                            default) or cu (Strata's rank_learned_profile:\n"
        "                            resident pairs first)\n"
        "  --llama-expert-route-trace DIR\n"
        "                            binary routing trace into DIR (created if\n"
        "                            missing; one fresh file a process, rotated at\n"
        "                            256 MB; each file replays alone; nothing is\n"
        "                            deleted). OFF by default; when on it stores every\n"
        "                            request's token ids and the experts it routed,\n"
        "                            i.e. the prompt and the answer in another form,\n"
        "                            on the serving host. A prompt record is about\n"
        "                            1.9 KB a prompt token (100k: ~190 MB), so DIR\n"
        "                            belongs on a dataset with room\n"
        "  --llama-kv K[:V]          the attention cache types, f16, q8_0 or q8_0:q4_0\n"
        "                            (default f16): q8_0 takes the cache to 53 %,\n"
        "                            q8_0:q4_0 to 41 %\n"
        "  --llama-allow-spill GiB  the largest spill the start may take: a start whose\n"
        "                            device demand plus the request-growth margin does not fit the\n"
        "                            card is run anyway ONLY when what it misses the card by is at\n"
        "                            most GiB AND the host can cover GiB, i.e. MemAvailable minus\n"
        "                            GiB leaves a 2 GiB floor (xe's BO backups are shmem outside the\n"
        "                            cgroup, so the host figure is the bound), with a warning that\n"
        "                            names every part; 0 (the default) refuses such a start at load,\n"
        "                            no silent fallback\n"
        "  --llama-swa-window        size the sliding-window KV layers to the model's\n"
        "                            window + a ubatch, not the whole context. Default: on\n"
        "                            for Inkling 2 Mini, off for every other model (prefix\n"
        "                            reuse is exact at the library default). Context\n"
        "                            checkpoints carry the window, so a cut below it resumes\n"
        "                            from one instead of re-prefilling\n"
        "  --no-llama-swa-window     keep the library's full-size sliding-window cache, on\n"
        "                            Inkling 2 Mini too\n"
        "  --llama-kv-resident MiB    the KV window (opt-in, experimental): K/V pages resident in VRAM\n"
        "                            up to MiB, the rest in host RAM, copied in per attention layer\n"
        "                            (refused unless LLAMA_KV_STREAM_UNSAFE=1; below 4096; the 24 GB\n"
        "                            card, --llama-kv q8_0:q4_0; GGML_OPENCL_FA_PAGED_OVERLAP=1\n"
        "                            copies on a second queue beside the attention)\n"
        "  --llama-kv-resident-decode MiB  the decode phase's budget (not built: refused)\n";
}

ArgParse parse_args(int argc, char** argv, Config& cfg) {
    auto fail = [](std::string msg) {
        ArgParse r;
        r.ok    = false;
        r.error = std::move(msg);
        return r;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];

        auto value = [&](std::string_view& out) {
            if (i + 1 >= argc) return false;
            out = argv[++i];
            return true;
        };

        std::string_view v;

        if (arg == "-h" || arg == "--help") {
            cfg.show_help = true;
        } else if (arg == "--version") {
            cfg.show_version = true;
        } else if (arg == "--check-levers") {
            cfg.check_levers = true;
        } else if (arg == "-v") {
            cfg.verbosity = 1;
        } else if (arg == "-vv") {
            cfg.verbosity = 2;
        } else if (arg == "--stub") {
            cfg.stub = true;
        } else if (arg == "--metrics") {
            cfg.metrics = true;
        } else if (arg == "--slots") {
            cfg.slots = true;
        } else if (arg == "--api-key") {
            if (!value(v) || v.empty()) return fail("--api-key needs a non-empty key");
            cfg.api_key = std::string(v);
        } else if (arg == "--api-key-file") {
            if (!value(v) || v.empty()) return fail("--api-key-file needs a path");
            cfg.api_key_file = std::string(v);
        } else if (arg == "--tls-cert") {
            if (!value(v) || v.empty()) return fail("--tls-cert needs a certificate path");
            cfg.tls_cert = std::string(v);
        } else if (arg == "--tls-key") {
            if (!value(v) || v.empty()) return fail("--tls-key needs a key path");
            cfg.tls_key = std::string(v);
        } else if (arg == "--engine") {
            if (!value(v)) return fail("--engine needs llama");
            if (v == "ov")
                return fail("--engine ov was retired with the OpenVINO engine in 0.8.0: the last release "
                            "that has it is 0.7.12, its record the tag openvino-history (see docs/history.md)");
            if (v != "llama") return fail("--engine takes llama (the only engine)");
            cfg.engine = std::string(v);
        } else if (arg == "--llama-cpu-moe") {
            if (!value(v) || !parse_int(v, cfg.llama_cpu_moe) || cfg.llama_cpu_moe < 0)
                return fail("--llama-cpu-moe needs a layer count >= 0");
        } else if (arg == "--llama-threads") {
            if (!value(v) || !parse_int(v, cfg.llama_threads) || cfg.llama_threads < 0)
                return fail("--llama-threads needs a thread count >= 0");
        } else if (arg == "--llama-mtp") {
            if (!value(v) || !parse_int(v, cfg.llama_mtp) || cfg.llama_mtp < 0 || cfg.llama_mtp > 7)
                return fail("--llama-mtp needs a draft count from 0 to 7 (a verify of up to 8 rows)");
        } else if (arg == "--llama-checkpoints") {
            if (!value(v) || !parse_int(v, cfg.llama_checkpoints) || cfg.llama_checkpoints < 0)
                return fail("--llama-checkpoints needs a count >= 0 (0: off)");
            cfg.llama_checkpoints_asked = cfg.llama_checkpoints > 0;
        } else if (arg == "--llama-checkpoint-step") {
            if (!value(v) || !parse_int(v, cfg.llama_checkpoint_step) || cfg.llama_checkpoint_step < 1)
                return fail("--llama-checkpoint-step needs a token count >= 1");
        } else if (arg == "--llama-expert-cache") {
            std::vector<std::string> items;
            if (!value(v) || !split_list(v, items))
                return fail("--llama-expert-cache needs a size in MiB >= 0 (0: off), or one per --device card (A,B)");
            cfg.llama_expert_cache_mib_dev.clear();
            for (const std::string& it : items) {
                int mib = 0;
                if (!parse_int(it, mib) || mib < 0)
                    return fail("--llama-expert-cache needs a size in MiB >= 0 (0: off), or one per --device card (A,B)");
                cfg.llama_expert_cache_mib_dev.push_back(mib);
            }
            cfg.llama_expert_cache_mib = cfg.llama_expert_cache_mib_dev.front();
        } else if (arg == "--llama-kv-resident") {
            if (!value(v) || !parse_int(v, cfg.llama_kv_resident_mib) || cfg.llama_kv_resident_mib < 0)
                return fail("--llama-kv-resident needs a size in MiB >= 0 (0: off; the rest of the KV streams from host RAM)");
            // the budget reaches libllama as a 32-bit byte count (llama_context_params::kv_resident_size)
            if (cfg.llama_kv_resident_mib >= 4096)
                return fail("--llama-kv-resident takes at most 4095 MiB in this build (the budget is a 32-bit byte count)");
            // The KV window (I5, docs/campaigns/kv-streaming-design.md) is an opt-in in 1.7.0: its per-layer page
            // moves and the copy-queue overlap are built and measured on the 24 GB card, not production-proven.
            // A budget is refused unless the operator sets the environment switch; this is the only opt-in gate
            // (libllama's own went with 0123zzzzz3; kv_stream_refusal.h then checks the card, the KV types, FA).
            if (cfg.llama_kv_resident_mib > 0 &&
                !(std::getenv("LLAMA_KV_STREAM_UNSAFE") && std::atoi(std::getenv("LLAMA_KV_STREAM_UNSAFE")) != 0))
                return fail("--llama-kv-resident: the KV window is an experimental opt-in and is refused unless "
                            "LLAMA_KV_STREAM_UNSAFE=1 is set (CHANGELOG 1.7.0: what it was measured on, the known gaps)");
        } else if (arg == "--llama-kv-resident-decode") {
            if (!value(v) || !parse_int(v, cfg.llama_kv_resident_decode_mib) || cfg.llama_kv_resident_decode_mib < 0)
                return fail("--llama-kv-resident-decode needs a size in MiB >= 0 (0: off)");
        } else if (arg == "--llama-layer-split") {
            if (!value(v) || !parse_int(v, cfg.llama_layer_split) || cfg.llama_layer_split < 1)
                return fail("--llama-layer-split needs a layer index K >= 1 (layers [0, K) on the first card)");
        } else if (arg == "--llama-dory-loops") {
            if (!value(v) || !parse_int(v, cfg.llama_dory_loops) || cfg.llama_dory_loops < 1 || cfg.llama_dory_loops > 4)
                return fail("--llama-dory-loops needs a loop count from 1 to 4");
        } else if (arg == "--llama-dory-kv") {
            if (!value(v) || (std::string(v) != "per_loop" && std::string(v) != "last_loop"))
                return fail("--llama-dory-kv takes per_loop or last_loop");
            cfg.llama_dory_kv = std::string(v);
        } else if (arg == "--llama-dory-max-loops") {
            if (!value(v) || !parse_int(v, cfg.llama_dory_max_loops) || cfg.llama_dory_max_loops < 0 || cfg.llama_dory_max_loops > 4)
                return fail("--llama-dory-max-loops needs a loop count from 1 to 4 (0: off)");
        } else if (arg == "--llama-dory-loop-draft") {
            if (!value(v) || !parse_int(v, cfg.llama_dory_loop_draft) || cfg.llama_dory_loop_draft < 0 || cfg.llama_dory_loop_draft > kDoryLoopDraftMax)
                return fail("--llama-dory-loop-draft needs 0 (off) or 1 to " + std::to_string(kDoryLoopDraftMax));
        } else if (arg == "--llama-dory-loop-draft-loops") {
            if (!value(v) || !parse_int(v, cfg.llama_dory_loop_draft_loops) || cfg.llama_dory_loop_draft_loops < 1 || cfg.llama_dory_loop_draft_loops >= kDoryMaxLoops)
                return fail("--llama-dory-loop-draft-loops needs 1 to " + std::to_string(kDoryMaxLoops - 1));
            cfg.llama_dory_loop_draft_loops_given = true;
        } else if (arg == "--llama-dory-loop-draft-min-p") {
            if (!value(v) || !parse_double(v, cfg.llama_dory_loop_draft_min_p) || cfg.llama_dory_loop_draft_min_p < 0.0 || cfg.llama_dory_loop_draft_min_p >= 1.0)
                return fail("--llama-dory-loop-draft-min-p needs a probability in [0, 1)");
        } else if (arg == "--llama-qwen35-loop-passes") {
            // the looped 27B (arch 'qwen35_loop', the loop series 0414-0422): the pass count of the context,
            // 1 to 4 served. What the loaded file can actually do - its loop.max_passes and the reserve the
            // loader installs - is read back at the load (exec/backend_llama.cpp), where refusing is the
            // engine's job; here only what cannot be meant is refused. Above 4 the band is unmeasured
            // (ckpt_final runs 4 of its 8), so it is an experiment and says so.
            if (!value(v) || !parse_int(v, cfg.llama_qwen35_loop_passes) || cfg.llama_qwen35_loop_passes < 1)
                return fail("--llama-qwen35-loop-passes needs a pass count >= 1 (an absent or 0 "
                            "value means the switch is off: one pass, an unlooped trunk; the count the "
                            "artifact was trained at is its own, reported on /props, not a value here)");
            if (cfg.llama_qwen35_loop_passes > 4 &&
                !(std::getenv("ARCINT_EXPERIMENT") && std::atoi(std::getenv("ARCINT_EXPERIMENT")) != 0))
                return fail("--llama-qwen35-loop-passes " + std::to_string(cfg.llama_qwen35_loop_passes) +
                            ": above 4 is an experimental opt-in (the artifact runs 4 of its 8 passes and the "
                            "band above is unmeasured); set ARCINT_EXPERIMENT=1 to serve it. What a context "
                            "asks and what the load pays are different switches: this flag moves the first, "
                            "the rows of recurrent state come from LLAMA_QWEN35_LOOP_PASSES at the load");
        } else if (arg == "--llama-mtp-card") {
            if (!value(v) || !parse_int(v, cfg.llama_mtp_card) || cfg.llama_mtp_card < 0)
                return fail("--llama-mtp-card needs a card index (0: the first --device card)");
        } else if (arg == "--llama-expert-profile") {
            if (!value(v)) return fail("--llama-expert-profile needs a profile file");
            cfg.llama_expert_profile = std::string(v);
        } else if (arg == "--llama-expert-cache-save") {
            if (!value(v)) return fail("--llama-expert-cache-save needs a profile file");
            cfg.llama_expert_cache_save = std::string(v);
        } else if (arg == "--llama-expert-cache-save-rule") {
            if (!value(v) || (std::string(v) != "xe" && std::string(v) != "cu"))
                return fail("--llama-expert-cache-save-rule takes xe or cu");
            cfg.llama_expert_cache_save_rule = std::string(v);
        } else if (arg == "--llama-expert-route-trace") {
            if (!value(v)) return fail("--llama-expert-route-trace needs a directory");
            cfg.llama_expert_route_trace = std::string(v);
        } else if (arg == "--llama-mtp-gguf") {
            if (!value(v)) return fail("--llama-mtp-gguf needs an MTP-only GGUF");
            cfg.llama_mtp_gguf = std::string(v);
        } else if (arg == "--llama-mtp-min-p") {
            if (!value(v) || !parse_double(v, cfg.llama_mtp_min_p) || cfg.llama_mtp_min_p < 0.0 || cfg.llama_mtp_min_p > 1.0)
                return fail("--llama-mtp-min-p needs a probability from 0 to 1");
        } else if (arg == "--llama-mtp-depth-max") {
            if (!value(v) || !parse_int(v, cfg.llama_mtp_depth_max) || cfg.llama_mtp_depth_max < 0)
                return fail("--llama-mtp-depth-max needs a token count >= 0 (0: never stop drafting)");
        } else if (arg == "--llama-mtp-policy") {
            if (!value(v) || (std::string(v) != "off" && std::string(v) != "cost"))
                return fail("--llama-mtp-policy takes off or cost");
            cfg.llama_mtp_policy = std::string(v) == "cost";
        } else if (arg == "--llama-mtp-cost-seed") {
            if (!value(v)) return fail("--llama-mtp-cost-seed needs a cost table: \"T1,T2,..;T1,..;T1,..\"");
            cfg.llama_mtp_cost_seed = std::string(v);
        } else if (arg == "--llama-dflash-gguf") {
            if (!value(v)) return fail("--llama-dflash-gguf needs a DFlash2 or DSpark drafter GGUF");
            cfg.llama_dflash_gguf = std::string(v);
        } else if (arg == "--llama-dflash") {
            if (!value(v) || !parse_int(v, cfg.llama_dflash) || cfg.llama_dflash < 1 || cfg.llama_dflash > 7)
                return fail("--llama-dflash needs a draft count from 1 to 7 (a block of up to 8, the drafter's trained size)");
        } else if (arg == "--llama-dflash-min-p") {
            if (!value(v) || !parse_double(v, cfg.llama_dflash_min_p) || cfg.llama_dflash_min_p < 0.0 ||
                cfg.llama_dflash_min_p > 1.0)
                return fail("--llama-dflash-min-p needs a probability from 0 to 1");
        } else if (arg == "--llama-dflash-kv") {
            if (!value(v)) return fail("--llama-dflash-kv needs K[:V] (f16, q8_0 or q8_0:q4_0)");
            const std::string kv(v);
            const size_t colon = kv.find(':');
            cfg.llama_dflash_kv_k = kv.substr(0, colon);
            cfg.llama_dflash_kv_v = colon == std::string::npos ? cfg.llama_dflash_kv_k : kv.substr(colon + 1);
            // the pairs --llama-kv admits (the attention kernels' pairs); f16 is the drafter as trained
            const std::string& k = cfg.llama_dflash_kv_k;
            const std::string& vt = cfg.llama_dflash_kv_v;
            if (!(k == vt && (k == "f16" || k == "q8_0")) && !(k == "q8_0" && vt == "q4_0"))
                return fail("--llama-dflash-kv takes f16, q8_0 or q8_0:q4_0");
        } else if (arg == "--llama-dflash-shortlist") {
            // the reference's coding profile serves 256 (INKLING2_DSPARK_SHORTLIST); the ordered top-k sorts K <= 1024.
            // 0 is off (the full chain); an absent flag is the DSpark drafter's 512 default, which the load applies (the
            // drafter's kind is known there, and a DFlash2 one refuses an explicit nonzero K)
            if (!value(v) || !parse_int(v, cfg.llama_dflash_shortlist) || cfg.llama_dflash_shortlist < 0 ||
                cfg.llama_dflash_shortlist > 1024)
                return fail("--llama-dflash-shortlist needs a candidate count from 0 to 1024 (0: off; absent: the DSpark "
                            "drafter's 512; the reference serves 256)");
            cfg.llama_dflash_shortlist_given = true;
        } else if (arg == "--llama-dflash-shortlist-probe") {
            // patch 0243, a measurement aid: a JSON line a verified draft (tools/dspark_probe_read.py)
            if (!value(v) || v.empty())
                return fail("--llama-dflash-shortlist-probe needs a file to write");
            cfg.llama_dflash_shortlist_probe = v;
        } else if (arg == "--llama-dflash-ubatch") {
            if (!value(v) || !parse_int(v, cfg.llama_dflash_ubatch) || cfg.llama_dflash_ubatch < 8 ||
                cfg.llama_dflash_ubatch > 512)
                return fail("--llama-dflash-ubatch needs a ubatch from 8 to 512");
        } else if (arg == "--llama-copy-lookup") {
            if (!value(v) || !parse_int(v, cfg.llama_copy_lookup) || cfg.llama_copy_lookup < 0 ||
                cfg.llama_copy_lookup > 96)
                return fail("--llama-copy-lookup needs a draft count from 0 to 96 (0: off)");
        } else if (arg == "--llama-copy-lookup-ngram") {
            if (!value(v) || !parse_int(v, cfg.llama_copy_lookup_ngram) || cfg.llama_copy_lookup_ngram < 2 ||
                cfg.llama_copy_lookup_ngram > 8)
                return fail("--llama-copy-lookup-ngram needs an n-gram length from 2 to 8 (default 4)");
        } else if (arg == "--llama-copy-lookup-min") {
            if (!value(v) || !parse_int(v, cfg.llama_copy_lookup_min) || cfg.llama_copy_lookup_min < 1 ||
                cfg.llama_copy_lookup_min > 96)
                return fail("--llama-copy-lookup-min needs a minimum match length from 1 to 96");
            cfg.llama_copy_lookup_min_given = true;
        } else if (arg == "--llama-slot-loan") {
            int mib = 0;
            if (!value(v) || !parse_int(v, mib) || mib < 0)
                return fail("--llama-slot-loan needs a size in MiB >= 1 (0: off)");
            cfg.llama_slot_loan_mib = mib;
        } else if (arg == "--llama-loan-chunk") {
            int n = 0;
            if (!value(v) || !parse_int(v, n) || n < 0)
                return fail("--llama-loan-chunk needs a token count >= 0 (0: the prefill chunk)");
            cfg.llama_loan_chunk = n;
        } else if (arg == "--llama-reserve-cells") {
            int n = 0;
            if (!value(v) || !parse_int(v, n) || n < 0)
                return fail("--llama-reserve-cells needs a cell count (0: the whole context)");
            cfg.llama_reserve_cells = static_cast<uint32_t>(n);
        } else if (arg == "--llama-mtp-vocab") {
            if (!value(v)) return fail("--llama-mtp-vocab needs a file of token ids");
            cfg.llama_mtp_vocab = std::string(v);
        } else if (arg == "--llama-kv") {
            if (!value(v)) return fail("--llama-kv needs K[:V] (f16, q8_0 or q8_0:q4_0)");
            const std::string kv(v);
            const size_t colon = kv.find(':');
            cfg.llama_kv_k = kv.substr(0, colon);
            cfg.llama_kv_v = colon == std::string::npos ? cfg.llama_kv_k : kv.substr(colon + 1);
            // the pairs contrib/llama.cpp 0015 has Intel attention kernels for
            // and that pass the answer-level bar: any other pair dequantizes all
            // of K and V to f32 on every call, and 4:4 drops the dense 27B's
            // top-1 agreement by 1.2 points (contrib/llama.cpp/README.md)
            const std::string& k = cfg.llama_kv_k;
            const std::string& vt = cfg.llama_kv_v;
            if (!(k == vt && (k == "f16" || k == "q8_0")) && !(k == "q8_0" && vt == "q4_0"))
                return fail("--llama-kv takes f16, q8_0 or q8_0:q4_0");
        } else if (arg == "--llama-swa-window") {
            cfg.llama_swa_window       = true;
            cfg.llama_swa_window_state = 1;
        } else if (arg == "--no-llama-swa-window") {
            cfg.llama_swa_window       = false;
            cfg.llama_swa_window_state = 0;
        } else if (arg == "--llama-allow-spill") {
            // a budget, not a bare flag: a start that does not fit is allowed only when
            // the host can cover it (core/spill_guard.h, spill_host_allows)
            int gib = 0;
            if (!value(v) || !parse_int(v, gib) || gib < 0)
                return fail("--llama-allow-spill needs a budget in GiB, e.g. --llama-allow-spill 8 (0 = off: "
                            "refuse as without the flag)");
            cfg.llama_allow_spill_gib = static_cast<size_t>(gib);
        } else if (arg == "--gguf") {
            if (!value(v)) return fail("--gguf needs a path");
            cfg.gguf_path = std::string(v);
        } else if (arg == "--mmproj") {
            if (!value(v)) return fail("--mmproj needs a path");
            cfg.mmproj_path = std::string(v);
        } else if (arg == "--tts") {
            cfg.tts = true;
        } else if (arg == "--tts-profiles") {
            if (!value(v)) return fail("--tts-profiles needs a directory");
            cfg.tts_profiles = std::string(v);
        } else if (arg == "--tts-lang") {
            if (!value(v)) return fail("--tts-lang needs a language code");
            cfg.tts_lang = std::string(v);
        } else if (arg == "--tts-gen-device") {
            if (!value(v)) return fail("--tts-gen-device needs a device");
            cfg.tts_gen_device = std::string(v);
        } else if (arg == "--embedding" || arg == "--embeddings") {
            // both spellings, as llama.cpp server takes them (common/arg.cpp's
            // {"--embedding", "--embeddings"}); the refusal text names the plural
            cfg.embedding = true;
        } else if (arg == "--pooling") {
            if (!value(v)) return fail("--pooling needs one of none, mean, cls, last");
            cfg.pooling = std::string(v);
        } else if (arg == "--embd-normalize") {
            if (!value(v) || !parse_int(v, cfg.embd_normalize))
                return fail("--embd-normalize needs an integer (-1 none, 0 max-abs, 1 taxicab, "
                            "2 euclidean, > 2 the p-norm)");
            cfg.embd_normalize_set = true;
        } else if (arg == "--device") {
            if (!value(v)) return fail("--device needs a value");
            cfg.device = std::string(v);
            cfg.device_given = true;
        } else if (arg == "--host") {
            if (!value(v)) return fail("--host needs a value");
            cfg.host = std::string(v);
        } else if (arg == "--port") {
            if (!value(v) || !parse_int(v, cfg.port)) return fail("--port needs an integer");
        } else if (arg == "--parallel") {
            if (!value(v) || !parse_int(v, cfg.parallel)) {
                return fail("--parallel needs an integer");
            }
            cfg.parallel_explicit = true;
        } else if (arg == "--lane-ctx") {
            // one context per --served-model-name, paired by index; checked
            // against the names below
            std::vector<std::string> items;
            if (!value(v) || !split_list(v, items))
                return fail("--lane-ctx needs a context per named lane (CA,CB in tokens)");
            cfg.lane_ctx.clear();
            for (const std::string& it : items) {
                int c = 0;
                if (!parse_int(it, c)) return fail("--lane-ctx needs a context per named lane (CA,CB in tokens), not '" + it + "'");
                cfg.lane_ctx.push_back(c);
            }
        } else if (arg == "--temp") {
            double d = 0.0;
            if (!value(v) || !parse_double(v, d)) return fail("--temp needs a number");
            cfg.temp = static_cast<float>(d);
        } else if (arg == "--top-p") {
            double d = 0.0;
            if (!value(v) || !parse_double(v, d)) return fail("--top-p needs a number");
            cfg.top_p = static_cast<float>(d);
        } else if (arg == "--min-p") {
            double d = 0.0;
            if (!value(v) || !parse_double(v, d)) return fail("--min-p needs a number");
            cfg.min_p = static_cast<float>(d);
        } else if (arg == "--top-k") {
            int k = 0;
            if (!value(v) || !parse_int(v, k)) return fail("--top-k needs an integer");
            cfg.top_k = k;
        } else if (arg == "--repetition-penalty") {
            double d = 0.0;
            if (!value(v) || !parse_double(v, d)) return fail("--repetition-penalty needs a number");
            cfg.repetition_penalty = static_cast<float>(d);
        } else if (arg == "--presence-penalty") {
            double d = 0.0;
            if (!value(v) || !parse_double(v, d)) return fail("--presence-penalty needs a number");
            cfg.presence_penalty = static_cast<float>(d);
        } else if (arg == "--answer-temp") {
            double d = 0.0;
            if (!value(v) || !parse_double(v, d)) return fail("--answer-temp needs a number");
            cfg.answer_temperature = static_cast<float>(d);
        } else if (arg == "--answer-top-p") {
            double d = 0.0;
            if (!value(v) || !parse_double(v, d)) return fail("--answer-top-p needs a number");
            cfg.answer_top_p = static_cast<float>(d);
        } else if (arg == "--answer-top-k") {
            int k = 0;
            if (!value(v) || !parse_int(v, k)) return fail("--answer-top-k needs an integer");
            cfg.answer_top_k = k;
        } else if (arg == "--answer-min-p") {
            double d = 0.0;
            if (!value(v) || !parse_double(v, d)) return fail("--answer-min-p needs a number");
            cfg.answer_min_p = static_cast<float>(d);
        } else if (arg == "--answer-presence-penalty") {
            double d = 0.0;
            if (!value(v) || !parse_double(v, d)) return fail("--answer-presence-penalty needs a number");
            cfg.answer_presence_penalty = static_cast<float>(d);
        } else if (arg == "--answer-frequency-penalty") {
            double d = 0.0;
            if (!value(v) || !parse_double(v, d)) return fail("--answer-frequency-penalty needs a number");
            cfg.answer_frequency_penalty = static_cast<float>(d);
        } else if (arg == "--nothink-temp") {
            double d = 0.0;
            if (!value(v) || !parse_double(v, d)) return fail("--nothink-temp needs a number");
            cfg.nothink_temp = static_cast<float>(d);
        } else if (arg == "--nothink-top-p") {
            double d = 0.0;
            if (!value(v) || !parse_double(v, d)) return fail("--nothink-top-p needs a number");
            cfg.nothink_top_p = static_cast<float>(d);
        } else if (arg == "--nothink-top-k") {
            int k = 0;
            if (!value(v) || !parse_int(v, k)) return fail("--nothink-top-k needs an integer");
            cfg.nothink_top_k = k;
        } else if (arg == "--nothink-min-p") {
            double d = 0.0;
            if (!value(v) || !parse_double(v, d)) return fail("--nothink-min-p needs a number");
            cfg.nothink_min_p = static_cast<float>(d);
        } else if (arg == "--nothink-presence-penalty") {
            double d = 0.0;
            if (!value(v) || !parse_double(v, d)) return fail("--nothink-presence-penalty needs a number");
            cfg.nothink_presence_penalty = static_cast<float>(d);
        } else if (arg == "--think-eog-mask") {
            cfg.think_eog_mask = true;
        } else if (arg == "--think-ctx-reserve") {
            int n = 0;
            if (!value(v) || !parse_int(v, n) || n < 0)
                return fail("--think-ctx-reserve needs a token count >= 0 (0: off)");
            cfg.think_ctx_reserve = n;
        } else if (arg == "--think-budget") {
            int n = 0;
            if (!value(v) || !parse_int(v, n) || n < 0)
                return fail("--think-budget needs a token count >= 0 (0: off)");
            cfg.think_budget = n;
        } else if (arg == "--tool-grammar") {
            cfg.tool_grammar = true;
        } else if (arg == "--tool-call-cut") {
            if (!value(v) || (std::string(v) != "item" && std::string(v) != "text"))
                return fail("--tool-call-cut takes item (the default) or text");
            cfg.tool_call_cut = std::string(v);
        } else if (arg == "--loop-guard") {
            if (!value(v)) return fail("--loop-guard needs off|detect|nudge|slap|door|ladder|ladder-nodoor");
            if (!loop_guard_parse(v)) return fail("--loop-guard needs off|detect|nudge|slap|door|ladder|ladder-nodoor");
            cfg.loop_guard = std::string(v);
        } else if (arg == "--loop-guard-match") {
            if (!value(v)) return fail("--loop-guard-match needs exact|near");
            if (!loop_guard_match_parse(v)) return fail("--loop-guard-match needs exact|near");
            cfg.loop_guard_match     = std::string(v);
            cfg.loop_guard_match_set = true;
        } else if (arg == "--loop-guard-window") {
            int n = 0;
            if (!value(v) || !parse_int(v, n) || n < 1) return fail("--loop-guard-window needs an integer >= 1");
            cfg.loop_guard_window = n;
        } else if (arg == "--loop-guard-threshold") {
            double d = 0.0;
            if (!value(v) || !parse_double(v, d) || d < 0.0 || d > 1.0)
                return fail("--loop-guard-threshold needs a number in [0, 1]");
            cfg.loop_guard_threshold = static_cast<float>(d);
        } else if (arg == "--loop-guard-door-grace") {
            int k = 0;
            if (!value(v) || !parse_int(v, k) || k < 0)
                return fail("--loop-guard-door-grace needs an integer >= 0");
            cfg.loop_guard_door_grace = k;
        } else if (arg == "--loop-guard-grace") {
            int k = 0;
            if (!value(v) || !parse_int(v, k) || k < 0) return fail("--loop-guard-grace needs an integer >= 0");
            cfg.loop_guard_grace = k;
        } else if (arg == "--chat-template-kwarg") {
            if (!value(v)) return fail("--chat-template-kwarg needs key=value");
            const std::string_view kv = v;
            const size_t           eq = kv.find('=');
            if (eq == std::string_view::npos) return fail("--chat-template-kwarg needs key=value");
            const std::string_view key = kv.substr(0, eq);
            const std::string_view val = kv.substr(eq + 1);
            if (key == "enable_thinking") {
                // The typed switch: the render path and the sampler row read it.
                if (cfg.think_default)
                    return fail("--chat-template-kwarg enable_thinking given twice");
                if (val == "true" || val == "1") {
                    cfg.think_default = true;
                } else if (val == "false" || val == "0") {
                    cfg.think_default = false;
                } else {
                    return fail("--chat-template-kwarg enable_thinking needs true or false");
                }
            } else {
                std::string    k;
                nlohmann::json jv;
                if (auto err = parse_template_kwarg_default(kv, k, jv)) return fail(*err);
                for (const auto& d : cfg.chat_template_kwarg_defaults)
                    if (d.first == k) return fail("--chat-template-kwarg " + k + " given twice");
                // A bare value with invalid UTF-8 is a string json cannot serialise
                // (dump throws type_error 316): a config error, not an abort.
                std::string text;
                try {
                    text = jv.dump();
                } catch (const std::exception&) {
                    return fail("--chat-template-kwarg " + k + ": the value is not valid UTF-8");
                }
                cfg.chat_template_kwarg_defaults.emplace_back(std::move(k), std::move(text));
            }
        } else if (arg == "--served-model-name") {
            // An empty value is refused rather than folded into "not given":
            // `--served-model-name ""` asks for a name, and silently serving the
            // canonical one instead is how a roster ends up pinned to a name
            // nobody chose.
            if (!value(v) || v.empty()) {
                return fail("--served-model-name needs a non-empty name");
            }
            cfg.served_model_name = std::string(v);
        } else if (arg == "--chat-template-file") {
            if (!value(v) || v.empty()) return fail("--chat-template-file needs a path");
            if (!cfg.chat_template_file.empty()) return fail("--chat-template-file given twice");
            cfg.chat_template_file = std::string(v);
        } else if (arg == "--queue-timeout") {
            if (!value(v) || !parse_double(v, cfg.queue_timeout_s)) {
                return fail("--queue-timeout needs a number of seconds");
            }
        } else if (arg == "--responses-store-entries") {
            if (!value(v) || !parse_int(v, cfg.responses_store_entries)) {
                return fail("--responses-store-entries needs an integer");
            }
        } else if (arg == "--responses-store-bytes") {
            if (!value(v) || !parse_int(v, cfg.responses_store_bytes)) {
                return fail("--responses-store-bytes needs an integer");
            }
        } else if (arg == "--responses-store-ttl") {
            if (!value(v) || !parse_int(v, cfg.responses_store_ttl_s)) {
                return fail("--responses-store-ttl needs an integer (seconds)");
            }
        } else if (arg == "--responses-dir") {
            if (!value(v) || v.empty()) return fail("--responses-dir needs a directory path");
            cfg.responses_dir = std::string(v);
        } else if (arg == "--stub-delay-ms") {
            if (!value(v) || !parse_int(v, cfg.stub_delay_ms)) {
                return fail("--stub-delay-ms needs an integer");
            }
        } else if (arg == "--http-threads") {
            if (!value(v) || !parse_int(v, cfg.http_threads)) {
                return fail("--http-threads needs an integer");
            }
        } else if (arg == "--n-ctx") {
            if (!value(v) || !parse_int(v, cfg.n_ctx)) return fail("--n-ctx needs an integer");
            // Distinguishes "the operator asked for this" from "nothing was
            // asked, take the model's own context" -- M7's auto-fit adopts
            // its computed max only in the second case.
            cfg.n_ctx_explicit = true;
        } else if (arg == "--prefill-chunk") {
            if (!value(v) || !parse_int(v, cfg.prefill_chunk)) {
                return fail("--prefill-chunk needs an integer");
            }
        } else if (arg == "--prefill-ubatch") {
            if (!value(v) || !parse_int(v, cfg.prefill_ubatch)) {
                return fail("--prefill-ubatch needs an integer");
            }
        } else if (is_retired_flag(std::string(arg))) {
            return fail(std::string(arg) + " was retired with the OpenVINO engine in 0.8.0 (see docs/history.md)");
        } else {
            return fail(log::format("unknown option '%s' (try --help)",
                                    std::string(arg).c_str()));
        }
    }

    if (cfg.show_help || cfg.show_version || cfg.check_levers) return {};

    // ------------------------------------------------------------ validation
    if (cfg.stub && !cfg.gguf_path.empty()) return fail("--gguf and --stub are mutually exclusive");
    // llama.cpp's --chat-template-file: the file's text replaces the GGUF's. Read
    // here, after --help/--version have returned, so a unit does not start on a
    // template it cannot use; the stub has no template to replace, and ignoring
    // the flag there would be a silent fallback.
    if (!cfg.chat_template_file.empty()) {
        if (cfg.stub) return fail("--chat-template-file needs a model (--gguf); --stub has no chat template");
        if (auto err = load_chat_template_file(cfg.chat_template_file, cfg.chat_template_text)) return fail(*err);
    }
    if (!cfg.stub && cfg.gguf_path.empty())
        return fail("nothing to serve: pass --gguf FILE, or --stub for the device-free stub backend");
    // The unit's thinking switch and its reasoning_effort default are one setting
    // in a request (none/off turn thinking off, every other level on): two
    // defaults that disagree would contradict each other on every request.
    if (cfg.think_default) {
        for (const auto& d : cfg.chat_template_kwarg_defaults) {
            if (d.first != "reasoning_effort") continue;
            const nlohmann::json lv = nlohmann::json::parse(d.second, nullptr, false);
            const bool off = lv.is_string() && (lv.get<std::string>() == "none" || lv.get<std::string>() == "off");
            if (off == *cfg.think_default)
                return fail("--chat-template-kwarg enable_thinking=" +
                            std::string(*cfg.think_default ? "true" : "false") +
                            " contradicts reasoning_effort=" + lv.get<std::string>() +
                            " (none/off mean thinking off, every other level thinking on)");
        }
    }
    // --tts (docs/milestone-1.2.0.md D4/D5): the operator-local profile
    // directory may come from the environment instead of the flag.
    if (cfg.tts && cfg.tts_profiles.empty()) {
        if (const char* env = std::getenv("ARCINT_TTS_PROFILES"); env != nullptr && *env != '\0')
            cfg.tts_profiles = env;
    }

    // The embeddings mode's companions (docs/embedding-service.md). Both are
    // load-time properties of the context the mode creates: a pooling or a norm
    // silently ignored on a language unit would be a served configuration
    // /props could not tell the truth about, so they are refused instead.
    if (!cfg.pooling.empty() && cfg.pooling != "none" && cfg.pooling != "mean" &&
        cfg.pooling != "cls" && cfg.pooling != "last") {
        return fail("--pooling takes none, mean, cls or last (llama.cpp's rank is the reranking "
                    "endpoint's, which arcint does not serve)");
    }
    if (!cfg.embedding) {
        if (!cfg.pooling.empty()) return fail("--pooling needs --embedding");
        if (cfg.embd_normalize_set) return fail("--embd-normalize needs --embedding");
    }
    // --embedding holds the context for a whole request: one lock around every
    // input and every chunk of a batch, from the first decode to the pooled
    // read (exec/backend_llama.cpp's embed()), because the embedding flag and
    // the output buffers it needs are the context's, not a lane's. The
    // language path takes the same lock a decode step, so with more than one
    // lane every other lane's token waits behind an embedding request -- one
    // many-input request is a long stall, not a short one. Refused at the
    // start rather than served slower than a reader expects; a unit that has
    // to decode while vectors are made is two units (the CPU one serves the
    // vectors, see --device CPU).
    if (cfg.embedding && cfg.parallel > 1)
        return fail("--embedding needs --parallel 1: an embedding request holds the context from its first chunk "
                    "to its pooled row, so a second lane's decode would wait behind it; serve the vectors from a "
                    "unit of their own (--device CPU) instead");

    if (cfg.port < 1 || cfg.port > 65535) return fail("--port must be in [1, 65535]");
    // A served name that is empty or blank would put an unusable id on
    // /v1/models, and a roster discovering names from there would take it.
    if (!cfg.served_model_name.empty() &&
        cfg.served_model_name.find_first_not_of(" \t\r\n") == std::string::npos) {
        return fail("--served-model-name cannot be blank");
    }
    if (cfg.parallel < 1) return fail("--parallel must be >= 1");
    if (!cfg.api_key.empty() && !cfg.api_key_file.empty())
        return fail("--api-key and --api-key-file are mutually exclusive: give one");
    if (cfg.tls_cert.empty() != cfg.tls_key.empty())
        return fail("--tls-cert and --tls-key must be given together");
    if (!cfg.tls_cert.empty()) {
#ifndef ARCINT_TLS
        return fail("--tls-cert/--tls-key need a build configured with -DARCINT_TLS=ON: this build has no TLS");
#endif
    }
    // --served-model-name A,B: named lanes (a single name, as before, may not
    // contain a comma). The first name is the served one.
    if (cfg.served_model_name.find(',') != std::string::npos) {
        std::vector<std::string> names;
        if (!split_list(cfg.served_model_name, names))
            return fail("--served-model-name A,B: a list of names, none empty");
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i].find_first_not_of(" \t\r\n") == std::string::npos)
                return fail("--served-model-name A,B: a name cannot be blank");
            if (names[i].find_first_of(" \t\r\n") != std::string::npos)
                return fail("--served-model-name A,B: '" + names[i] + "' contains whitespace (a request's model field would not reach it)");
            for (size_t j = 0; j < i; ++j)
                if (names[i] == names[j]) return fail("--served-model-name names " + names[i] + " twice: a name picks one lane");
        }
        cfg.served_model_name = names[0];
        cfg.lane_names        = std::move(names);
    }
    if (!(cfg.queue_timeout_s >= 0.0 && cfg.queue_timeout_s <= 3600.0)) {
        return fail("--queue-timeout must be between 0 and 3600 seconds");
    }
    if (cfg.http_threads < 0) return fail("--http-threads must be >= 0");
    if (cfg.responses_store_entries < 0)
        return fail("--responses-store-entries must be >= 0");
    if (cfg.responses_store_bytes < 0) return fail("--responses-store-bytes must be >= 0");
    if (cfg.responses_store_ttl_s < 0) return fail("--responses-store-ttl must be >= 0");
    if (cfg.stub_delay_ms < 0) return fail("--stub-delay-ms must be >= 0");
    if (cfg.device.empty()) return fail("--device must not be empty");
    if (cfg.stub_delay_ms > 0 && !cfg.stub) return fail("--stub-delay-ms only applies to --stub");
    if (cfg.n_ctx < 0) return fail("--n-ctx must be >= 0");
    if (cfg.prefill_chunk < 0) return fail("--prefill-chunk must be >= 0");
    if (cfg.prefill_ubatch < 0) return fail("--prefill-ubatch must be >= 0");
    // The libllama engine is the only one; a bare --gguf selects it.
    if (cfg.engine.empty()) cfg.engine = "llama";
    // Named lanes (DESIGN §4.2, amended 2026-10-07): the libllama engine's
    // shared KV pool (docs/campaigns/lanes-agent-subagent.md), and the stub's
    // admission for the device-free suites
    if (!cfg.lane_names.empty() || !cfg.lane_ctx.empty()) {
        constexpr size_t kMaxLanes = 4;
        if (cfg.lane_ctx.empty())
            return fail("--served-model-name A,B names lanes: give each its context with --lane-ctx CA,CB");
        if (cfg.lane_names.empty())
            return fail(cfg.served_model_name.empty()
                            ? "--lane-ctx needs the lanes' names: --served-model-name A,B"
                            : "--lane-ctx with one name: one lane's context is --n-ctx (named lanes are two or more)");
        if (cfg.lane_names.size() != cfg.lane_ctx.size())
            return fail(log::format("--served-model-name lists %zu names and --lane-ctx %zu contexts: they pair by index",
                                    cfg.lane_names.size(), cfg.lane_ctx.size()));
        if (cfg.lane_names.size() > kMaxLanes)
            return fail(log::format("%zu named lanes: at most %zu", cfg.lane_names.size(), kMaxLanes));
        long long sum = 0;
        for (int c : cfg.lane_ctx) {
            // llama.cpp pads the context to 256 (llama-context.cpp:291): a cap
            // off that grid would make the pool larger than the lanes' sum
            if (c <= 0 || c % 256 != 0)
                return fail(log::format("--lane-ctx %d: a lane's context is a positive multiple of 256", c));
            sum += c;
        }
        if (sum > INT32_MAX) return fail("--lane-ctx: the lanes' contexts sum past 2^31 tokens");
        if (cfg.n_ctx_explicit)
            return fail("--n-ctx and --lane-ctx: the lanes' contexts are the context; give --lane-ctx alone");
        if (cfg.parallel_explicit && cfg.parallel != static_cast<int>(cfg.lane_names.size()))
            return fail(log::format("--parallel %d disagrees with %zu named lanes (the lane count is the number of names)",
                                    cfg.parallel, cfg.lane_names.size()));
        cfg.parallel = static_cast<int>(cfg.lane_names.size());
    }
    if (cfg.stub) {
        if (cfg.llama_cpu_moe > 0 || cfg.llama_threads > 0 || cfg.llama_mtp > 0 || !cfg.llama_mtp_vocab.empty() ||
            !cfg.llama_mtp_gguf.empty() || cfg.llama_mtp_min_p > 0.0 || cfg.llama_mtp_policy ||
            !cfg.llama_mtp_cost_seed.empty() || cfg.llama_dflash_on() || cfg.llama_dflash > 0 ||
            cfg.llama_dflash_min_p > 0.0 || cfg.llama_dflash_ubatch > 0 ||
            cfg.llama_copy_lookup > 0 || cfg.llama_copy_lookup_min_given || cfg.llama_copy_lookup_ngram != 4 ||
            cfg.llama_dflash_kv_k != "f16" || cfg.llama_dflash_kv_v != "f16" || cfg.llama_dflash_shortlist > 0 ||
            !cfg.llama_dflash_shortlist_probe.empty() || cfg.llama_kv_k != "f16" || cfg.llama_kv_v != "f16" || cfg.llama_swa_window_state != -1 || cfg.llama_checkpoints != 32 || cfg.llama_checkpoint_step != 8192 ||
            cfg.llama_expert_cache_on() || !cfg.llama_expert_profile.empty() || cfg.llama_layer_split > 0 || cfg.llama_mtp_card >= 0 ||
            cfg.llama_dory_loops > 0 || !cfg.llama_dory_kv.empty() || cfg.llama_dory_max_loops > 0 ||
            cfg.llama_qwen35_loop_passes > 0 || cfg.llama_reserve_cells > 0 || cfg.tts || !cfg.tts_profiles.empty() || cfg.tts_lang != "de" ||
            cfg.tts_gen_device != "gpu" || !cfg.mmproj_path.empty())
            return fail("--llama-cpu-moe, --llama-threads, --llama-mtp, --llama-mtp-vocab/-gguf/-min-p, --llama-dflash/-gguf/-min-p/-ubatch/-kv/-shortlist/-shortlist-probe, "
                        "--llama-kv, --llama-swa-window, --llama-checkpoints/-step, "
                        "--llama-expert-cache/-profile, --llama-layer-split, --llama-mtp-card, --llama-dory-loops/-kv/-max-loops, "
                        "--llama-qwen35-loop-passes, --llama-reserve-cells, --mmproj and --tts "
                        "(-profiles/-lang/-gen-device) are options of "
                        "the libllama engine (--gguf), not of --stub");
        return {};
    }
    // --embedding with named lanes: named lanes are llama.cpp's kv_unified
    // (cp.kv_unified above), so every lane's cells are read out of the one pool
    // they share, and a single sequence's pooled row answered from a unified
    // pool is not the row a context of its own answers -- measured on this
    // stack, a 3-token reference sequence at the same pin answers a different
    // hidden state from token 0 when the reference runs with a unified pool
    // instead of `--no-kv-unified`. A unit that serves embeddings therefore
    // keeps one context for them (--n-ctx). Refused at the start rather than
    // served unverified; the embedding surface does not need named lanes (its
    // batch is one slot, one sequence), and a lane's pick is a request field,
    // not a vector's.
    if (cfg.embedding && !cfg.lane_names.empty())
        return fail("--embedding with named lanes (--served-model-name A,B --lane-ctx CA,CB): the lanes share one KV "
                    "pool (llama.cpp's kv_unified), and a pooled row read from a shared pool is not the row a lane "
                    "of its own answers; serve the embeddings from a unit with one context (--n-ctx)");

    // Named lanes select llama.cpp's unified KV pool (cp.kv_unified, exec/backend_llama.cpp),
    // and on this series that pool is the known defect: patch 0119's slot collision, so a lane
    // reads cells another lane's step wrote and the mode answers the same wrong text for every
    // prompt (the release record's known issue, measured on the CPU backend). The shape checks
    // above still tell a malformed start what is malformed, and --embedding keeps its own
    // reason; a well-formed named-lane start is refused here rather than served wrong, because
    // nothing on the path to the answer is right. The stub has no pool to share and keeps its
    // lanes: the device-free suites drive the lane surface through it.
    if (!cfg.stub && cfg.named_lanes())
        return fail("--lane-ctx (named lanes: one unified KV pool) is not a supported configuration in this "
                    "build: the mode produces wrong output, the same garbage for every prompt (the release "
                    "record's known issue, measured on the CPU backend), because of the slot collision in "
                    "patch 0119, which is older than this series. Serve one context (--n-ctx) or equal lanes "
                    "(--parallel N)");

    // --llama-dory-max-loops (contrib/llama.cpp 0118): a refusal here, never a quiet fallback to the
    // unit's count. That the library has the symbol, that the model is a 'dory' one and that
    // the tables took the count are checked at the load (exec/backend_llama.cpp).
    if (cfg.llama_dory_max_loops > 0) {
        // dory1 needs the last_loop recurrent KV (with per_loop a request at another count would read
        // cache layers no earlier request wrote); dory2 serves per_loop too (its GDP state is per-loop
        // in both modes). The architecture is known only at the load, so dory1's per_loop refusal is
        // dory_resolve's; here only what is never valid for either.
        if (cfg.llama_dory_loops > cfg.llama_dory_max_loops)
            return fail("--llama-dory-max-loops " + std::to_string(cfg.llama_dory_max_loops) +
                        " is below --llama-dory-loops " + std::to_string(cfg.llama_dory_loops));
        if (cfg.tts || !cfg.mmproj_path.empty())
            return fail("--llama-dory-max-loops: a 'dory' model has no projector; start without --mmproj and --tts");
    }
    if (const std::string no = dory_loop_draft_config_refusal(
            cfg.llama_dory_loop_draft, cfg.llama_dory_loop_draft_loops, cfg.llama_dory_loop_draft_loops_given,
            cfg.llama_dory_loop_draft_min_p, cfg.llama_dory_loops, cfg.llama_dory_max_loops,
            cfg.llama_mtp > 0 || !cfg.llama_mtp_gguf.empty(), cfg.llama_dflash_on());
        !no.empty())
        return fail(no);
    if (cfg.llama_dory_loop_draft > 0 && (cfg.tts || !cfg.mmproj_path.empty()))
        return fail("--llama-dory-loop-draft: a 'dory2' model has no projector; start without --mmproj and --tts");
    // --tts: a mmproj with the audio-generation half and the enrolled voices'
    // directory. The flag without either is a boot error, not a request-time
    // one: the process could never answer the routes it was told to serve.
    if (cfg.tts && cfg.mmproj_path.empty())
        return fail("--tts needs --mmproj (the audio-generation projector: the speaker encoder and the acoustic decoder)");
    if (cfg.tts && cfg.tts_profiles.empty())
        return fail("--tts needs --tts-profiles DIR (or $ARCINT_TTS_PROFILES): the enrolled voices' profile "
                    "directory (tools/tts_enrol.py, docs/speech-service.md D5)");
    if (!cfg.tts && !cfg.tts_profiles.empty())
        return fail("--tts-profiles needs --tts (the audio-generation path)");
    if (!cfg.tts && cfg.tts_lang != "de")
        return fail("--tts-lang needs --tts");
    if (!cfg.tts && cfg.tts_gen_device != "gpu")
        return fail("--tts-gen-device needs --tts (the audio-generation path)");
    if (cfg.tts_gen_device != "gpu" && cfg.tts_gen_device != "cpu")
        return fail("--tts-gen-device takes gpu (the card, the default) or cpu (the hybrid: backbone on the card, the mmproj graphs on the CPU)");
    {
        static const char* const kTtsLangs[] = {"zh", "en", "de", "it", "pt", "es", "ja", "ko", "fr", "ru"};
        bool known = false;
        for (const char* l : kTtsLangs) if (cfg.tts_lang == l) known = true;
        if (!known)
            return fail("--tts-lang takes one of the backbone's codec_language codes: zh, en, de, it, pt, es, ja, ko, fr, ru");
    }
    // DFlash2: one drafter a context (the MTP layer is then not loaded)
    if (cfg.llama_dflash > 0 && !cfg.llama_dflash_on()) return fail("--llama-dflash needs --llama-dflash-gguf (the drafter)");
    if (cfg.llama_dflash_min_p > 0.0 && !cfg.llama_dflash_on())
        return fail("--llama-dflash-min-p needs --llama-dflash-gguf (the drafter)");
    if ((cfg.llama_dflash_kv_k != "f16" || cfg.llama_dflash_kv_v != "f16") && !cfg.llama_dflash_on())
        return fail("--llama-dflash-kv needs --llama-dflash-gguf (the drafter)");
    if (cfg.llama_dflash_ubatch > 0 && !cfg.llama_dflash_on())
        return fail("--llama-dflash-ubatch needs --llama-dflash-gguf (the drafter)");
    if (cfg.llama_dflash_shortlist > 0 && !cfg.llama_dflash_on())
        return fail("--llama-dflash-shortlist needs --llama-dflash-gguf (the drafter)");
    if (!cfg.llama_dflash_shortlist_probe.empty() && !cfg.llama_dflash_on())
        return fail("--llama-dflash-shortlist-probe needs --llama-dflash-gguf (the drafter)");
    if (cfg.llama_dflash_on() && (cfg.llama_mtp > 0 || !cfg.llama_mtp_vocab.empty() || !cfg.llama_mtp_gguf.empty() ||
                                  cfg.llama_mtp_min_p > 0.0 || cfg.llama_mtp_policy || !cfg.llama_mtp_cost_seed.empty()))
        return fail("--llama-dflash-gguf and --llama-mtp (-vocab, -gguf, -min-p) are exclusive: one drafter a context, "
                    "the DFlash2 drafter or the MTP head");
    if (cfg.llama_dflash_on() && cfg.llama_dflash == 0) cfg.llama_dflash = 7;   // the drafter's block of 8
    if (cfg.llama_dflash_on() && cfg.llama_dflash_ubatch == 0) cfg.llama_dflash_ubatch = 64;
    if (cfg.llama_copy_lookup == 0 && (cfg.llama_copy_lookup_min_given || cfg.llama_copy_lookup_ngram != 4))
        return fail("--llama-copy-lookup-ngram and --llama-copy-lookup-min need --llama-copy-lookup N");
    if (cfg.llama_copy_lookup > 0) {
        const bool has_inner = cfg.llama_dflash_on() || cfg.llama_mtp > 0;
        if (!cfg.llama_copy_lookup_min_given)
            cfg.llama_copy_lookup_min = has_inner ? std::min(4, cfg.llama_copy_lookup) : 1;
        if (cfg.llama_copy_lookup_min > cfg.llama_copy_lookup)
            return fail("--llama-copy-lookup-min exceeds --llama-copy-lookup");
    }
    if (!cfg.llama_mtp_vocab.empty() && cfg.llama_mtp <= 0) return fail("--llama-mtp-vocab needs --llama-mtp");
    if (!cfg.llama_mtp_gguf.empty() && cfg.llama_mtp <= 0) return fail("--llama-mtp-gguf needs --llama-mtp");
    if (cfg.llama_mtp_min_p > 0.0 && cfg.llama_mtp <= 0) return fail("--llama-mtp-min-p needs --llama-mtp");
    if (cfg.llama_mtp_depth_max > 0 && cfg.llama_mtp <= 0) return fail("--llama-mtp-depth-max needs --llama-mtp");
    if (cfg.llama_mtp_policy && cfg.llama_mtp <= 0) return fail("--llama-mtp-policy needs --llama-mtp");
    if (!cfg.llama_mtp_cost_seed.empty() && !cfg.llama_mtp_policy)
        return fail("--llama-mtp-cost-seed needs --llama-mtp-policy cost");
    if (cfg.llama_expert_cache_on() && cfg.llama_cpu_moe <= 0)
        return fail("--llama-expert-cache caches experts --llama-cpu-moe keeps in host memory: give --llama-cpu-moe");
    if (!cfg.llama_expert_profile.empty() && !cfg.llama_expert_cache_on())
        return fail("--llama-expert-profile needs --llama-expert-cache");
    if (!cfg.llama_expert_cache_save.empty() && !cfg.llama_expert_cache_on())
        return fail("--llama-expert-cache-save needs --llama-expert-cache");
    // the save would write over the profile the same run reads: refuse at config
    if (!cfg.llama_expert_cache_save.empty() && cfg.llama_expert_cache_save == cfg.llama_expert_profile)
        return fail("--llama-expert-cache-save must differ from --llama-expert-profile: the save would overwrite it");
    // --device: one card, or the two of a layer split (no automatic split:
    // the split point decides each card's VRAM, so it is the operator's)
    if (!split_list(cfg.device, cfg.llama_devices))
        return fail("--device GPU.0,GPU.1: a list of cards, none empty");
    for (size_t i = 0; i < cfg.llama_devices.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            if (cfg.llama_devices[i] == cfg.llama_devices[j]) return fail("--device names " + cfg.llama_devices[i] + " twice");
    if (cfg.llama_devices.size() > 2) return fail("--device takes one card, or two for --llama-layer-split");
    // --device CPU names no card (exec/opencl_card_select.h): it is one path, not
    // a card among two, so a list that holds it and a word that names no compute
    // path at all are refused here, before any OpenCL
    {
        size_t n_cpu = 0;
        for (const std::string& w : cfg.llama_devices) n_cpu += device_is_cpu(w) ? 1 : 0;
        for (const std::string& w : cfg.llama_devices)
            if (const std::string no = device_word_refusal(w); !no.empty()) return fail(no);
        if (n_cpu > 0 && cfg.llama_devices.size() > 1)
            return fail("--device CPU takes no card: give CPU alone (a card is GPU.0/GPU.N or a device-name substring)");
    }
    // --device CPU has no card, so the flags that place something on one or run
    // a card kernel cannot be honoured: the expert cache's slots are card
    // memory, Dory's recurrent KV and its forecasts are the card's, a draft head
    // (MTP/DFlash2) is a second context on the card, and the TTS projector's own
    // graphs are the card's too. Refused at the start, with the word that runs
    // on the CPU -- a start that silently ignored them would serve a
    // configuration /props could not describe. (--llama-kv-resident/-decode are
    // refused by the KV stream rule itself, which takes the ask without a
    // device.)
    const bool cpu_device = cfg.llama_devices.size() == 1 && device_is_cpu(cfg.llama_devices[0]);
    if (cpu_device) {
        std::string card_only;
        if (cfg.llama_expert_cache_on() || !cfg.llama_expert_cache_mib_dev.empty() ||
            !cfg.llama_expert_profile.empty() || !cfg.llama_expert_cache_save.empty())
            card_only += ", --llama-expert-cache (-mib, -profile, -save)";
        if (cfg.llama_dory_loops > 0 || !cfg.llama_dory_kv.empty() || cfg.llama_dory_max_loops > 0 ||
            cfg.llama_dory_loop_draft > 0 || cfg.llama_dory_loop_draft_loops_given ||
            cfg.llama_dory_loop_draft_min_p > 0.0)
            card_only += ", --llama-dory-loops/-kv/-max-loops/-loop-draft";
        if (cfg.llama_mtp > 0 || !cfg.llama_mtp_vocab.empty() || !cfg.llama_mtp_gguf.empty() ||
            cfg.llama_mtp_min_p > 0.0 || cfg.llama_mtp_policy || !cfg.llama_mtp_cost_seed.empty() ||
            cfg.llama_mtp_depth_max > 0 || cfg.llama_dflash_on() || cfg.llama_dflash > 0)
            card_only += ", --llama-mtp / --llama-dflash (a drafter on the card)";
        if (cfg.tts || !cfg.tts_profiles.empty() || cfg.tts_lang != "de" || cfg.tts_gen_device != "gpu")
            card_only += ", --tts (-profiles, -lang, -gen-device)";
        if (!card_only.empty())
            return fail("--device CPU runs llama.cpp's CPU backend and can place nothing on a card: " +
                        card_only.substr(2) + " need one (start with a card, --device GPU.N)");
    }
    if (cfg.llama_devices.size() == 2 && cfg.llama_layer_split <= 0)
        return fail("two cards need --llama-layer-split K (layers [0, K) on the first card; there is no automatic split)");
    if (cfg.llama_layer_split > 0 && cfg.llama_devices.size() != 2)
        return fail("--llama-layer-split needs two cards: --device GPU.0,GPU.1");
    // the dense agent runs on one card, and no DFlash drafter for a split
    // model is known (docs/campaigns/dflash2-agent.md, operator 2026-10-16)
    if (cfg.llama_dflash_on() && cfg.llama_layer_split > 0)
        return fail("--llama-dflash-gguf is not supported under --llama-layer-split: the DFlash2 drafter runs with a "
                    "model on one card");
    if (cfg.llama_mtp_card >= 0 && (cfg.llama_devices.size() != 2 || cfg.llama_mtp_card >= static_cast<int>(cfg.llama_devices.size())))
        return fail("--llama-mtp-card N: a card of the layer split (0 or 1)");
    if (cfg.llama_mtp_card >= 0 && cfg.llama_mtp_gguf.empty())
        return fail("--llama-mtp-card places the --llama-mtp-gguf model (the GGUF's own MTP layer runs with the last layer)");
    if (cfg.llama_devices.size() == 2 && cfg.llama_mtp_card < 0) cfg.llama_mtp_card = 0;
    if (!cfg.llama_expert_cache_mib_dev.empty() && cfg.llama_expert_cache_mib_dev.size() != cfg.llama_devices.size())
        return fail("--llama-expert-cache takes one size per --device card (A,B in MiB; 0: none on that card)");

    return {};
}

std::optional<std::string> apply_operator_defaults(const Config& cfg, SamplerDefaults& d) {
    SamplerOverrides o;
    o.temperature        = cfg.temp;
    o.top_p              = cfg.top_p;
    o.top_k              = cfg.top_k;
    o.min_p              = cfg.min_p;
    o.repetition_penalty = cfg.repetition_penalty;
    o.presence_penalty   = cfg.presence_penalty;
    o.answer_temperature = cfg.answer_temperature;
    o.answer_top_p       = cfg.answer_top_p;
    o.answer_top_k       = cfg.answer_top_k;
    o.answer_min_p       = cfg.answer_min_p;
    o.answer_presence_penalty  = cfg.answer_presence_penalty;
    o.answer_frequency_penalty = cfg.answer_frequency_penalty;
    if (cfg.think_eog_mask) o.think_eog_mask = true;
    if (cfg.think_ctx_reserve > 0) o.think_ctx_reserve = cfg.think_ctx_reserve;
    if (cfg.think_budget > 0) o.think_budget = cfg.think_budget;
    if (cfg.tool_grammar)   o.tool_grammar   = true;
    // loop-guard: off changes nothing and does not mark the defaults operator;
    // any other rung carries its window/threshold/grace with it.
    if (const auto mode = loop_guard_parse(cfg.loop_guard); mode && *mode != LoopGuardMode::Off) {
        o.loop_guard           = *mode;
        o.loop_guard_window    = cfg.loop_guard_window;
        o.loop_guard_threshold = cfg.loop_guard_threshold;
        o.loop_guard_grace     = cfg.loop_guard_grace;
        o.loop_guard_door_grace = cfg.loop_guard_door_grace;
    }
    if (cfg.loop_guard_match_set) {
        if (const auto match = loop_guard_match_parse(cfg.loop_guard_match)) o.loop_guard_match = *match;
    }
    o.nothink_temperature      = cfg.nothink_temp;
    o.nothink_top_p            = cfg.nothink_top_p;
    o.nothink_top_k            = cfg.nothink_top_k;
    o.nothink_min_p            = cfg.nothink_min_p;
    o.nothink_presence_penalty = cfg.nothink_presence_penalty;
    return sampler_defaults_apply(d, o);
}

}  // namespace lgc
