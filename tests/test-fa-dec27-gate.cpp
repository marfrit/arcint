// The decode flash-attention arm's gate as a CPU unit test: fa_dec27_gate_op /
// fa_dec27_gate_call and the pure tile and key-split functions (fa_dec27_tiles,
// fa_dec27_mask_slots, fa_dec27_splits, fa_dec27_split_blocks) of
// ggml/src/ggml-opencl/fa_dec27_gate.h. No device, no OpenCL: the header takes an
// op's tensors' type / ne / nb / view_offs, its params and a buffer alignment.
//
// The rows are the model's line (the dense 27B hybrid's attention with -ctk q8_0
// -ctv q4_0: q [256, rows, 24] nb [4, 24576, 1024], K [256, n_kv, 4] nb [34,
// 1088, 272], V [256, n_kv, 4] nb [18, 576, 144]) and the rule each red macro
// breaks: FA_DEC27_GATE_RED_EXTRA, _RED_STRIDE, _RED_ROW_BLOCK, _RED_NO_MIN_KV
// and FA_DEC27_SPLIT_RED_NO_WAVE. A build of this file with one of those macros
// fails its cells; without them every cell holds.
//
// The functions take no getenv and no setenv here: the switch's text is not read
// in this file. force and row_block are arguments.
#include "ggml.h"
#include "../ggml/src/ggml-opencl/fa_dec27_gate.h"   // the gate, pure (no OpenCL call, no backend state)

#include <cstdio>
#include <cstring>

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL: dec27 "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// -----------------------------------------------------------------------------------------
// the call: the model's line, one tensor a slot
// -----------------------------------------------------------------------------------------
static ggml_tensor g_t[8];
static ggml_tensor g_op;

static void base_call(int rows, int64_t n_kv) {
    std::memset(g_t, 0, sizeof(g_t));
    std::memset(&g_op, 0, sizeof(g_op));

    ggml_tensor * q = &g_t[0];
    q->type = GGML_TYPE_F32;
    q->ne[0] = 256; q->ne[1] = rows; q->ne[2] = 24; q->ne[3] = 1;
    q->nb[0] = 4; q->nb[1] = 24576; q->nb[2] = 1024;

    ggml_tensor * k = &g_t[1];
    k->type = GGML_TYPE_Q8_0;
    k->ne[0] = 256; k->ne[1] = n_kv; k->ne[2] = 4; k->ne[3] = 1;
    k->nb[0] = 34; k->nb[1] = 1088; k->nb[2] = 272;

    ggml_tensor * v = &g_t[2];
    v->type = GGML_TYPE_Q4_0;
    v->ne[0] = 256; v->ne[1] = n_kv; v->ne[2] = 4; v->ne[3] = 1;
    v->nb[0] = 18; v->nb[1] = 576; v->nb[2] = 144;

    ggml_tensor * mask = &g_t[3];
    mask->type = GGML_TYPE_F16;
    mask->ne[0] = n_kv; mask->ne[1] = rows; mask->ne[2] = 1; mask->ne[3] = 1;
    mask->nb[0] = 2; mask->nb[1] = (size_t) n_kv * 2;

    g_op.type = GGML_TYPE_F32;
    g_op.ne[0] = 256; g_op.ne[1] = 24; g_op.ne[2] = rows; g_op.ne[3] = 1;
    g_op.nb[0] = 4; g_op.nb[1] = 1024; g_op.nb[2] = 24576;

    g_op.src[0] = q;
    g_op.src[1] = k;
    g_op.src[2] = v;
    g_op.src[3] = mask;
}

// the gate's verdict on the current call: 1 accept with *why unset, 0 refuse with *why set
static void gate_cell(const char * row, size_t align, int intel, const char * want) {
    const char * why = nullptr;
    const int got = fa_dec27_gate_op(&g_op, align, intel, &why);
    if (want == nullptr) {
        CHECK(got == 1, "%s gate_op: want accept, got %d (%s)", row, got, why ? why : "-");
    } else {
        CHECK(got == 0 && why != nullptr && std::strcmp(why, want) == 0,
              "%s gate_op: want refuse %s, got %d (%s)", row, want, got, why ? why : "-");
    }
}

static void call_cell(const char * row, int row_block, int force, const char * want) {
    const char * why = nullptr;
    const int got = fa_dec27_gate_call(&g_op, row_block, force, 256, 1, &why);
    if (want == nullptr) {
        CHECK(got == 1, "%s gate_call: want accept, got %d (%s)", row, got, why ? why : "-");
    } else {
        CHECK(got == 0 && why != nullptr && std::strcmp(why, want) == 0,
              "%s gate_call: want refuse %s, got %d (%s)", row, want, got, why ? why : "-");
    }
}

// -----------------------------------------------------------------------------------------
// the model's call and every rule the gate holds
// -----------------------------------------------------------------------------------------
static void check_gate_op() {
    base_call(4, 8192);
    gate_cell("model 4 rows", 256, 1, nullptr);

    base_call(8, 8192);
    gate_cell("model 8 rows", 256, 1, nullptr);

    // the device
    base_call(4, 8192);
    gate_cell("not an intel device", 256, 0, "device");

    // rows: the arm's 4 to 8
    base_call(3, 8192);
    gate_cell("3 rows", 256, 1, "rows");
    base_call(9, 8192);
    gate_cell("9 rows", 256, 1, "rows");

    // the cache types
    base_call(4, 8192);
    g_t[2].type = GGML_TYPE_Q5_0;
    gate_cell("v q5_0", 256, 1, "kv-type");
    base_call(4, 8192);
    g_t[1].type = GGML_TYPE_Q4_0;
    gate_cell("k q4_0", 256, 1, "kv-type");

    // head size
    base_call(4, 8192);
    g_t[0].ne[0] = 128;
    gate_cell("q head 128", 256, 1, "head");

    // one stream
    base_call(4, 8192);
    g_t[0].ne[3] = 2;
    gate_cell("two streams", 256, 1, "streams");

    // a sink is another kernel's call
    base_call(4, 8192);
    g_op.src[FA_DEC27_SRC_SINK] = &g_t[4];
    gate_cell("a sink", 256, 1, "sinks");

    // every slot after the sink up to the op's last is not the arm's: a ring, a
    // host store, an indexed bias, a page table, the port's sources
    base_call(4, 8192);
    g_op.src[6] = &g_t[5];
    gate_cell("an indexed bias table in slot 6", 256, 1, "extra-sources");
    base_call(4, 8192);
    g_op.src[12] = &g_t[5];
    gate_cell("a ring in slot 12", 256, 1, "extra-sources");
    base_call(4, 8192);
    g_op.src[FA_DEC27_SRC_PORT_SINK] = &g_t[5];
    gate_cell("a port source in its last slot", 256, 1, "extra-sources");

    // a page table alone is looked at by the red rule's own build too
    base_call(4, 8192);
    g_op.src[FA_DEC27_SRC_FIRST_EXTRA] = &g_t[5];
    gate_cell("a page table", 256, 1, "extra-sources");

    // the params: ALiBi, a softcap
    base_call(4, 8192);
    {
        const float mb = 0.25f;
        std::memcpy((char *) g_op.op_params + sizeof(float), &mb, sizeof(mb));
    }
    gate_cell("alibi", 256, 1, "alibi");
    base_call(4, 8192);
    {
        const float sc = 30.0f;
        std::memcpy((char *) g_op.op_params + 2 * sizeof(float), &sc, sizeof(sc));
    }
    gate_cell("softcap", 256, 1, "softcap");

    // the shapes: one kv head a query head group, the same keys
    base_call(4, 8192);
    g_t[1].ne[1] = 4096;
    gate_cell("v keys differ", 256, 1, "shape");
    base_call(4, 8192);
    g_t[0].ne[2] = 25;
    gate_cell("n_head not a multiple of n_head_kv", 256, 1, "shape");
    base_call(4, 8192);
    g_op.ne[2] = 2;   // dst rows fewer than the call's
    gate_cell("dst rows short", 256, 1, "dst");

    // tiles: 64 a kv head at most
    base_call(8, 8192);
    g_t[0].ne[2] = 1024; g_t[1].ne[2] = 1; g_t[2].ne[2] = 1;
    g_op.ne[1] = 1024;
    gate_cell("1024 heads on 1 kv head", 256, 1, "tiles");

    // the mask: f16 [n_kv, rows], one head and one stream
    base_call(4, 8192);
    g_op.src[3] = nullptr;
    gate_cell("no mask", 256, 1, "mask");
    base_call(4, 8192);
    g_t[3].type = GGML_TYPE_F32;
    gate_cell("f32 mask", 256, 1, "mask");
    base_call(4, 8192);
    g_t[3].nb[0] = 4;
    gate_cell("mask stride 4", 256, 1, "mask");
    base_call(4, 8192);
    g_t[3].ne[2] = 2;
    gate_cell("mask two heads", 256, 1, "mask");

    // dst: f32, D floats a head, 4-aligned strides
    base_call(4, 8192);
    g_op.nb[0] = 2;
    gate_cell("dst stride 2", 256, 1, "dst");

    // Q: D contiguous floats, 4-aligned strides, a 4-aligned view offset
    base_call(4, 8192);
    g_t[0].nb[1] = 24576 + 2;
    gate_cell("q row stride odd", 256, 1, "layout-q");
    base_call(4, 8192);
    g_t[0].view_offs = 2;
    gate_cell("q view offset 2", 256, 1, "layout-q");

    // the buffer alignment
    base_call(4, 8192);
    gate_cell("buffer alignment 32", 32, 1, "layout-align");

    // K: q8_0 34-byte blocks, a surface pitch of at least 60 + 272, a multiple of 16
    base_call(4, 8192);
    g_t[1].nb[1] = 332;
    gate_cell("k row pitch not a multiple of 16", 256, 1, "layout-k");
    base_call(4, 8192);
    g_t[1].nb[0] = 32;
    gate_cell("k block stride 32", 256, 1, "layout-k");
    base_call(4, 8192);
    g_t[1].nb[2] = 274;
    gate_cell("k head stride odd", 256, 1, "layout-k");

    // V: q4_0 18-byte blocks, a pitch of at least 204, a multiple of 16
    base_call(4, 8192);
    g_t[2].nb[1] = 204;
    gate_cell("v row pitch not a multiple of 16", 256, 1, "layout-v");

    // the model's own head strides are what the arm takes (the red stride rule's cell)
    base_call(4, 8192);
    gate_cell("model head strides 272 / 144", 256, 1, nullptr);
}

// -----------------------------------------------------------------------------------------
// the call as the dispatch sees it: the crossover and the row-block split
// -----------------------------------------------------------------------------------------
static void check_gate_call() {
    base_call(4, 8192);
    call_cell("8192 keys, no force", 0, 0, nullptr);
    base_call(4, 8192);
    call_cell("8192 keys, force", 0, 1, nullptr);
    base_call(4, 131072);
    call_cell("131072 keys, no force", 0, 0, nullptr);

    // below the measured crossover the dispatch keeps today's kernel: designed, not a fallback
    base_call(4, 4096);
    call_cell("4096 keys, no force", 0, 0, "below-crossover");
    base_call(4, 4096);
    call_cell("4096 keys, force", 0, 1, nullptr);
    base_call(4, 8191);
    call_cell("8191 keys, no force", 0, 0, "below-crossover");

    // a block of a 9 to 64-row call's split is not the arm's
    base_call(6, 8192);
    call_cell("a row block", 1, 0, "row-block");
    base_call(6, 8192);
    call_cell("a row block, forced", 1, 1, "row-block");

    // the row-block rule runs before the shape's gate: a block is refused as a
    // block, whatever its sources
    base_call(6, 8192);
    g_op.src[FA_DEC27_SRC_SINK] = &g_t[4];
    call_cell("a row block with a sink", 1, 0, "row-block");
}

// -----------------------------------------------------------------------------------------
// the tiles: a query "row" of a kv head is a (head, token) pair, a sub-group owns 8
// -----------------------------------------------------------------------------------------
static void check_tiles() {
    struct { int G, rows, want; } R[] = {
        { 6, 4,  3 }, { 6, 8,  6 }, { 8, 1,  1 }, { 4, 2,  1 },
        { 1, 8,  1 }, { 16, 4, 8 }, { 16, 8, 16 }, { 2, 5,  2 },
    };
    for (const auto & r : R) {
        const int got = fa_dec27_tiles(r.G, r.rows);
        CHECK(got == r.want, "fa_dec27_tiles(G %d, rows %d): want %d, got %d", r.G, r.rows, r.want, got);
    }
    // the / 8 rounds up: G * rows = 9 is two tiles
    CHECK(fa_dec27_tiles(3, 3) == 2, "fa_dec27_tiles(3, 3): want 2, got %d", fa_dec27_tiles(3, 3));
}

// -----------------------------------------------------------------------------------------
// the tokens a tile's rows span (the kernel is built with it, -DDEC27_MT)
// -----------------------------------------------------------------------------------------
static void check_mask_slots() {
    // the header's own figures: G 6 -> 2, G 8 -> 1, G 4 -> 2, G 1 -> 8
    struct { int G, rows, want; } R[] = {
        { 6, 4, 2 }, { 6, 8, 2 }, { 8, 1, 1 }, { 8, 8, 1 },
        { 4, 2, 2 }, { 4, 8, 2 }, { 1, 8, 8 }, { 2, 4, 4 },
    };
    for (const auto & r : R) {
        const int got = fa_dec27_mask_slots(r.G, r.rows);
        CHECK(got == r.want, "fa_dec27_mask_slots(G %d, rows %d): want %d, got %d", r.G, r.rows, r.want, got);
    }
    // the widest tile decides, not the first
    // G 6, rows 4: tiles 3, rows a tile 8..7 1 token, 15..8 2 tokens, 23..16 2 tokens
    CHECK(fa_dec27_mask_slots(6, 4) == 2, "fa_dec27_mask_slots(6, 4): want 2, got %d", fa_dec27_mask_slots(6, 4));
}

// -----------------------------------------------------------------------------------------
// the key split: one wave, floor min_blocks blocks a split, the wave rule's step-down
// -----------------------------------------------------------------------------------------
static void check_splits() {
    // B70 (256 CUs, 32 cores, 1,024 threads), the model's 4 kv heads x 3 tiles = 12 threads a split
    const int tps_model = 12;
    CHECK(fa_dec27_cores(256) == 32, "fa_dec27_cores(256): want 32, got %d", fa_dec27_cores(256));
    CHECK(fa_dec27_wave(256) == 1024, "fa_dec27_wave(256): want 1024, got %d", fa_dec27_wave(256));
    CHECK(fa_dec27_cores(160) == 20, "fa_dec27_cores(160): want 20, got %d", fa_dec27_cores(160));
    CHECK(fa_dec27_cores(4) == 0, "fa_dec27_cores(4): want 0, got %d", fa_dec27_cores(4));
    CHECK(fa_dec27_wave(4) == 0, "fa_dec27_wave(4): want 0, got %d", fa_dec27_wave(4));

    // 8192 keys = 256 blocks, 16 a split: below one wave (192 threads)
    CHECK(fa_dec27_splits(tps_model, 256, 8192, 0, 0) == 16,
          "fa_dec27_splits(12, B70, 8192): want 16, got %d", fa_dec27_splits(tps_model, 256, 8192, 0, 0));
    // 131072 keys = 4096 blocks, capped at 256: 3,072 threads, stepped down to the
    // most p in one wave whose threads are a multiple of the 32 cores: 960 (p 80)
    CHECK(fa_dec27_splits(tps_model, 256, 131072, 0, 0) == 80,
          "fa_dec27_splits(12, B70, 131072): want 80, got %d", fa_dec27_splits(tps_model, 256, 131072, 0, 0));
    // B60 (160 CUs, 640 threads, 20 cores): p 53 then down to 50 (600 threads, a multiple of 20)
    CHECK(fa_dec27_splits(tps_model, 160, 131072, 0, 0) == 50,
          "fa_dec27_splits(12, B60, 131072): want 50, got %d", fa_dec27_splits(tps_model, 160, 131072, 0, 0));
    // a device whose wave is 0 (under 8 CUs) takes the block floor alone: 256
    CHECK(fa_dec27_splits(tps_model, 4, 131072, 0, 0) == 256,
          "fa_dec27_splits(12, wave 0, 131072): want 256, got %d", fa_dec27_splits(tps_model, 4, 131072, 0, 0));
    // the floor: 512 keys a split at least; a floor of 64 blocks a split keeps 64
    // splits (768 threads, inside one wave)
    CHECK(fa_dec27_splits(tps_model, 256, 131072, 0, 64) == 64,
          "fa_dec27_splits(12, B70, 131072, min 64): want 64, got %d", fa_dec27_splits(tps_model, 256, 131072, 0, 64));
    // a short call: one split
    CHECK(fa_dec27_splits(tps_model, 256, 32, 0, 0) == 1,
          "fa_dec27_splits(12, B70, 32): want 1, got %d", fa_dec27_splits(tps_model, 256, 32, 0, 0));
    CHECK(fa_dec27_splits(tps_model, 256, 8192, 3, 0) == 3,
          "fa_dec27_splits(12, B70, 8192, force 3): want 3, got %d", fa_dec27_splits(tps_model, 256, 8192, 3, 0));
    CHECK(fa_dec27_splits(tps_model, 256, 32, 3, 0) == 1,
          "fa_dec27_splits(12, B70, 32, force 3): want 1, got %d", fa_dec27_splits(tps_model, 256, 32, 3, 0));
    CHECK(fa_dec27_splits(tps_model, 256, 131072, 1000, 0) == 256,
          "fa_dec27_splits(12, B70, 131072, force 1000): want 256, got %d", fa_dec27_splits(tps_model, 256, 131072, 1000, 0));
    CHECK(fa_dec27_splits(0, 256, 8192, 0, 0) == 1,
          "fa_dec27_splits(0 threads a split): want 1, got %d", fa_dec27_splits(0, 256, 8192, 0, 0));
}

// -----------------------------------------------------------------------------------------
// the blocks a split walks
// -----------------------------------------------------------------------------------------
static void check_split_blocks() {
    struct { int64_t n_kv; int p; int want; } R[] = {
        { 8192,  16,  16 },     // 256 blocks a 16 splits
        { 131072, 80, 52 },     // 4096 blocks a 80 splits: 52, the last one 94 keys
        { 1000,   3, 11 },      // 32 blocks a 3 splits: 11 blocks (352 keys)
        { 32,     1,  1 },
        { 8192,   0, 256 },  // p 0 is one split, not one block short     // p 0 is one split
    };
    for (const auto & r : R) {
        const int got = fa_dec27_split_blocks(r.n_kv, r.p);
        CHECK(got == r.want, "fa_dec27_split_blocks(%lld, p %d): want %d, got %d",
              (long long) r.n_kv, r.p, r.want, got);
    }
    // a split past the blocks walks none
    CHECK(fa_dec27_split_blocks(8192, 300) == 1,
          "fa_dec27_split_blocks(8192, p 300): want 1, got %d", fa_dec27_split_blocks(8192, 300));
}

int main() {
    check_gate_op();
    check_gate_call();
    check_tiles();
    check_mask_slots();
    check_splits();
    check_split_blocks();
    std::printf("fa dec27 gate: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed != 0 ? 1 : 0;
}
