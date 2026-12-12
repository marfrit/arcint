#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable

// 0266: MUL_MAT_ID's expert GEMM for a prompt batch on the 2D-block int8 family, the arm `id2d`
// (GGML_OPENCL_KQ_MM_ID_I8_2D=1; IQ4_NL and Q8_0 experts, sub-group 16). Its own program:
// kq_i8_ops.inc, then this file. A failure here costs this arm only; the wide and the narrow int8
// tiles (mul_mm_kq_i8_wide.cl, mul_mm_kq_i8.cl) are not touched and run every launch the gate
// declines.
//
// The structure is the dense Q8_0 int8 kernel's (kernel_mul_mm_kq2d_q8_0_i8, mul_mm_kq_2d.cl):
//   - a lane is a weight row. A sub-group's sixteen rows of a K block come by one transposed 2D
//     block read from the flat code plane (the expert's rows are rows e * ne01 .. of one surface of
//     n_expert * ne01 rows), 32 bytes a row: one block of Q8_0, two of IQ4_NL;
//   - the pairs are the a operand: one 2D block read brings 32 packed rows x 32 codes in the matrix
//     unit's layout, shared by the work-group's sub-groups through L1;
//   - no local memory; the next block's codes and activation rows are read a block ahead.
// The wide tile stages its activations in local memory with two barriers a 256 of K and gathers its
// weights per lane; the dense kernel's form measured 77 TOPS against the wide tile's 12 on the same
// card and weights (contrib/llama.cpp/README.md, 0266).
//
// What differs from the dense kernel, and why:
//   - routed pairs are not consecutive tokens, and a block read takes consecutive rows. So the
//     quantized activation (today's quantizer, per column, unchanged) is copied once a route into
//     the route's own order by kernel_id2d_pack: packed row s holds the pair pairs[s], rows of K
//     bytes back to back (kq_id2d_col / kq_id2d_xq / kq_id2d_xd of kq_i8_ops.inc, the text the host
//     test checks). An expert's pairs are then consecutive rows and a route tile (expert, first,
//     count <= 32) is the 32 rows at `first`; rows past first + count are another tile's and their
//     results are dropped. The pack also writes each row's output offset, so no GEMM lane divides;
//   - the activation keeps one scale per 32 of K (the dense kernel: one per 256). K is then any
//     multiple of 32 -- the served down projection is K 1,152 = 4.5 x 256 -- and the codes and
//     scales are the wide tile's own. The price is a multiply a DPAS a 32-block more than the dense
//     kernel pays. The sum's expression is the wide tile's: acc += float(dot) * ws * xs, K ascending;
//   - ID2D_PAIR (default 1): a work-group takes two consecutive route tiles of one expert, so one
//     weight read and one IQ4_NL decode serve 64 pairs (8 DPAS) and an expert's weights are walked
//     once per 64 pairs. The route stays at 32 pairs a tile; the pairing is this kernel's: a tile
//     at an even place among its expert's tiles leads and takes the next one when there is one
//     (the route cuts an expert's pairs in order, so their rows are consecutive and only an
//     expert's last tile is short); a tile at an odd place returns at once. The place is found by
//     halving back along the tile list (an expert's tiles are consecutive there), ten loads at
//     most. -DID2D_PAIR=0: every tile alone;
//   - a group of 8 pairs past the tile's count is skipped by the whole work-group (the count is one
//     load at the work-group's id, the DPAS keeps its full mask): kq_id2d_groups.
//
// The 2D block reads stay inside the extension's stated limits (cl_intel_subgroup_2d_block_io): the
// planes' origins on 64 bytes, widths of 64 bytes to 2^24, pitches multiples of 16, heights under
// 2^24, byte reads at multiples of 4 (the host's gate and its geometry check). The packed
// activation has 64 rows of padding and the surface's height names them, so a tile's read past the
// last pair stays inside the surface. A sub-group past the rows (a band's padding) reads the
// expert's last sixteen rows and stores nothing.
//
// Bounds and rounding: |a| <= 127, |b| <= 127, a 32-block's dot is at most 516,128, exact in int32
// and in f32. ws (an f16) and xs (an f32) round as in the wide tile.

#ifndef ID2D_PAIR
#define ID2D_PAIR 1
#endif
#if ID2D_PAIR
#define ID2D_NT 2             // route tiles a work-group
#else
#define ID2D_NT 1
#endif
#define ID2D_NG (4 * ID2D_NT) // 8-pair groups a work-group
// 32-blocks of K between two work-group barriers: the dense kernel's 32 super-blocks. The
// sub-groups share the activation tile through L1 and drift apart over a long K without one.
#ifndef ID2D_KSYNC
#define ID2D_KSYNC 256
#endif

// what the program was built with: one work-item writes it, the host reads it back once at load.
// groups(15) is 2, and 1 under the mutation KQ_ID2D_RED=4, so a red build proves itself.
#if defined(KQ_ID2D_RED)
#define ID2D_RED_VALUE KQ_ID2D_RED
#else
#define ID2D_RED_VALUE 0
#endif
#ifdef ID2D_KV_MUX
#define ID2D_KV_VALUE 1
#else
#define ID2D_KV_VALUE 0
#endif
kernel void kernel_id2d_probe(global int * out) {
    if (get_global_id(0) == 0) {
        out[0] = kq_id2d_groups(15);
        out[1] = ID2D_RED_VALUE;
        out[2] = ID2D_PAIR;
        out[3] = ID2D_KV_VALUE;
    }
}

// ---- the pack: the per-column int8 activation into the route's order ----
// One sub-group a packed row s: the K codes of column kq_id2d_col(pairs[s]) to row s by 512- and
// 64-byte block copies (K is a multiple of 32; a last 32 bytes go two a lane), the column's K / 32
// scales to the block-major scale plane, and the pair's output offset. A row is written whole, so
// nothing of an earlier pack shows through. The column is clamped so a stale pair cannot read
// outside the activation; the gate lets no tensor through whose route leaves a row unset.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_id2d_pack(global const char * xq, global const float * xd, global const int * pairs,
                             int n_pairs, int n_used, int ne11, int n_cols,
                             global char * oq, global float * od, global ulong * oo,
                             ulong nb1, ulong nb2, int ne00, int tp) {
    const int s = get_group_id(0);
    if (s >= n_pairs) return;
    const int lane = get_sub_group_local_id();
    const int p = pairs[s];
    const int col = clamp(kq_id2d_col(p, n_used, ne11), 0, n_cols - 1);
    const int n32 = ne00 / 32;
    global const char * src = xq + (ulong) col * ne00;
    global char * row = oq + (ulong) kq_id2d_xq(s, 0, ne00);
    int k = 0;
    for (; k + 512 <= ne00; k += 512) {
        intel_sub_group_block_write8((global uint *)(row + k), intel_sub_group_block_read8((global const uint *)(src + k)));
    }
    for (; k + 64 <= ne00; k += 64) {
        intel_sub_group_block_write((global uint *)(row + k), intel_sub_group_block_read((global const uint *)(src + k)));
    }
    if (k < ne00) {
        vstore2(vload2(lane, src + k), lane, row + k);
    }
    for (int kb = lane; kb < n32; kb += 16) {
        od[kq_id2d_xd(s, kb, tp)] = xd[(ulong) col * n32 + kb];
    }
    if (lane == 0) {
        oo[s] = (ulong) kq_idg_tok(p, n_used) * nb2 + (ulong) kq_idg_slot(p, n_used) * nb1;
    }
}

// ---- the b operand of IQ4_NL: 16 code bytes -> 32 s8 values, 8 dwords ----
// Byte j of a block holds weight j in its low nibble and weight 16 + j in its high one
// (dequantize_row_iq4_nl), the value kvalues_iq4nl[nibble], already an s8: so dwords 0..3 of the b
// operand are the low nibbles' values and 4..7 the high ones', K ascending, as kq_i8_decode_iq4nl
// builds it. The default is a 256-entry table a code byte (16 gathers a block): entry b holds the
// low nibble's value in byte 0 and the high one's in byte 2, so two entries or-ed a byte apart are a
// half of each result dword. -DID2D_KV_MUX is the form with no memory read, the table as a mux tree
// over the code's bit planes (mul_mm_id_i8_sg8.cl's id_kv4). Which is faster on a card is the
// card's to say; the table is the default because the wide tile's lookup is a gather and its cost
// is on record (README, 0266).
#ifdef ID2D_KV_MUX
static inline uint id2d_mask(uint w, int b) {
    const uint m = (w >> b) & 0x01010101u;
    return (m << 8) - m;
}
#define ID2D_K(v) ((uint)(uchar)(v) * 0x01010101u)
#define ID2D_SEL(x, y, m) ((x) ^ (((x) ^ (y)) & (m)))
static inline uint id2d_kv4(uint w, int b) {
    const uint m0 = id2d_mask(w, b), m1 = id2d_mask(w, b + 1), m2 = id2d_mask(w, b + 2), m3 = id2d_mask(w, b + 3);
    const uint a0 = ID2D_SEL(ID2D_K(-127), ID2D_K(-104), m0), a1 = ID2D_SEL(ID2D_K(-83), ID2D_K(-65), m0);
    const uint a2 = ID2D_SEL(ID2D_K(-49), ID2D_K(-35), m0), a3 = ID2D_SEL(ID2D_K(-22), ID2D_K(-10), m0);
    const uint a4 = ID2D_SEL(ID2D_K(1), ID2D_K(13), m0), a5 = ID2D_SEL(ID2D_K(25), ID2D_K(38), m0);
    const uint a6 = ID2D_SEL(ID2D_K(53), ID2D_K(69), m0), a7 = ID2D_SEL(ID2D_K(89), ID2D_K(113), m0);
    const uint b0 = ID2D_SEL(a0, a1, m1), b1 = ID2D_SEL(a2, a3, m1), b2 = ID2D_SEL(a4, a5, m1), b3 = ID2D_SEL(a6, a7, m1);
    const uint c0 = ID2D_SEL(b0, b1, m2), c1 = ID2D_SEL(b2, b3, m2);
    return ID2D_SEL(c0, c1, m3);
}
#define ID2D_IQ4_W(w, lo, hi) { lo = as_int(id2d_kv4((w), 0)); hi = as_int(id2d_kv4((w), 4)); }
#else
constant uint id2d_kv_pair[256] = {
    0x00810081u, 0x00810098u, 0x008100ADu, 0x008100BFu, 0x008100CFu, 0x008100DDu, 0x008100EAu, 0x008100F6u,
    0x00810001u, 0x0081000Du, 0x00810019u, 0x00810026u, 0x00810035u, 0x00810045u, 0x00810059u, 0x00810071u,
    0x00980081u, 0x00980098u, 0x009800ADu, 0x009800BFu, 0x009800CFu, 0x009800DDu, 0x009800EAu, 0x009800F6u,
    0x00980001u, 0x0098000Du, 0x00980019u, 0x00980026u, 0x00980035u, 0x00980045u, 0x00980059u, 0x00980071u,
    0x00AD0081u, 0x00AD0098u, 0x00AD00ADu, 0x00AD00BFu, 0x00AD00CFu, 0x00AD00DDu, 0x00AD00EAu, 0x00AD00F6u,
    0x00AD0001u, 0x00AD000Du, 0x00AD0019u, 0x00AD0026u, 0x00AD0035u, 0x00AD0045u, 0x00AD0059u, 0x00AD0071u,
    0x00BF0081u, 0x00BF0098u, 0x00BF00ADu, 0x00BF00BFu, 0x00BF00CFu, 0x00BF00DDu, 0x00BF00EAu, 0x00BF00F6u,
    0x00BF0001u, 0x00BF000Du, 0x00BF0019u, 0x00BF0026u, 0x00BF0035u, 0x00BF0045u, 0x00BF0059u, 0x00BF0071u,
    0x00CF0081u, 0x00CF0098u, 0x00CF00ADu, 0x00CF00BFu, 0x00CF00CFu, 0x00CF00DDu, 0x00CF00EAu, 0x00CF00F6u,
    0x00CF0001u, 0x00CF000Du, 0x00CF0019u, 0x00CF0026u, 0x00CF0035u, 0x00CF0045u, 0x00CF0059u, 0x00CF0071u,
    0x00DD0081u, 0x00DD0098u, 0x00DD00ADu, 0x00DD00BFu, 0x00DD00CFu, 0x00DD00DDu, 0x00DD00EAu, 0x00DD00F6u,
    0x00DD0001u, 0x00DD000Du, 0x00DD0019u, 0x00DD0026u, 0x00DD0035u, 0x00DD0045u, 0x00DD0059u, 0x00DD0071u,
    0x00EA0081u, 0x00EA0098u, 0x00EA00ADu, 0x00EA00BFu, 0x00EA00CFu, 0x00EA00DDu, 0x00EA00EAu, 0x00EA00F6u,
    0x00EA0001u, 0x00EA000Du, 0x00EA0019u, 0x00EA0026u, 0x00EA0035u, 0x00EA0045u, 0x00EA0059u, 0x00EA0071u,
    0x00F60081u, 0x00F60098u, 0x00F600ADu, 0x00F600BFu, 0x00F600CFu, 0x00F600DDu, 0x00F600EAu, 0x00F600F6u,
    0x00F60001u, 0x00F6000Du, 0x00F60019u, 0x00F60026u, 0x00F60035u, 0x00F60045u, 0x00F60059u, 0x00F60071u,
    0x00010081u, 0x00010098u, 0x000100ADu, 0x000100BFu, 0x000100CFu, 0x000100DDu, 0x000100EAu, 0x000100F6u,
    0x00010001u, 0x0001000Du, 0x00010019u, 0x00010026u, 0x00010035u, 0x00010045u, 0x00010059u, 0x00010071u,
    0x000D0081u, 0x000D0098u, 0x000D00ADu, 0x000D00BFu, 0x000D00CFu, 0x000D00DDu, 0x000D00EAu, 0x000D00F6u,
    0x000D0001u, 0x000D000Du, 0x000D0019u, 0x000D0026u, 0x000D0035u, 0x000D0045u, 0x000D0059u, 0x000D0071u,
    0x00190081u, 0x00190098u, 0x001900ADu, 0x001900BFu, 0x001900CFu, 0x001900DDu, 0x001900EAu, 0x001900F6u,
    0x00190001u, 0x0019000Du, 0x00190019u, 0x00190026u, 0x00190035u, 0x00190045u, 0x00190059u, 0x00190071u,
    0x00260081u, 0x00260098u, 0x002600ADu, 0x002600BFu, 0x002600CFu, 0x002600DDu, 0x002600EAu, 0x002600F6u,
    0x00260001u, 0x0026000Du, 0x00260019u, 0x00260026u, 0x00260035u, 0x00260045u, 0x00260059u, 0x00260071u,
    0x00350081u, 0x00350098u, 0x003500ADu, 0x003500BFu, 0x003500CFu, 0x003500DDu, 0x003500EAu, 0x003500F6u,
    0x00350001u, 0x0035000Du, 0x00350019u, 0x00350026u, 0x00350035u, 0x00350045u, 0x00350059u, 0x00350071u,
    0x00450081u, 0x00450098u, 0x004500ADu, 0x004500BFu, 0x004500CFu, 0x004500DDu, 0x004500EAu, 0x004500F6u,
    0x00450001u, 0x0045000Du, 0x00450019u, 0x00450026u, 0x00450035u, 0x00450045u, 0x00450059u, 0x00450071u,
    0x00590081u, 0x00590098u, 0x005900ADu, 0x005900BFu, 0x005900CFu, 0x005900DDu, 0x005900EAu, 0x005900F6u,
    0x00590001u, 0x0059000Du, 0x00590019u, 0x00590026u, 0x00590035u, 0x00590045u, 0x00590059u, 0x00590071u,
    0x00710081u, 0x00710098u, 0x007100ADu, 0x007100BFu, 0x007100CFu, 0x007100DDu, 0x007100EAu, 0x007100F6u,
    0x00710001u, 0x0071000Du, 0x00710019u, 0x00710026u, 0x00710035u, 0x00710045u, 0x00710059u, 0x00710071u,
};
#define ID2D_IQ4_W(w, lo, hi) {                                                                       \
        const uint t0 = id2d_kv_pair[(w) & 0xFFu], t1 = id2d_kv_pair[((w) >> 8) & 0xFFu];             \
        const uint t2 = id2d_kv_pair[((w) >> 16) & 0xFFu], t3 = id2d_kv_pair[(w) >> 24];              \
        const uint pa = t0 | (t1 << 8), pb = t2 | (t3 << 8);                                          \
        lo = as_int((pa & 0xFFFFu) | (pb << 16));                                                     \
        hi = as_int((pa >> 16) | (pb & 0xFFFF0000u));                                                 \
    }
#endif

// ---- the shared parts of the two GEMM kernels ----
// 16 weight rows x 8 dwords from dword xdw of the code plane, transposed: lane l is row wy + l
#define ID2D_WREAD(dst, pitch, xdw)                                                                   \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((const global void *) q, (pitch), n_rows, (pitch), \
        (int2)((int)(xdw), wy), (dst))
// 32 packed rows from row `row`, codes kk .. kk + 31
#define ID2D_AREAD(dst, kk, row)                                                                      \
    intel_sub_group_2d_block_read_8b_32r32x1c((const global void *) xq, ne00, xq_rows, ne00,          \
        (int2)((int)(kk), (int)(row)), (dst))

#define ID2D_ARGS global const char * xq, global const float * xd, global const ulong * oo,           \
                  global const int4 * tiles, global const int * n_tiles, global char * dst, ulong offd, \
                  int ne00, int ne01, int n_rows, int xq_rows, int tp

// the tile, or the two tiles, of this work-group: `first` its first packed row, `total` its pairs,
// ng its 8-pair groups. Every value is one load at the work-group's id; the broadcasts say so.
#if ID2D_PAIR
#define ID2D_TILE                                                                                     \
    int back = 0, far = ti;                                 /* this tile's place among its expert's: */ \
    while (back < far) {                                    /* the furthest tile before it that is   */ \
        const int mid = (back + far + 1) >> 1;              /* the same expert's, by halving         */ \
        if (tiles[ti - mid].x == te.x) back = mid; else far = mid - 1;                                \
    }                                                                                                 \
    if ((back & 1) != 0) return;                            /* the tile before this one took it */     \
    const int4 tnext = tiles[min(ti + 1, nt - 1)];                                                    \
    const int nf    = (ti + 1 < nt && tnext.x == te.x) ? tnext.z : 0;                                 \
    const int total = sub_group_broadcast(te.z + nf, 0);                                              \
    const int ng    = sub_group_broadcast(kq_id2d_groups(te.z) + kq_id2d_groups(nf), 0);
#else
#define ID2D_TILE                                                                                     \
    const int total = sub_group_broadcast(te.z, 0);                                                   \
    const int ng    = sub_group_broadcast(kq_id2d_groups(te.z), 0);
#endif

#define ID2D_PROLOGUE                                                                                 \
    const int ti = get_group_id(0);                                                                   \
    const int nt = *n_tiles;                                                                          \
    if (ti >= nt) return;                                                                             \
    const int4 te = tiles[ti];                                                                        \
    ID2D_TILE                                                                                         \
    const int lane  = get_sub_group_local_id();                                                       \
    const int r0    = (get_group_id(1) * (int)(get_local_size(0) / 16) + get_sub_group_id()) * 16;    \
    const int wy    = te.x * ne01 + min(r0, ne01 - 16);     /* the sub-group's first surface row */    \
    const int n32   = ne00 / 32, n4 = n32 & ~3;                                                       \
    const int first = sub_group_broadcast(te.y, 0);                                                   \
    global const half * ds = d + ((ulong) wy + lane) * n32; /* the lane's row of block scales */      \
    float8 acc[ID2D_NG];                                                                              \
    _Pragma("unroll")                                                                                 \
    for (int g = 0; g < ID2D_NG; ++g) acc[g] = (float8)(0.f);

// One route tile's part of a 32-block kb, in three forms; the K loop is built once for each state of
// the work-group's two tiles (ID2D_RUN), so a loop's body has no branch on it. The tile's 32
// activation rows of block kb are in acur[h]; the rows of the next block, kbn, are read first, a
// block ahead of their use, as the dense kernel reads them. Then four DPAS, then their four
// accumulations (the DPAS come first, so two matrix instructions that wait on each other are never
// adjacent), in the wide tile's expression. xp is the block's first scale; a tile's 32 are two
// loads, which the scale pitch's overhang of 31 rows keeps inside the plane.
//   FULL: all four 8-pair groups hold pairs;
//   PART: the groups under ng do (a tile's last slice; none of them under the mutation that drops it);
//   NONE: the work-group has no second tile.
#define ID2D_HALF_NONE(h, kbn, bq, ws)
#define ID2D_HALF_FULL(h, kbn, bq, ws)                                                                \
        {                                                                                             \
            ushort anx[32];                                                                           \
            ID2D_AREAD(anx, (kbn) * 32, first + 32 * (h));                                            \
            int8 ir[4];                                                                               \
            _Pragma("unroll")                                                                         \
            for (int u = 0; u < 4; ++u)                                                               \
                ir[u] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, acur[h] + 8 * u)), (bq), (int8)(0)); \
            const float16 xa = vload16(2 * (h), xp), xb = vload16(2 * (h) + 1, xp);                   \
            const float8 xs[4] = { xa.lo, xa.hi, xb.lo, xb.hi };                                      \
            _Pragma("unroll")                                                                         \
            for (int u = 0; u < 4; ++u)                                                               \
                acc[4 * (h) + u] += convert_float8(ir[u]) * (float8)(ws) * xs[u];                     \
            _Pragma("unroll")                                                                         \
            for (int z = 0; z < 32; ++z) acur[h][z] = anx[z];                                         \
        }
#define ID2D_HALF_PART(h, kbn, bq, ws)                                                                \
        {                                                                                             \
            ushort anx[32];                                                                           \
            ID2D_AREAD(anx, (kbn) * 32, first + 32 * (h));                                            \
            int8 ir[4];                                                                               \
            _Pragma("unroll")                                                                         \
            for (int u = 0; u < 4; ++u) {                                                             \
                ir[u] = (int8)(0);                                                                    \
                if (4 * (h) + u < ng)                                                                 \
                    ir[u] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, acur[h] + 8 * u)), (bq), (int8)(0)); \
            }                                                                                         \
            const float16 xa = vload16(2 * (h), xp), xb = vload16(2 * (h) + 1, xp);                   \
            const float8 xs[4] = { xa.lo, xa.hi, xb.lo, xb.hi };                                      \
            _Pragma("unroll")                                                                         \
            for (int u = 0; u < 4; ++u) {                                                             \
                if (4 * (h) + u < ng)                                                                 \
                    acc[4 * (h) + u] += convert_float8(ir[u]) * (float8)(ws) * xs[u];                 \
            }                                                                                         \
            _Pragma("unroll")                                                                         \
            for (int z = 0; z < 32; ++z) acur[h][z] = anx[z];                                         \
        }

// the first block's activation rows, for the tiles a loop runs
#define ID2D_A0_NONE(h)
#define ID2D_A0_FULL(h) ID2D_AREAD(acur[h], 0, first + 32 * (h));
#define ID2D_A0_PART(h) ID2D_AREAD(acur[h], 0, first + 32 * (h));

// the K loop for each state of the tiles: LOOP(H0, H1) is the type's loop with the forms of the
// first and the second tile
#if ID2D_PAIR
#define ID2D_RUN(LOOP)                                                                                \
    if (ng == 8)     { LOOP(FULL, FULL) }                                                             \
    else if (ng > 4) { LOOP(FULL, PART) }                                                             \
    else if (ng == 4) { LOOP(FULL, NONE) }                                                            \
    else             { LOOP(PART, NONE) }
#define ID2D_A0(H0, H1)                 ID2D_A0_##H0(0) ID2D_A0_##H1(1)
#define ID2D_HALVES(H0, H1, kbn, bq, ws) ID2D_HALF_##H0(0, kbn, bq, ws) ID2D_HALF_##H1(1, kbn, bq, ws)
#else
#define ID2D_RUN(LOOP)                                                                                \
    if (ng == 4) { LOOP(FULL, NONE) }                                                                 \
    else         { LOOP(PART, NONE) }
#define ID2D_A0(H0, H1)                 ID2D_A0_##H0(0)
#define ID2D_HALVES(H0, H1, kbn, bq, ws) ID2D_HALF_##H0(0, kbn, bq, ws)
#endif

// component m of group g is packed row first + 8 g + m; its output row is at the offset the pack
// wrote. A row at or past first + total is another tile's and is not stored.
#define ID2D_EPILOGUE                                                                                 \
    if (r0 < ne01) {                                                                                  \
        _Pragma("unroll")                                                                             \
        for (int g = 0; g < ID2D_NG; ++g) {                                                           \
            if (g < ng) {                                                                             \
                const float v[8] = { acc[g].s0, acc[g].s1, acc[g].s2, acc[g].s3,                      \
                                     acc[g].s4, acc[g].s5, acc[g].s6, acc[g].s7 };                    \
                _Pragma("unroll")                                                                     \
                for (int m = 0; m < 8; ++m) {                                                         \
                    const int s = first + 8 * g + m;                                                  \
                    if (s < first + total) ((global float *)(dst + offd + oo[s]))[r0 + lane] = v[m];  \
                }                                                                                     \
            }                                                                                         \
        }                                                                                             \
    }

// Q8_0: the code plane holds 32 s8 codes a block, ne00 bytes a row, so a read is the b operand as
// stored; d holds one f16 scale a block, row-major. The loop walks four blocks at a time (a lane's
// four block scales are one load) with the next block's codes read ahead; the blocks of a K that is
// not a multiple of 128 follow one at a time, each with its own reads.
#define ID2D_Q8_LOOP(H0, H1)                                                                          \
    ushort acur[ID2D_NT][32];                                                                         \
    ID2D_A0(H0, H1)                                                                                   \
    uint qn[8];                                                                                       \
    ID2D_WREAD(qn, ne00, 0);                                                                          \
    for (int kc = 0; kc < n4; kc += 4) {                                                              \
        if ((kc & (ID2D_KSYNC - 1)) == 0) barrier(CLK_LOCAL_MEM_FENCE);                               \
        const float4 dv = vload_half4(0, ds + kc);                                                    \
        const float da[4] = { dv.s0, dv.s1, dv.s2, dv.s3 };                                           \
        _Pragma("unroll")                                                                             \
        for (int j = 0; j < 4; ++j) {                                                                 \
            const int kb = kc + j, kbn = min(kb + 1, n32 - 1);                                        \
            global const float * xp = xd + kq_id2d_xd(first, kb, tp);                                 \
            int8 bq;                                                                                  \
            _Pragma("unroll")                                                                         \
            for (int i = 0; i < 8; ++i) bq[i] = as_int(qn[i]);                                        \
            ID2D_WREAD(qn, ne00, kbn * 8);                                                            \
            ID2D_HALVES(H0, H1, kbn, bq, da[j])                                                       \
        }                                                                                             \
    }                                                                                                 \
    for (int kb = n4; kb < n32; ++kb) {                                                               \
        const int kbn = min(kb + 1, n32 - 1);                                                         \
        global const float * xp = xd + kq_id2d_xd(first, kb, tp);                                     \
        const float wst = vload_half(kb, ds);                                                         \
        uint qt[8];                                                                                   \
        ID2D_WREAD(qt, ne00, kb * 8);                                                                 \
        int8 bq;                                                                                      \
        _Pragma("unroll")                                                                             \
        for (int i = 0; i < 8; ++i) bq[i] = as_int(qt[i]);                                            \
        ID2D_HALVES(H0, H1, kbn, bq, wst)                                                             \
    }

__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_mul_mm_id2d_q8_0_i8(global const uchar * q, global const half * d, ID2D_ARGS) {
    ID2D_PROLOGUE
    ID2D_RUN(ID2D_Q8_LOOP)
    ID2D_EPILOGUE
}

// IQ4_NL: the code plane holds 16 bytes a block, ne00 / 2 bytes a row, so a read is two blocks: a
// chunk's blocks (0, 1) and (2, 3), each pair read a pair ahead. The read after a chunk's second
// pair is the next chunk's first; past the last whole chunk it is the row's last two blocks, so a
// read never leaves the row. A block of a K that is not a multiple of 128 is read with its
// neighbour inside the row -- the block before it when it is the row's last and the count is odd --
// and takes its half of the read.
#define ID2D_IQ4_B(bq, w, o)                                                                          \
    int8 bq;                                                                                          \
    ID2D_IQ4_W(w[(o) + 0], bq.s0, bq.s4)                                                              \
    ID2D_IQ4_W(w[(o) + 1], bq.s1, bq.s5)                                                              \
    ID2D_IQ4_W(w[(o) + 2], bq.s2, bq.s6)                                                              \
    ID2D_IQ4_W(w[(o) + 3], bq.s3, bq.s7)

#define ID2D_IQ4_LOOP(H0, H1)                                                                         \
    ushort acur[ID2D_NT][32];                                                                         \
    ID2D_A0(H0, H1)                                                                                   \
    uint qn[8];                                                                                       \
    ID2D_WREAD(qn, ne00 / 2, 0);                                                                      \
    for (int kc = 0; kc < n4; kc += 4) {                                                              \
        if ((kc & (ID2D_KSYNC - 1)) == 0) barrier(CLK_LOCAL_MEM_FENCE);                               \
        const float4 dv = vload_half4(0, ds + kc);                                                    \
        const float da[4] = { dv.s0, dv.s1, dv.s2, dv.s3 };                                           \
        _Pragma("unroll")                                                                             \
        for (int pr = 0; pr < 2; ++pr) {                                                              \
            uint qw[8];                                                                               \
            _Pragma("unroll")                                                                         \
            for (int i = 0; i < 8; ++i) qw[i] = qn[i];                                                \
            ID2D_WREAD(qn, ne00 / 2, min(kc + 2 * pr + 2, n32 - 2) * 4);                              \
            _Pragma("unroll")                                                                         \
            for (int hb = 0; hb < 2; ++hb) {                                                          \
                const int kb = kc + 2 * pr + hb, kbn = min(kb + 1, n32 - 1);                          \
                global const float * xp = xd + kq_id2d_xd(first, kb, tp);                             \
                ID2D_IQ4_B(bq, qw, 4 * hb)                                                            \
                ID2D_HALVES(H0, H1, kbn, bq, da[2 * pr + hb])                                         \
            }                                                                                         \
        }                                                                                             \
    }                                                                                                 \
    for (int kb = n4; kb < n32; ++kb) {                                                               \
        const int kbn = min(kb + 1, n32 - 1);                                                         \
        global const float * xp = xd + kq_id2d_xd(first, kb, tp);                                     \
        const float wst = vload_half(kb, ds);                                                         \
        const int xb = min(kb & ~1, n32 - 2);                                                         \
        uint qt[8], qs[4];                                                                            \
        ID2D_WREAD(qt, ne00 / 2, xb * 4);                                                             \
        _Pragma("unroll")                                                                             \
        for (int i = 0; i < 4; ++i) qs[i] = kb != xb ? qt[4 + i] : qt[i];                             \
        ID2D_IQ4_B(bq, qs, 0)                                                                         \
        ID2D_HALVES(H0, H1, kbn, bq, wst)                                                             \
    }

__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_mul_mm_id2d_iq4_nl_i8(global const uchar * q, global const half * d, ID2D_ARGS) {
    ID2D_PROLOGUE
    ID2D_RUN(ID2D_IQ4_LOOP)
    ID2D_EPILOGUE
}
