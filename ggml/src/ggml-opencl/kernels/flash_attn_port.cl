#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable

// Flash attention for a prompt after trellis-serve's fa::Kern<128> (the vendored
// kernel and the port's plan are in the arcint tree:
// contrib/refkernels/trellis-fa/). One sub-group (16 lanes) owns an (head,
// 8-query-row) tile and walks 32-key blocks (QR 8, KT 16, KBT 2, NC D/16); the
// work-group is G heads x QTW adjacent query tiles of one kv head, sharing keys.
// What OpenCL forces (opencl-plan.md): a DPAS needs 16 lanes, so the 8 rows are
// one sub-group's collaboration, not one work-item's private state.
//
// Q: with PORT_QHOIST (the 256-GRF build) a tile's 8 x 128 Q values are read once
// and held in registers, as fa::Kern holds Qc. With PORT_QF32 as well they come
// straight from the op's f32 Q (D contiguous, any row and head stride), 16 floats a
// sub-group block read, converted to f16 in registers: no prepass launch, no
// scratch. Otherwise Q is the f16 scratch [head][row][D] that
// kernel_flash_attn_port_q16 below writes once a call, read by 2D block reads -
// once a tile with PORT_QHOIST, once a key block without it (128 GRF).
//
// Positions, not bins: qpos[n_q] and kpos[n_kv] (the host walks the cells and
// emits them: patch 0194), the window as a scalar, and one class a 16-key group
// (cflag: 1 = keys at consecutive positions, all of the query's sequence, no
// empty cell; 2 = every cell empty; 0 = anything else) and one flag a 8-row
// group (rflag: 1 = consecutive rows of that sequence). dist = qpos - kpos;
// future and window cells are compares, so a linear group under a linear row
// group reads no mask. Any other pair takes the general path: the mask decides
// what is visible, and the bias is a clamped table read a key.
//
// The keys a tile visits: fa::Kern computes [lo, hi) a tile from qpos0/kpos0. Here
// the positions are arrays (a ring cache has a seam, a cache has empty cells), so
// the bounds are a test a 32-key block: a block is skipped when each of its two
// groups is empty (class 2), past n_kv, or linear under linear rows with every
// key in the future of the tile's last row or behind the window of its first.
// A skipped block costs two flag reads and two position reads. -DGB_NO_SKIP
// walks every block (the A/B arm; the answers are the same).
//
// The indexed bias is ggml_flash_attn_ext_set_bias's: the table f32 [row][head][bin],
// bin-fastest (src[6]), and a key's bin is the op's, bins[row][key] (src[7], I32) - the
// kernel reads it, it does not derive it. A bin outside [0, n_bins) adds nothing. The bias
// is added to the f16 mask value as it is (the mask rounded, then the f32 bias added).
// The bins are the same for every head of a row and for every layer that shares the tensor, so
// what they are is asked once, by kernel_flash_attn_port_class below: one int a (tile, 16-key
// group) at desc[tile * desc_pitch + group]. PORT_CLASS_PAD: every live row's 16 keys are the pad
// bin (the row's pad value, no table read). b0 >= 15: row r's 16 bins fall by one from b0 + r,
// all of them inside the table (one block read a row and a shuffle). PORT_CLASS_MIXED: neither,
// and this kernel reads the row's bins itself, as it does for every group when it is handed no
// class (desc_pitch 0): a group that is a run or all pad in its row is still read as one.
// GB_BINS_FROM_POS (RED=30) is the form before that: the bin taken from the positions as
// the clamped distance (the last bin the pad), a linear group's 16 bins one block read;
// it equals the op's bins only where they are that distance. Four more reds, of the group
// reads alone: GB_BINS_GROUP_FROM_POS (RED=31) takes a pad or run group's bins from the
// positions; GB_BINS_ENDS_ONLY (RED=32) asks a group's first and last key only, and
// GB_CLASS_ROW0 (RED=36) the tile's first row only, of what the group is; GB_CLASS_TAIL_PAD
// (RED=38) says all pad of the keys past the last whole group.
//
// The softmax is fa::Kern's online form: m starts at the sink logit, a block's
// row maximum updates it, alpha = exp2(m - m_new) rescales l and O, and
// p = exp2(s - m_new) <= 1 is what goes to f16 for P V. l is a lane's partial
// sum; the sink's own term (1 at the start, rescaled by every alpha) lives in
// lane 0, and one reduction a row at the end gives the denominator.
//
// The red cases the build offers (GGML_OPENCL_FA_PORT_RED): GB_PAD_KEYS_OFF=1
// shifts every K/V read one key row up, so the scores are another token's and
// the answers differ. Rows and keys past the surface height read zeros (the 2D
// block read clamps there) and their results are dropped. A shifted row is an
// answer difference, not a fault. GB_SKIP_SINK drops the
// sink's term from the denominator. GB_NO_BIAS (GGML_OPENCL_FA_PORT_PROBE=nobias)
// is a timing probe, not a red case: the table is never read, so the difference
// to the full kernel is what the table's bytes cost.
// GB_PAD_ZERO (RED=4) takes the pad bin (n_bins - 1) as zero instead of reading it: a
// table whose pad bin is not zero must then FAIL.
//
// PORT_KV8 (0199q1): K and V are a q8_0 cache read in place - ggml's blocks, 34 bytes for
// 32 values (an f16 scale d, then 32 int8 codes), DKQ/32 blocks a (key, kv head) = HB8
// bytes. Nothing is staged and no K or V value is rounded: the codes reach the DPAS as
// exact f16 numbers, built by integer operations on the dwords the block reads return
// (B16: the f16 of 1152 + code is 0x6400 | (byte ^ 0x80)), and each scale multiplies in f32.
//   K: a key row's HB8 bytes are 34 dwords, read as rows by the transposed dword read
//      (lane = key), 8 dwords a read at dwords 0, 8, 16, 24 and 26 of the head (the last
//      overlaps, so no read leaves the head's bytes). A block's two DPAS take 4 dwords of
//      codes each; a block that starts 2 bytes off a dword (blocks 0 and 2) has its codes
//      0, 1, 30, 31 in the halves of two dwords, spliced into one. B16 emits a dword's
//      bytes 0 and 2 before its bytes 1 and 3, so the tile's Q is held in that lane order
//      (read once a tile, by index). S = sum over b of d_b(key) * (sum q (1152 + code) -
//      1152 sum q): the accumulator starts at -1152 sum q (a tile constant a block and
//      row, summed by the DPAS itself), and the scale multiplies the f32 sum once a block.
//   V: the transformed byte read (lane = byte column, 32 key rows a lane) gives the codes of 16
//      dims and both key groups in one read. The extension allows it only at a byte
//      column that is a multiple of 4 (as it allows the short read at even shorts
//      only), and the codes of blocks 0 and 2 start 2 bytes off: so an odd block's two
//      reads are its codes 0..15 and 16..31, an even block's are its codes 2..17 and
//      18..31 plus the next block's scale (2 lanes), and those 2 lanes take the block's
//      codes 0 and 1 from a third read at the block's first byte (a lane shuffle). A
//      read's lane is then not dim 16 c + lane; the output store has the map (KV8_ODIM).
//      B16 makes the codes f16. The scale of (key, block)
//      stands under the sum over keys, so it cannot follow the DPAS; it goes into the
//      other operand, which has the key in its lane: pe = f16(p d 128), a q8_0 block's own
//      P (d gathered a key, 128 comes off in the final division). The accumulator starts
//      1152 sum pe lower.
// The surface base is the head's first byte rounded down to 64 (the block reads want the
// base aligned; a head's bytes start anywhere in the row: the model's row is 8 heads x
// 136 bytes) and the remainder goes into the x coordinate, so the head's first byte must
// be a multiple of 4 from that base (dword reads; fa_port_gate.h asks it of the strides).
// What is assumed of the two reads and only a device can show: the transposed read's lane
// is the row (as KREAD's is), the transformed byte read's lane is the column and its 32
// bytes are the rows in order (as VREAD's 16 shorts are), x in bytes. Of the extension's
// stated limits the reads keep: a 64-byte aligned base, x a multiple of 4 for the byte read,
// a width of 136 to 196 bytes (a multiple of 4, within 64..2^24), a height of n_kv rows
// (1..2^24: the gate bounds n_kv), a pitch not below the width and a multiple of 16.
// Red: GB_KV8_K_SCALE2 (RED=6) applies K's scale twice, GB_KV8_V_BLOCK (RED=7) takes V's
// scale from the next block of the row; both must FAIL the q8_0 cases.

// PORT_SPLIT (0223, a build of its own: the unsplit program is not changed by it): the key split
// of a global call, 0045's form. The grid's z is kv-head-major, then the split s, then the row
// group: z = ((kvh * n_split + s) * ngroups + grp) * qtw + qti, so work-groups that read the same
// keys are dispatched together. Split s walks the 32-key blocks [s * split_blocks, (s + 1) *
// split_blocks) of [kv_lo, kv_hi); split 0 starts from the sink, as the unsplit kernel does, every
// other split from (M_INIT, 0). At the end a split writes its state, not the output: O as the
// sub-group holds it (8 chunks of float8 a lane, one block write a chunk), the rows' m and their
// reduced l, FA_PORT_SPLIT_STATE_FLOATS (fa_port_gate.h) floats a (split, head, tile). For q8_0, O
// still holds the x128 of KV8_PSCALE (a q4_0 V: the x8 of V4_PSCALE; PV_PSCALE either way).
// kernel_flash_attn_port_merge then takes M = max m_s,
// w_s = exp2(m_s - M), O = sum w_s O_s, l = sum w_s l_s, and writes O / l. An empty split's state
// (M_INIT, 0) weighs exp2(M_INIT - M) = 0: split 0 carries the sink, so M is at least the sink's.
// Red (GGML_OPENCL_FA_PORT_RED, the split build only): 10 (GB_SPLIT_RED_NOMAX) adds the states
// without their maxima (w = 1), 11 (GB_SPLIT_RED_DROP1) drops split 1's state, 12
// (GB_SPLIT_RED_SINKS) starts every split from the sink, 13 (GB_SPLIT_RED_SEAM) skips the first block
// of every split >= 1 (a lost seam block). Each must FAIL every split case.
// The seam by one key (0226b; the split build only; the needle cases of test-backend-ops, needle=1, carry a dominant key
// on each side of every seam): 21 (GB_SPLIT_RED_SEAM_LOSE1) drops the first key of every split >= 1, 22
// (GB_SPLIT_RED_SEAM_DUP1) starts every split >= 1 one block early with only the key before its seam live, so that key
// is walked twice; 23 (GB_SPLIT_RED_TAIL_CLIP1) ends the last split one block short, so the call's last 32 keys are
// never attended. Each must FAIL the needle cases (their needles include the call's tail); the other cases' bounds do
// not see a lost or doubled key, and not a clipped block at the tail either.
#ifndef PORT_SPLIT
#define PORT_SPLIT 0
#endif
#define SPLIT_STATE (NC * QR * 16 + 2 * QR)   // = FA_PORT_SPLIT_STATE_FLOATS at DKQ 128

#ifndef QR
#define QR 8
#endif
#ifndef BK
#define BK 32
#endif
#define NKB (BK / 16)   // two 16-key groups a block
#ifndef DKQ
#define DKQ 128
#endif
#define NC (DKQ / 16)   // eight D chunks
#define M_INIT (-3.0e38f)
#define LOG2E 1.4426950408889634f
#ifndef PORT_QHOIST
#define PORT_QHOIST 0
#endif
#ifndef PORT_QF32
#define PORT_QF32 0
#endif
#ifndef PORT_UNIFORM
#define PORT_UNIFORM 1
#endif
#if PORT_QF32 && !PORT_QHOIST
#error "PORT_QF32 needs PORT_QHOIST: the f32 rows are converted once a tile"
#endif
#ifndef GB_PAD_KEYS_OFF
#define GB_PAD_KEYS_OFF 0    // the red case: every key read one row up
#endif
#ifdef GB_SKIP_SINK
#define SINK_L 0.f           // the red case: the sink's term dropped
#else
#define SINK_L 1.f
#endif

#ifndef PORT_KV8
#define PORT_KV8 0
#endif
#if PORT_KV8 && DKQ % 32 != 0
#error "PORT_KV8: a head is whole q8_0 blocks of 32 values"
#endif
#if PORT_KV8 && DKQ % 64 != 0
#error "PORT_KV8: an even block's V read takes the first 2 bytes of the block after it, so a head is an even number of blocks, DKQ % 64 == 0"
#endif
#define HB8 (DKQ / 32 * 34)   // q8_0: bytes a (key, kv head)
#define NB8 (DKQ / 32)        // q8_0: blocks a (key, kv head)

#define DPAS(a, b, c) intel_sub_group_f16_f16_matrix_mad_k16(a, b, c)
#define QREAD(c, y) as_short8(__builtin_IB_subgroup_block_read_flat_u16_m8k16v1((long) qb, DKQ * 2 - 1, n_q - 1, qp - 1, (int2)(16 * (c), (y))))
#define KREAD(c, y) as_int8(__builtin_IB_subgroup_block_read_flat_transpose_u32_k8((long) kb, DKQ * 2 - 1, n_kv - 1, kp - 1, (int2)(8 * (c), (y) + GB_PAD_KEYS_OFF)))
#define VREAD(c, y) as_int8(__builtin_IB_subgroup_block_read_flat_transform_u16_k16((long) vb, DKQ * 2 - 1, n_kv - 1, vp - 1, (int2)(16 * (c), (y) + GB_PAD_KEYS_OFF)))

// the reads flash_attn_dpas2.cl declares; the table's run read is
// cl_intel_subgroups' intel_sub_group_block_read (one uint a lane), a builtin
ushort8 __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(long base, int w, int h, int p, int2 c);
uint8   __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(long base, int w, int h, int p, int2 c);
uint8   __builtin_IB_subgroup_block_read_flat_transform_u16_k16(long base, int w, int h, int p, int2 c);
#if PORT_KV8
#if !PORT_QHOIST || !PORT_QF32
#error "PORT_KV8 needs PORT_QHOIST and PORT_QF32: a tile's Q is held in registers in its own lane order"
#endif
uint8   __builtin_IB_subgroup_block_read_flat_transform_u8_k32(long base, int w, int h, int p, int2 c);
// K: 8 dwords of 16 key rows from dword w of the head, lane = key
#define K8W(w, y) __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(kb, kx + HB8 - 1, n_kv - 1, kp - 1, (int2)(kx / 4 + (w), (y) + GB_PAD_KEYS_OFF))
// V: the codes of D chunk c of 32 key rows, lane = dim, a byte a key
// xb: the byte column in the head, a multiple of 4 (cl_intel_subgroup_2d_block_io: undefined otherwise;
// vx is one by the gate's rule). V8X(c): the column of read c - block c / 2 at byte 34 (c / 2), its
// codes from byte + 2: an odd block's codes are on a multiple of 4, an even block's read starts at its code 2
#define V8R(xb, y) __builtin_IB_subgroup_block_read_flat_transform_u8_k32(vb, vx + HB8 - 1, n_kv - 1, vp - 1, (int2)(vx + (xb), (y) + GB_PAD_KEYS_OFF))
#define V8X(c) (34 * ((c) / 2) + ((((c) / 2) & 1) ? 2 : 4) + 16 * ((c) & 1))
#if (34 * 0 + 4) % 4 != 0 || (34 * 1 + 2) % 4 != 0 || (34 * 2 + 4) % 4 != 0 || (34 * 3 + 2) % 4 != 0 || (34 * 2) % 4 != 0
#error "PORT_KV8: a V read off the 4-byte grid"
#endif
// the dim (of the block's 32) lane l of read c holds: an odd block 16 (c & 1) + l; an even block
// 2 + l, then 18 + l with the block's dims 0, 1 in lanes 14, 15
#define KV8_ODIM(c, l) ((((c) / 2) & 1) ? 16 * ((c) & 1) + (l) : (((c) & 1) ? ((l) < 14 ? 18 + (l) : (l) - 14) : 2 + (l)))
// 16 codes in 4 dwords -> 16 halves of value 1152 + code, by integer operations on whole
// dwords: a code's byte u (two's complement) with its top bit flipped is code + 128, and
// 0x6400 | x is the f16 of 1024 + x for x < 1024. The halves come out as the dwords' bytes
// 0 and 2 (the first 8 halves), then their bytes 1 and 3 (the last 8): half h is byte
// 2 (h & 1) + (h >> 3) of dword (h & 7) >> 1. Whoever multiplies them puts its other
// operand in that order (KV8_ORD).
#define KV8_BIAS 1152.0f
#define KV8_PSCALE 128.0f     // P V runs on f16(p d 128): see the P V phase
#define KV8_ONES ((int8)(0x3C003C00))   // sixteen 1.0h, a DPAS b operand
#define B16(w) ((uint8)(((w) & 0x00FF00FFu) ^ 0x64806480u, (((w) >> 8) & 0x00FF00FFu) ^ 0x64806480u))
#define KV8_ORD(h) (4 * (((h) & 7) >> 1) + 2 * ((h) & 1) + ((h) >> 3))   // the code (of 16 in 4 dwords) half h holds
#ifdef GB_KV8_V_BLOCK
#define V8B(b) (((b) + 1) % NB8)   // the red case: the scale of the next block
#else
#define V8B(b) (b)
#endif
#endif

// PORT_V4 (0225): the q8_0 K build with a q4_0 V cache read in place - ggml's blocks, 18 bytes for 32 values (an f16
// scale d, then 16 bytes whose byte j holds value j in its low nibble and value j + 16 in its high one, each value
// (nibble - 8) d), DKQ/32 blocks a (key, kv head) = HB4 bytes. K is read as the q8_0 build reads it; only V changes.
//   V: one transformed byte read a block (16 byte columns x 32 key rows: lane = quant byte j, a byte a key) gives the
//      block's two D chunks: dims 32 b + j from the low nibbles, 32 b + 16 + j from the high ones. The extension asks a
//      byte read's column on the 4-byte grid: an odd block's quant bytes start on it (18 b + 2 = 20, 56); an even
//      block's start 2 bytes off it (2, 38), so it is read at 18 b + 4 (lanes 0..13 = quant bytes 2..15, lanes 14, 15
//      the next block's scale) and lanes 14, 15 take quant bytes 0, 1 from lanes 2, 3 of a read at the block's first
//      byte (18 b), as the q8_0 build splices its even blocks. The store has the lane-to-dim map (V4_ODIM).
//   The nibbles become f16 by integer operations on whole dwords, as B16 does for q8_0 codes: 0x6400 | n is the f16 of
//   1024 + n = 1032 + (n - 8), in the same key order as B16 (a dword's keys 0 and 2, then 1 and 3), so P's shuffle and
//   the scale in P (d gathered a key) are the q8_0 build's; the accumulator starts 1032 sum pe lower.
//   The scale in P is pe = f16(p d 8), not q8_0's p d 128: q4_0's d is the block's largest-magnitude value over -8
//   (signed, 16 times q8_0's d for the same values), so p d 8 is p times that value, as q8_0's p d 128 is (d = amax /
//   127), and stays in f16's range for every block an f16 cache could hold (|value| <= 65504, |d| <= 8188). p d 128
//   would leave it above a block maximum of 4,094 at p = 1, and on the negative side, which q8_0's d never has, as
//   -inf. 8 * d is clamped to +-65504 on both sides: only a block past an f16 cache's range (|d| > 8,188, a block
//   maximum past 65,504) reaches it, and there the clamp is silent, as the q8_0 build's fmin is past its own range.
//   8 comes off in the final division and in the merge (PV_PSCALE).
// Red (GGML_OPENCL_FA_PORT_RED): 14 (GB_V4_NIBBLE_SWAP) takes the high nibble for the low dims and the low for the high;
// 15 (GB_V4_SCALE_BLOCK) takes V's scale from the next block of the row. Each must FAIL every q8_0:q4_0 case.
// 16 (GB_V4_PSCALE128) restores q8_0's scale in P (p d 128, clamped above only): it must FAIL the large-V case
// (test-backend-ops v_amp, block maxima to 8,000) and pass the other q8_0:q4_0 cases. Either way of failing counts: a
// block with a negative maximum past 4,094 (d > 511.75) is clamped by the fmin, a finite error up to about half its
// value; one with a positive maximum past it (d < -511.75) gives -inf in P on a key with p > 65504 / (128 |d|).
#ifndef PORT_V4
#define PORT_V4 0
#endif
#if PORT_V4 && !PORT_KV8
#error "PORT_V4 is the q8_0 K build's: K q8_0, V q4_0"
#endif
#if PORT_V4
#define HB4 (DKQ / 32 * 18)   // q4_0: bytes a (key, kv head)
#define V4R(xb, y) __builtin_IB_subgroup_block_read_flat_transform_u8_k32(vb, vx + HB4 - 1, n_kv - 1, vp - 1, (int2)(vx + (xb), (y) + GB_PAD_KEYS_OFF))
#define V4X(b) (18 * (b) + (((b) & 1) ? 2 : 4))
#if (18 * 0 + 4) % 4 != 0 || (18 * 1 + 2) % 4 != 0 || (18 * 2 + 4) % 4 != 0 || (18 * 3 + 2) % 4 != 0 || (18 * 2) % 4 != 0
#error "PORT_V4: a V read off the 4-byte grid"
#endif
// the quant byte (of the block's 16) lane l of block b's read holds after the splice, and the dim (of the block's 32)
// lane l of chunk c holds
#define V4J(b, l) (((b) & 1) ? (l) : ((l) < 14 ? (l) + 2 : (l) - 14))
#define V4_ODIM(c, l) (16 * ((c) & 1) + V4J((c) / 2, (l)))
#define V4_BIAS 1032.0f
#ifdef GB_V4_PSCALE128
// the red case: 0225's first scale line, q8_0's (p d 128, clamped above only): past a block maximum of 4,094 a d > 0
// is clamped (a finite error) and a d < 0 leaves f16 as -inf once p > 65504 / (128 |d|)
#define V4_PSCALE 128.0f
#define V4_DS(d) fmin(V4_PSCALE * (d), 65504.0f)
#else
#define V4_PSCALE 8.0f        // P V runs on f16(p d 8): see above
#define V4_DS(d) clamp(V4_PSCALE * (d), -65504.0f, 65504.0f)
#endif
#define PV_PSCALE V4_PSCALE
#ifdef GB_V4_NIBBLE_SWAP
#define B16L(w) ((uint8)((((w) >> 4) & 0x000F000Fu) | 0x64006400u, (((w) >> 12) & 0x000F000Fu) | 0x64006400u))
#define B16H(w) ((uint8)(((w) & 0x000F000Fu) | 0x64006400u, (((w) >> 8) & 0x000F000Fu) | 0x64006400u))
#else
#define B16L(w) ((uint8)(((w) & 0x000F000Fu) | 0x64006400u, (((w) >> 8) & 0x000F000Fu) | 0x64006400u))
#define B16H(w) ((uint8)((((w) >> 4) & 0x000F000Fu) | 0x64006400u, (((w) >> 12) & 0x000F000Fu) | 0x64006400u))
#endif
#ifdef GB_V4_SCALE_BLOCK
#define V4B(b) (((b) + 1) % NB8)   // the red case: the scale of the next block
#else
#define V4B(b) (b)
#endif
#else
#define PV_PSCALE KV8_PSCALE  // the q8_0 build's P V scale (unused by the f16 build)
#endif

// Q to f16, unscaled, [head][row][DKQ]: a work-item per 8 values. q_nb1 is the op's
// query-row stride and q_nb2 its head stride, whatever the view (the model's Q is a
// permuted [D, Lq, Hq] with nb1 = Hq*D*4, nb2 = D*4).
kernel void kernel_flash_attn_port_q16(global const char * q, ulong q_offset, ulong q_nb1, ulong q_nb2,
                                       int n_q, int n_head, global half * dst) {
    const int c8 = get_global_id(0), row = get_global_id(1), head = get_global_id(2);
    if (c8 >= DKQ / 8 || row >= n_q || head >= n_head) return;
    const float8 x = vload8(c8, (global const float *)(q + q_offset + (ulong) head * q_nb2 + (ulong) row * q_nb1));
    vstore8(convert_half8(x), 0, dst + ((ulong) head * n_q + row) * DKQ + 8 * c8);
}

// What the op's bins are, a (tile, 16-key group): see "the indexed bias" at the top. A work-group is
// one sub-group; it has one tile and PORT_CLASS_GROUPS groups. A group that is not 16 whole keys is
// MIXED; rows past n_q are not asked. A run is asked to leave all QR rows inside the table, the
// rows past n_q too: the reader's block read of such a row (its result is dropped) stays in it.
#define PORT_CLASS_GROUPS 64
#define PORT_CLASS_PAD    (-1)
#define PORT_CLASS_MIXED  (-2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_flash_attn_port_class(
        global const int * bix, ulong bix_offset, ulong bix_nb1,
        int n_q, int n_kv, int n_bins, global int * desc, int desc_pitch) {
    const int lane = get_sub_group_local_id();
    const int g0 = (int) get_group_id(0) * PORT_CLASS_GROUPS, qt = (int) get_group_id(1);
    const int q0 = qt * QR;
    if (q0 >= n_q) return;
    const int g1 = min(g0 + PORT_CLASS_GROUPS, desc_pitch);
    for (int g = g0; g < g1; ++g) {
        int cls = PORT_CLASS_MIXED;
        if (g * 16 + 16 <= n_kv) {
            int b0 = 0, not_pad = 0, not_run = 0;
            _Pragma("unroll")
            for (int r = 0; r < QR; ++r) {
                const size_t row = (size_t) min(q0 + r, n_q - 1);
                const global int * ixr = (global const int *) ((global const char *) bix + bix_offset + row * bix_nb1);
                const int bin = as_int(intel_sub_group_block_read((global const uint *) (ixr + g * 16)));
                if (r == 0) b0 = sub_group_broadcast(bin, 0u);
#if defined(GB_BINS_ENDS_ONLY)     // the red case: the lanes between the ends are not asked
                const bool ask = q0 + r < n_q && (lane == 0 || lane == 15);
#elif defined(GB_CLASS_ROW0)       // the red case: the tile's other rows are not asked
                const bool ask = r == 0;
#else
                const bool ask = q0 + r < n_q;
#endif
                not_pad |= ask ? bin ^ (n_bins - 1) : 0;
                not_run |= ask ? bin ^ (b0 + r - lane) : 0;
            }
            if (!sub_group_any(not_pad != 0)) cls = PORT_CLASS_PAD;
            else if (b0 >= 15 && b0 + QR - 1 < n_bins && !sub_group_any(not_run != 0)) cls = b0;
        }
#ifdef GB_CLASS_TAIL_PAD        // the red case: a group that is not 16 whole keys taken as all pad
        else cls = PORT_CLASS_PAD;
#endif
        if (lane == 0) desc[(size_t) qt * desc_pitch + g] = cls;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_flash_attn_port(
        global const char * q, ulong q_offset, ulong q_nb1, ulong q_nb2,
        global const char * k, ulong k_offset, ulong k_nb1, ulong k_nb2,
        global const char * v, ulong v_offset, ulong v_nb1, ulong v_nb2,
        global char * dst, ulong o_offset, ulong o_nb1, ulong o_nb2,
        global const void * mask_void, ulong mask_offset, ulong mask_nb1,
        global const float * sink, ulong sink_offset,
        global const float * table, ulong table_offset, int n_bins,
        global const int * bix, ulong bix_offset, ulong bix_nb1,
        global const int * desc, int desc_pitch,
        global const int * kpos, ulong kpos_offset,
        global const int * qpos, ulong qpos_offset,
        global const char * cflag, ulong cflag_offset,
        global const char * rflag, ulong rflag_offset,
        int n_q, int n_kv, int n_head, int hkv, int qtw, int ngroups,
        int kv_lo, int kv_hi, int window, float scale_log2
#if PORT_SPLIT
        , int n_split, int split_blocks, global float * part
#endif
        )
{
    const int lane = get_sub_group_local_id();
    // z and g are the same in all 16 lanes of a sub-group, but an id read from the lane
    // payload is a varying value to the compiler: every index, branch and loop below would
    // then be SIMD-16 control flow, every scalar load a 16-lane gather of one address.
    // The broadcast of lane 0 makes them uniform (PORT_UNIFORM=0: the varying form, the A/B).
#if PORT_UNIFORM
    const int z    = sub_group_broadcast((int) get_global_id(2), 0u);
    const int g    = sub_group_broadcast((int) get_local_id(1), 0u);
#else
    const int z    = get_global_id(2);
    const int g    = get_local_id(1);
#endif
    const int qti  = z % qtw, unit = z / qtw;
#if PORT_SPLIT
    const int grp  = unit % ngroups, ksp = unit / ngroups;
    const int kvh  = ksp / n_split, sidx = ksp % n_split;
#else
    const int kvh  = unit / ngroups, grp = unit % ngroups;
#endif
    const int qt   = grp * qtw + qti;
    const int q0   = qt * QR;
    if (q0 >= n_q) return;
    const int head = kvh * (n_head / hkv) + g;

    // Q is the op's f32 Q (PORT_QF32) or the f16 scratch [head][row][D]; either way q_nb1 is
    // a row's stride and q_nb2 a head's. K/V are [D, Lk, Hk] with D fastest (nb1 a key row,
    // nb2 a kv head); the head slice is the base offset.
    const long qb = (long) (q + q_offset) + (long) head * (long) q_nb2;
#if PORT_KV8
    // the head's first byte, as an aligned surface base and a byte offset in its rows
    const long ka = (long) (k + k_offset) + (long) kvh * (long) k_nb2;
    const long va = (long) (v + v_offset) + (long) kvh * (long) v_nb2;
    const long kb = ka & ~63L, vb = va & ~63L;
    const int  kx = (int) (ka & 63L), vx = (int) (va & 63L);
#else
    const long kb = (long) (k + k_offset) + (long) kvh * (long) k_nb2;
    const long vb = (long) (v + v_offset) + (long) kvh * (long) v_nb2;
#endif
    const global int * kps = (global const int *)((global const char *) kpos + kpos_offset);
    const global int * qps = (global const int *)((global const char *) qpos + qpos_offset);
    const global char * cfl = (global const char *)(cflag + cflag_offset);
    const global char * rfl = (global const char *)(rflag + rflag_offset);
    const global half * mb = (global const half *)((global const char *) mask_void + mask_offset);
    const global float * tb = (global const float *)((global const char *) table + table_offset);
    const global char * ixb = (global const char *) bix + bix_offset;
    const global float * sk = (global const float *)((global const char *) sink + sink_offset);

    const int qp = (int) q_nb1, kp = (int) k_nb1, vp = (int) v_nb1;   // row pitches (bytes)
    const bool rg_lin = rfl[q0 / QR] != 0;
    const int nrow = min(QR, n_q - q0);

    // the tile's rows: position, table row and mask row (a row past n_q repeats the last one
    // and is never live), and the online softmax state with the sink as the initial (m, l)
    int    qpr[QR];
    size_t trow[QR], mrow[QR], irow[QR];
    float  m[QR], l[QR], padv[QR];
    _Pragma("unroll")
    for (int r = 0; r < QR; ++r) {
        const bool live = r < nrow;
        const int  row  = min(q0 + r, n_q - 1);
        qpr[r]  = qps[row];
        trow[r] = ((size_t) row * n_head + head) * n_bins;       // where the row has its bias values
        mrow[r] = (size_t) row * (mask_nb1 / sizeof(half));     // where the row has its mask
        irow[r] = (size_t) row * bix_nb1;                        // where the row has its keys' bins (bytes)
#ifdef GB_PAD_ZERO
        padv[r] = 0.f;                                           // the red case: the pad bin assumed zero
#else
        padv[r] = tb[trow[r] + n_bins - 1];                      // the row's pad bin: the bias of a key at or past the extent
#endif
        const float s2 = LOG2E * sk[(size_t) row * n_head + head];
#if PORT_SPLIT
        // split 0 carries the sink; the others start empty (the merge weighs them by their own m)
#ifdef GB_SPLIT_RED_SINKS
        const bool sinkhere = true;                              // the red case: the sink in every split
#else
        const bool sinkhere = sidx == 0;
#endif
        m[r] = live && sinkhere ? s2 : M_INIT;
        l[r] = (live && sinkhere && lane == 0) ? SINK_L : 0.f;
#else
        m[r] = live ? s2 : M_INIT;
        l[r] = (live && lane == 0) ? SINK_L : 0.f;
#endif
    }
    const int qmin = qpr[0], qmax = qpr[0] + nrow - 1;   // the tile's span when rg_lin

    float8 o[NC];
    _Pragma("unroll")
    for (int c = 0; c < NC; ++c) o[c] = (float8)(0.f);

#if PORT_QHOIST
    short8 qa[NC];
#if PORT_KV8
    // Q in the order K's codes come out of the dword reads (the K phase below): set s is
    // 16 dims of q8_0 block s / 2, lane h holds dim 32 (s / 2) + code, where
    //   an odd block (codes on dwords):         code = 16 (s & 1) + KV8_ORD(h)
    //   an even block (codes 2 bytes off them): the first set is codes 2..17 (2 + KV8_ORD(h)),
    //     the second codes 18..29 and, in its last dword, 0, 1, 30, 31 (the splice of the
    //     dwords the block starts and ends in)
    float nq[NB8][QR];     // -1152 x the sum of a row's Q over a block's 32 dims: the DPAS accumulator's start
    {
        const int ko = KV8_ORD(lane);
        const int e1 = ko < 12 ? 18 + ko : (ko < 14 ? ko - 12 : ko + 16);
        _Pragma("unroll")
        for (int c = 0; c < NC; ++c) {
            const int code = ((c / 2) & 1) ? 16 * (c & 1) + ko : ((c & 1) ? e1 : 2 + ko);
            float qv[QR];
            _Pragma("unroll")
            for (int r = 0; r < QR; ++r) {
                const global char * qrow = q + q_offset + (ulong) head * q_nb2 + (ulong) min(q0 + r, n_q - 1) * q_nb1;
                qv[r] = ((global const float *) qrow)[32 * (c / 2) + code];
            }
            qa[c] = as_short8(convert_half8((float8)(qv[0], qv[1], qv[2], qv[3], qv[4], qv[5], qv[6], qv[7])));
        }
        // the sums through the DPAS itself (b = sixteen 1.0h), so they are sums of the f16 Q
        _Pragma("unroll")
        for (int b = 0; b < NB8; ++b) {
            const float8 qs = DPAS(qa[2 * b + 1], KV8_ONES, DPAS(qa[2 * b], KV8_ONES, (float8)(0.f)));
            const float qsr[QR] = { qs.s0, qs.s1, qs.s2, qs.s3, qs.s4, qs.s5, qs.s6, qs.s7 };
            _Pragma("unroll")
            for (int r = 0; r < QR; ++r) nq[b][r] = -KV8_BIAS * sub_group_broadcast(qsr[r], 0u);
        }
    }
#elif PORT_QF32
    _Pragma("unroll")
    for (int c = 0; c < NC; ++c) {
        // lane = dim 16 c + lane, component = row: the a operand, as QREAD returns it
        float qv[QR];
        _Pragma("unroll")
        for (int r = 0; r < QR; ++r) {
            const global char * qrow = q + q_offset + (ulong) head * q_nb2 + (ulong) min(q0 + r, n_q - 1) * q_nb1;
            qv[r] = as_float(intel_sub_group_block_read((global const uint *) qrow + 16 * c));
        }
        qa[c] = as_short8(convert_half8((float8)(qv[0], qv[1], qv[2], qv[3], qv[4], qv[5], qv[6], qv[7])));
    }
#else
    _Pragma("unroll")
    for (int c = 0; c < NC; ++c) qa[c] = QREAD(c, q0);
#endif
#define QA(c) qa[c]
#else
#define QA(c) QREAD(c, q0)
#endif

#if PORT_SPLIT
    // this split's blocks of [kv_lo, kv_hi); a split past the call's blocks walks none
#ifdef GB_SPLIT_RED_SEAM
    const int s_lo = kv_lo + sidx * split_blocks * BK + (sidx > 0 ? BK : 0);   // the red case: a seam block lost
#else
    const int s_lo = kv_lo + sidx * split_blocks * BK;
#endif
#ifdef GB_SPLIT_RED_TAIL_CLIP1
    // the red case: the last split's walk ends one block short (its tail's keys never attended)
    const int s_hi = min(kv_hi, kv_lo + (sidx + 1) * split_blocks * BK) - (sidx == n_split - 1 ? BK : 0);
#else
    const int s_hi = min(kv_hi, kv_lo + (sidx + 1) * split_blocks * BK);
#endif
#ifdef GB_SPLIT_RED_SEAM_DUP1
    // the red case: one block before the seam, only its last key live (that key counted by both splits)
    for (int t0 = s_lo - (sidx > 0 ? BK : 0); t0 < s_hi; t0 += BK) {
#else
    for (int t0 = s_lo; t0 < s_hi; t0 += BK) {
#endif
#else
    for (int t0 = kv_lo; t0 < kv_hi; t0 += BK) {
#endif
        // ---- the block's two key groups: class, first position, dead or not ----
        bool glin[NKB], gdead[NKB];
        int  gk0[NKB];
        bool skip = true;
        _Pragma("unroll")
        for (int gb = 0; gb < NKB; ++gb) {
            const int  kg  = t0 + gb * 16;
            const bool in  = kg < n_kv;
            const int  kgc = min(kg, n_kv - 1);
            const int  cf  = in ? (int) cfl[kgc >> 4] : 2;
            const int  k0  = kps[kgc];
            const int  cnt = min(16, n_kv - kg);
            bool dead = cf == 2;
            if (cf == 1 && rg_lin) {
                // every key in the future of the last row, or behind the window of the first
                dead = k0 > qmax || (window > 0 && qmin - (k0 + cnt - 1) >= window);
            }
            glin[gb]  = cf == 1 && rg_lin;
            gdead[gb] = dead;
            gk0[gb]   = k0;
            skip = skip && dead;
        }
#ifndef GB_NO_SKIP
        if (skip) continue;
#endif
        // what the two groups' bins are (no class: the rows below ask it themselves); a dead group's bias is not read
        int gcls[NKB] = { PORT_CLASS_MIXED, PORT_CLASS_MIXED };
        if (desc_pitch > 0) {
            const int2 dc = vload2(0, desc + (size_t) qt * desc_pitch + (t0 >> 4));
            gcls[0] = gdead[0] ? PORT_CLASS_PAD : dc.s0;
            gcls[1] = gdead[1] ? PORT_CLASS_PAD : dc.s1;
        }

        // ---- S = Q K^T: lane = key, component = row ----
        float8 s[NKB];
#if PORT_KV8
        _Pragma("unroll")
        for (int gb = 0; gb < NKB; ++gb) {
            // the 16 key rows of the group, 34 dwords a row: W0..7, W8..15, W16..23, W24..31, W26..33
            const int y = t0 + gb * 16;
            const uint8 r0 = K8W(0, y), r1 = K8W(8, y), r2 = K8W(16, y), r3 = K8W(24, y), r4 = K8W(26, y);
            // block b: bytes 34 b, 34 b + 1 the scale, then 32 codes. Blocks 0 and 2 start on a
            // dword (0, 17): the scale is its low short, codes 0, 1 its high short, codes 30, 31
            // the low short of the dword 8 on, whose high short is the next block's scale
            const float kd[NB8] = { (float) as_half((ushort) r0.s0), (float) as_half((ushort) (r1.s0 >> 16)),
                                    (float) as_half((ushort) r2.s1), (float) as_half((ushort) (r3.s1 >> 16)) };
            const uint x0 = (r0.s0 >> 16) | (r1.s0 << 16), x2 = (r2.s1 >> 16) | (r3.s1 << 16);
            const uint4 ks[NC] = {
                r0.s1234, (uint4)(r0.s567, x0),
                r1.s1234, (uint4)(r1.s567, r2.s0),
                r2.s2345, (uint4)(r2.s67, r3.s0, x2),
                r4.s0123, r4.s4567 };
            float8 acc = (float8)(0.f);
            _Pragma("unroll")
            for (int b = 0; b < NB8; ++b) {
                // sum over the block's 32 dims of q (1152 + code), from -1152 sum q: sum q code
                float8 t = (float8)(nq[b][0], nq[b][1], nq[b][2], nq[b][3], nq[b][4], nq[b][5], nq[b][6], nq[b][7]);
                t = DPAS(qa[2 * b], as_int8(B16(ks[2 * b])), t);
                t = DPAS(qa[2 * b + 1], as_int8(B16(ks[2 * b + 1])), t);
#ifdef GB_KV8_K_SCALE2
                acc += t * (kd[b] * kd[b]);      // the red case: the scale applied twice
#else
                acc += t * kd[b];
#endif
            }
            s[gb] = acc;
        }
#else
        _Pragma("unroll")
        for (int gb = 0; gb < NKB; ++gb) s[gb] = (float8)(0.f);
        _Pragma("unroll")
        for (int c = 0; c < NC; ++c) {
            const short8 a = QA(c);
            s[0] = DPAS(a, KREAD(c, t0), s[0]);
            s[1] = DPAS(a, KREAD(c, t0 + 16), s[1]);
        }
#endif

        // ---- score -> per-row components: validity, mask, bias, in one pass ----
        float sc[NKB][QR];
        _Pragma("unroll")
        for (int gb = 0; gb < NKB; ++gb) {
            const int  kg   = t0 + gb * 16;
            const int  kk   = min(kg + lane, n_kv - 1);
            bool live = kg + lane < n_kv && !gdead[gb];
#if PORT_SPLIT && defined(GB_SPLIT_RED_SEAM_LOSE1)
            live = live && !(sidx > 0 && kg + lane == s_lo);          // the red case: the seam's first key lost
#endif
#if PORT_SPLIT && defined(GB_SPLIT_RED_SEAM_DUP1)
            live = live && !(sidx > 0 && t0 < s_lo && kg + lane != s_lo - 1);   // the extra block: its last key only
#endif
            const int  kpl  = kps[kk];
#if !defined(GB_NO_BIAS) && !defined(GB_BINS_FROM_POS)
            // the rows' bias, a lane its key's: the group's class decides how the table is read
            float bvs[QR];
            if (gcls[gb] == PORT_CLASS_PAD) {
                _Pragma("unroll")
                for (int r = 0; r < QR; ++r) bvs[r] = padv[r];
            } else if (gcls[gb] >= 0) {
                _Pragma("unroll")
                for (int r = 0; r < QR; ++r) {
                    const float tv = as_float(intel_sub_group_block_read(
                        (global const uint *) (tb + trow[r] + (gcls[gb] + r - 15))));
                    bvs[r] = intel_sub_group_shuffle(tv, (uint) (15 - lane));
#ifdef GB_PAD_ZERO
                    if (gcls[gb] + r - lane == n_bins - 1) bvs[r] = 0.f;   // the red case: the pad bin assumed zero
#endif
                }
            } else {
                _Pragma("unroll")
                for (int r = 0; r < QR; ++r) {
                    // the keys' bins are the op's (src[7]), one block read a row where the group is
                    // whole; what they are decides the table's read. All 16 the pad bin: the row's pad
                    // value, read once a tile. Falling by one from b0: one block read, lane j takes
                    // lane 15-j's value. Anything else: a read a key.
                    const global int * ixr = (global const int *) (ixb + irow[r]);
                    int bin;
                    if (kg + 16 <= n_kv) bin = as_int(intel_sub_group_block_read((global const uint *) (ixr + kg)));
                    else                 bin = ixr[kk];
                    const int b0 = sub_group_broadcast(bin, 0u);
#ifdef GB_BINS_ENDS_ONLY      // the red case: the lanes between the ends are not asked
                    const int  b15 = sub_group_broadcast(bin, 15u);
                    const bool gpad = b0 == n_bins - 1 && b15 == n_bins - 1;
                    const bool grun = b0 >= 15 && b0 < n_bins && b15 == b0 - 15;
#else
                    const bool gpad = sub_group_all(bin == n_bins - 1);
                    const bool grun = b0 >= 15 && b0 < n_bins && sub_group_all(bin == b0 - lane);
#endif
                    if (gpad) {
                        bvs[r] = padv[r];
                    } else if (grun) {
                        const float tv = as_float(intel_sub_group_block_read(
                            (global const uint *) (tb + trow[r] + (b0 - 15))));
                        bvs[r] = intel_sub_group_shuffle(tv, (uint) (15 - lane));
                    } else {
                        bvs[r] = bin >= 0 && bin < n_bins ? tb[trow[r] + bin] : 0.f;
                    }
#ifdef GB_PAD_ZERO
                    if (bin == n_bins - 1) bvs[r] = 0.f;                 // the red case: the pad bin assumed zero
#endif
                }
            }
#ifdef GB_BINS_GROUP_FROM_POS // the red case: a pad or run group's bins derived from the positions
            if (gcls[gb] != PORT_CLASS_MIXED) {
                _Pragma("unroll")
                for (int r = 0; r < QR; ++r) bvs[r] = tb[trow[r] + (qpr[r] < kpl ? n_bins - 1 : min(qpr[r] - kpl, n_bins - 1))];
            }
#endif
#endif
            const float sv8[QR] = { s[gb].s0, s[gb].s1, s[gb].s2, s[gb].s3, s[gb].s4, s[gb].s5, s[gb].s6, s[gb].s7 };
            _Pragma("unroll")
            for (int r = 0; r < QR; ++r) {
                const int  d   = qpr[r] - kpl;
                bool  vis;
                float mv = 0.f;
                if (glin[gb]) {
                    vis = r < nrow && live && d >= 0 && (window == 0 || d < window);
                } else {
                    // the general path: the mask decides (empty cells, other sequences, a seam).
                    // -inf (by its bits: the build is finite-math) and the f16 lowest hide a cell,
                    // any other value is added to the score (natural-log units, like the bias)
                    const ushort mu = as_ushort(mb[mrow[r] + kk]);
                    const bool hidden = (mu & 0x7C00) == 0x7C00 || mu == 0xFBFF;
                    mv  = hidden ? 0.f : (float) as_half(mu);
                    vis = r < nrow && live && !hidden;
                }
                float bv = 0.f;
#ifndef GB_NO_BIAS    // the timing probe: no table read at all (the answers are wrong)
#ifndef GB_BINS_FROM_POS
                bv = bvs[r];
#else
                if (glin[gb]) {
                    // the run: this row's distance to the group's first key is d0 (lane-uniform),
                    // lane j's is d0 - j. With d0 in [15, n_bins-1] the 16 bins d0-15 .. d0 are one
                    // block read and lane j takes lane 15-j's value; a group wholly at or past the
                    // pad bin takes the row's pad value, read once a tile (zero in the model's
                    // unfolded table, but the kernel does not assume it); otherwise a clamped read a key.
                    const int d0 = qpr[r] - gk0[gb];
                    if (d0 - 15 < n_bins - 1) {
                        if (d0 >= 15 && d0 <= n_bins - 1) {
                            const float tv = as_float(intel_sub_group_block_read(
                                (global const uint *) (tb + trow[r] + (d0 - 15))));
                            bv = intel_sub_group_shuffle(tv, (uint) (15 - lane));
                        } else {
                            const int bin = d < 0 ? n_bins - 1 : (d < n_bins - 1 ? d : n_bins - 1);
                            bv = tb[trow[r] + bin];
                        }
                    } else {
                        bv = padv[r];      // the whole group at or past the extent: the pad bin's value
                    }
                } else {
                    const int bin = d < 0 ? n_bins - 1 : (d < n_bins - 1 ? d : n_bins - 1);
                    bv = tb[trow[r] + bin];
                }
#endif
#endif
                sc[gb][r] = vis ? sv8[r] * scale_log2 + LOG2E * (mv + bv) : M_INIT;
            }
        }

        // ---- the online softmax: the rows' block maxima, alpha, l ----
        float alpha[QR];
        _Pragma("unroll")
        for (int r = 0; r < QR; ++r) {
            const float mx = sub_group_reduce_max(fmax(sc[0][r], sc[1][r]));
            const float mn = fmax(m[r], mx);
            alpha[r] = native_exp2(m[r] - mn);
            m[r] = mn;
            l[r] *= alpha[r];
        }

        // ---- p = exp2(s - m) <= 1, f16 a lane, l the lane's partial sum ----
#if PORT_KV8
        float pf[NKB][QR];      // the f16 p as floats: P V scales them a q8_0 block
        _Pragma("unroll")
        for (int gb = 0; gb < NKB; ++gb) {
            _Pragma("unroll")
            for (int r = 0; r < QR; ++r) {
                const half ph = (half)(sc[gb][r] > 0.5f * M_INIT ? native_exp2(sc[gb][r] - m[r]) : 0.f);
                pf[gb][r] = (float) ph;
                l[r] += pf[gb][r];
            }
        }
#else
        short8 pa[NKB];
        _Pragma("unroll")
        for (int gb = 0; gb < NKB; ++gb) {
            half ph[QR];
            _Pragma("unroll")
            for (int r = 0; r < QR; ++r) {
                ph[r] = (half)(sc[gb][r] > 0.5f * M_INIT ? native_exp2(sc[gb][r] - m[r]) : 0.f);
                l[r] += (float) ph[r];
            }
            pa[gb] = as_short8((half8)(ph[0], ph[1], ph[2], ph[3], ph[4], ph[5], ph[6], ph[7]));
        }
#endif

        // ---- O = O alpha + P V, lane = dim, components = rows ----
        const float8 av = (float8)(alpha[0], alpha[1], alpha[2], alpha[3], alpha[4], alpha[5], alpha[6], alpha[7]);
#if PORT_V4
        // O += sum over keys of p d (nibble - 8): the q8_0 build's P V with a q4_0 V (see PORT_V4 above)
        const int vord = lane < 8 ? 2 * lane : 2 * lane - 15;
        float ps[NKB][QR];
        _Pragma("unroll")
        for (int gb = 0; gb < NKB; ++gb) {
            _Pragma("unroll")
            for (int r = 0; r < QR; ++r) ps[gb][r] = intel_sub_group_shuffle(pf[gb][r], (uint) vord);
        }
        _Pragma("unroll")
        for (int b = 0; b < NB8; ++b) {
            short8 pe[NKB];
            _Pragma("unroll")
            for (int gb = 0; gb < NKB; ++gb) {
                // the scale of this lane's key: a row past n_kv repeats the last one (its p is 0)
                const int kr = min(t0 + gb * 16 + vord + GB_PAD_KEYS_OFF, n_kv - 1);
                const float ds = V4_DS(vload_half(0, (global const half *)(v + v_offset + (ulong) kvh * v_nb2 +
                                                                          (ulong) kr * v_nb1 + 18 * V4B(b))));
                half eh[QR];
                _Pragma("unroll")
                for (int r = 0; r < QR; ++r) eh[r] = (half)(ps[gb][r] * ds);
                pe[gb] = as_short8((half8)(eh[0], eh[1], eh[2], eh[3], eh[4], eh[5], eh[6], eh[7]));
            }
            const float8 ns = DPAS(pe[1], KV8_ONES, DPAS(pe[0], KV8_ONES, (float8)(0.f))) * -V4_BIAS;
            uint8 vr = V4R(V4X(b), t0);          // 4 dwords a lane: the first key group, then the second
            if ((b & 1) == 0) {
                // an even block: lanes 14, 15 read the next block's scale; they take the block's quant bytes 0, 1 from
                // lanes 2, 3 of a read at the block's first byte
                const uint8 v0 = V4R(18 * b, t0);
                const uint vsrc = (uint) (lane >= 14 ? lane - 12 : lane);
                const int  vfix = lane >= 14;
                vr = (uint8)(vfix ? intel_sub_group_shuffle(v0.s0, vsrc) : vr.s0, vfix ? intel_sub_group_shuffle(v0.s1, vsrc) : vr.s1,
                             vfix ? intel_sub_group_shuffle(v0.s2, vsrc) : vr.s2, vfix ? intel_sub_group_shuffle(v0.s3, vsrc) : vr.s3,
                             vfix ? intel_sub_group_shuffle(v0.s4, vsrc) : vr.s4, vfix ? intel_sub_group_shuffle(v0.s5, vsrc) : vr.s5,
                             vfix ? intel_sub_group_shuffle(v0.s6, vsrc) : vr.s6, vfix ? intel_sub_group_shuffle(v0.s7, vsrc) : vr.s7);
            }
            float8 acc = o[2 * b] * av + ns;     // the low nibbles: dims 32 b + j
            acc = DPAS(pe[0], as_int8(B16L(vr.lo)), acc);
            acc = DPAS(pe[1], as_int8(B16L(vr.hi)), acc);
            o[2 * b] = acc;
            acc = o[2 * b + 1] * av + ns;        // the high nibbles: dims 32 b + 16 + j
            acc = DPAS(pe[0], as_int8(B16H(vr.lo)), acc);
            acc = DPAS(pe[1], as_int8(B16H(vr.hi)), acc);
            o[2 * b + 1] = acc;
        }
#elif PORT_KV8
        // O += sum over keys of p d code. The scale d of (key, q8_0 block) stands under the sum
        // over keys, so it goes into the a operand, which has the key in its lane: pe =
        // f16(p d 128), a block's own P. 128 keeps p d in f16's range for every |v| an f16
        // cache could hold (d < 512), and comes off in the final division. The b operand is
        // then V's codes alone, as B16 gives them (1152 + code, a group's even keys then its
        // odd ones): P's lanes and the scales take that key order, and the accumulator starts
        // 1152 sum pe lower (the sum by the DPAS itself, on sixteen 1.0h).
        const int vord = lane < 8 ? 2 * lane : 2 * lane - 15;
        float ps[NKB][QR];
        _Pragma("unroll")
        for (int gb = 0; gb < NKB; ++gb) {
            _Pragma("unroll")
            for (int r = 0; r < QR; ++r) ps[gb][r] = intel_sub_group_shuffle(pf[gb][r], (uint) vord);
        }
        _Pragma("unroll")
        for (int b = 0; b < NB8; ++b) {
            short8 pe[NKB];
            _Pragma("unroll")
            for (int gb = 0; gb < NKB; ++gb) {
                // the scale of this lane's key: a row past n_kv repeats the last one (its p is 0)
                const int kr = min(t0 + gb * 16 + vord + GB_PAD_KEYS_OFF, n_kv - 1);
                const float ds = fmin(KV8_PSCALE * vload_half(0, (global const half *)(v + v_offset + (ulong) kvh * v_nb2 +
                                                                                       (ulong) kr * v_nb1 + 34 * V8B(b))), 65504.0f);
                half eh[QR];
                _Pragma("unroll")
                for (int r = 0; r < QR; ++r) eh[r] = (half)(ps[gb][r] * ds);
                pe[gb] = as_short8((half8)(eh[0], eh[1], eh[2], eh[3], eh[4], eh[5], eh[6], eh[7]));
            }
            const float8 ns = DPAS(pe[1], KV8_ONES, DPAS(pe[0], KV8_ONES, (float8)(0.f))) * -KV8_BIAS;
            _Pragma("unroll")
            for (int c = 2 * b; c < 2 * b + 2; ++c) {
                uint8 vr = V8R(V8X(c), t0);      // 4 dwords a lane: the first key group, then the second
                if ((c & 3) == 1) {
                    // an even block's second read: lanes 14, 15 are the next block's scale. They
                    // take the block's codes 0, 1: lanes 2, 3 of a read at the block's first byte
                    const uint8 v0 = V8R(34 * (c / 2), t0);
                    const uint vsrc = (uint) (lane >= 14 ? lane - 12 : lane);
                    const int  vfix = lane >= 14;
                    vr = (uint8)(vfix ? intel_sub_group_shuffle(v0.s0, vsrc) : vr.s0, vfix ? intel_sub_group_shuffle(v0.s1, vsrc) : vr.s1,
                                 vfix ? intel_sub_group_shuffle(v0.s2, vsrc) : vr.s2, vfix ? intel_sub_group_shuffle(v0.s3, vsrc) : vr.s3,
                                 vfix ? intel_sub_group_shuffle(v0.s4, vsrc) : vr.s4, vfix ? intel_sub_group_shuffle(v0.s5, vsrc) : vr.s5,
                                 vfix ? intel_sub_group_shuffle(v0.s6, vsrc) : vr.s6, vfix ? intel_sub_group_shuffle(v0.s7, vsrc) : vr.s7);
                }
                float8 acc = o[c] * av + ns;
                acc = DPAS(pe[0], as_int8(B16(vr.lo)), acc);
                acc = DPAS(pe[1], as_int8(B16(vr.hi)), acc);
                o[c] = acc;
            }
        }
#else
        _Pragma("unroll")
        for (int c = 0; c < NC; ++c) {
            float8 acc = o[c] * av;
            _Pragma("unroll")
            for (int gb = 0; gb < NKB; ++gb) acc = DPAS(pa[gb], VREAD(c, t0 + gb * 16), acc);
            o[c] = acc;
        }
#endif
    }

#if PORT_SPLIT
    // ---- the split's state, not the output: O as the sub-group holds it, then the rows' m (lanes
    // 0..7) and their reduced l (lanes 8..15); the merge kernel below divides ----
    global float * st = part + ((size_t) (sidx * n_head + head) * (size_t) ((n_q + QR - 1) / QR) + (size_t) qt) * SPLIT_STATE;
    _Pragma("unroll")
    for (int c = 0; c < NC; ++c) intel_sub_group_block_write8((global uint *) (st + c * QR * 16), as_uint8(o[c]));
    float mlv = 0.f;
    _Pragma("unroll")
    for (int r = 0; r < QR; ++r) {
        const float lv = sub_group_reduce_add(l[r]);
        mlv = lane == r ? m[r] : (lane == QR + r ? lv : mlv);
    }
    st[NC * QR * 16 + lane] = mlv;
}

// 0223: the merge of a split call's states, one sub-group a (head, 8-row tile): M = max m_s,
// w_s = exp2(m_s - M), O = sum w_s O_s, l = sum w_s l_s, out = O / l (x 1/128 for q8_0) into the
// op's dst [D, n_head, n_q] at head * o_nb1 + row * o_nb2. The sink is in split 0's state already.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_flash_attn_port_merge(global const float * part, global char * dst, ulong o_offset, ulong o_nb1, ulong o_nb2,
                                         int n_q, int n_head, int n_split)
{
    const int lane = get_sub_group_local_id();
    const int head = sub_group_broadcast((int) get_global_id(1), 0u);
    const int qt   = sub_group_broadcast((int) get_global_id(2), 0u);
    const int ntiles = (n_q + QR - 1) / QR;
    if (head >= n_head || qt >= ntiles) return;
    const int q0 = qt * QR, nrow = min(QR, n_q - q0);
    const size_t sstride = (size_t) n_head * (size_t) ntiles * SPLIT_STATE;    // one split's states
    global const float * st0 = part + ((size_t) head * (size_t) ntiles + (size_t) qt) * SPLIT_STATE;

    float mx[QR];
    _Pragma("unroll")
    for (int r = 0; r < QR; ++r) mx[r] = M_INIT;
    for (int s = 0; s < n_split; ++s) {
        const float ml = st0[(size_t) s * sstride + NC * QR * 16 + lane];
        _Pragma("unroll")
        for (int r = 0; r < QR; ++r) mx[r] = fmax(mx[r], sub_group_broadcast(ml, (uint) r));
    }

    float  ls[QR];
    float8 o[NC];
    _Pragma("unroll")
    for (int r = 0; r < QR; ++r) ls[r] = 0.f;
    _Pragma("unroll")
    for (int c = 0; c < NC; ++c) o[c] = (float8)(0.f);
    for (int s = 0; s < n_split; ++s) {
#ifdef GB_SPLIT_RED_DROP1
        if (s == 1) continue;                    // the red case: split 1's state dropped
#endif
        global const float * st = st0 + (size_t) s * sstride;
        const float ml = st[NC * QR * 16 + lane];
        float w[QR];
        _Pragma("unroll")
        for (int r = 0; r < QR; ++r) {
            const float ms = sub_group_broadcast(ml, (uint) r), lv = sub_group_broadcast(ml, (uint) (QR + r));
#ifdef GB_SPLIT_RED_NOMAX
            w[r] = 1.f;                          // the red case: the states added without their maxima
#else
            w[r] = ms > 0.5f * M_INIT ? native_exp2(ms - mx[r]) : 0.f;
#endif
            ls[r] += w[r] * lv;
        }
        const float8 wv = (float8)(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
        _Pragma("unroll")
        for (int c = 0; c < NC; ++c) o[c] += wv * as_float8(intel_sub_group_block_read8((global const uint *) (st + c * QR * 16)));
    }
    float inv[QR];
    _Pragma("unroll")
    for (int r = 0; r < QR; ++r) {
#if PORT_KV8
        inv[r] = ls[r] > 0.f ? (1.f / PV_PSCALE) / ls[r] : 0.f;   // the states' O holds PV_PSCALE x the sum: it comes off here
#else
        inv[r] = ls[r] > 0.f ? 1.f / ls[r] : 0.f;
#endif
    }
    _Pragma("unroll")
    for (int c = 0; c < NC; ++c) {
        const float ov[QR] = { o[c].s0, o[c].s1, o[c].s2, o[c].s3, o[c].s4, o[c].s5, o[c].s6, o[c].s7 };
        _Pragma("unroll")
        for (int r = 0; r < QR; ++r) {
            if (r >= nrow) continue;
            global float * orow = (global float *)(dst + o_offset + (size_t) head * o_nb1 + (size_t) (q0 + r) * o_nb2);
#if PORT_V4
            orow[32 * (c / 2) + V4_ODIM(c, lane)] = ov[r] * inv[r];
#elif PORT_KV8
            orow[32 * (c / 2) + KV8_ODIM(c, lane)] = ov[r] * inv[r];
#else
            orow[c * 16 + lane] = ov[r] * inv[r];
#endif
        }
    }
}
#else
    // ---- the reduction once, the store ----
    float inv[QR];
    _Pragma("unroll")
    for (int r = 0; r < QR; ++r) {
        const float lv = sub_group_reduce_add(l[r]);
#if PORT_KV8
        inv[r] = lv > 0.f ? (1.f / PV_PSCALE) / lv : 0.f;    // O holds 128 x the sum (a q4_0 V: 8 x; the P V phase)
#else
        inv[r] = lv > 0.f ? 1.f / lv : 0.f;
#endif
    }
    _Pragma("unroll")
    for (int c = 0; c < NC; ++c) {
        const float ov[QR] = { o[c].s0, o[c].s1, o[c].s2, o[c].s3, o[c].s4, o[c].s5, o[c].s6, o[c].s7 };
        _Pragma("unroll")
        for (int r = 0; r < QR; ++r) {
            if (r >= nrow) continue;
            // the op's dst is [D, n_head, n_q]: o_nb1 is a head's stride, o_nb2 a query row's
            global float * orow = (global float *)(dst + o_offset + (size_t)head * o_nb1 + (size_t)(q0 + r) * o_nb2);
#if PORT_V4
            orow[32 * (c / 2) + V4_ODIM(c, lane)] = ov[r] * inv[r];
#elif PORT_KV8
            orow[32 * (c / 2) + KV8_ODIM(c, lane)] = ov[r] * inv[r];
#else
            orow[c * 16 + lane] = ov[r] * inv[r];
#endif
        }
    }
}
#endif
