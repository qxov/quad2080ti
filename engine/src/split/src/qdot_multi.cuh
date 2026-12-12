// The decode dots with the weight side lifted out of the row loop (moe.cuh's job_rows / unit_dot).
//
// One dot reads a weight block (its codes, its scales, its grid lookups and its sign expansion) and one q8_1 activation
// block. Over the window's rows the weight side is the same: called once a row, the engine fetches and decodes a weight
// block T times and only its products differ, which is what makes the MoE kernels cost their whole margin per window
// row (tools/moe_gemv_bench.cu: gate|up IQ2_S 98.6 GB/s at one row, 41.3 GB/s at four, where the same layout read
// plainly still runs at 535 GB/s).
//
// The structs below do the upstream dot's integer work exactly as src/qdot.cuh has it and hold its results in
// registers, then put each row's activation words against them, into that row's own accumulator. The order of the terms
// is unchanged - weight block by weight block, row by row - so every row's answer is the same bits the single-row dot
// gives (tools/qdot_multi_test.cu checks it).
//
// The i-quant dots here are the CUDA ones: a HIP build decodes the three i-quants through iqdot_hip.cuh's own integer
// work, so it keeps the per-row dots (multi_of<type> below is false there).
#pragma once

#include "qdot.cuh"

// (like dense.cuh and moe.cuh this file is included by kernels.cu inside fnx's anonymous namespace: qtraits and vdr_of
//  are found there)
namespace {

// ---------------------------------------------------------------- IQ2_S
// the grid lookups and the sign expansion once: 8 sign-expanded words, the block's two 4-bit scales, its own scale
struct mq2s {
    int gl[4], gh[4];       // the four l0 pairs, sign-expanded
    int ls0, ls1;
    float wh;
    int i2;                 // iqs / 2: the q8_1 block this lane owns

    __device__ __forceinline__ void load(const void* vbq, int kbx, int iqs, const uint32_t* smtab = nullptr) {
        const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;

        const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
        const uint8_t* qs = (const uint8_t*) &qs_packed;

        const int qh = bq2->qh[iqs / 2];

        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;

        ls0 = bq2->scales[iqs / 2] & 0x0F;
        ls1 = bq2->scales[iqs / 2] >> 4;
        wh = __half2float(bq2->d);
        i2 = iqs / 2;

#pragma unroll
        for (int l0 = 0, i = 0; l0 < 8; l0 += 2, ++i) {
            const int* grid_pos = (const int*) (iq2s_grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));

            const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);

            gl[i] = __vsub4(grid_pos[0] ^ signs0, signs0);
            gh[i] = __vsub4(grid_pos[1] ^ signs1, signs1);
        }
    }

    // rows(j) is the j-th row's q8_1 block base: tmp[j] += that row's dot with the held weight, for the MC rows from j0
    template <int MC, class Rows>
    __device__ __forceinline__ void add(Rows rows, int j0, int n, float* tmp) const {
#pragma unroll
        for (int j = j0; j < j0 + MC; ++j) {
            if (j >= n) break;
            const block_q8_1* bq8_1 = rows(j);

            int sumi0 = 0, sumi1 = 0;
#pragma unroll
            for (int l0 = 0, i = 0; l0 < 8; l0 += 2, ++i) {
                const int u0 = get_int_b4(bq8_1[i2].qs, l0 + 0);
                const int u1 = get_int_b4(bq8_1[i2].qs, l0 + 1);

                if (l0 < 4) {
                    sumi0 = qd_dp4a(gl[i], u0, sumi0);
                    sumi0 = qd_dp4a(gh[i], u1, sumi0);
                } else {
                    sumi1 = qd_dp4a(gl[i], u0, sumi1);
                    sumi1 = qd_dp4a(gh[i], u1, sumi1);
                }
            }
            const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
            tmp[j] += wh * __low2float(bq8_1[i2].ds) * sumi;
        }
    }
};

// ---------------------------------------------------------------- IQ3_XXS
struct mq3xxs {
    int gl[4], gh[4];
    int ls;
    float wh;
    int i2;

    __device__ __forceinline__ void load(const void* vbq, int kbx, int iqs, const uint32_t* smtab = nullptr) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;

        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = (const uint8_t*) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);

        ls = aux32 >> 28;
        wh = __half2float(bq3->d);
        i2 = iqs / 2;

#pragma unroll
        for (int l0 = 0, i = 0; l0 < 8; l0 += 2, ++i) {
            const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));

            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            gl[i] = __vsub4(grid_pos.x ^ signs0, signs0);

            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            gh[i] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
    }

    template <int MC, class Rows>
    __device__ __forceinline__ void add(Rows rows, int j0, int n, float* tmp) const {
#pragma unroll
        for (int j = j0; j < j0 + MC; ++j) {
            if (j >= n) break;
            const block_q8_1* bq8_1 = rows(j);

            int sumi = 0;
#pragma unroll
            for (int l0 = 0, i = 0; l0 < 8; l0 += 2, ++i) {
                const int u0 = get_int_b4(bq8_1[i2].qs, l0 + 0);
                const int u1 = get_int_b4(bq8_1[i2].qs, l0 + 1);

                sumi = qd_dp4a(gl[i], u0, sumi);
                sumi = qd_dp4a(gh[i], u1, sumi);
            }
            sumi = (ls * sumi + sumi / 2) / 2;
            tmp[j] += wh * __low2float(bq8_1[i2].ds) * sumi;
        }
    }
};

// ---------------------------------------------------------------- IQ3_S
struct mq3s {
    int gl[4], gh[4];
    int sc;                 // 1 + 2 * the block's 4-bit scale
    float wh;
    int i2;

    __device__ __forceinline__ void load(const void* vbq, int kbx, int iqs, const uint32_t* smtab = nullptr) {
        const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;

        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* qs = (const uint8_t*) &qs_packed;

        const int qh = bq3->qh[iqs / 2];

        const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;

        sc = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        wh = __half2float(bq3->d);
        i2 = iqs / 2;

#pragma unroll
        for (int l0 = 0, i = 0; l0 < 8; l0 += 2, ++i) {
            const uint32_t* tab = smtab ? smtab : iq3s_grid;
            const int2 grid_pos = make_int2(tab[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                            tab[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);

            const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);

            gl[i] = __vsub4(grid_pos.x ^ signs0, signs0);
            gh[i] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
    }

    template <int MC, class Rows>
    __device__ __forceinline__ void add(Rows rows, int j0, int n, float* tmp) const {
#pragma unroll
        for (int j = j0; j < j0 + MC; ++j) {
            if (j >= n) break;
            const block_q8_1* bq8_1 = rows(j);

            int sumi = 0;
#pragma unroll
            for (int l0 = 0, i = 0; l0 < 8; l0 += 2, ++i) {
                const int u0 = get_int_b4(bq8_1[i2].qs, l0 + 0);
                const int u1 = get_int_b4(bq8_1[i2].qs, l0 + 1);

                sumi = qd_dp4a(gl[i], u0, sumi);
                sumi = qd_dp4a(gh[i], u1, sumi);
            }
            sumi *= sc;
            tmp[j] += wh * __low2float(bq8_1[i2].ds) * sumi;
        }
    }
};

// ---------------------------------------------------------------- IQ4_NL (4-bit indices into the kvalues table)
struct mq4nl {
    int v[2][2];            // get_int_from_table_16's x and y, per l
    float wh;
    int iqs;

    __device__ __forceinline__ void load(const void* vbq, int kbx, int iqs_, const uint32_t* smtab = nullptr) {
        const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;

        wh = __half2float(bq4->d);
        iqs = iqs_;
#pragma unroll
        for (int l = 0; l < VDR_IQ4_NL; ++l) {
            const int aux_q4 = get_int_b2(bq4->qs, iqs + l);
            const int2 t = get_int_from_table_16(aux_q4, kvalues_iq4nl);
            v[l][0] = t.x;
            v[l][1] = t.y;
        }
    }

    // the row's q8_1 block is used as the upstream dot uses it: the iqs offset indexes its qs words directly
    template <int MC, class Rows>
    __device__ __forceinline__ void add(Rows rows, int j0, int n, float* tmp) const {
#pragma unroll
        for (int j = j0; j < j0 + MC; ++j) {
            if (j >= n) break;
            const block_q8_1* bq8_1 = rows(j);
            const int* q8 = (const int*) bq8_1->qs + iqs;

            int sumi = 0;
#pragma unroll
            for (int l = 0; l < VDR_IQ4_NL; ++l) {
                sumi = qd_dp4a(v[l][0], q8[l + 0], sumi);
                sumi = qd_dp4a(v[l][1], q8[l + 4], sumi);
            }
            tmp[j] += wh * __low2float(bq8_1->ds) * sumi;
        }
    }
};

// The types whose decode is lifted here; every other type keeps the single-row dot, so it is unchanged either way.
template <GgmlType type> constexpr bool multi_of = false;
#if !FNX_HIP
template <> constexpr bool multi_of<T_IQ2_S> = true;
template <> constexpr bool multi_of<T_IQ3_XXS> = true;
template <> constexpr bool multi_of<T_IQ3_S> = true;
template <> constexpr bool multi_of<T_IQ4_NL> = true;
#endif

template <GgmlType t> struct multi_for;                // (the member is not called `type`: the parameter is)
template <> struct multi_for<T_IQ2_S> { using holder = mq2s; };
template <> struct multi_for<T_IQ3_XXS> { using holder = mq3xxs; };
template <> struct multi_for<T_IQ3_S> { using holder = mq3s; };
template <> struct multi_for<T_IQ4_NL> { using holder = mq4nl; };

// n rows of activations against one weight block: tmp[0..n) accumulates exactly as TT calls to vdot would, rows(j)
// being the j-th row's q8_1 block base.
template <GgmlType type, int TT, class Rows>
__device__ __forceinline__ void vdots(const void* v, Rows rows, int kbx, int iqs, int n, float* tmp,
                                   const uint32_t* smtab = nullptr) {
    if constexpr (multi_of<type>) {
        constexpr int MC = TT > 8 ? 8 : TT;   // MC > 8 only past the rows decode runs at; re-decode to keep registers
#pragma unroll
        for (int j0 = 0; j0 < TT; j0 += MC) {
            typename multi_for<type>::holder m;
            m.load(v, kbx, iqs, smtab);
            m.template add<MC, Rows>(rows, j0, n, tmp);
        }
    } else {
#pragma unroll
        for (int j = 0; j < TT; ++j)
            if (j < n) tmp[j] += vdot<type>(v, rows(j), kbx, iqs);
    }
}

// n rows against one weight row's U-column unit, s[0..n) - unit_dot's multi-row form, the rows' q8_1 blocks being h's
// own (h_stride the stride from one row's blocks to the next).
template <GgmlType type, int U, int TT>
__device__ __forceinline__ void unit_dots(const char* wrow, int u, const block_q8_1* h, int h_stride, int n, float* s) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
#pragma unroll
    for (int j = 0; j < TT; ++j) s[j] = 0.f;
    if constexpr (U % qk == 0) {
#pragma unroll
        for (int b = 0; b < U / qk; ++b) {
            const int kbx = u * (U / qk) + b;
#pragma unroll
            for (int i = 0; i < qi / vdr; ++i)
                vdots<type, TT>(wrow, [&](int j) { return h + j * h_stride + kbx * (qk / QK8_1); }, kbx, vdr * i, n, s);
        }
    } else {
        __trap();   // a type whose blocks are wider than the unit: the launcher refuses it
    }
}

}  // namespace
