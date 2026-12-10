// The q8_1 twin registry, the q8_1 quantize launch, and the matxvec launchers (mmvq, gemv_f32): one
// TU of the split kernels.cu (kcommon.cuh holds the shared device helpers).
#include "kcommon.cuh"

namespace fnx {

std::vector<Q8Twin>& q8_twins() {
    static std::vector<Q8Twin> v;
    return v;
}
void q8_twin(const void* q8, size_t bytes, int8_t* tq, float* td) { q8_twins().push_back({(const char*) q8, bytes, tq, td}); }
void q8_untwin(const void* q8) {
    auto& v = q8_twins();
    const auto it = std::find_if(v.begin(), v.end(), [&](const Q8Twin& w) { return w.q8 == (const char*) q8; });
    if (it == v.end()) throw std::runtime_error("q8_untwin: a buffer with no twin");
    v.erase(it);
}

void quantize_q8_1(const float* x, void* q, int n, int rows, void* st) {
    int8_t* tq;
    float* td;
    twin_of(q, n, tq, td);
    k_quantize<<<dim3((n / 32 + 7) / 8, rows), 256, 0, (cudaStream_t) st>>>(x, (block_q8_1*) q, n, tq, td);
    ck_launch("quantize_q8_1");
}
namespace {
template <GgmlType type>
void mmvq_t(const DW& W, size_t w_stride, const Job* jobs, const int* njobs, int njobs_max, const void* y, float* out,
            int out_stride, cudaStream_t s) {
    constexpr int qk = qtraits<type>::qk, per_block = qtraits<type>::qi / vdr_of<type>();
    const int lanes = (W.n_in / qk) * per_block;   // lanes that keep every block of a row busy
    int G = per_block;
    while (G < lanes && G < 32) G *= 2;
    const int ys = W.n_in / 32;
#define FNX_G(g) k_mmvq<type, g><<<dim3((W.n_out + MMVQ_THREADS / g - 1) / (MMVQ_THREADS / g), njobs_max), MMVQ_THREADS, 0, s>>>( \
        (const char*) W.p, w_stride, W.row_bytes, W.n_out, W.n_in, jobs, njobs, njobs_max, (const block_q8_1*) y, ys, out, out_stride)
    if constexpr (per_block <= 2) { if (G == 2) { FNX_G(2); return; } }
    if constexpr (per_block <= 4) { if (G == 4) { FNX_G(4); return; } }
    if constexpr (per_block <= 8) { if (G == 8) { FNX_G(8); return; } }
    if constexpr (per_block <= 16) { if (G == 16) { FNX_G(16); return; } }
    FNX_G(32);
#undef FNX_G
}
}  // namespace

void mmvq(const DW& W, size_t w_stride, const Job* jobs, const int* njobs, int njobs_max, const void* y, float* out,
          int out_stride, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    switch (W.type) {
        case T_Q8_0: mmvq_t<T_Q8_0>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        case T_Q4_K: mmvq_t<T_Q4_K>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        case T_Q5_K: mmvq_t<T_Q5_K>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        case T_Q5_1: mmvq_t<T_Q5_1>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        case T_Q6_K: mmvq_t<T_Q6_K>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        default: throw std::runtime_error("mmvq: weight type " + std::to_string(W.type) + " not handled");
    }
    ck_launch("mmvq");
}

namespace {
template <int T>
void gemv_f32_t(const float* W, const float* x, float* y, int rows, cudaStream_t s) {
    // a block per row while that still gives every SM a block or two; a warp per row beyond
    if (rows <= 160) k_gemv_f32<T, 4><<<rows, 128, 0, s>>>(W, x, y, rows);
    else k_gemv_f32<T, 1><<<(rows + 7) / 8, 256, 0, s>>>(W, x, y, rows);
}
}  // namespace

void gemv_f32(const float* W, const float* x, float* y, int rows, int n, int T, void* st) {
    if (n != N) throw std::runtime_error("gemv_f32: rows of N columns only");
    cudaStream_t s = (cudaStream_t) st;
    switch (T) {
        case 1: gemv_f32_t<1>(W, x, y, rows, s); break;
        case 2: gemv_f32_t<2>(W, x, y, rows, s); break;
        case 3: gemv_f32_t<3>(W, x, y, rows, s); break;
        case 4: gemv_f32_t<4>(W, x, y, rows, s); break;
        case 5: gemv_f32_t<5>(W, x, y, rows, s); break;
        case 6: gemv_f32_t<6>(W, x, y, rows, s); break;
        case 7: gemv_f32_t<7>(W, x, y, rows, s); break;
        case 8: gemv_f32_t<8>(W, x, y, rows, s); break;
        case 9: gemv_f32_t<9>(W, x, y, rows, s); break;
        case 10: gemv_f32_t<10>(W, x, y, rows, s); break;
        case 11: gemv_f32_t<11>(W, x, y, rows, s); break;
        case 12: gemv_f32_t<12>(W, x, y, rows, s); break;
        case 13: gemv_f32_t<13>(W, x, y, rows, s); break;
        case 14: gemv_f32_t<14>(W, x, y, rows, s); break;
        case 15: gemv_f32_t<15>(W, x, y, rows, s); break;
        case 16: gemv_f32_t<16>(W, x, y, rows, s); break;
        default: throw std::runtime_error("gemv_f32: T out of range");
    }
    ck_launch("gemv_f32");
}

}  // namespace fnx
