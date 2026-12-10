// The recurrent layer: the gdn kernels and their .cuh includes, the decode-side gdn_* launchers and the
// prompt-path group (with the tensor-core scan switch): one TU of the split kernels.cu.
#include "kcommon.cuh"

namespace fnx {
namespace {

// ---------------------------------------------------------------- recurrent layer
__global__ void k_gdn_conv(const float* x, float* hist, const float* w, float* out, int ch, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float win[3 + MAXT];
    for (int i = 0; i < 3; ++i) win[i] = hist[i * ch + c];
    for (int t = 0; t < T; ++t) win[3 + t] = x[(size_t) t * ch + c];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = 0; t < T; ++t)
        out[(size_t) t * ch + c] = silu_(w0 * win[t] + w1 * win[t + 1] + w2 * win[t + 2] + w3 * win[t + 3]);
    for (int i = 0; i < 3; ++i) hist[i * ch + c] = win[T + i];
}

// L2 norm of every q and k head: x / sqrt(sum x^2 + eps)
__global__ void k_gdn_qk_norm(float* conv, int nk, int ch, float eps) {
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;   // 2 * nk heads of HS
    float* x = conv + (size_t) t * ch + h * HS;
    __shared__ float sh[32];
    const float v = x[i];
    const float ss = block_sum(v * v, sh);
    x[i] = v * rsqrtf(ss + eps);
}

__global__ void k_gdn_gates(const float* alpha, const float* beta_raw, const float* dt, const float* a, float* g, float* beta,
                            int nv, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nv * T) return;
    const int h = i % nv;
    const float x = alpha[i] + dt[h];
    const float sp = x > 20.0f ? x : log1pf(__expf(x));
    g[i] = sp * a[h];
    beta[i] = sigm(beta_raw[i]);
}

// one block per value head; thread (col, part) owns rows [part*32, part*32+32) of state column col.
// S is stored transposed: S_T[col][i] = S[i][col].
__global__ void __launch_bounds__(HS * 4) k_gdn_step(float* S, const float* conv, const float* g, const float* beta, float* o,
                                                    int nk, int nv, int ch, int T) {
    const int lv = blockIdx.x, kh = lv % nk, col = threadIdx.x >> 2, part = threadIdx.x & 3;
    float* st = S + ((size_t) lv * HS + col) * HS + part * 32;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = st[r];
    __shared__ float qs[HS], ks[HS];
    const float scale = rsqrtf((float) HS);
    for (int t = 0; t < T; ++t) {
        const float* row = conv + (size_t) t * ch;
        __syncthreads();
        if (threadIdx.x < HS) qs[threadIdx.x] = row[kh * HS + threadIdx.x];
        else if (threadIdx.x < 2 * HS) ks[threadIdx.x - HS] = row[nk * HS + kh * HS + threadIdx.x - HS];
        __syncthreads();
        const float gv = __expf(g[t * nv + lv]), bv = beta[t * nv + lv];
        const float vv = row[2 * nk * HS + lv * HS + col];
        float kv = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) kv += s[r] * ks[part * 32 + r];
        kv += __shfl_xor_sync(0xffffffffu, kv, 1);
        kv += __shfl_xor_sync(0xffffffffu, kv, 2);
        const float delta = (vv - gv * kv) * bv;
        float at = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            s[r] = gv * s[r] + ks[part * 32 + r] * delta;
            at += s[r] * qs[part * 32 + r];
        }
        at += __shfl_xor_sync(0xffffffffu, at, 1);
        at += __shfl_xor_sync(0xffffffffu, at, 2);
        if (part == 0) o[(size_t) t * nv * HS + lv * HS + col] = at * scale;
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) st[r] = s[r];
}

// rms_norm(o) * w * sigmoid(z), per value head
__global__ void k_gdn_out_norm(const float* o, const float* z, const float* w, float* y, int nv, float eps) {
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    const size_t at = (size_t) t * nv * HS + h * HS + i;
    __shared__ float sh[32];
    const float v = o[at];
    const float ms = block_sum(v * v, sh) / (float) HS;
#if FNX_27B   // the 27B gates with silu(z), Flash-Next with sigmoid(z)
    y[at] = v * rsqrtf(ms + eps) * w[i] * z[at] * sigm(z[at]);
#else
    y[at] = v * rsqrtf(ms + eps) * w[i] * sigm(z[at]);
#endif
}

#include "gdn_core.cuh"
#include "gdn_prompt.cuh"
#include "gdn_tc_prompt.cuh"
}  // namespace

void gdn_conv(const float* qkv, float* hist, const float* w, float* out, int ch, int T, void* st) {
    k_gdn_conv<<<(ch + 255) / 256, 256, 0, (cudaStream_t) st>>>(qkv, hist, w, out, ch, T);
    ck_launch("gdn_conv");
}
void gdn_qk_norm(float* conv, int nk, int ch, int T, void* st) {
    k_gdn_qk_norm<<<dim3(2 * nk, T), HS, 0, (cudaStream_t) st>>>(conv, nk, ch, 1e-6f);
    ck_launch("gdn_qk_norm");
}
void gdn_gates(const float* alpha, const float* beta_raw, const float* dt_bias, const float* ssm_a, float* g, float* beta, int nv,
               int T, void* st) {
    k_gdn_gates<<<(nv * T + 127) / 128, 128, 0, (cudaStream_t) st>>>(alpha, beta_raw, dt_bias, ssm_a, g, beta, nv, T);
    ck_launch("gdn_gates");
}
void gdn_step(float* S, const float* conv, const float* g, const float* beta, float* o, int nk, int nv, int ch, int T, void* st) {
    k_gdn_step<<<nv, HS * 4, 0, (cudaStream_t) st>>>(S, conv, g, beta, o, nk, nv, ch, T);
    ck_launch("gdn_step");
}
void gdn_out_norm(const float* o, const float* z, const float* w, float* y, int nv, int T, float eps, void* st) {
    k_gdn_out_norm<<<dim3(nv, T), HS, 0, (cudaStream_t) st>>>(o, z, w, y, nv, eps);
    ck_launch("gdn_out_norm");
}
static std::atomic<bool> g_gdn_tc_default{true};
void gdn_tc_set_default(bool on) { g_gdn_tc_default = on; }
static std::atomic<bool> g_attn_i8_default{false};
void attn_i8_set_default(bool on) { g_attn_i8_default = on; }
bool attn_i8_default() { return g_attn_i8_default.load(); }
size_t gdn_scratch_floats(int nv) { return (size_t) MAXT * nv * HS + (size_t) nv * MAXT * GDN_Q + (size_t) MAXT * nv; }

void gdn_core(const float* qkvz, const float* ab, float* hist, const float* convw, const float* dt, const float* a, const float* nw,
              float* S, void* yq, const int* ctl, float* scratch, float* snap, float* hsnap, int nk, int nv, const int* vmap, int T,
              float eps, void* st, float* y32) {
    cudaStream_t s = (cudaStream_t) st;
    block_q8_1* y = (block_q8_1*) yq;
    int8_t* tq;
    float* td;
    twin_of(yq, nv * HS, tq, td);
#define FNX_GDN(t) k_gdn_core<t><<<nv * GDN_Q, GDN_THREADS, 0, s>>>(qkvz, ab, hist, convw, dt, a, nw, S, y, ctl, scratch, snap, hsnap, nk, nv, vmap, eps, tq, td, y32, GdnLanes{})
    switch (T) {
        case 1: FNX_GDN(1); break;
        case 2: FNX_GDN(2); break;
        case 3: FNX_GDN(3); break;
        case 4: FNX_GDN(4); break;
        case 5: FNX_GDN(5); break;
        case 6: FNX_GDN(6); break;
        case 7: FNX_GDN(7); break;
        case 8: FNX_GDN(8); break;
        case 9: FNX_GDN(9); break;
        case 10: FNX_GDN(10); break;
        case 11: FNX_GDN(11); break;
        case 12: FNX_GDN(12); break;
        case 13: FNX_GDN(13); break;
        case 14: FNX_GDN(14); break;
        case 15: FNX_GDN(15); break;
        case 16: FNX_GDN(16); break;
        default: throw std::runtime_error("gdn_core: T out of range");
    }
#undef FNX_GDN
    ck_launch("gdn_core");
}

void gdn_core_lanes(const float* qkvz, const float* ab, const float* convw, const float* dt, const float* a, const float* nw, void* yq,
                    float* scratch, int nk, int nv, const int* vmap, const GdnLanes& gl, int T, float eps, void* st) {
    if (T < 1 || T > MAXT) throw std::runtime_error("gdn_core_lanes: T out of range");
    if (!gl.S || !gl.hist || !gl.ctl) throw std::runtime_error("gdn_core_lanes: no lane rows");
    int8_t* tq;
    float* td;
    twin_of(yq, nv * HS, tq, td);
    k_gdn_core<1><<<dim3(nv * GDN_Q, T), GDN_THREADS, 0, (cudaStream_t) st>>>(qkvz, ab, nullptr, convw, dt, a, nw, nullptr, (block_q8_1*) yq,
                                                                              nullptr, scratch, nullptr, nullptr, nk, nv, vmap, eps, tq, td,
                                                                              nullptr, gl);
    ck_launch("gdn_core_lanes");
}

void gdn_core_segs(const float* qkvz, const float* ab, const float* convw, const float* dt, const float* a, const float* nw, void* yq,
                   float* scratch, int nk, int nv, const int* vmap, const GdnLanes& gl, int nseg, int T, float eps, void* st) {
    if (nseg < 1 || T < 1 || nseg * T > MAXT) throw std::runtime_error("gdn_core_segs: segments out of range");
    if (!gl.S || !gl.hist || !gl.ctl || !gl.row0 || !gl.snap || !gl.hsnap) throw std::runtime_error("gdn_core_segs: no segment rows");
    cudaStream_t s = (cudaStream_t) st;
    int8_t* tq;
    float* td;
    twin_of(yq, nv * HS, tq, td);
#define FNX_GDN(t) k_gdn_core<t><<<dim3(nv * GDN_Q, nseg), GDN_THREADS, 0, s>>>(qkvz, ab, nullptr, convw, dt, a, nw, nullptr, (block_q8_1*) yq, \
                                                                          nullptr, scratch, nullptr, nullptr, nk, nv, vmap, eps, tq, td, nullptr, gl)
    switch (T) {
        case 1: FNX_GDN(1); break;
        case 2: FNX_GDN(2); break;
        case 3: FNX_GDN(3); break;
        case 4: FNX_GDN(4); break;
        case 5: FNX_GDN(5); break;
        case 6: FNX_GDN(6); break;
        case 7: FNX_GDN(7); break;
        case 8: FNX_GDN(8); break;
        case 9: FNX_GDN(9); break;
        case 10: FNX_GDN(10); break;
        case 11: FNX_GDN(11); break;
        case 12: FNX_GDN(12); break;
        case 13: FNX_GDN(13); break;
        case 14: FNX_GDN(14); break;
        case 15: FNX_GDN(15); break;
        case 16: FNX_GDN(16); break;
        default: throw std::runtime_error("gdn_core_segs: T out of range");
    }
#undef FNX_GDN
    ck_launch("gdn_core_segs");
}

static void gdn_prompt_impl(const float* qkvz, const float* ab, float* hist, const float* convw, const float* dt, const float* a, const float* nw,
                       float* S, const int* ctl, int ng, int nk, int nv, const int* vmap, int C, float eps, float* xc, float* sq, float* y32,
                       float* chw, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    const int ch = (2 * nk + nv) * HS;
    k_gdn_pf_conv<<<dim3(C, 2 * nk + nv), HS, 0, s>>>(qkvz, hist, convw, ctl, xc, nk, nv);
    k_gdn_pf_hist<<<(ch + 255) / 256, 256, 0, s>>>(qkvz, hist, ctl, ng, C, nk, nv);
#if FNX_GDN_TC_ON
    // FNX_PFX_GDN_TC: on by default on NVIDIA sm_80+ except for the IQ3_S-type sets (FNX_PFX_GDN_TC=0/1 overrides): Strata's tensor-core chunk scan (gdn_tc_prompt.cuh); false -> this card cannot run it, the sub-chunk kernels below do
    static const int gdn_tc_env = (int) fnx::env_int("FNX_PFX_GDN_TC", -1);   // -1: the file decides (gdn_tc_set_default)
    const bool gdn_tc = gdn_tc_env >= 0 ? gdn_tc_env != 0 : g_gdn_tc_default.load();
    if (gdn_tc && gdn_tc_run(xc, ab, dt, a, S, y32, nk, nv, vmap, C, s)) {
        k_gdn_pf_norm_own<<<dim3(C, nv), HS, 0, s>>>(qkvz, nw, y32, nk, nv, eps);
        ck_launch("gdn_prompt");
        return;
    }
#endif
    static const bool chunked = [] {
        const char* e = std::getenv("FNX_PF_GDN_CHUNK");
        if (e && std::strcmp(e, "0") && std::strcmp(e, "1")) throw std::runtime_error(std::string("FNX_PF_GDN_CHUNK: 0 or 1, not '") + e + "'");
        return !e || !std::strcmp(e, "1");
    }();
    bool use_chunked = chunked;
    if (use_chunked) {
        static thread_local int smem_ok[16] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (smem_ok[dev] == 0) {
            if (cudaFuncSetAttribute(k_gdn_ch_rec, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) GCH_REC_SMEM) != cudaSuccess) {
                cudaGetLastError(); // Clear invalid argument on sm_75 (64KB smem limit) and fall back to k_gdn_pf_rec
                smem_ok[dev] = -1;
            } else {
                smem_ok[dev] = 1;
            }
        }
        if (smem_ok[dev] < 0) use_chunked = false;
    }
    if (use_chunked) {
        // FNX_PF_GDN_CHECK=1 (debugging): the row-by-row kernel on the same inputs first, then how far the sub-chunk
        // path's outputs and end state are from its (largest difference over the largest value)
        static const bool check = std::getenv("FNX_PF_GDN_CHECK") != nullptr;
        std::vector<float> y_ref, s_ref;
        const size_t ns = (size_t) nv * HS * HS, ny = (size_t) C * nv * HS;
        if (check) {
            float *s0, *yr;
            if (cudaMalloc(&s0, ns * 4) != cudaSuccess || cudaMalloc(&yr, ny * 4) != cudaSuccess) ck_launch("gdn check: alloc");
            cudaMemcpyAsync(s0, S, ns * 4, cudaMemcpyDeviceToDevice, s);
            k_gdn_pf_rec<<<nv * GDN_Q, GDN_PF_THREADS, 0, s>>>(xc, ab, dt, a, S, yr, sq, nk, nv, vmap, C);
            y_ref.resize(ny), s_ref.resize(ns);
            cudaMemcpyAsync(y_ref.data(), yr, ny * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(s_ref.data(), S, ns * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(S, s0, ns * 4, cudaMemcpyDeviceToDevice, s);
            cudaStreamSynchronize(s);
            cudaFree(s0), cudaFree(yr);
        }
        k_gdn_ch_prep<<<dim3((C + GCH - 1) / GCH, nv), GCH_THREADS, 0, s>>>(xc, ab, dt, a, vmap, nk, nv, C, chw);
        k_gdn_ch_rec<<<nv * GCH_REC_BLOCKS_PER_HEAD, GCR_THREADS, GCH_REC_SMEM, s>>>(xc, chw, S, y32, nk, nv, vmap, C);
        if (check) {
            std::vector<float> y(ny), sn(ns);
            cudaMemcpyAsync(y.data(), y32, ny * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(sn.data(), S, ns * 4, cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            auto rel = [](const std::vector<float>& r, const std::vector<float>& x) {
                double md = 0, mv = 0;
                for (size_t i = 0; i < r.size(); ++i) md = std::max(md, (double) std::fabs(r[i] - x[i])), mv = std::max(mv, (double) std::fabs(r[i]));
                return md / std::max(mv, 1e-30);
            };
            std::fprintf(stderr, "gdn check: C %d, outputs %.3g, end state %.3g (largest difference over largest value)\n", C,
                         rel(y_ref, y), rel(s_ref, sn));
        }
        k_gdn_pf_norm_own<<<dim3(C, nv), HS, 0, s>>>(qkvz, nw, y32, nk, nv, eps);
    } else {
        k_gdn_pf_rec<<<nv * GDN_Q, GDN_PF_THREADS, 0, s>>>(xc, ab, dt, a, S, y32, sq, nk, nv, vmap, C);
        k_gdn_pf_norm<<<dim3(C, nv), HS, 0, s>>>(qkvz, nw, sq, y32, nk, nv, eps);
    }
    ck_launch("gdn_prompt");
}
// FNX_GDN_TIME=1 (measuring): CUDA events around every prompt GDN call of a card (conv, history, scan, norm), their GPU time summed per
// card and printed to stderr each time 36 x 32768 rows (a 32K prompt through the 36 recurrent layers) have gone through it (the events are read a call late, nothing waits on the GPU)
void gdn_prompt(const float* qkvz, const float* ab, float* hist, const float* convw, const float* dt, const float* a, const float* nw,
                float* S, const int* ctl, int ng, int nk, int nv, const int* vmap, int C, float eps, float* xc, float* sq, float* y32,
                float* chw, void* st) {
    static const bool timed = fnx::env_int("FNX_GDN_TIME", 0) != 0;
    if (!timed) {
        gdn_prompt_impl(qkvz, ab, hist, convw, dt, a, nw, S, ctl, ng, nk, nv, vmap, C, eps, xc, sq, y32, chw, st);
        return;
    }
    struct Rec { cudaEvent_t e0, e1; int rows; };
    struct Dev { std::vector<Rec> pend; double ms = 0; long rows = 0, calls = 0, since = 0; };
    static thread_local Dev devs[16];
    int dev = 0;
    cudaGetDevice(&dev);
    Dev& d = devs[dev & 15];
    cudaStream_t s = (cudaStream_t) st;
    Rec r{nullptr, nullptr, C};
    cudaEventCreate(&r.e0), cudaEventCreate(&r.e1);
    cudaEventRecord(r.e0, s);
    gdn_prompt_impl(qkvz, ab, hist, convw, dt, a, nw, S, ctl, ng, nk, nv, vmap, C, eps, xc, sq, y32, chw, st);
    cudaEventRecord(r.e1, s);
    d.pend.push_back(r);
    while (!d.pend.empty() && cudaEventQuery(d.pend.front().e1) == cudaSuccess) {
        Rec q = d.pend.front();
        d.pend.erase(d.pend.begin());
        float ms = 0;
        cudaEventElapsedTime(&ms, q.e0, q.e1);
        d.ms += ms, d.rows += q.rows, d.since += q.rows, ++d.calls;
        cudaEventDestroy(q.e0), cudaEventDestroy(q.e1);
        if (d.since >= 36L * 32768) {
            std::fprintf(stderr, "gdn time: card %d: %.1f ms GPU over %ld calls, %ld rows (%.4f ms a row)\n", dev, d.ms, d.calls, d.rows, d.ms / (double) d.rows);
            d.ms = 0, d.rows = d.calls = d.since = 0;
        }
    }
}

size_t gdn_prompt_work_floats(int C, int nv) { return (size_t) ((C + GCH - 1) / GCH) * nv * GCH_PREP_FLOATS; }

}  // namespace fnx
