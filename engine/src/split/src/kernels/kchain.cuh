// FNX_OV_CHAIN: the fused draft chain's between-step work, the part draft_rows_post does on the host today
// (engine_common.cu). One graph per card holds both draft steps; these three kernels are what sits between them:
//
//   k_chain_merge     publish this card's draft argmax, take the four cards', pick the global best exactly as
//                     draft_rows_post does (best starts at card 0; a card with a non-empty vocabulary slice wins on a
//                     strictly greater logit, so the lowest card keeps a tie), and leave the winning draft index here.
//   k_chain_row_copy  the next step's source row: the draft layer's own row chain_ctl[2] of this pass's mtp_R, copied
//                     into mtp_src row 0. The row number is in device memory so one graph serves every kept count.
//   k_chain_embed     the chosen draft token's embedding row, read from the page-locked copy of token_embd.weight
//                     (rows of Q8_0, indexed by draft-vocabulary index) and dequantized as Engine::embed_token does.
//
// The exchange is the ring's own mechanism (kernels/kring.cu): page-locked memory every card reaches, the tag in a
// word's high half and the payload in its low half, a system fence between a card's payload store and its tag store.
// Every spin is BOUNDED: a card whose partner never launched its graph sets err bit 32 and merges from what did
// arrive, so a fused graph can be wrong-but-loud, never stuck. Two steps a round, so the slot set alternates with the
// tag's parity, exactly like the ring's two sets; tags never repeat (Engine::ring_tag) until clear_rings zeroes this
// mailbox too.
//
// Included by kernels/kring.cu inside namespace fnx (the CMake target lists kring.cu; a new .cu there would mean a
// CMakeLists edit for one spike).
namespace {

// ~1 ms at 1.5 GHz. The four fused graphs go onto the cards from one host thread within microseconds of each other
// (CardPool), so a partner that takes longer than this never came at all (a failed launch, a card reset). The ring's
// own bound is 4e9 cycles; a chain merge waits inside a graph the next round's work cannot start until, so it is kept short.
constexpr long long CHAIN_SPIN_CYCLES = 1500000LL;

// an fp16 bit pattern's value, the same widening as fnx::h2f (engine_common.cu) and __half2float: exact for every
// pattern, so the dequantized row matches the host's embed_token bit for bit
__device__ __forceinline__ float chain_h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s << 31;
        else {
            int ee = 0;
            uint32_t mm = m;
            while (!(mm & 1024)) { mm <<= 1; --ee; }
            u = (s << 31) | ((uint32_t) (ee + 127 - 14) << 23) | ((mm & 1023) << 13);
        }
    } else if (e == 31) u = (s << 31) | 0x7f800000u | (m << 13);
    else u = (s << 31) | ((e + 112) << 23) | (m << 13);
    return __uint_as_float(u);
}

// [0] the draft index (the argmax's, already this card's dv0 + local index), [1] the logit's bits with the tag above
// it. The tag store is the flag: it follows the index store behind a system fence, so a tag that matches means the
// index beside it is this round's.
__device__ __forceinline__ void chain_publish(unsigned long long* slot, unsigned tag, unsigned idx, float v) {
    *(volatile unsigned long long*) slot = (unsigned long long) idx;
    __threadfence_system();
    *(volatile unsigned long long*) (slot + 1) = (unsigned long long) __float_as_uint(v) | ((unsigned long long) tag << 32);
}

// false: the partner's word never carried this tag (bounded spin). v and idx are undefined then.
__device__ __forceinline__ bool chain_take(const unsigned long long* slot, unsigned tag, float& v, int& idx) {
    const long long t0 = clock64();
    unsigned long long w;
    for (;;) {
        w = *(const volatile unsigned long long*) (slot + 1);
        if ((unsigned) (w >> 32) == tag) break;
        if (clock64() - t0 > CHAIN_SPIN_CYCLES) return false;
    }
    __threadfence_system();
    v = __uint_as_float((unsigned) w);
    idx = (int) *(const volatile unsigned long long*) slot;
    return true;
}

// one block, one warp: eight host-memory words and a scan over NCARD of them
__global__ void k_chain_merge(ChainMb mb, const float* bv, const int* bi, int step) {
    const unsigned tag = (unsigned) mb.ctl[1];
    const int set = (int) (tag & 1u);
    __shared__ float sv[NCARD];
    __shared__ int si[NCARD];
    if (threadIdx.x < NCARD) {
        const unsigned long long* slot = mb.mb + ((size_t) set * NCARD + threadIdx.x) * 2;
        sv[threadIdx.x] = 0.f;
        si[threadIdx.x] = 0;
        // publish first (my own slot), then take every card's: with the parity sets and unique tags a partner's stale
        // word never carries this tag, so a wait is a real wait
        if (threadIdx.x == mb.card) chain_publish((unsigned long long*) slot, tag, (unsigned) *bi, *bv);
        float v = 0.f;
        int idx = 0;
        if (!chain_take(slot, tag, v, idx)) {
            atomicOr(mb.err, 32u);   // a chain merge's partner never published: the round is lost, the graph is not stuck
            if (threadIdx.x == mb.card) v = *bv, idx = *bi;   // merge from what did arrive
        }
        sv[threadIdx.x] = v;
        si[threadIdx.x] = idx;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    // draft_rows_post's rule, word for word: best starts at 0, and a card whose slice is empty never takes it
    int best = 0;
    for (int c = 1; c < NCARD; ++c)
        if ((mb.active & (1u << c)) && sv[c] > sv[best]) best = c;
    mb.out[step * 2 + 0] = si[best];
    mb.out[step * 2 + 1] = best;
}

// one row of w floats from src + (*row) * w to dst: the chain step's source row, its number in device memory
__global__ void k_chain_row_copy(const float* src, float* dst, const int* row, int w) {
    const float4* s = reinterpret_cast<const float4*>(src + (size_t) (*row) * w);
    float4* d = reinterpret_cast<float4*>(dst);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < w / 4; i += gridDim.x * blockDim.x) d[i] = s[i];
}

// one thread per Q8_0 block of 32 values: the scale, then the 32 int8s, exactly Engine::embed_token's loop
__global__ void k_chain_embed(const uint8_t* tab, int row_bytes, const int* di, float* out) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= N / 32) return;
    const uint8_t* row = tab + (size_t) (*di) * (size_t) row_bytes;
    uint16_t dh;
    {
        const uint8_t* p = row + b * 34;
        dh = (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8));
    }
    const float d = chain_h2f(dh);
    const uint8_t* q = row + b * 34 + 2;
    float* o = out + b * 32;
#pragma unroll
    for (int j = 0; j < 32; ++j) o[j] = d * (float) (int8_t) q[j];
}
}  // namespace

void chain_merge(const ChainMb& mb, const float* bv, const int* bi, int step, void* st) {
    k_chain_merge<<<1, 32, 0, (cudaStream_t) st>>>(mb, bv, bi, step);
    ck_launch("chain merge");
}

void chain_row_copy(const float* src, float* dst, const int* row, int w, void* st) {
    const int n4 = w / 4;
    k_chain_row_copy<<<(unsigned) std::min(16, (n4 + 255) / 256), 256, 0, (cudaStream_t) st>>>(src, dst, row, w);
    ck_launch("chain source row");
}

void chain_embed(const uint8_t* tab, int row_bytes, const int* di, float* out, void* st) {
    k_chain_embed<<<(N / 32 + 31) / 32, 32, 0, (cudaStream_t) st>>>(tab, row_bytes, di, out);
    ck_launch("chain embed");
}
