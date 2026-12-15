// The load-time split of a Q8_0 tensor into the split layout the dense kernels read: one TU of the split kernels.cu.
// A permutation and nothing else: the bytes of a block stay as they are, its 2 scale bytes and its 32 values only
// change place.  That is why this replaces the loader's host loop (model.cpp's Up::dense) byte for byte: no
// arithmetic, no rounding, nothing for the two forms to disagree about.
//
// The one kernel TU that does not include kcommon.cuh: it needs none of the dot products, the thread counts or the
// q8_1 twin registry there, and keeping them out leaves the loader's tool (tools/q8split_parity.cu) a TU of its own to
// link against rather than the whole quantized kernel family.
#include "kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace fnx {
namespace {

// A block of threads stages a run of Q8_0 blocks in shared memory and writes them out again. 256 Q8_0 blocks per
// block of threads, a multiple of 8, because 8 * 34 = 272 is a multiple of 16: the run a block of threads stages then
// always starts on a 16-byte boundary, so the staged read is whole 16-byte vectors with no head of its own (only the
// last run of a range, whose block count need not be a multiple of 8, has its up to 15 odd bytes copied by hand).
constexpr int Q8SP_THREADS = 256;
constexpr int Q8SP_BLK = 256;

inline void ck_split(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ uint32_t le32(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

// src: nblk blocks of 34 bytes, the block's f16 scale then its 32 int8 values.  q: the same values, nblk * 32 of them
// in the same order; d: the same scales, nblk of them.  Grid-stride over runs: the launcher caps the grid, so one
// block of threads can take several runs and shared memory holds one of them at a time.
__global__ void k_q8split(const uint8_t* __restrict__ src, int8_t* __restrict__ q, uint16_t* __restrict__ d, size_t nblk) {
    __shared__ uint8_t sm[Q8SP_BLK * 34 + 16];   // the pad keeps the vector staging inside the run
    for (size_t c = blockIdx.x; c * (size_t) Q8SP_BLK < nblk; c += gridDim.x) {
        const size_t base = c * (size_t) Q8SP_BLK;
        const size_t cnt = nblk - base < (size_t) Q8SP_BLK ? nblk - base : (size_t) Q8SP_BLK;
        const size_t in = cnt * 34, full = in / 16 * 16;
        const uint4* g = (const uint4*) (src + base * 34);
        for (size_t i = threadIdx.x; i < full / 16; i += Q8SP_THREADS) ((uint4*) sm)[i] = g[i];
        for (size_t i = full + threadIdx.x; i < in; i += Q8SP_THREADS) sm[i] = src[base * 34 + i];
        __syncthreads();
        // one thread to a Q8_0 block: its 32 values leave as the two 16-byte stores the layout wants (a block's values
        // begin at a multiple of 32 in q), its scale as the single u16 d wants
        for (size_t b = threadIdx.x; b < cnt; b += Q8SP_THREADS) {
            const uint8_t* blk = sm + b * 34;
            uint16_t sc;
            std::memcpy(&sc, blk, 2);
            d[base + b] = sc;
            uint4* out = (uint4*) (q + (base + b) * 32);
            out[0] = make_uint4(le32(blk + 2), le32(blk + 6), le32(blk + 10), le32(blk + 14));
            out[1] = make_uint4(le32(blk + 18), le32(blk + 22), le32(blk + 26), le32(blk + 30));
        }
        __syncthreads();
    }
}
}  // namespace

// the whole range in one launch: at most 16 blocks of threads per SM, the run loop above taking the rest of the range
void q8_split(const void* src, int8_t* q, uint16_t* d, size_t nblk, void* st) {
    if (!nblk) return;
    if (((uintptr_t) src & 15) || ((uintptr_t) q & 15) || ((uintptr_t) d & 1))
        throw std::runtime_error("q8_split: the Q8_0 copy and q need 16-byte alignment, d 2-byte");
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0)
        throw std::runtime_error("q8_split: cannot read the card's SM count");
    const size_t need = (nblk + Q8SP_BLK - 1) / Q8SP_BLK;
    const size_t grid = need < (size_t) sms * 16 ? need : (size_t) sms * 16;
    k_q8split<<<(unsigned) grid, Q8SP_THREADS, 0, (cudaStream_t) st>>>((const uint8_t*) src, q, d, nblk);
    ck_split("q8_split");
}

// over slices of at most slice_bytes of the Q8_0 input (0: the whole tensor in one slice).  A slice begins on a whole
// block and holds a whole number of 8-block runs, which is what keeps each slice's raw bytes 16-byte aligned; the last
// slice takes what is left.
void q8_split_slices(const void* src, int8_t* q, uint16_t* d, size_t nblk, size_t slice_bytes, void* st) {
    if (!nblk) return;
    if (((uintptr_t) src & 15) || ((uintptr_t) q & 15) || ((uintptr_t) d & 1))
        throw std::runtime_error("q8_split_slices: the Q8_0 copy and q need 16-byte alignment, d 2-byte");
    size_t per = nblk;   // no slice size: one slice
    if (slice_bytes) {
        per = slice_bytes / 34;
        per -= per % 8;
        if (per < 8) per = 8;   // a slice under one run: one run, however small the tensor
    }
    for (size_t b0 = 0; b0 < nblk; b0 += per) {
        const size_t left = nblk - b0;
        q8_split((const uint8_t*) src + b0 * 34, q + b0 * 32, d + b0, left < per ? left : per, st);
    }
}

}  // namespace fnx
