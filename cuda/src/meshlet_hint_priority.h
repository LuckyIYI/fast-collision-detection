#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define FCD_MESHLET_HINT_INLINE __host__ __device__ __forceinline__
#else
#define FCD_MESHLET_HINT_INLINE inline
#endif

namespace fcd {
namespace meshlet_detail {

// Reversible priorities let atomicMin select a reverse hint independently of
// writer arrival order, using the same four 32-bit slots. Complementing the
// bijective mixer keeps UINT32_MAX fixed and reserves it for an empty slot.
// Rotation changes the priority order over 32 steps without storing a second ID.
FCD_MESHLET_HINT_INLINE uint32_t msEncodeHint(uint32_t id, uint32_t step) {
    uint32_t x = ~id;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    const uint32_t rotation = step & 31u;
#if defined(__CUDA_ARCH__)
    return ~__funnelshift_l(x, x, rotation);
#else
    return ~((x << rotation) | (x >> ((32u - rotation) & 31u)));
#endif
}

FCD_MESHLET_HINT_INLINE uint32_t msDecodeHint(uint32_t key, uint32_t step) {
    if (key == UINT32_MAX) return key;
    uint32_t x = ~key;
    const uint32_t rotation = step & 31u;
#if defined(__CUDA_ARCH__)
    x = __funnelshift_r(x, x, rotation);
#else
    x = (x >> rotation) | (x << ((32u - rotation) & 31u));
#endif
    // Undo each xor-shift and multiply in reverse order (modulo 2^32).
    x ^= x >> 16u;
    x *= 0x43021123u;
    x ^= (x >> 15u) ^ (x >> 30u);
    x *= 0x1d69e2a5u;
    x ^= x >> 16u;
    return ~x;
}

} // namespace meshlet_detail
} // namespace fcd

#undef FCD_MESHLET_HINT_INLINE
