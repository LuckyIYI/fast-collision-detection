#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

#if FCD_ST_KNN_SLOTS != 4 || !defined(BODY_CROSS)
#error The body filter only covers the K=4 candidate paths.
#endif

// Benchmark only. Each loaded variant processes one fixed topology at a time.
// A face or edge has the label of its first vertex (checked by the host).
static constexpr unsigned maxVertices = 16384;
static __device__ uint32_t bodyIds[maxVertices];

static __device__ __forceinline__ bool acceptBody(uint32_t a, uint32_t b) {
    return (bodyIds[a] != bodyIds[b]) == bool(BODY_CROSS);
}

#ifdef BODY_MESHLET
static uint32_t original[maxVertices];
static unsigned registered;

extern "C" __attribute__((visibility("default"))) int set_meshlet_bodies(unsigned n, const uint32_t *ids) {
    if (n > maxVertices)
        return 1;
    std::copy_n(ids, n, original);
    registered = n;
    return 0;
}

static bool uploadReordered(unsigned n, const uint32_t *order) {
    if (n != registered)
        return false;
    uint32_t reordered[maxVertices];
    for (unsigned i = 0; i < n; ++i) {
        if (order[i] >= n)
            return false;
        reordered[i] = original[order[i]];
    }
    return cudaMemcpyToSymbol(bodyIds, reordered, n * sizeof(uint32_t)) == cudaSuccess;
}
#else
extern "C" __attribute__((visibility("default"))) int set_hash_bodies(unsigned n, const uint32_t *ids) {
    if (n > maxVertices)
        return 1;
    return cudaMemcpyToSymbol(bodyIds, ids, n * sizeof(uint32_t)) != cudaSuccess;
}
#endif
