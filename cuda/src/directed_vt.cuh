#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include "fast_collision.h"

namespace fcd {

// World-batched, directed point-set -> triangle-mesh (VT-only) CUDA engine.
//
// Static topology (target faces, BVH8 / meshlet tables, spatially sorted query order,
// and query clusters) is constructed once from the rest pose and shared read-only
// across all `worldCount` worlds. Dynamic bounds and per-world temporal witness caches
// are laid out in world-local coordinates (no spatial mega-mesh packing), with zero
// edge-edge or target self-collision work.
class DirectedVtCudaEngine {
public:
    FcdConfig config{};
    uint32_t targetVertexCount = 0u;
    uint32_t faceCount = 0u;
    uint32_t queryCount = 0u;
    uint32_t worldCount = 0u;
    uint32_t maxVtPairs = 0u;
    uint32_t foundVt = 0u;
    int deviceId = 0;
    bool valid = false;

    DirectedVtCudaEngine(
        const float* restTargetXyz,
        uint32_t targetVertexCount,
        const uint32_t* faces,
        uint32_t faceCount,
        const float* restQueryXyz,
        uint32_t queryCount,
        uint32_t worldCount,
        const FcdConfig& cfg
    );
    ~DirectedVtCudaEngine();

    DirectedVtCudaEngine(const DirectedVtCudaEngine&) = delete;
    DirectedVtCudaEngine& operator=(const DirectedVtCudaEngine&) = delete;

    void setBackend(FcdBackend backend);
    void reset();

    int32_t encodeDetect(
        const float* d_targetXyz,
        const float* d_queryXyz,
        const uint8_t* d_activeQueries,
        float queryRadius,
        uint32_t* d_vtQ,
        uint32_t* d_vtF,
        uint32_t* d_counters,
        uint32_t overrideMaxVt,
        cudaStream_t stream
    );

    int32_t encodeDetectNearest(
        const float* d_targetXyz,
        const float* d_queryXyz,
        const uint8_t* d_activeQueries,
        float queryRadius,
        int32_t* d_nearestFace,
        float* d_nearestDist2,
        cudaStream_t stream
    );

    int32_t detectRaw(
        const float* targetXyz,
        const float* queryXyz,
        float queryRadius,
        uint32_t* outVtQ,
        uint32_t* outVtF,
        FcdDetectStats* outStats
    );

private:
    struct Impl;
    Impl* impl = nullptr;
};

} // namespace fcd
