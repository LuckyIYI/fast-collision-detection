#pragma once

#include "collision_mesh.hpp"
#include "fcd_internal.cuh"

namespace fcd {

class MeshletCcdCuda {
public:
    explicit MeshletCcdCuda(const CollisionMesh& mesh);
    ~MeshletCcdCuda();

    MeshletCcdCuda(const MeshletCcdCuda&) = delete;
    MeshletCcdCuda& operator=(const MeshletCcdCuda&) = delete;

    void reset(cudaStream_t stream);
    uint32_t activePairCapacity() const;
    bool reserveActivePairs(uint32_t minActivePairs);

    cudaError_t encodeDetectCCD(
        const float* d_pos0,
        const float* d_pos1,
        float queryRadius,
        uint32_t mode,
        uint32_t* d_vtV,
        uint32_t* d_vtF,
        uint32_t* d_ee0,
        uint32_t* d_ee1,
        uint32_t* d_counters,
        uint32_t maxVtPairs,
        uint32_t maxEePairs,
        cudaStream_t stream
    );

    cudaError_t encodeFilterPrimitiveCandidates(
        const float* d_pos0,
        const float* d_pos1,
        float queryRadius,
        uint32_t mode,
        int2* d_vfOverlaps,
        int2* d_eeOverlaps,
        uint32_t* d_counters,
        uint32_t maxVfOverlaps,
        uint32_t maxEeOverlaps,
        cudaStream_t stream
    );

private:
    struct Impl;
    Impl* impl = nullptr;
};

} // namespace fcd
