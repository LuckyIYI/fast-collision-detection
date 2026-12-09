#pragma once

#include "collision_mesh.hpp"
#include "fcd_internal.cuh"

namespace fcd {

class MeshletKnnCuda {
public:
    float builtRadius = 0.0f;
    float lastRadius = 0.0f;
    bool builtHighRecall = false;
    bool valid = false;

    MeshletKnnCuda(
        const CollisionMesh& mesh,
        float queryRadius,
        bool highRecall = false,
        cudaStream_t initStream = nullptr
    );
    ~MeshletKnnCuda();

    MeshletKnnCuda(const MeshletKnnCuda&) = delete;
    MeshletKnnCuda& operator=(const MeshletKnnCuda&) = delete;

    cudaError_t reset(cudaStream_t stream);
    uint32_t stepIndex() const;

    cudaError_t encodeDetect(
        const float* d_pos,
        float queryRadius,
        uint32_t* d_vtV,
        uint32_t* d_vtF,
        uint32_t* d_ee0,
        uint32_t* d_ee1,
        uint32_t* d_counters,
        uint32_t maxVtPairs,
        uint32_t maxEePairs,
        cudaStream_t stream
    );

private:
    struct Impl;
    Impl* impl = nullptr;
};

} // namespace fcd
