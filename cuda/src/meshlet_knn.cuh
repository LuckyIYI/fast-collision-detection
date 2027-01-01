#pragma once

#include "collision_mesh.hpp"
#include "fcd_internal.cuh"

namespace fcd {

class MeshletKnnCuda {
public:
    float builtRadius = 0.0f;
    float lastRadius = 0.0f;
    bool builtHighRecall = false;
    bool builtSpatial = false;
    bool valid = false;

    MeshletKnnCuda(
        const CollisionMesh& mesh,
        float queryRadius,
#ifdef FCD_SPLIT
        bool highRecall, bool spatial, cudaStream_t initStream, const uint32_t* bodyIds, bool external, uint32_t stride
#else
        bool highRecall = false,
        bool spatial = false,
        cudaStream_t initStream = nullptr
#endif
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

#ifdef FCD_TEST_HOOKS
    // mode, steps since full discovery, step index, VT budget bits, state words, virtual samples.
    bool testState(uint32_t out[6]) const;
    // Anchor positions of the absolute CFL test, in the caller's vertex order.
    bool testAnchors(float* xyz) const;
    // Force the serial or the fork-join launch order.
    bool testSetSerialDag(bool serial);
    // Inject one non-local seed into the next VT input, using original vertex and face IDs.
    bool testSeedVt(uint32_t vertex, uint32_t face);
    // Read the hints the next step will consume for an original edge, and its reordered ID. With keep >= -1,
    // also clear the VT and EE caches and every hint except that edge's slot `keep` (-1 keeps none).
    bool testReverseHints(uint32_t edge, int32_t keep, uint32_t hints[4], uint32_t* reordered);
#endif

private:
    struct Impl;
    Impl* impl = nullptr;
};

} // namespace fcd
