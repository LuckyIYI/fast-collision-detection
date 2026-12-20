#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace fcd {

struct CollisionMesh;

class SignedTransportCuda {
  public:
    SignedTransportCuda() = default;
    ~SignedTransportCuda();
    SignedTransportCuda(const SignedTransportCuda&) = delete;
    SignedTransportCuda& operator=(const SignedTransportCuda&) = delete;

    bool init(const CollisionMesh& mesh, const uint32_t* d_bodyIds = nullptr, int bodyFilter = 0);
    bool setReuse(bool enabled, cudaStream_t stream = nullptr);
    bool reuseEnabled() const { return d_retained != nullptr; }
    cudaError_t reset(cudaStream_t stream = nullptr);

    // Standalone current-pose Top-K (K = 4 or 8), cold or prev-ID reuse.
    cudaError_t encodeStandalone(
        cudaStream_t stream, const float* d_pos, float queryRadius,
        uint32_t* d_vtV, uint32_t* d_vtF, uint32_t* d_ee0, uint32_t* d_ee1,
        uint32_t* d_counts, uint32_t maxVt, uint32_t maxEe,
        bool preserveCounters, uint32_t topK);

    // STNC + Signed Fast: write up to K fresh STNC-ordered hits per owner into
    // d_vtHints / d_eeHints and update d_prevPos4. If motionSlot >= 0, skip work
    // on GPU when d_motionFlags[motionSlot] == 0 (CUDA Graph compatible).
    cudaError_t encodeFastDiscovery(
        cudaStream_t stream, const float* d_pos, float queryRadius,
        uint32_t* d_counts, const uint32_t* d_motionFlags, int motionSlot,
        uint32_t* d_vtHints, uint32_t* d_eeHints, float4* d_prevPos4,
        const uint32_t* d_inverse, uint32_t topK);

    // STNC + Signed Exact: read K STNC proposals per owner from d_stVtCand / d_stEeCand,
    // revalidate & deduplicate, traverse Signed Transport, emit exact Top-K winners
    // directly, and write exact winners back to d_stVtCand / d_stEeCand.
    cudaError_t encodeExactDiscovery(
        cudaStream_t stream, const float* d_pos, float queryRadius,
        uint32_t* d_vtV, uint32_t* d_vtF, uint32_t* d_ee0, uint32_t* d_ee1,
        uint32_t* d_counts, uint32_t maxVt, uint32_t maxEe, bool preserveCounters,
        uint32_t* d_stVtCand, uint32_t* d_stEeCand, const uint32_t* d_inverse,
        bool stRemap, const uint32_t* d_stFacePerm, const uint32_t* d_stEdgePerm,
        uint32_t topK);

  private:
    void release();

    uint32_t nv = 0, nt = 0, ne = 0;
    uint32_t leafT = 0, leafE = 0, bandsT = 0, bandsE = 0, outerT = 0, outerE = 0;
    bool directRing = false;
    int bodyFilter = 0;
    const uint32_t* d_bodies = nullptr; // borrowed from detector

    uint4* d_items = nullptr;
    uint32_t* d_order = nullptr;
    uint2* d_directory = nullptr;
    uint32_t* d_blocks = nullptr; // FcdSignedBlock (3 uints) or neighbours (uint)
    uint32_t* d_origToMat = nullptr;
    float4* d_geometry = nullptr;
    void* d_fine = nullptr;
    void* d_bands = nullptr;
    void* d_outer = nullptr;
    uint32_t* d_retained = nullptr;
    size_t retainedElems = 0;
};

} // namespace fcd
