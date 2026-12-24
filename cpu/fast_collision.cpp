// The portable library exports the same synchronous detector ABI. It
// consumes FastCollision's mesh and original labels on every platform.
#include "fast_collision.h"
#include "fcd_core.h"
#include "fcd_mesh.hpp"
#include "signed_transport.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

struct FcdDetector {
    fcd::SignedTransport transport;
    std::vector<uint32_t> edges;
    uint32_t vertexCount;
    uint32_t explicitMaxVT, explicitMaxEE;
    uint32_t maxVT, maxEE;
    uint32_t foundVT = 0, foundEE = 0;
    float radius;

    FcdDetector(fcd::CollisionMesh& mesh, const FcdConfig& config)
        : transport(mesh), edges(std::move(mesh.edges)), vertexCount(mesh.vertexCount),
          explicitMaxVT(config.max_vt_pairs), explicitMaxEE(config.max_ee_pairs),
          maxVT(fcd_core_resolve_max_pairs(mesh.vertexCount, config.max_vt_pairs, FCD_CAND_K)),
          maxEE(fcd_core_resolve_max_pairs(mesh.edgeCount, config.max_ee_pairs, FCD_CAND_K)),
          radius(fcd_core_resolve_query_radius(config.query_radius)) {}
};

extern "C" {
void fcd_default_config(FcdBackend backend, float queryRadius, FcdConfig* out) {
    if (out)
        *out = FcdConfig{backend, fcd_core_resolve_query_radius(queryRadius), 0, 0, 2, 1, 0};
}

FcdDetector* fcd_create(const float* rest, uint32_t nv, const uint32_t* faces, uint32_t nt,
                        const FcdConfig* config) {
    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_SIGNED_TRANSPORT, FCD_DEFAULT_QUERY_RADIUS, &cfg);
    if (config)
        cfg = *config;
    // Three edges per face and four possible writes per original edge.
    if (cfg.backend != FCD_BACKEND_SIGNED_TRANSPORT || !rest || !faces || !nv || !nt || nv > UINT32_MAX / 4 ||
        nt > UINT32_MAX / 12 || !fcd::CollisionMesh::facesAreInRange(faces, nt, nv) ||
        !fcd::CollisionMesh::positionsAreFinite(rest, nv))
        return nullptr;
    const float r = fcd_core_resolve_query_radius(cfg.query_radius);
    if (!std::isnormal(r * r))
        return nullptr;
    try {
        fcd::CollisionMesh mesh(rest, nv, faces, nt);
        std::unique_ptr<FcdDetector> handle = std::make_unique<FcdDetector>(mesh, cfg);
        return handle.release();
    } catch (...) {
        return nullptr;
    }
}

void fcd_destroy(FcdDetector* det) {
    delete det;
}

void fcd_reset(FcdDetector* det) {
    if (!det)
        return;
    (*det).transport.reset();
    (*det).foundVT = 0;
    (*det).foundEE = 0;
}

int32_t fcd_set_signed_transport_reuse(FcdDetector* det, int32_t enabled) {
    if (!det || !(*det).transport.setReuse(enabled != 0))
        return -1;
    return 0;
}

int32_t fcd_set_top_k(FcdDetector* det, int32_t topK) {
    if (!det || (topK != 4 && topK != 8))
        return -1;
    const uint32_t k = static_cast<uint32_t>(topK);
    if (!(*det).transport.setTopK(k))
        return -1;
    (*det).maxVT = fcd_core_resolve_max_pairs((*det).vertexCount, (*det).explicitMaxVT, k);
    (*det).maxEE = fcd_core_resolve_max_pairs(static_cast<uint32_t>((*det).edges.size() / 2), (*det).explicitMaxEE, k);
    return 0;
}

int32_t fcd_set_st_signed_discovery(FcdDetector*, int32_t) {
    return -1;
}

void fcd_get_pair_capacity(const FcdDetector* det, uint32_t* vt, uint32_t* ee) {
    if (vt)
        *vt = det ? (*det).maxVT : 0;
    if (ee)
        *ee = det ? (*det).maxEE : 0;
}

void fcd_get_result_capacity(const FcdDetector* det, uint32_t* vt, uint32_t* ee) {
    fcd_get_pair_capacity(det, vt, ee);
}

void fcd_get_found_counts(const FcdDetector* det, uint32_t* vt, uint32_t* ee) {
    if (vt)
        *vt = det ? (*det).foundVT : 0;
    if (ee)
        *ee = det ? (*det).foundEE : 0;
}

uint32_t fcd_edge_count(const FcdDetector* det) {
    return det ? static_cast<uint32_t>((*det).edges.size() / 2) : 0;
}

void fcd_get_edges(const FcdDetector* det, uint32_t* out) {
    if (det && out)
        std::copy((*det).edges.begin(), (*det).edges.end(), out);
}

int32_t fcd_detect_sized(FcdDetector* det, const float* xyz, float radius, uint32_t* v, uint32_t* f,
                         uint32_t* a, uint32_t* b, uint32_t vtCapacity, uint32_t eeCapacity,
                         FcdDetectStats* stats) {
    if (!det || !xyz || !stats)
        return -1;
    FcdDetector& owner = *det;
    fcd::SignedPairs vt{v, f, std::min(vtCapacity, owner.maxVT), 0};
    fcd::SignedPairs ee{a, b, std::min(eeCapacity, owner.maxEE), 0};
    if (!owner.transport.detect(xyz, radius > 0.f ? radius : owner.radius, vt, ee))
        return -1;
    owner.foundVT = vt.count;
    owner.foundEE = ee.count;
    *stats = FcdDetectStats{std::min(vt.count, vt.capacity), std::min(ee.count, ee.capacity), 0.};
    return 0;
}

int32_t fcd_detect(FcdDetector* det, const float* xyz, float radius, uint32_t* v, uint32_t* f, uint32_t* a,
                   uint32_t* b, FcdDetectStats* stats) {
    return fcd_detect_sized(det, xyz, radius, v, f, a, b, UINT32_MAX, UINT32_MAX, stats);
}

// This library has one backend, no stride tuning and no directed VT.
void fcd_set_backend(FcdDetector*, FcdBackend) {
}
void fcd_set_fast_budget(FcdDetector*, int) {
}
void fcd_set_bvh_high_recall(FcdDetector*, int) {
}
FcdDetector* fcd_create_directed_vt(const float*, uint32_t, const uint32_t*, uint32_t, const float*, uint32_t,
                                    uint32_t, const FcdConfig*) {
    return nullptr;
}
int32_t fcd_set_directed_groups(FcdDetector*, const uint32_t*, const uint32_t*) {
    return -1;
}
int32_t fcd_detect_directed_vt(FcdDetector*, const float*, const float*, float, uint32_t*, uint32_t*,
                               FcdDetectStats*) {
    return -1;
}
} // extern "C"
