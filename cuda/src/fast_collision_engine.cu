#include "fast_collision.h"
#include "fast_collision_cuda.h"
#include "fcd_core.h"
#include "collision_mesh.hpp"
#include "fcd_internal.cuh"
#include "meshlet_knn.cuh"
#include "meshlet_ccd.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#if defined(_WIN32)
#define FCD_API
#else
#define FCD_API __attribute__((visibility("default")))
#endif

namespace fcd {

static inline bool cudaOk(cudaError_t err) {
    return err == cudaSuccess;
}

struct ScopedCudaDevice {
    int prevDevice = -1;
    bool switched = false;
    bool ok = false;

    explicit ScopedCudaDevice(int targetDevice) {
        if (targetDevice < 0) return;
        if (cudaGetDevice(&prevDevice) != cudaSuccess) return;
        if (prevDevice == targetDevice) {
            ok = true;
            return;
        }
        if (cudaSetDevice(targetDevice) == cudaSuccess) {
            switched = true;
            ok = true;
        }
    }

    ~ScopedCudaDevice() {
        if (switched && prevDevice >= 0) {
            if (cudaSetDevice(prevDevice) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

template <typename T>
static T* allocDevice(size_t count) {
    const size_t bytes = std::max<size_t>(16, count * sizeof(T));
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    return ptr;
}

template <typename T>
static T* uploadDevice(const std::vector<T>& data) {
    T* ptr = allocDevice<T>(data.size());
    if (!ptr) return nullptr;
    if (!data.empty()) {
        if (cudaMemcpy(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(ptr);
            return nullptr;
        }
    }
    return ptr;
}

template <typename T>
static T* allocZeroDevice(size_t count) {
    const size_t bytes = std::max<size_t>(16, count * sizeof(T));
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    if (cudaMemset(ptr, 0, bytes) != cudaSuccess) {
        cudaFree(ptr);
        return nullptr;
    }
    return ptr;
}

class FastCollisionCudaEngine {
public:
    CollisionMesh mesh;
    FcdConfig config{};
    bool stFastBudget = false;
    int bvhTopK = 4;
    uint32_t maxVtPairs = 0;
    uint32_t maxEePairs = 0;
    uint32_t hashBuckets = 16384;
    uint32_t stepCounter = 0;
    uint32_t stDetectCount = 0;
    uint32_t bvhDetectCount = 0;
    uint32_t lastBvhDetectStep = 0;

    // Static topology buffers
    uint32_t* d_faces = nullptr;
    uint32_t* d_edges = nullptr;
    uint32_t* d_vertGraph8 = nullptr;
    uint4*    d_vertAdj8 = nullptr;
    uint4*    d_vertAdj8Compact = nullptr;
    bool      canCompactVertAdj8 = false;
    bool      ringMore = false;  // some vertex has more than 8 neighbors
    uint32_t* d_faceAdj4 = nullptr;
    uint32_t* d_faceEdges = nullptr;
    uint32_t* d_edgeAdj8 = nullptr;
    uint32_t* d_vertFace2 = nullptr;

    // ST-kNN state buffers
    uint32_t* d_faceHashCount = nullptr;
    uint32_t* d_faceHashSlots = nullptr;
    StFaceGeo* d_stFaceGeo = nullptr;
    StEdgeGeo* d_stEdgeGeo = nullptr;
    uint32_t* d_vtCandA = nullptr;
    uint32_t* d_vtCandB = nullptr;
    uint32_t* d_eeCandA = nullptr;
    uint32_t* d_eeCandB = nullptr;
    uint32_t* d_vtRevA = nullptr;
    uint32_t* d_vtRevB = nullptr;
    uint32_t* d_eeRevA = nullptr;
    uint32_t* d_eeRevB = nullptr;
    float4*   d_stPrevPos4 = nullptr;
    uint32_t* d_stDoHashFlag = nullptr;
    uint32_t* d_stLongState = nullptr;
    uint32_t* d_stLongEdgeQueue = nullptr;
    bool      stHashStateMayBeSet = false;
    float     lastStRadius = 0.0f;

    // BVH8 state buffers
    Bvh8CudaParams bvh8FaceU{};
    Bvh8CudaParams bvh8EdgeU{};
    uint4*    d_bvh8FaceVerts = nullptr;
    uint4*    d_bvh8EdgeVerts = nullptr;
    uint4*    d_bvh8EdgeChildMaxIDs = nullptr;
    uint32_t* d_bvh8VertOrder = nullptr;
    Bvh8Node* d_bvh8FaceNodes = nullptr;
    Bvh8Node* d_bvh8EdgeNodes = nullptr;
    float4*   d_bvh8Pos4A = nullptr;
    float4*   d_bvh8Pos4B = nullptr;
    float4*   d_bvh8PredPos4 = nullptr;
    uint32_t* d_bvh8FastFlag = nullptr;
    uint32_t* d_bvh8PrevVt = nullptr;
    uint32_t* d_bvh8PrevEe = nullptr;
    uint2*    d_bvh8SweptRanges = nullptr;
    BvhBounds* d_bvh8FaceScratchA = nullptr;
    BvhBounds* d_bvh8FaceScratchB = nullptr;
    BvhBounds* d_bvh8EdgeScratchA = nullptr;
    BvhBounds* d_bvh8EdgeScratchB = nullptr;

    // GridHash state buffers (lazily allocated on first GRID_HASH use / setBackend)
    uint32_t     gridBuckets = 16384;
    uint32_t     gridFaceEntryCap = 0;
    uint32_t     gridEdgeEntryCap = 0;
    bool         gridReady = false;
    GridFaceRec* d_gridFaceBoxes = nullptr;
    GridEdgeRec* d_gridEdgeBoxes = nullptr;
    uint32_t*    d_gridFaceCount = nullptr;
    uint32_t*    d_gridEdgeCount = nullptr;
    uint32_t*    d_gridFaceOffset = nullptr;
    uint32_t*    d_gridEdgeOffset = nullptr;
    uint32_t*    d_gridFaceCursor = nullptr;
    uint32_t*    d_gridEdgeCursor = nullptr;
    uint32_t*    d_gridFaceBlockSums = nullptr;
    uint32_t*    d_gridEdgeBlockSums = nullptr;
    GridFaceRec* d_gridFaceSorted = nullptr;
    GridEdgeRec* d_gridEdgeSorted = nullptr;
    uint32_t*    d_gridOverflowCnt = nullptr;
    GridFaceRec* d_gridFaceOverflow = nullptr;
    GridEdgeRec* d_gridEdgeOverflow = nullptr;
    uint32_t*    d_gridVertOrder = nullptr;
    uint32_t*    d_gridEdgeOrder = nullptr;
    uint4*       d_gridPrevVt = nullptr;
    uint4*       d_gridPrevEe = nullptr;

    // Meshlet-kNN & Meshlet-CCD state (lazily constructed on first use)
    std::unique_ptr<MeshletKnnCuda> meshletKnn;
    std::unique_ptr<MeshletCcdCuda> meshletCcd;
    float*    d_standalonePos1 = nullptr;
    uint32_t* d_ccdVtV = nullptr;
    uint32_t* d_ccdVtF = nullptr;
    uint32_t* d_ccdEe0 = nullptr;
    uint32_t* d_ccdEe1 = nullptr;
    uint32_t* d_ccdCounters = nullptr;
    uint32_t  ccdVtCap = 0;
    uint32_t  ccdEeCap = 0;
    FcdCcdMode ccdMode = FCD_CCD_MODE_ST_HULL;
    uint32_t  lastCcdActivePairs = 0;

    // Standalone synchronous buffers + stream + events
    float*    d_standalonePos = nullptr;
    float*    h_pinnedPos = nullptr;
    uint32_t* d_standaloneVtV = nullptr;
    uint32_t* d_standaloneVtF = nullptr;
    uint32_t* d_standaloneEe0 = nullptr;
    uint32_t* d_standaloneEe1 = nullptr;
    uint32_t* d_standaloneCounters = nullptr;
    uint32_t* h_pinnedCounters = nullptr;
    // Pairs the last detectRaw found before clamping to the output capacity.
    uint32_t foundVt = 0u;
    uint32_t foundEe = 0u;

    int deviceId = -1;
    cudaStream_t stream = nullptr;
    cudaEvent_t evStart = nullptr;
    cudaEvent_t evStop = nullptr;
    bool valid = false;

    FastCollisionCudaEngine(
        const float* restPos,
        uint32_t vCount,
        const uint32_t* facesPtr,
        uint32_t fCount,
        const FcdConfig& cfg
    ) : mesh(restPos, vCount, facesPtr, fCount), config(cfg) {
        config.query_radius = fcd_core_resolve_query_radius(config.query_radius);
        if (config.bvh_stride == 0u) config.bvh_stride = 1u;

#ifdef FCD_BVH_TOP_K
        bvhTopK = static_cast<int>(fcd_core_resolve_bvh_top_k(config.bvh_stride, FCD_BVH_TOP_K));
#else
        bvhTopK = static_cast<int>(fcd_core_resolve_bvh_top_k(config.bvh_stride, 0u));
#endif
        const uint32_t v = mesh.vertexCount;
        const uint32_t f = mesh.faceCount;
        const uint32_t e = mesh.edgeCount;
        // Size for the largest backend so fcd_set_backend can reuse the output buffers.
        const uint32_t pairSlots = std::max(CAND_STRIDE, static_cast<uint32_t>(bvhTopK));
        maxVtPairs = fcd_core_resolve_max_pairs(v, config.max_vt_pairs, pairSlots);
        maxEePairs = fcd_core_resolve_max_pairs(e, config.max_ee_pairs, pairSlots);

        int devCount = 0;
        if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0) return;
        if (cudaGetDevice(&deviceId) != cudaSuccess || deviceId < 0) return;
        if (cudaStreamCreate(&stream) != cudaSuccess) return;
        if (cudaEventCreate(&evStart) != cudaSuccess) return;
        if (cudaEventCreate(&evStop) != cudaSuccess) return;

        // Upload static mesh topology
        d_faces      = uploadDevice(mesh.faces);
        d_edges      = uploadDevice(mesh.edges);
        d_vertGraph8 = uploadDevice(mesh.vertGraph8);
        d_faceAdj4   = uploadDevice(mesh.faceAdj4);
        d_faceEdges  = uploadDevice(mesh.faceEdges);
        d_edgeAdj8   = uploadDevice(mesh.edgeAdj8);
        d_vertFace2  = uploadDevice(mesh.vertFace2);

        std::vector<uint4> vertAdj4(mesh.vertAdjFull.size() / 4);
        std::memcpy(vertAdj4.data(), mesh.vertAdjFull.data(), vertAdj4.size() * sizeof(uint4));
        d_vertAdj8 = uploadDevice(vertAdj4);
        ringMore = mesh.vertAdjFull.size() > static_cast<size_t>(v) * 8u;
        canCompactVertAdj8 = !ringMore;  // 16-bit deltas cannot hold the overflow offset
        std::vector<uint4> vertAdjCompact(std::max<size_t>(1, v), make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u));
        auto packI16Pair = [](int16_t a, int16_t b) -> uint32_t {
            return static_cast<uint32_t>(static_cast<uint16_t>(a))
                 | (static_cast<uint32_t>(static_cast<uint16_t>(b)) << 16u);
        };
        for (uint32_t i = 0; i < v && canCompactVertAdj8; ++i) {
            int16_t d[8];
            const size_t base = static_cast<size_t>(i) * 8;
            for (uint32_t k = 0; k < 8u; ++k) {
                const uint32_t nb = mesh.vertAdj8[base + k];
                if (nb == INVALID_ID) {
                    d[k] = static_cast<int16_t>(-32768);
                } else {
                    const int64_t diff = static_cast<int64_t>(nb) - static_cast<int64_t>(i);
                    if (diff < -32767 || diff > 32767) {
                        canCompactVertAdj8 = false;
                        break;
                    }
                    d[k] = static_cast<int16_t>(diff);
                }
            }
            if (canCompactVertAdj8) {
                vertAdjCompact[i] = make_uint4(
                    packI16Pair(d[0], d[1]), packI16Pair(d[2], d[3]),
                    packI16Pair(d[4], d[5]), packI16Pair(d[6], d[7]));
            }
        }
        if (canCompactVertAdj8) {
            d_vertAdj8Compact = uploadDevice(vertAdjCompact);
        }

        // ST-kNN buffers (fcd_core_choose_hash_buckets returns a power of 2 >= 16384)
        const uint32_t hb = fcd_core_choose_hash_buckets(f, e);
        hashBuckets = hb;

        d_faceHashCount = allocZeroDevice<uint32_t>(static_cast<size_t>(hb) * 2u);
        d_faceHashSlots = allocZeroDevice<uint32_t>(static_cast<size_t>(hb) * 8u);
        // Per-step packed geometry: 48 bytes per face, 32 per edge (StFaceGeo / StEdgeGeo). Every
        // ST-kNN step rewrites all of it before reading, so it is left uninitialised.
        d_stFaceGeo     = allocDevice<StFaceGeo>(std::max<uint32_t>(1u, f));
        d_stEdgeGeo     = allocDevice<StEdgeGeo>(std::max<uint32_t>(1u, e));
        const size_t vtSlots = std::max<size_t>(1, static_cast<size_t>(v) * CAND_STRIDE);
        const size_t eeSlots = std::max<size_t>(1, static_cast<size_t>(e) * CAND_STRIDE);
        d_vtCandA       = allocDevice<uint32_t>(vtSlots);
        d_vtCandB       = allocDevice<uint32_t>(vtSlots);
        d_eeCandA       = allocDevice<uint32_t>(eeSlots);
        d_eeCandB       = allocDevice<uint32_t>(eeSlots);
        d_vtRevA        = allocDevice<uint32_t>(vtSlots);
        d_vtRevB        = allocDevice<uint32_t>(vtSlots);
        d_eeRevA        = allocDevice<uint32_t>(eeSlots);
        d_eeRevB        = allocDevice<uint32_t>(eeSlots);
        d_stPrevPos4    = allocZeroDevice<float4>(std::max<uint32_t>(1u, v));
        // [0..1] ping-pong CFL flags, [2] last build step, [3] its 1/cell (bits), [4] prev hash buf, [5] cur hash buf.
        d_stDoHashFlag    = allocZeroDevice<uint32_t>(6);
        // [0..1] slot 0 (long-edge queue count, warp cursor), [2..3] slot 1 (count, cursor).
        d_stLongState     = allocZeroDevice<uint32_t>(4);
        d_stLongEdgeQueue = allocDevice<uint32_t>(std::max<uint32_t>(1u, e));

        // BVH8 layout + component-aware spatial-median ordering (shared C++17 core)
        uint32_t fTotalNodes = 1u, eTotalNodes = 1u;
        fcd_core_build_bvh8_layout(f, v, maxVtPairs, config.query_radius, &bvh8FaceU, &fTotalNodes);
        fcd_core_build_bvh8_layout(e, v, maxEePairs, config.query_radius, &bvh8EdgeU, &eTotalNodes);

        const uint32_t idVectors = 2u * bvh8EdgeU.levelCount[0];
        const uint32_t childMaxCount = fcd_core_bvh8_edge_child_max_count(&bvh8EdgeU);
        std::vector<uint32_t> faceVertsRaw(static_cast<size_t>(f) * 4u);
        std::vector<uint32_t> edgeVertsRaw(static_cast<size_t>(e) * 4u);
        std::vector<uint32_t> vertOrder(v);
        std::vector<uint32_t> edgeLeafIdsRaw(static_cast<size_t>(idVectors) * 4u, 0u);
        std::vector<uint32_t> edgeChildMaxRaw(std::max<size_t>(4u, childMaxCount), 0u);
        fcd_core_build_bvh8_geometry_raw(
            mesh.restPositions.data(), v,
            mesh.faces.data(), f,
            mesh.edges.data(), e,
            mesh.compIds.data(),
            bvh8FaceU.numLevels, bvh8EdgeU.numLevels,
            faceVertsRaw.data(), edgeVertsRaw.data(), vertOrder.data(),
            edgeLeafIdsRaw.data(), edgeChildMaxRaw.data()
        );
        std::vector<uint4> faceVerts(f);
        for (uint32_t k = 0u; k < f; ++k) {
            const size_t base = static_cast<size_t>(k) * 4u;
            faceVerts[k] = make_uint4(faceVertsRaw[base + 0u], faceVertsRaw[base + 1u], faceVertsRaw[base + 2u], faceVertsRaw[base + 3u]);
        }
        std::vector<uint4> edgeVerts(static_cast<size_t>(e) + idVectors, make_uint4(0u, 0u, 0u, 0u));
        for (uint32_t k = 0u; k < e; ++k) {
            const size_t base = static_cast<size_t>(k) * 4u;
            edgeVerts[k] = make_uint4(edgeVertsRaw[base + 0u], edgeVertsRaw[base + 1u], edgeVertsRaw[base + 2u], edgeVertsRaw[base + 3u]);
        }
        for (uint32_t k = 0u; k < idVectors; ++k) {
            const size_t base = static_cast<size_t>(k) * 4u;
            edgeVerts[static_cast<size_t>(e) + k] = make_uint4(
                edgeLeafIdsRaw[base + 0u], edgeLeafIdsRaw[base + 1u],
                edgeLeafIdsRaw[base + 2u], edgeLeafIdsRaw[base + 3u]
            );
        }
        const size_t childMaxVecs = std::max<size_t>(1u, (childMaxCount + 3u) / 4u);
        std::vector<uint4> edgeChildMaxIDs(childMaxVecs, make_uint4(0u, 0u, 0u, 0u));
        for (size_t k = 0u; k < childMaxVecs; ++k) {
            const size_t base = k * 4u;
            edgeChildMaxIDs[k] = make_uint4(
                (base + 0u < edgeChildMaxRaw.size()) ? edgeChildMaxRaw[base + 0u] : 0u,
                (base + 1u < edgeChildMaxRaw.size()) ? edgeChildMaxRaw[base + 1u] : 0u,
                (base + 2u < edgeChildMaxRaw.size()) ? edgeChildMaxRaw[base + 2u] : 0u,
                (base + 3u < edgeChildMaxRaw.size()) ? edgeChildMaxRaw[base + 3u] : 0u
            );
        }

        d_bvh8FaceVerts = uploadDevice(faceVerts);
        d_bvh8EdgeVerts = uploadDevice(edgeVerts);
        d_bvh8EdgeChildMaxIDs = uploadDevice(edgeChildMaxIDs);
        d_bvh8VertOrder = uploadDevice(vertOrder);
        d_bvh8FaceNodes = allocZeroDevice<Bvh8Node>(std::max<uint32_t>(1u, fTotalNodes));
        // Edge nodes: compact tree, edge frame origin (16 bytes), relative compact tree (bvh8.cu).
        d_bvh8EdgeNodes = allocZeroDevice<Bvh8Node>(2u * std::max<uint32_t>(1u, eTotalNodes) + 1u);
        d_bvh8Pos4A     = allocZeroDevice<float4>(std::max<uint32_t>(1u, v));
        d_bvh8Pos4B     = allocZeroDevice<float4>(std::max<uint32_t>(1u, v));
        d_bvh8PredPos4  = allocZeroDevice<float4>(std::max<uint32_t>(1u, v));
        d_bvh8FastFlag  = allocZeroDevice<uint32_t>(1);
        d_bvh8PrevVt    = allocZeroDevice<uint32_t>(std::max<size_t>(1u, static_cast<size_t>(v) * bvhTopK));
        d_bvh8PrevEe    = allocZeroDevice<uint32_t>(std::max<size_t>(1u, static_cast<size_t>(e) * bvhTopK));
        d_bvh8SweptRanges = allocZeroDevice<uint2>(std::max<size_t>(1u, static_cast<size_t>(v) + e));

        uint32_t fScratchA = 1u, fScratchB = 1u, eScratchA = 1u, eScratchB = 1u;
        fcd_core_bvh8_scratch_counts(f, &fScratchA, &fScratchB);
        fcd_core_bvh8_scratch_counts(e, &eScratchA, &eScratchB);
        d_bvh8FaceScratchA = allocZeroDevice<BvhBounds>(fScratchA);
        d_bvh8FaceScratchB = allocZeroDevice<BvhBounds>(fScratchB);
        d_bvh8EdgeScratchA = allocZeroDevice<BvhBounds>(eScratchA);
        d_bvh8EdgeScratchB = allocZeroDevice<BvhBounds>(eScratchB);

        // GridHash bucket count (buffers allocated lazily via ensureGridHash)
        gridBuckets = (std::max(f, e) <= 8192u) ? 16384u : 65536u;

        // Standalone buffers
        d_standalonePos      = uploadDevice(mesh.restPositions);
        cudaHostAlloc(&h_pinnedPos, std::max<size_t>(16, static_cast<size_t>(v) * 3u * sizeof(float)), cudaHostAllocDefault);
        d_standaloneVtV      = allocZeroDevice<uint32_t>(maxVtPairs);
        d_standaloneVtF      = allocZeroDevice<uint32_t>(maxVtPairs);
        d_standaloneEe0      = allocZeroDevice<uint32_t>(maxEePairs);
        d_standaloneEe1      = allocZeroDevice<uint32_t>(maxEePairs);
        d_standaloneCounters = allocZeroDevice<uint32_t>(16);
        cudaHostAlloc(&h_pinnedCounters, 16 * sizeof(uint32_t), cudaHostAllocDefault);

        if (!d_faces || !d_edges || !d_vertGraph8 || !d_vertAdj8 || !d_faceAdj4 ||
            !d_faceEdges || !d_edgeAdj8 || !d_vertFace2 || !d_faceHashCount || !d_faceHashSlots ||
            !d_stFaceGeo || !d_stEdgeGeo ||
            !d_vtCandA || !d_vtCandB || !d_eeCandA || !d_eeCandB ||
            !d_vtRevA || !d_vtRevB || !d_eeRevA || !d_eeRevB ||
            !d_stPrevPos4 || !d_stDoHashFlag ||
            !d_stLongState || !d_stLongEdgeQueue || (canCompactVertAdj8 && !d_vertAdj8Compact) ||
            !d_bvh8FaceVerts || !d_bvh8EdgeVerts || !d_bvh8EdgeChildMaxIDs || !d_bvh8VertOrder ||
            !d_bvh8FaceNodes || !d_bvh8EdgeNodes ||
            !d_bvh8Pos4A || !d_bvh8Pos4B || !d_bvh8PredPos4 || !d_bvh8FastFlag ||
            !d_bvh8PrevVt || !d_bvh8PrevEe || !d_bvh8SweptRanges ||
            !d_bvh8FaceScratchA || !d_bvh8FaceScratchB ||
            !d_bvh8EdgeScratchA || !d_bvh8EdgeScratchB ||
            !d_standalonePos || !h_pinnedPos || !d_standaloneVtV || !d_standaloneVtF ||
            !d_standaloneEe0 || !d_standaloneEe1 || !d_standaloneCounters ||
            !h_pinnedCounters) {
            return;
        }

        if (!reset()) return;
        if (config.backend == FCD_BACKEND_GRID_HASH) {
            if (!ensureGridHash()) return;
        }
        if (config.backend == FCD_BACKEND_MESHLET_KNN) {
            const bool wantHigh = (config.meshlet_high_recall != 0u);
            meshletKnn = std::make_unique<MeshletKnnCuda>(mesh, config.query_radius, wantHigh, stream);
            if (!meshletKnn->valid || !cudaOk(cudaStreamSynchronize(stream))) {
                meshletKnn.reset();
                return;
            }
        }
        valid = true;
    }

    ~FastCollisionCudaEngine() {
        if (deviceId < 0) return;
        ScopedCudaDevice guard(deviceId);
        if (stream) (void)cudaStreamSynchronize(stream);
        meshletKnn.reset();
        cudaFree(d_faces);
        cudaFree(d_edges);
        cudaFree(d_vertGraph8);
        cudaFree(d_vertAdj8);
        cudaFree(d_vertAdj8Compact);
        cudaFree(d_faceAdj4);
        cudaFree(d_faceEdges);
        cudaFree(d_edgeAdj8);
        cudaFree(d_vertFace2);
        cudaFree(d_faceHashCount);
        cudaFree(d_faceHashSlots);
        cudaFree(d_stFaceGeo);
        cudaFree(d_stEdgeGeo);
        cudaFree(d_vtCandA);
        cudaFree(d_vtCandB);
        cudaFree(d_eeCandA);
        cudaFree(d_eeCandB);
        cudaFree(d_vtRevA);
        cudaFree(d_vtRevB);
        cudaFree(d_eeRevA);
        cudaFree(d_eeRevB);
        cudaFree(d_stPrevPos4);
        cudaFree(d_stDoHashFlag);
        cudaFree(d_stLongState);
        cudaFree(d_stLongEdgeQueue);
        cudaFree(d_bvh8FaceVerts);
        cudaFree(d_bvh8EdgeVerts);
        cudaFree(d_bvh8EdgeChildMaxIDs);
        cudaFree(d_bvh8VertOrder);
        cudaFree(d_bvh8FaceNodes);
        cudaFree(d_bvh8EdgeNodes);
        cudaFree(d_bvh8Pos4A);
        cudaFree(d_bvh8Pos4B);
        cudaFree(d_bvh8PredPos4);
        cudaFree(d_bvh8FastFlag);
        cudaFree(d_bvh8PrevVt);
        cudaFree(d_bvh8PrevEe);
        cudaFree(d_bvh8SweptRanges);
        cudaFree(d_bvh8FaceScratchA);
        cudaFree(d_bvh8FaceScratchB);
        cudaFree(d_bvh8EdgeScratchA);
        cudaFree(d_bvh8EdgeScratchB);
        cudaFree(d_gridFaceBoxes);
        cudaFree(d_gridEdgeBoxes);
        cudaFree(d_gridFaceCount);
        cudaFree(d_gridEdgeCount);
        cudaFree(d_gridFaceOffset);
        cudaFree(d_gridEdgeOffset);
        cudaFree(d_gridFaceCursor);
        cudaFree(d_gridEdgeCursor);
        cudaFree(d_gridFaceBlockSums);
        cudaFree(d_gridEdgeBlockSums);
        cudaFree(d_gridFaceSorted);
        cudaFree(d_gridEdgeSorted);
        cudaFree(d_gridOverflowCnt);
        cudaFree(d_gridFaceOverflow);
        cudaFree(d_gridEdgeOverflow);
        cudaFree(d_gridVertOrder);
        cudaFree(d_gridEdgeOrder);
        cudaFree(d_gridPrevVt);
        cudaFree(d_gridPrevEe);
        cudaFree(d_standalonePos);
        cudaFree(d_standalonePos1);
        cudaFree(d_ccdVtV);
        cudaFree(d_ccdVtF);
        cudaFree(d_ccdEe0);
        cudaFree(d_ccdEe1);
        cudaFree(d_ccdCounters);
        cudaFree(d_standaloneVtV);
        cudaFree(d_standaloneVtF);
        cudaFree(d_standaloneEe0);
        cudaFree(d_standaloneEe1);
        cudaFree(d_standaloneCounters);
        if (h_pinnedPos) cudaFreeHost(h_pinnedPos);
        if (h_pinnedCounters) cudaFreeHost(h_pinnedCounters);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
        if (stream) cudaStreamDestroy(stream);
    }

    bool ensureGridHash() {
        if (gridReady) return true;
        const uint32_t v = mesh.vertexCount;
        const uint32_t f = mesh.faceCount;
        const uint32_t e = mesh.edgeCount;
        const uint32_t gridBlocks = gridBuckets / 256u;
        gridFaceEntryCap = std::max<uint32_t>(f * 6u, 4096u);
        gridEdgeEntryCap = std::max<uint32_t>(e * 6u, 4096u);

        d_gridFaceBoxes     = allocZeroDevice<GridFaceRec>(std::max<size_t>(1, f));
        d_gridEdgeBoxes     = allocZeroDevice<GridEdgeRec>(std::max<size_t>(1, e));
        d_gridFaceCount     = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridEdgeCount     = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridFaceOffset    = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridEdgeOffset    = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridFaceCursor    = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridEdgeCursor    = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridFaceBlockSums = allocZeroDevice<uint32_t>(std::max<size_t>(1, gridBlocks));
        d_gridEdgeBlockSums = allocZeroDevice<uint32_t>(std::max<size_t>(1, gridBlocks));
        d_gridFaceSorted    = allocZeroDevice<GridFaceRec>(gridFaceEntryCap);
        d_gridEdgeSorted    = allocZeroDevice<GridEdgeRec>(gridEdgeEntryCap);
        d_gridOverflowCnt   = allocZeroDevice<uint32_t>(4);
        d_gridFaceOverflow  = allocZeroDevice<GridFaceRec>(std::max<size_t>(1, f));
        d_gridEdgeOverflow  = allocZeroDevice<GridEdgeRec>(std::max<size_t>(1, e));
        d_gridPrevVt        = allocZeroDevice<uint4>(std::max<size_t>(1, v));
        d_gridPrevEe        = allocZeroDevice<uint4>(std::max<size_t>(1, e));

        // Rest-pose Morton query order for warp-coherent cell lookups.
        float minX = 1e30f, minY = 1e30f, minZ = 1e30f;
        float maxX = -1e30f, maxY = -1e30f, maxZ = -1e30f;
        for (uint32_t i = 0; i < v; ++i) {
            const float x = mesh.restPositions[i * 3 + 0];
            const float y = mesh.restPositions[i * 3 + 1];
            const float z = mesh.restPositions[i * 3 + 2];
            if (x < minX) minX = x; if (x > maxX) maxX = x;
            if (y < minY) minY = y; if (y > maxY) maxY = y;
            if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
        }
        const float invX = 1.0f / fmaxf(maxX - minX, 1e-6f);
        const float invY = 1.0f / fmaxf(maxY - minY, 1e-6f);
        const float invZ = 1.0f / fmaxf(maxZ - minZ, 1e-6f);
        auto expand10 = [](uint32_t x) -> uint32_t {
            x &= 0x3FFu;
            x = (x | (x << 16)) & 0x030000FFu;
            x = (x | (x << 8))  & 0x0300F00Fu;
            x = (x | (x << 4))  & 0x030C30C3u;
            x = (x | (x << 2))  & 0x09249249u;
            return x;
        };
        auto morton = [&](float x, float y, float z) -> uint32_t {
            const uint32_t ix = static_cast<uint32_t>(fminf(fmaxf((x - minX) * invX, 0.0f), 1.0f) * 1023.0f);
            const uint32_t iy = static_cast<uint32_t>(fminf(fmaxf((y - minY) * invY, 0.0f), 1.0f) * 1023.0f);
            const uint32_t iz = static_cast<uint32_t>(fminf(fmaxf((z - minZ) * invZ, 0.0f), 1.0f) * 1023.0f);
            return expand10(ix) | (expand10(iy) << 1) | (expand10(iz) << 2);
        };
        std::vector<std::pair<uint32_t, uint32_t>> vKeys(v);
        for (uint32_t i = 0; i < v; ++i) {
            vKeys[i] = { morton(mesh.restPositions[i * 3], mesh.restPositions[i * 3 + 1], mesh.restPositions[i * 3 + 2]), i };
        }
        std::sort(vKeys.begin(), vKeys.end());
        std::vector<uint32_t> hVertOrder(v);
        for (uint32_t i = 0; i < v; ++i) hVertOrder[i] = vKeys[i].second;
        d_gridVertOrder = uploadDevice(hVertOrder);

        std::vector<std::pair<uint32_t, uint32_t>> eKeys(e);
        for (uint32_t i = 0; i < e; ++i) {
            const uint32_t a = mesh.edges[i * 2 + 0], b = mesh.edges[i * 2 + 1];
            const float mx = 0.5f * (mesh.restPositions[a * 3 + 0] + mesh.restPositions[b * 3 + 0]);
            const float my = 0.5f * (mesh.restPositions[a * 3 + 1] + mesh.restPositions[b * 3 + 1]);
            const float mz = 0.5f * (mesh.restPositions[a * 3 + 2] + mesh.restPositions[b * 3 + 2]);
            eKeys[i] = { morton(mx, my, mz), i };
        }
        std::sort(eKeys.begin(), eKeys.end());
        std::vector<uint32_t> hEdgeOrder(e);
        for (uint32_t i = 0; i < e; ++i) hEdgeOrder[i] = eKeys[i].second;
        d_gridEdgeOrder = uploadDevice(hEdgeOrder);

        if (!d_gridFaceBoxes || !d_gridEdgeBoxes || !d_gridFaceCount || !d_gridEdgeCount ||
            !d_gridFaceOffset || !d_gridEdgeOffset || !d_gridFaceCursor || !d_gridEdgeCursor ||
            !d_gridFaceBlockSums || !d_gridEdgeBlockSums || !d_gridFaceSorted || !d_gridEdgeSorted ||
            !d_gridOverflowCnt || !d_gridFaceOverflow || !d_gridEdgeOverflow ||
            !d_gridVertOrder || !d_gridEdgeOrder || !d_gridPrevVt || !d_gridPrevEe) {
            return false;
        }
        if (!cudaOk(cudaMemsetAsync(d_gridPrevVt, 0xFF, std::max<size_t>(1, v) * sizeof(uint4), stream))) return false;
        if (!cudaOk(cudaMemsetAsync(d_gridPrevEe, 0xFF, std::max<size_t>(1, e) * sizeof(uint4), stream))) return false;
        if (!cudaOk(cudaStreamSynchronize(stream))) return false;
        gridReady = true;
        return true;
    }

    void setBackend(FcdBackend backend) {
        const bool changed = (config.backend != backend);
        config.backend = backend;
        if (backend == FCD_BACKEND_GRID_HASH) {
            ScopedCudaDevice guard(deviceId);
            if (!guard.ok) return;
            if (!gridReady) {
                (void)ensureGridHash();
            } else if (changed && d_gridPrevVt && d_gridPrevEe) {
                (void)cudaMemsetAsync(d_gridPrevVt, 0xFF, std::max<size_t>(1, static_cast<size_t>(mesh.vertexCount)) * sizeof(uint4), stream);
                (void)cudaMemsetAsync(d_gridPrevEe, 0xFF, std::max<size_t>(1, static_cast<size_t>(mesh.edgeCount)) * sizeof(uint4), stream);
                (void)cudaStreamSynchronize(stream);
            }
        }
        if (backend == FCD_BACKEND_MESHLET_KNN) {
            ScopedCudaDevice guard(deviceId);
            if (!guard.ok) return;
            const bool wantHigh = (config.meshlet_high_recall != 0u);
            if (!meshletKnn || meshletKnn->builtHighRecall != wantHigh) {
                if (meshletKnn) {
                    (void)cudaStreamSynchronize(stream);
                }
                meshletKnn = std::make_unique<MeshletKnnCuda>(mesh, config.query_radius, wantHigh, stream);
                if (meshletKnn && !meshletKnn->valid) {
                    meshletKnn.reset();
                } else if (meshletKnn) {
                    (void)cudaStreamSynchronize(stream);
                }
            } else if (changed) {
                if (cudaOk(meshletKnn->reset(stream))) {
                    (void)cudaStreamSynchronize(stream);
                }
            }
        }
    }

    bool reset() {
        ScopedCudaDevice guard(deviceId);
        if (!guard.ok) return false;
        const size_t vtBytes = std::max<size_t>(1, static_cast<size_t>(mesh.vertexCount) * CAND_STRIDE) * sizeof(uint32_t);
        const size_t eeBytes = std::max<size_t>(1, static_cast<size_t>(mesh.edgeCount) * CAND_STRIDE) * sizeof(uint32_t);
        bool ok = true;
        ok = cudaOk(cudaMemsetAsync(d_vtCandA, 0xFF, vtBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_vtCandB, 0xFF, vtBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_eeCandA, 0xFF, eeBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_eeCandB, 0xFF, eeBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_vtRevA, 0xFF, vtBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_vtRevB, 0xFF, vtBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_eeRevA, 0xFF, eeBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_eeRevB, 0xFF, eeBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_standaloneCounters, 0, 2 * sizeof(uint32_t), stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_bvh8FastFlag, 0, sizeof(uint32_t), stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_stDoHashFlag, 0, 6 * sizeof(uint32_t), stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_stLongState, 0, 4 * sizeof(uint32_t), stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_faceHashCount, 0, static_cast<size_t>(hashBuckets) * 2u * sizeof(uint32_t), stream)) && ok;
        if (d_bvh8PrevVt && d_bvh8PrevEe) {
            ok = cudaOk(cudaMemsetAsync(d_bvh8PrevVt, 0xFF, static_cast<size_t>(mesh.vertexCount) * bvhTopK * sizeof(uint32_t), stream)) && ok;
            ok = cudaOk(cudaMemsetAsync(d_bvh8PrevEe, 0xFF, static_cast<size_t>(mesh.edgeCount) * bvhTopK * sizeof(uint32_t), stream)) && ok;
        }
        if (d_gridPrevVt && d_gridPrevEe) {
            ok = cudaOk(cudaMemsetAsync(d_gridPrevVt, 0xFF, std::max<size_t>(1, static_cast<size_t>(mesh.vertexCount)) * sizeof(uint4), stream)) && ok;
            ok = cudaOk(cudaMemsetAsync(d_gridPrevEe, 0xFF, std::max<size_t>(1, static_cast<size_t>(mesh.edgeCount)) * sizeof(uint4), stream)) && ok;
        }
        if (meshletKnn) {
            ok = cudaOk(meshletKnn->reset(stream)) && ok;
        }
        ok = cudaOk(cudaStreamSynchronize(stream)) && ok;
        stHashStateMayBeSet = false;
        lastStRadius = 0.0f;
        h_pinnedCounters[0] = 0u;
        h_pinnedCounters[1] = 0u;
        foundVt = 0u;
        foundEe = 0u;
        stepCounter = 0u;
        stDetectCount = 0u;
        bvhDetectCount = 0u;
        if (meshletCcd) meshletCcd->reset(stream);
        return ok;
    }

    int32_t encodeDetect(
        const float* d_pos,
        float queryRadius,
        uint32_t* d_vtV,
        uint32_t* d_vtF,
        uint32_t* d_ee0,
        uint32_t* d_ee1,
        uint32_t* d_counters,
        uint32_t overrideMaxVt,
        uint32_t overrideMaxEe,
        cudaStream_t targetStream
    ) {
        ScopedCudaDevice guard(deviceId);
        if (!guard.ok) return -1;
        const float qR = (queryRadius > 0.0f) ? queryRadius : config.query_radius;
        const uint32_t maxVt = (overrideMaxVt > 0u) ? overrideMaxVt : maxVtPairs;
        const uint32_t maxEe = (overrideMaxEe > 0u) ? overrideMaxEe : maxEePairs;

        if (config.backend == FCD_BACKEND_BVH8) {
            const uint32_t stride = std::max<uint32_t>(1u, config.bvh_stride);
            const uint32_t step = stepCounter;
            if ((step % stride) == 0u && bvhDetectCount > 0u && step - lastBvhDetectStep != stride) {
                bvhDetectCount = 0u;
            }
            uint32_t bvhPingIdx = 0u;
            if (!fcd_core_prepare_bvh8_step(
                    &stepCounter, &bvhDetectCount, config.bvh_stride, qR, maxVt, maxEe,
                    &bvh8FaceU, &bvh8EdgeU, &bvhPingIdx, nullptr)) {
                return 0;
            }
            lastBvhDetectStep = step;
            const bool bvhPing = (bvhPingIdx == 0u);
            float4* curPos4 = bvhPing ? d_bvh8Pos4A : d_bvh8Pos4B;
            const float4* prevPos4 = bvhPing ? d_bvh8Pos4B : d_bvh8Pos4A;

            const cudaError_t err = launchBvh8(
                bvh8FaceU, bvh8EdgeU, bvhTopK,
                d_pos, prevPos4, curPos4, d_bvh8PredPos4, d_bvh8FastFlag, d_bvh8VertOrder,
                d_bvh8FaceVerts, d_bvh8EdgeVerts, d_bvh8EdgeChildMaxIDs, d_vertAdj8, ringMore,
                d_bvh8FaceNodes, d_bvh8EdgeNodes,
                d_bvh8FaceScratchA, d_bvh8FaceScratchB,
                d_bvh8EdgeScratchA, d_bvh8EdgeScratchB,
                d_counters, d_vtV, d_vtF, d_ee0, d_ee1,
                d_bvh8PrevVt, d_bvh8PrevEe, d_bvh8SweptRanges,
                targetStream
            );
            return cudaOk(err) ? 1 : -1;
        }

        if (config.backend == FCD_BACKEND_MESHLET_KNN) {
            const bool wantHigh = (config.meshlet_high_recall != 0u);
            const bool needsRebuild = !meshletKnn
                || meshletKnn->builtHighRecall != wantHigh
                || qR > meshletKnn->builtRadius * 1.5f
                || qR < meshletKnn->builtRadius * 0.67f;
            if (needsRebuild) {
                // Rebuilding allocates/uploads on the host and is illegal during CUDA Graph capture.
                cudaStreamCaptureStatus capStatus = cudaStreamCaptureStatusNone;
                if (!cudaOk(cudaStreamIsCapturing(targetStream, &capStatus))
                    || capStatus != cudaStreamCaptureStatusNone) {
                    return -1;
                }
                if (meshletKnn) {
                    if (!cudaOk(cudaStreamSynchronize(targetStream))) return -1;
                }
                meshletKnn = std::make_unique<MeshletKnnCuda>(mesh, qR, wantHigh, targetStream);
                if (!meshletKnn || !meshletKnn->valid) {
                    meshletKnn.reset();
                    return -1;
                }
            } else if (std::fabs(qR - meshletKnn->lastRadius) > 1e-6f * std::max(meshletKnn->builtRadius, 1e-6f)
                       && meshletKnn->stepIndex() > 0u) {
                // Query radius changed within [0.67x, 1.5x] of builtRadius: restart temporal reuse
                // asynchronously on targetStream (CUDA Graph capturable) so newly in-range pairs
                // are not missed until the next periodic discovery stride.
                if (!cudaOk(meshletKnn->reset(targetStream))) return -1;
            }
            ++stepCounter;
            const cudaError_t err = meshletKnn->encodeDetect(
                d_pos, qR, d_vtV, d_vtF, d_ee0, d_ee1, d_counters, maxVt, maxEe, targetStream
            );
            return cudaOk(err) ? 1 : -1;
        }

        if (config.backend == FCD_BACKEND_GRID_HASH) {
            if (!gridReady && !ensureGridHash()) return -1;
            ++stepCounter;
            GridHashCudaParams gridU{};
            gridU.vertexCount    = mesh.vertexCount;
            gridU.faceCount      = mesh.faceCount;
            gridU.edgeCount      = mesh.edgeCount;
            gridU.maxVtPairs     = maxVt;
            gridU.maxEePairs     = maxEe;
            gridU.hashBuckets    = gridBuckets;
            gridU.hashMask       = gridBuckets - 1u;
            gridU.numBlocks      = gridBuckets / 256u;
            const float maxHEF   = 0.75f * mesh.avgEdgeLen;
            const float maxHEE   = 0.65f * mesh.avgEdgeLen;
            const float cellF    = qR + maxHEF;
            const float cellE    = qR + 2.0f * maxHEE;
            gridU.invCellF       = 1.0f / cellF;
            gridU.invCellE       = 1.0f / cellE;
            gridU.queryRadiusSq  = qR * qR;
            gridU.queryRadius    = qR;
            gridU.faceEntryCap   = gridFaceEntryCap;
            gridU.edgeEntryCap   = gridEdgeEntryCap;
            gridU.maxHalfExtentF = maxHEF;
            gridU.maxHalfExtentE = maxHEE;
            gridU.cellSizeF      = cellF;
            gridU.cellSizeE      = cellE;
            gridU.pad0           = 0u;
            gridU.pad1           = 0u;

            const cudaError_t err = launchGridHash(
                gridU,
                d_pos, d_faces, d_edges, d_vertAdj8, ringMore,
                d_gridFaceBoxes, d_gridEdgeBoxes,
                d_gridFaceCount, d_gridEdgeCount,
                d_gridFaceOffset, d_gridEdgeOffset,
                d_gridFaceCursor, d_gridEdgeCursor,
                d_gridFaceBlockSums, d_gridEdgeBlockSums,
                d_gridFaceSorted, d_gridEdgeSorted,
                d_gridOverflowCnt, d_gridFaceOverflow, d_gridEdgeOverflow,
                d_gridVertOrder, d_gridEdgeOrder, d_gridPrevVt, d_gridPrevEe,
                d_counters, d_vtV, d_vtF, d_ee0, d_ee1,
                targetStream
            );
            return cudaOk(err) ? 1 : -1;
        }

        // ST-kNN backend
        ++stepCounter;
        StCudaParams stU{};
        uint32_t pingIdx = 0u;
        int32_t cflCheckInt = 0;
        fcd_core_prepare_st_step(
            &stDetectCount, config.hash_stride,
            mesh.vertexCount, mesh.faceCount, mesh.edgeCount, hashBuckets,
            qR, mesh.avgEdgeLen, maxVt, maxEe,
            &stU, &pingIdx, &cflCheckInt
        );
        fcd_core_track_st_radius(&lastStRadius, &stU, &cflCheckInt);
        const bool doHashActive = (stU.doHash & FCD_ST_DO_HASH_MASK) != 0u;
        const bool cflCheck = (cflCheckInt != 0);
        bool forgetBuild = false;
        if (doHashActive || cflCheck) {
            stHashStateMayBeSet = true;
        } else if (stHashStateMayBeSet) {
            forgetBuild = true;
            stHashStateMayBeSet = false;
        }
        if (stFastBudget) {
            stU.doHash |= FCD_ST_FLAG_FAST_BUDGET;
        }
        assert(stU.hashBuckets == hashBuckets && (hashBuckets & 3u) == 0u);
        assert(((stU.doHash & FCD_ST_FLAG_FAST_BUDGET) != 0u) == stFastBudget);
        const bool ping = (pingIdx == 0u);
        const uint32_t* vtIn     = ping ? d_vtCandA : d_vtCandB;
        uint32_t*       vtOut    = ping ? d_vtCandB : d_vtCandA;
        const uint32_t* eeIn     = ping ? d_eeCandA : d_eeCandB;
        uint32_t*       eeOut    = ping ? d_eeCandB : d_eeCandA;
        uint32_t*       vtRevIn  = ping ? d_vtRevA : d_vtRevB;
        uint32_t*       vtRevOut = ping ? d_vtRevB : d_vtRevA;
        uint32_t*       eeRevIn  = ping ? d_eeRevA : d_eeRevB;
        uint32_t*       eeRevOut = ping ? d_eeRevB : d_eeRevA;

        const void* stAdjPtr = canCompactVertAdj8
            ? static_cast<const void*>(d_vertAdj8Compact)
            : static_cast<const void*>(d_vertAdj8);
        const cudaError_t err = launchStKnn(
            stU, cflCheck, forgetBuild, canCompactVertAdj8, ringMore, stFastBudget,
            d_pos, d_stPrevPos4, d_stDoHashFlag,
            d_stLongState, d_stLongEdgeQueue,
            d_faces, d_edges,
            d_vertGraph8, stAdjPtr, d_faceAdj4, d_faceEdges, d_edgeAdj8, d_vertFace2,
            d_faceHashCount, d_faceHashSlots,
            d_stFaceGeo, d_stEdgeGeo,
            vtIn, vtOut, eeIn, eeOut,
            vtRevIn, vtRevOut, eeRevIn, eeRevOut,
            d_counters, d_vtV, d_vtF, d_ee0, d_ee1,
            targetStream
        );
        return cudaOk(err) ? 1 : -1;
    }

    int32_t detectRaw(
        const float* positionsPtr,
        float queryRadius,
        uint32_t* outVtV,
        uint32_t* outVtF,
        uint32_t* outEe0,
        uint32_t* outEe1,
        FcdDetectStats* outStats
    ) {
        foundVt = 0u;
        foundEe = 0u;
        ScopedCudaDevice guard(deviceId);
        if (!guard.ok) return -1;
        const size_t posBytes = static_cast<size_t>(mesh.vertexCount) * 3u * sizeof(float);
        const bool willSkip = (config.backend == FCD_BACKEND_BVH8)
                           && (fcd_core_will_skip_bvh8_step(stepCounter, config.bvh_stride) != 0);

        double gpuMs = 0.0;
        if (!willSkip) {
            std::memcpy(h_pinnedPos, positionsPtr, posBytes);
            if (!cudaOk(cudaMemcpyAsync(d_standalonePos, h_pinnedPos, posBytes, cudaMemcpyHostToDevice, stream))) {
                return -1;
            }
            cudaEventRecord(evStart, stream);
            const int32_t encoded = encodeDetect(
                d_standalonePos, queryRadius,
                d_standaloneVtV, d_standaloneVtF,
                d_standaloneEe0, d_standaloneEe1,
                d_standaloneCounters,
                0u, 0u, stream
            );
            if (encoded < 0) return -1;
            cudaEventRecord(evStop, stream);
            cudaMemcpyAsync(h_pinnedCounters, d_standaloneCounters, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
            if (!cudaOk(cudaStreamSynchronize(stream))) return -1;

            float elapsedMs = 0.0f;
            cudaEventElapsedTime(&elapsedMs, evStart, evStop);
            gpuMs = static_cast<double>(elapsedMs);
        } else {
            // Skipped amortized BVH8 step: advance stepCounter, bill 0.0 ms, reuse cached pairs.
            ++stepCounter;
            gpuMs = 0.0;
        }

        foundVt = h_pinnedCounters[0];
        foundEe = h_pinnedCounters[1];
        const uint32_t vtCnt = std::min(h_pinnedCounters[0], maxVtPairs);
        const uint32_t eeCnt = std::min(h_pinnedCounters[1], maxEePairs);

        if (outVtV && outVtF && vtCnt > 0u) {
            cudaMemcpyAsync(outVtV, d_standaloneVtV, vtCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(outVtF, d_standaloneVtF, vtCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        }
        if (outEe0 && outEe1 && eeCnt > 0u) {
            cudaMemcpyAsync(outEe0, d_standaloneEe0, eeCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(outEe1, d_standaloneEe1, eeCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        }
        if ((outVtV && outVtF && vtCnt > 0u) || (outEe0 && outEe1 && eeCnt > 0u)) {
            if (!cudaOk(cudaStreamSynchronize(stream))) return -1;
        }

        if (outStats) {
            outStats->vt_count = vtCnt;
            outStats->ee_count = eeCnt;
            outStats->gpu_ms = gpuMs;
        }
        return 0;
    }

    uint32_t ccdActivePairCapacity() {
        if (!meshletCcd) meshletCcd = std::make_unique<MeshletCcdCuda>(mesh);
        return meshletCcd ? meshletCcd->activePairCapacity() : 0u;
    }

    bool reserveCcdActivePairs(uint32_t minPairs) {
        if (!meshletCcd) meshletCcd = std::make_unique<MeshletCcdCuda>(mesh);
        return meshletCcd && meshletCcd->reserveActivePairs(minPairs);
    }

    bool ensureCcdOutputCapacities(uint32_t vtCap, uint32_t eeCap) {
        if (vtCap > ccdVtCap) {
            const uint32_t doubled = (ccdVtCap <= UINT32_MAX / 2u) ? (ccdVtCap * 2u) : vtCap;
            const uint32_t target = std::max(vtCap, doubled);
            uint32_t* newV = allocDevice<uint32_t>(target);
            uint32_t* newF = allocDevice<uint32_t>(target);
            if (!newV || !newF) {
                cudaFree(newV);
                cudaFree(newF);
                return false;
            }
            cudaFree(d_ccdVtV);
            cudaFree(d_ccdVtF);
            d_ccdVtV = newV;
            d_ccdVtF = newF;
            ccdVtCap = target;
        }
        if (eeCap > ccdEeCap) {
            const uint32_t doubled = (ccdEeCap <= UINT32_MAX / 2u) ? (ccdEeCap * 2u) : eeCap;
            const uint32_t target = std::max(eeCap, doubled);
            uint32_t* new0 = allocDevice<uint32_t>(target);
            uint32_t* new1 = allocDevice<uint32_t>(target);
            if (!new0 || !new1) {
                cudaFree(new0);
                cudaFree(new1);
                return false;
            }
            cudaFree(d_ccdEe0);
            cudaFree(d_ccdEe1);
            d_ccdEe0 = new0;
            d_ccdEe1 = new1;
            ccdEeCap = target;
        }
        return true;
    }

    int32_t encodeDetectCCD(
        const float* d_pos0, const float* d_pos1, float queryRadius,
        uint32_t* d_vtV, uint32_t* d_vtF, uint32_t* d_ee0, uint32_t* d_ee1,
        uint32_t* d_counters, uint32_t capVt, uint32_t capEe, cudaStream_t s
    ) {
        if (std::isnan(queryRadius)) return FCD_STATUS_ERROR;
        if (!meshletCcd) meshletCcd = std::make_unique<MeshletCcdCuda>(mesh);
        float qR = (queryRadius >= 0.0f) ? queryRadius : config.query_radius;
        cudaError_t err = meshletCcd->encodeDetectCCD(
            d_pos0, d_pos1, qR, static_cast<uint32_t>(ccdMode),
            d_vtV, d_vtF, d_ee0, d_ee1, d_counters, capVt, capEe, s);
        return cudaOk(err) ? 1 : FCD_STATUS_ERROR;
    }

    int32_t detectCCDRaw(
        const float* pos0Ptr, const float* pos1Ptr, float queryRadius,
        uint32_t* outVtV, uint32_t* outVtF, uint32_t* outEe0, uint32_t* outEe1,
        uint32_t vtCap, uint32_t eeCap, FcdDetectStats* outStats
    ) {
        if (std::isnan(queryRadius)) return FCD_STATUS_ERROR;
        if ((outVtV == nullptr) != (outVtF == nullptr)) return FCD_STATUS_ERROR;
        if ((outEe0 == nullptr) != (outEe1 == nullptr)) return FCD_STATUS_ERROR;

        const size_t posBytes = static_cast<size_t>(mesh.vertexCount) * 3u * sizeof(float);
        if (!d_standalonePos1) d_standalonePos1 = allocDevice<float>(static_cast<size_t>(mesh.vertexCount) * 3u);
        if (!d_ccdCounters) d_ccdCounters = allocZeroDevice<uint32_t>(4);
        if (!d_standalonePos1 || !d_ccdCounters) return FCD_STATUS_ERROR;

        const uint32_t writeVtCap = (outVtV && outVtF) ? vtCap : 0u;
        const uint32_t writeEeCap = (outEe0 && outEe1) ? eeCap : 0u;
        if (!ensureCcdOutputCapacities(writeVtCap, writeEeCap)) return FCD_STATUS_ERROR;
        if (!meshletCcd) meshletCcd = std::make_unique<MeshletCcdCuda>(mesh);

        if (!cudaOk(cudaMemcpyAsync(d_standalonePos, pos0Ptr, posBytes, cudaMemcpyHostToDevice, stream)) ||
            !cudaOk(cudaMemcpyAsync(d_standalonePos1, pos1Ptr, posBytes, cudaMemcpyHostToDevice, stream))) {
            return FCD_STATUS_ERROR;
        }

        uint32_t hCnt[3] = {0u, 0u, 0u};
        double gpuMs = 0.0;
        while (true) {
            const uint32_t curActiveCap = meshletCcd->activePairCapacity();
            cudaEventRecord(evStart, stream);
            int32_t rc = encodeDetectCCD(
                d_standalonePos, d_standalonePos1, queryRadius,
                writeVtCap > 0u ? d_ccdVtV : nullptr,
                writeVtCap > 0u ? d_ccdVtF : nullptr,
                writeEeCap > 0u ? d_ccdEe0 : nullptr,
                writeEeCap > 0u ? d_ccdEe1 : nullptr,
                d_ccdCounters, writeVtCap, writeEeCap, stream
            );
            cudaEventRecord(evStop, stream);
            cudaMemcpyAsync(hCnt, d_ccdCounters, 3 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
            if (!cudaOk(cudaStreamSynchronize(stream)) || rc < 0) return FCD_STATUS_ERROR;

            float ms = 0.0f;
            cudaEventElapsedTime(&ms, evStart, evStop);
            gpuMs = static_cast<double>(ms);

            if (hCnt[2] > curActiveCap) {
                if (!meshletCcd->reserveActivePairs(hCnt[2])) return FCD_STATUS_ERROR;
                continue;
            }
            break;
        }

        const uint32_t totalVt = hCnt[0];
        const uint32_t totalEe = hCnt[1];
        lastCcdActivePairs = hCnt[2];
        const uint32_t writtenVt = std::min(totalVt, vtCap);
        const uint32_t writtenEe = std::min(totalEe, eeCap);
        if (outVtV && outVtF && writtenVt > 0u) {
            if (!cudaOk(cudaMemcpy(outVtV, d_ccdVtV, writtenVt * sizeof(uint32_t), cudaMemcpyDeviceToHost)) ||
                !cudaOk(cudaMemcpy(outVtF, d_ccdVtF, writtenVt * sizeof(uint32_t), cudaMemcpyDeviceToHost))) {
                return FCD_STATUS_ERROR;
            }
        }
        if (outEe0 && outEe1 && writtenEe > 0u) {
            if (!cudaOk(cudaMemcpy(outEe0, d_ccdEe0, writtenEe * sizeof(uint32_t), cudaMemcpyDeviceToHost)) ||
                !cudaOk(cudaMemcpy(outEe1, d_ccdEe1, writtenEe * sizeof(uint32_t), cudaMemcpyDeviceToHost))) {
                return FCD_STATUS_ERROR;
            }
        }
        if (outStats) {
            outStats->vt_count = totalVt;
            outStats->ee_count = totalEe;
            outStats->gpu_ms = gpuMs;
        }
        return (totalVt > vtCap || totalEe > eeCap) ? FCD_STATUS_BUFFER_OVERFLOW : FCD_STATUS_OK;
    }
};

} // namespace fcd

struct FcdDetector {
    std::unique_ptr<fcd::FastCollisionCudaEngine> engine;
};

extern "C" {

FCD_API void fcd_default_config(FcdBackend backend, float query_radius, FcdConfig* out_config) {
    if (!out_config) return;
    out_config->backend = backend;
    out_config->query_radius = fcd_core_resolve_query_radius(query_radius);
    out_config->max_vt_pairs = 0u;
    out_config->max_ee_pairs = 0u;
    out_config->hash_stride = 2u;
    out_config->bvh_stride = 1u;
    out_config->meshlet_high_recall = 0u;
}

FCD_API FcdDetector* fcd_create(
    const float* rest_positions,
    uint32_t vertex_count,
    const uint32_t* faces,
    uint32_t face_count,
    const FcdConfig* config
) {
    if (!rest_positions || !faces || vertex_count == 0u || face_count == 0u) return nullptr;
    // The engine builds its CollisionMesh first; a face index past the vertex arrays would
    // write past vertFace2 and read past restPositions there.
    if (!fcd::CollisionMesh::facesAreInRange(faces, face_count, vertex_count)) return nullptr;
    // A NaN or infinite rest position has no place in the rest-pose orderings built next.
    if (!fcd::CollisionMesh::positionsAreFinite(rest_positions, vertex_count)) return nullptr;
    FcdConfig cfg{};
    if (config) {
        cfg = *config;
    } else {
        fcd_default_config(FCD_BACKEND_ST_KNN, 0.0075f, &cfg);
    }
    auto eng = std::make_unique<fcd::FastCollisionCudaEngine>(rest_positions, vertex_count, faces, face_count, cfg);
    if (!eng->valid) return nullptr;
    auto* det = new FcdDetector{ std::move(eng) };
    return det;
}

FCD_API void fcd_destroy(FcdDetector* det) {
    delete det;
}

FCD_API void fcd_set_backend(FcdDetector* det, FcdBackend backend) {
    if (!det || !det->engine) return;
    det->engine->setBackend(backend);
}

FCD_API void fcd_set_fast_budget(FcdDetector* det, int enabled) {
    if (!det || !det->engine) return;
    det->engine->stFastBudget = (enabled != 0);
}

FCD_API void fcd_reset(FcdDetector* det) {
    if (!det || !det->engine) return;
    det->engine->reset();
}

FCD_API void fcd_get_pair_capacity(const FcdDetector* det, uint32_t* out_max_vt, uint32_t* out_max_ee) {
    const bool ok = det && det->engine;
    if (out_max_vt) *out_max_vt = ok ? det->engine->maxVtPairs : 0u;
    if (out_max_ee) *out_max_ee = ok ? det->engine->maxEePairs : 0u;
}

FCD_API void fcd_get_found_counts(const FcdDetector* det, uint32_t* out_found_vt, uint32_t* out_found_ee) {
    const bool ok = det && det->engine;
    if (out_found_vt) *out_found_vt = ok ? det->engine->foundVt : 0u;
    if (out_found_ee) *out_found_ee = ok ? det->engine->foundEe : 0u;
}

FCD_API uint32_t fcd_edge_count(const FcdDetector* det) {
    if (!det || !det->engine) return 0u;
    return det->engine->mesh.edgeCount;
}

FCD_API void fcd_get_edges(const FcdDetector* det, uint32_t* out_edges) {
    if (!det || !det->engine || !out_edges) return;
    const auto& edges = det->engine->mesh.edges;
    if (!edges.empty()) {
        std::memcpy(out_edges, edges.data(), edges.size() * sizeof(uint32_t));
    }
}

FCD_API int32_t fcd_detect(
    FcdDetector* det,
    const float* positions,
    float query_radius,
    uint32_t* out_vt_v,
    uint32_t* out_vt_f,
    uint32_t* out_ee_0,
    uint32_t* out_ee_1,
    FcdDetectStats* out_stats
) {
    if (!det || !det->engine || !positions) return -1;
    return det->engine->detectRaw(positions, query_radius, out_vt_v, out_vt_f, out_ee_0, out_ee_1, out_stats);
}

FCD_API int32_t fcd_cuda_encode_detect(
    FcdDetector* det,
    const float* d_positions,
    float query_radius,
    uint32_t* d_vt_v,
    uint32_t* d_vt_f,
    uint32_t* d_ee_0,
    uint32_t* d_ee_1,
    uint32_t* d_counters,
    uint32_t override_max_vt,
    uint32_t override_max_ee,
    cudaStream_t stream
) {
    if (!det || !det->engine || !d_positions || !d_vt_v || !d_vt_f || !d_ee_0 || !d_ee_1 || !d_counters) {
        return -1;
    }
    return det->engine->encodeDetect(
        d_positions, query_radius, d_vt_v, d_vt_f, d_ee_0, d_ee_1,
        d_counters, override_max_vt, override_max_ee, stream
    );
}

FCD_API void fcd_set_ccd_mode(FcdDetector* det, FcdCcdMode mode) {
    if (!det || !det->engine) return;
    if (mode >= FCD_CCD_MODE_ST_HULL && mode <= FCD_CCD_MODE_ROOT_GJK) {
        det->engine->ccdMode = mode;
    }
}

FCD_API FcdCcdMode fcd_get_ccd_mode(const FcdDetector* det) {
    if (!det || !det->engine) return FCD_CCD_MODE_ST_HULL;
    return det->engine->ccdMode;
}

FCD_API uint32_t fcd_ccd_last_active_pairs(const FcdDetector* det) {
    if (!det || !det->engine) return 0u;
    return det->engine->lastCcdActivePairs;
}

FCD_API uint32_t fcd_ccd_active_pair_capacity(FcdDetector* det) {
    if (!det || !det->engine) return 0u;
    return det->engine->ccdActivePairCapacity();
}

FCD_API int32_t fcd_ccd_reserve_active_pairs(FcdDetector* det, uint32_t min_active_pairs) {
    if (!det || !det->engine) return FCD_STATUS_ERROR;
    return det->engine->reserveCcdActivePairs(min_active_pairs) ? FCD_STATUS_OK : FCD_STATUS_ERROR;
}

FCD_API int32_t fcd_detect_ccd(
    FcdDetector* det,
    const float* positions0,
    const float* positions1,
    float query_radius,
    uint32_t* out_vt_v,
    uint32_t* out_vt_f,
    uint32_t* out_ee_0,
    uint32_t* out_ee_1,
    uint32_t vt_capacity,
    uint32_t ee_capacity,
    FcdDetectStats* out_stats
) {
    if (!det || !det->engine || !positions0 || !positions1) return FCD_STATUS_ERROR;
    return det->engine->detectCCDRaw(
        positions0, positions1, query_radius,
        out_vt_v, out_vt_f, out_ee_0, out_ee_1,
        vt_capacity, ee_capacity, out_stats);
}

FCD_API int32_t fcd_cuda_encode_detect_ccd(
    FcdDetector* det,
    const float* d_positions0,
    const float* d_positions1,
    float query_radius,
    uint32_t* d_vt_v,
    uint32_t* d_vt_f,
    uint32_t* d_ee_0,
    uint32_t* d_ee_1,
    uint32_t* d_counters,
    uint32_t max_vt_pairs,
    uint32_t max_ee_pairs,
    cudaStream_t stream
) {
    if (!det || !det->engine || !d_positions0 || !d_positions1 || !d_counters) {
        return FCD_STATUS_ERROR;
    }
    if ((d_vt_v == nullptr) != (d_vt_f == nullptr)) return FCD_STATUS_ERROR;
    if ((d_ee_0 == nullptr) != (d_ee_1 == nullptr)) return FCD_STATUS_ERROR;
    if (max_vt_pairs > 0u && (!d_vt_v || !d_vt_f)) return FCD_STATUS_ERROR;
    if (max_ee_pairs > 0u && (!d_ee_0 || !d_ee_1)) return FCD_STATUS_ERROR;
    return det->engine->encodeDetectCCD(
        d_positions0, d_positions1, query_radius,
        d_vt_v, d_vt_f, d_ee_0, d_ee_1,
        d_counters, max_vt_pairs, max_ee_pairs, stream);
}

FCD_API int32_t fcd_cuda_device_name(char* out_name, size_t max_len) {
    if (!out_name || max_len == 0) return -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return -1;
    std::snprintf(out_name, max_len, "%s", prop.name);
    return 0;
}

FCD_API int32_t fcd_cuda_set_device(int32_t device_id) {
    return (cudaSetDevice(device_id) == cudaSuccess) ? 0 : -1;
}

} // extern "C"
