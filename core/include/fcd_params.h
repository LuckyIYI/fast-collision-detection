#ifndef FCD_PARAMS_H
#define FCD_PARAMS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Shared algorithmic constants (single source of truth across host, Metal, and CUDA). */
#define FCD_INVALID_ID               0xffffffffu
#define FCD_CAND_STRIDE              4u
#define FCD_CAND_K                   4u
#define FCD_HASH_SLOTS_VT            8u
#define FCD_ST_MAX_HASH_BUCKETS      4194304u
#define FCD_LOCAL_CREASE_R2          (0.0024f * 0.0024f)
#define FCD_DEFAULT_QUERY_RADIUS     0.0075f
#define FCD_ST_HASH_CELL_R_SCALE     0.75f
#define FCD_ST_HASH_CELL_EDGE_SCALE  0.65f
#define FCD_BVH8_R2H_SCALE           1.005f
#define FCD_BVH8_R2H_EPS             1.0e-6f
#define FCD_BVH8_BOX_TEST_RADIUS     0.004f
#define FCD_BVH8_PRED_CFL_R2_SCALE   0.0625f /* (0.25 * r)^2: 2 * delta <= r - 0.5r critical slack */
#define FCD_BVH8_SECOND_PASS_CURRENT_POSE (-1.0e-30f)
#define FCD_BVH8_REFIT_SKIP_POS4     1u
#define FCD_BVH8_REFIT_PRESERVE_COUNTERS 2u
#define FCD_BVH8_REFIT_FULL_LOOKAHEAD 4u
#define FCD_ST_DO_HASH_MASK          3u
#define FCD_ST_FLAG_FAST_BUDGET      4u
#define FCD_ST_FLAG_PRESERVE_COUNTERS 8u
#define FCD_ST_FLAG_FAN_RECOVERY    16u
#define FCD_ST_FLAG_NO_EMIT         32u
#define FCD_ST_FLAG_SIGNED_REV8     64u

/* GPU uniform buffer for ST-kNN kernels (48 bytes, 4-byte aligned). */
typedef struct FcdStParams {
    uint32_t vertexCount;
    uint32_t faceCount;
    uint32_t edgeCount;
    uint32_t maxVtPairs;
    uint32_t maxEePairs;
    uint32_t hashBuckets;
    uint32_t hashMask;
    uint32_t detectCount;
    uint32_t edgeProbePhase;
    float queryRadius;
    float invHashCell;      /* 1.0f / max(queryRadius * 0.75f + avgEdgeLen * 0.65f, avgEdgeLen) */
    uint32_t doHash;        /* 0 = off-hash (check doHashFlag), 1 = hash (stride=1), 2 = hash + save prevPos (stride>1) */
} FcdStParams;

/* GPU uniform buffer for BVH8 refit + query kernels (92 bytes, 4-byte aligned). */
typedef struct FcdBvh8Params {
    uint32_t vertexCount;
    uint32_t primCount;
    uint32_t numLevels;
    uint32_t maxPairs;
    float queryRadius;
    float queryRadiusSq;
    float predictScale;
    uint32_t levelOffset[8];
    uint32_t levelCount[8];
} FcdBvh8Params;

/* GPU uniform buffer for BVH8 upper-tree refit pass (16 bytes, 4-byte aligned). */
typedef struct FcdBvh8UpperParams {
    uint32_t startLevel;
    uint32_t faceInCount;
    uint32_t edgeInCount;
    uint32_t faceTgCount;
} FcdBvh8UpperParams;

/* Intermediate FP32 AABB bounds between BVH8 refit passes (32 bytes). */
typedef struct FcdBvhBounds {
    float loX, loY, loZ, _pad0;
    float hiX, hiY, hiZ, _pad1;
} FcdBvhBounds;

#ifdef __cplusplus
}
#endif

#endif /* FCD_PARAMS_H */
