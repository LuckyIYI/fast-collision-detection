// Comprehensive C99 regression suite for GPU Continuous Collision Detection (CCD).
// Links identically against FastCollisionC (Apple Metal) or FastCollisionCUDA (NVIDIA CUDA).
#include "fast_collision.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmp_u64(const void* a, const void* b) {
    uint64_t ua = *(const uint64_t*)a;
    uint64_t ub = *(const uint64_t*)b;
    return (ua > ub) - (ua < ub);
}

// 1. Fix 1: Winding helical ribbon (zero-thickness & near-threshold) + 1-ring hinged foldover at r = 0
static void test_winding_ribbon_and_hinge(void) {
    float p[54], q[54];
    uint32_t f[48];
    const int dx[4] = {1, 0, -1, 0};
    const int dy[4] = {0, 1, 0, -1};
    for (int j = 0; j <= 8; ++j) {
        for (int k = 0; k < 2; ++k) {
            int i = j * 2 + k;
            p[3 * i + 0] = q[3 * i + 0] = (0.10f + 0.02f * (float)k) * (float)dx[j % 4];
            p[3 * i + 1] = q[3 * i + 1] = (0.10f + 0.02f * (float)k) * (float)dy[j % 4];
            p[3 * i + 2] = 0.003f * (float)j;
            q[3 * i + 2] = -p[3 * i + 2];
        }
    }
    for (int j = 0; j < 8; ++j) {
        uint32_t i = (uint32_t)(j * 2);
        uint32_t local[6] = {i, i + 1, i + 2, i + 1, i + 3, i + 2};
        for (int k = 0; k < 6; ++k) f[6 * j + k] = local[k];
    }

    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_ST_KNN, 0.002f, &cfg);
    FcdDetector* det = fcd_create(p, 18, f, 16, &cfg);
    assert(det != NULL);

    uint32_t vtV[2048], vtF[2048], ee0[2048], ee1[2048];
    FcdDetectStats stats;

    // Zero thickness (r = 0) and small radii must never skip the intra-meshlet self-pair
    const float exactRadii[4] = {0.0f, 1.0e-6f, 5.0e-6f, 2.0e-5f};
    for (int rIdx = 0; rIdx < 4; ++rIdx) {
        fcd_reset(det);
        int32_t rc = fcd_detect_ccd(det, p, q, exactRadii[rIdx], vtV, vtF, ee0, ee1, 2048, 2048, &stats);
        assert(rc == FCD_STATUS_OK);
        assert(stats.vt_count == 60u && stats.ee_count == 130u);
    }

    // Near-threshold static separation on the same ribbon geometry:
    // adjacent turns (|j1 - j2| = 4) separated in Z by gap `dz4`.
    // Set z(j) = (dz4 / 4.0f) * j statically (p == q): min non-adjacent turn gap is dz4.
    {
        float sHit[54], sMiss[54];
        memcpy(sHit, p, sizeof(p));
        memcpy(sMiss, p, sizeof(p));
        for (int j = 0; j <= 8; ++j) {
            for (int k = 0; k < 2; ++k) {
                int i = j * 2 + k;
                sHit[3 * i + 2]  = (0.00198f / 4.0f) * (float)j; // 1.98 mm between turn 0 and turn 1 (< 2.00 mm)
                sMiss[3 * i + 2] = (0.00205f / 4.0f) * (float)j; // 2.05 mm between turn 0 and turn 1 (> 2.00 mm)
            }
        }
        fcd_reset(det);
        assert(fcd_detect_ccd(det, sHit, sHit, 0.002f, vtV, vtF, ee0, ee1, 2048, 2048, &stats) == FCD_STATUS_OK);
        assert(stats.vt_count >= 12u && stats.ee_count >= 16u);

        fcd_reset(det);
        assert(fcd_detect_ccd(det, sMiss, sMiss, 0.002f, vtV, vtF, ee0, ee1, 2048, 2048, &stats) == FCD_STATUS_OK);
        assert(stats.vt_count == 0u && stats.ee_count == 0u);
    }
    fcd_destroy(det);

    // 1-ring hinged triangle foldover through 180 deg at r = 0.0f
    {
        const float h0[12] = {
            0.0f, 0.0f, 0.0f,   0.1f, 0.0f, 0.0f,   0.04f, 0.08f, 0.0f,
            0.04f, 0.04f, 0.05f
        };
        const float h1[12] = {
            0.0f, 0.0f, 0.0f,   0.1f, 0.0f, 0.0f,   0.04f, 0.08f, 0.0f,
            0.04f, 0.04f, -0.05f
        };
        const uint32_t hf[6] = {0, 1, 2,  1, 0, 3};
        FcdDetector* hDet = fcd_create(h0, 4, hf, 2, &cfg);
        assert(hDet != NULL);
        assert(fcd_detect_ccd(hDet, h0, h1, 0.0f, vtV, vtF, ee0, ee1, 64, 64, &stats) == FCD_STATUS_OK);
        assert(stats.vt_count >= 1u);
        fcd_destroy(hDet);
    }
}

// 2. Fix 2: Degenerate / collapsed triangles (A=B, B=C, A=C, A=B=C, and distinct collinear vertices)
static void test_degenerate_triangles(void) {
    const uint32_t orders[6][3] = {
        {0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {2, 1, 0}, {1, 0, 2}
    };
    const float r = 0.002f;
    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_ST_KNN, r, &cfg);
    uint32_t vtV[16], vtF[16], ee0[16], ee1[16];
    FcdDetectStats stats;

    for (int o = 0; o < 6; ++o) {
        // Static collapsed segment A=B=(0,0,0), C=(0.1,0,0), probe at 1 mm (< 2 mm) vs 4 mm (> 2 mm)
        const float segHit[12]  = {0, 0, 0,  0, 0, 0,  0.1f, 0, 0,  0.05f, 0.001f, 0};
        const float segMiss[12] = {0, 0, 0,  0, 0, 0,  0.1f, 0, 0,  0.05f, 0.004f, 0};
        FcdDetector* det = fcd_create(segHit, 4, orders[o], 1, &cfg);
        assert(det != NULL);

        assert(fcd_detect_ccd(det, segHit, segHit, r, vtV, vtF, ee0, ee1, 16, 16, &stats) == FCD_STATUS_OK);
        assert(stats.vt_count == 1u && vtV[0] == 3u && vtF[0] == 0u);

        fcd_reset(det);
        assert(fcd_detect_ccd(det, segMiss, segMiss, r, vtV, vtF, ee0, ee1, 16, 16, &stats) == FCD_STATUS_OK);
        assert(stats.vt_count == 0u);

        // Moving probe tunneling across collapsed segment A=B at t = 0.5
        const float tun0[12] = {0, 0, 0,  0, 0, 0,  0.1f, 0, 0,  0.05f, 0.0005f,  0.05f};
        const float tun1[12] = {0, 0, 0,  0, 0, 0,  0.1f, 0, 0,  0.05f, 0.0005f, -0.05f};
        fcd_reset(det);
        assert(fcd_detect_ccd(det, tun0, tun1, r, vtV, vtF, ee0, ee1, 16, 16, &stats) == FCD_STATUS_OK);
        assert(stats.vt_count == 1u);

        // All 3 corners collapsed to origin A=B=C=(0,0,0), moving probe grazing at 1 mm vs 4 mm
        const float pt0H[12] = {0, 0, 0,  0, 0, 0,  0, 0, 0,  -0.05f, 0.001f, 0};
        const float pt1H[12] = {0, 0, 0,  0, 0, 0,  0, 0, 0,   0.05f, 0.001f, 0};
        const float pt0M[12] = {0, 0, 0,  0, 0, 0,  0, 0, 0,  -0.05f, 0.004f, 0};
        const float pt1M[12] = {0, 0, 0,  0, 0, 0,  0, 0, 0,   0.05f, 0.004f, 0};
        fcd_reset(det);
        assert(fcd_detect_ccd(det, pt0H, pt1H, r, vtV, vtF, ee0, ee1, 16, 16, &stats) == FCD_STATUS_OK);
        assert(stats.vt_count == 1u);
        fcd_reset(det);
        assert(fcd_detect_ccd(det, pt0M, pt1M, r, vtV, vtF, ee0, ee1, 16, 16, &stats) == FCD_STATUS_OK);
        assert(stats.vt_count == 0u);

        // Distinct collinear vertices (0,0,0)-(0.03,0.04,0)-(0.09,0.12,0) with in-plane XY offset
        const float colHit[12]  = {0, 0, 0,  0.03f, 0.04f, 0,  0.09f, 0.12f, 0,  0.045f - 0.0008f, 0.06f + 0.0006f, 0};
        const float colMiss[12] = {0, 0, 0,  0.03f, 0.04f, 0,  0.09f, 0.12f, 0,  0.045f - 0.0040f, 0.06f + 0.0030f, 0};
        fcd_reset(det);
        assert(fcd_detect_ccd(det, colHit, colHit, r, vtV, vtF, ee0, ee1, 16, 16, &stats) == FCD_STATUS_OK);
        assert(stats.vt_count == 1u);
        fcd_reset(det);
        assert(fcd_detect_ccd(det, colMiss, colMiss, r, vtV, vtF, ee0, ee1, 16, 16, &stats) == FCD_STATUS_OK);
        assert(stats.vt_count == 0u);

        fcd_destroy(det);
    }
}

// 3. Fix 3: Output buffer capacity, overflow detection + exact retry, and internal activePairs auto-growth
static void test_capacities_and_active_queue_growth(void) {
    enum { N240 = 240 };
    const uint32_t expectedVt240 = 3u * N240 * (N240 - 1u);          // 172,080
    const uint32_t expectedEe240 = 9u * N240 * (N240 - 1u) / 2u;     // 258,120

    float* pos = (float*)calloc(N240 * 9, sizeof(float));
    uint32_t* faces = (uint32_t*)calloc(N240 * 3, sizeof(uint32_t));
    assert(pos && faces);
    for (uint32_t l = 0; l < N240; ++l) {
        pos[9 * l + 3] = 0.125f;
        pos[9 * l + 7] = 0.125f;
        for (uint32_t k = 0; k < 3; ++k) faces[l * 3 + k] = l * 3 + k;
    }

    // Intentionally leave cfg.max_vt_pairs = 0 / max_ee_pairs = 0 (default DCD caps)
    // to verify fcd_detect_ccd honors caller vt_capacity / ee_capacity independently!
    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_ST_KNN, 0.002f, &cfg);
    FcdDetector* det = fcd_create(pos, N240 * 3, faces, N240, &cfg);
    assert(det != NULL);

    // (a) Count-only pre-query with NULL buffers and 0 capacity -> reports overflow + exact required sizes
    FcdDetectStats stats = {0};
    int32_t rc = fcd_detect_ccd(det, pos, pos, 0.002f, NULL, NULL, NULL, NULL, 0, 0, &stats);
    assert(rc == FCD_STATUS_BUFFER_OVERFLOW);
    assert(stats.vt_count == expectedVt240 && stats.ee_count == expectedEe240);

    // (b) Undersized non-NULL buffers -> reports FCD_STATUS_BUFFER_OVERFLOW, never overruns canary guard
    const uint32_t smallVt = 10000u, smallEe = 20000u;
    const uint32_t canary = 0xDEADBEEFu;
    uint32_t* vtV = (uint32_t*)malloc((smallVt + 4) * sizeof(uint32_t));
    uint32_t* vtF = (uint32_t*)malloc((smallVt + 4) * sizeof(uint32_t));
    uint32_t* ee0 = (uint32_t*)malloc((smallEe + 4) * sizeof(uint32_t));
    uint32_t* ee1 = (uint32_t*)malloc((smallEe + 4) * sizeof(uint32_t));
    assert(vtV && vtF && ee0 && ee1);
    for (uint32_t g = 0; g < 4; ++g) {
        vtV[smallVt + g] = canary; vtF[smallVt + g] = canary;
        ee0[smallEe + g] = canary; ee1[smallEe + g] = canary;
    }
    rc = fcd_detect_ccd(det, pos, pos, 0.002f, vtV, vtF, ee0, ee1, smallVt, smallEe, &stats);
    assert(rc == FCD_STATUS_BUFFER_OVERFLOW);
    assert(stats.vt_count == expectedVt240 && stats.ee_count == expectedEe240);
    for (uint32_t g = 0; g < 4; ++g) {
        assert(vtV[smallVt + g] == canary && vtF[smallVt + g] == canary);
        assert(ee0[smallEe + g] == canary && ee1[smallEe + g] == canary);
    }

    // (c) Reallocate to exact required sizes reported by stats and retry -> full result, rc == 0, 0 duplicates
    vtV = (uint32_t*)realloc(vtV, stats.vt_count * sizeof(uint32_t));
    vtF = (uint32_t*)realloc(vtF, stats.vt_count * sizeof(uint32_t));
    ee0 = (uint32_t*)realloc(ee0, stats.ee_count * sizeof(uint32_t));
    ee1 = (uint32_t*)realloc(ee1, stats.ee_count * sizeof(uint32_t));
    assert(vtV && vtF && ee0 && ee1);

    rc = fcd_detect_ccd(det, pos, pos, 0.002f, vtV, vtF, ee0, ee1, stats.vt_count, stats.ee_count, &stats);
    assert(rc == FCD_STATUS_OK);
    assert(stats.vt_count == expectedVt240 && stats.ee_count == expectedEe240);

    uint64_t* keys = (uint64_t*)malloc(expectedEe240 * sizeof(uint64_t));
    assert(keys != NULL);
    for (uint32_t i = 0; i < expectedVt240; ++i) {
        assert(vtV[i] < N240 * 3u && vtF[i] < N240);
        assert(vtV[i] / 3u != vtF[i]);
        keys[i] = ((uint64_t)vtV[i] << 32) | (uint64_t)vtF[i];
    }
    qsort(keys, expectedVt240, sizeof(uint64_t), cmp_u64);
    for (uint32_t i = 1; i < expectedVt240; ++i) assert(keys[i] != keys[i - 1]);

    for (uint32_t i = 0; i < expectedEe240; ++i) {
        assert(ee0[i] < ee1[i] && ee1[i] < N240 * 3u);
        keys[i] = ((uint64_t)ee0[i] << 32) | (uint64_t)ee1[i];
    }
    qsort(keys, expectedEe240, sizeof(uint64_t), cmp_u64);
    for (uint32_t i = 1; i < expectedEe240; ++i) assert(keys[i] != keys[i - 1]);

    free(keys);
    free(vtV); free(vtF); free(ee0); free(ee1);
    fcd_destroy(det);
    free(pos); free(faces);

    // (d) Internal activePairs queue overflow & automatic growth:
    // 380 disconnected triangles -> M = 380 meshlets, initial activePairCap = max(65536, 380*96) = 65536,
    // while active meshlet pairs = 380 * 381 / 2 = 72,390 > 65,536!
    {
        enum { N380 = 380 };
        const uint32_t expVt380 = 3u * N380 * (N380 - 1u);          // 432,060
        const uint32_t expEe380 = 9u * N380 * (N380 - 1u) / 2u;     // 648,090
        float* p380 = (float*)calloc(N380 * 9, sizeof(float));
        uint32_t* f380 = (uint32_t*)calloc(N380 * 3, sizeof(uint32_t));
        assert(p380 && f380);
        for (uint32_t l = 0; l < N380; ++l) {
            p380[9 * l + 3] = 0.125f;
            p380[9 * l + 7] = 0.125f;
            for (uint32_t k = 0; k < 3; ++k) f380[l * 3 + k] = l * 3 + k;
        }
        FcdDetector* d380 = fcd_create(p380, N380 * 3, f380, N380, &cfg);
        assert(d380 != NULL);
        uint32_t initActCap = fcd_ccd_active_pair_capacity(d380);
        assert(initActCap == 65536u);

        FcdDetectStats st380 = {0};
        rc = fcd_detect_ccd(d380, p380, p380, 0.002f, NULL, NULL, NULL, NULL, expVt380, expEe380, &st380);
        assert(rc == FCD_STATUS_OK);
        assert(fcd_ccd_active_pair_capacity(d380) >= 72390u);
        assert(st380.vt_count == expVt380 && st380.ee_count == expEe380);

        fcd_destroy(d380);
        free(p380); free(f380);
    }
}

// 4. Fix 4 & Fix 5: Non-degenerate grazing VT + isolated crossing vertices (1 and 40 unreferenced vertices)
static void test_grazing_and_isolated_vertices(void) {
    const uint32_t tri[3] = {0, 1, 2};
    const float r = 0.002f;
    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_ST_KNN, r, &cfg);
    uint32_t vtV[128], vtF[128], ee0[128], ee1[128];
    FcdDetectStats stats;

    // Non-degenerate grazing VT (closest approach Float(0.002).nextDown at t = 1/101)
    {
        const float startX = -1.0f / 101.0f;
        const float yHit = nextafterf(r, 0.0f);
        const float v0[12] = {0, 0, 0,  0, -0.1f, 0,  0, -0.1f, 0.1f,  startX, yHit, 0};
        float v1[12];
        memcpy(v1, v0, sizeof(v0));
        v1[9] = startX + 1.0f;
        FcdDetector* det = fcd_create(v0, 4, tri, 1, &cfg);
        assert(det != NULL);
        assert(fcd_detect_ccd(det, v0, v1, r, vtV, vtF, ee0, ee1, 64, 64, &stats) == FCD_STATUS_OK);
        assert(stats.vt_count == 1u && vtV[0] == 3u && vtF[0] == 0u);
        fcd_destroy(det);
    }

    // Single isolated crossing vertex (probe.c reproducer)
    {
        const float s[12] = {0, 0, 0,  0.1f, 0, 0,  0, 0.1f, 0,  0.02f, 0.02f,  0.1f};
        const float t[12] = {0, 0, 0,  0.1f, 0, 0,  0, 0.1f, 0,  0.02f, 0.02f, -0.1f};
        FcdDetector* det = fcd_create(s, 4, tri, 1, &cfg);
        assert(det != NULL);
        assert(fcd_detect_ccd(det, s, t, r, vtV, vtF, ee0, ee1, 64, 64, &stats) == FCD_STATUS_OK);
        assert(stats.vt_count == 1u && stats.ee_count == 0u && vtV[0] == 3u && vtF[0] == 0u);
        fcd_destroy(det);
    }

    // 40 isolated vertices (spanning >1 tail meshlet): 25 cross triangle (0,1,2), 15 stay far outside
    {
        enum { NV = 43 };
        float p0[NV * 3], p1[NV * 3];
        p0[0] = 0; p0[1] = 0; p0[2] = 0;
        p0[3] = 0.2f; p0[4] = 0; p0[5] = 0;
        p0[6] = 0; p0[7] = 0.2f; p0[8] = 0;
        memcpy(p1, p0, 9 * sizeof(float));
        for (int k = 0; k < 40; ++k) {
            int v = 3 + k;
            if (k < 25) {
                p0[3 * v + 0] = p1[3 * v + 0] = 0.01f + 0.003f * (float)(k % 10);
                p0[3 * v + 1] = p1[3 * v + 1] = 0.01f + 0.003f * (float)(k / 10);
                p0[3 * v + 2] =  0.08f;
                p1[3 * v + 2] = -0.08f;
            } else {
                p0[3 * v + 0] = p1[3 * v + 0] = 0.5f + 0.01f * (float)k;
                p0[3 * v + 1] = p1[3 * v + 1] = 0.5f;
                p0[3 * v + 2] =  0.08f;
                p1[3 * v + 2] = -0.08f;
            }
        }
        FcdDetector* det = fcd_create(p0, NV, tri, 1, &cfg);
        assert(det != NULL);
        assert(fcd_detect_ccd(det, p0, p1, r, vtV, vtF, ee0, ee1, 128, 128, &stats) == FCD_STATUS_OK);
        assert(stats.vt_count == 25u && stats.ee_count == 0u);
        fcd_destroy(det);
    }
}

int main(void) {
    test_winding_ribbon_and_hinge();
    test_degenerate_triangles();
    test_capacities_and_active_queue_growth();
    test_grazing_and_isolated_vertices();
    printf("PASS scripts/test_ccd_review_regressions.c (all 5 Codex review categories verified)\n");
    return 0;
}
