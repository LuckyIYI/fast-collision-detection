// Build the shared library first, then link this C99 test against FastCollisionC (Metal) or
// FastCollisionCUDA.
//
// Regression tests for meshlet-knn correctness fixes:
//   1. Single NaN/Inf vertex must not poison healthy vertices in the same 32-lane cluster or
//      meshlet/superbox, while still recovering cleanly on the next finite frame (#101).
//   2. High-valence (8-neighbor) meshlet reuse VT seed propagation and ms_reuse_ee .z/.w
//      cached-face skip checks across both fast and high-recall modes.
//   3. Degenerate triangle in builder + long-edge (vCnt > 0, wingLim == 4) high-recall reuse
//      and zero-invalid/duplicate-pair invariants.
#include "fast_collision.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int check_valid_pairs(
    uint32_t v_count, uint32_t f_count, uint32_t e_count,
    const uint32_t* faces, const uint32_t* edges,
    uint32_t vt_count, const uint32_t* vt_v, const uint32_t* vt_f,
    uint32_t ee_count, const uint32_t* ee_0, const uint32_t* ee_1
) {
    for (uint32_t i = 0; i < vt_count; ++i) {
        uint32_t v = vt_v[i], f = vt_f[i];
        if (v >= v_count || f >= f_count) {
            fprintf(stderr, "invalid VT bounds: (%u, %u)\n", v, f);
            return 1;
        }
        uint32_t a = faces[f * 3 + 0], b = faces[f * 3 + 1], c = faces[f * 3 + 2];
        if (v == a || v == b || v == c) {
            fprintf(stderr, "invalid VT incident vertex: (%u, %u)\n", v, f);
            return 1;
        }
        for (uint32_t j = i + 1; j < vt_count; ++j) {
            if (vt_v[j] == v && vt_f[j] == f) {
                fprintf(stderr, "duplicate VT pair: (%u, %u)\n", v, f);
                return 1;
            }
        }
    }
    for (uint32_t i = 0; i < ee_count; ++i) {
        uint32_t e0 = ee_0[i], e1 = ee_1[i];
        if (e0 >= e_count || e1 >= e_count || e0 >= e1) {
            fprintf(stderr, "invalid EE order/bounds: (%u, %u)\n", e0, e1);
            return 1;
        }
        uint32_t u0 = edges[e0 * 2 + 0], u1 = edges[e0 * 2 + 1];
        uint32_t v0 = edges[e1 * 2 + 0], v1 = edges[e1 * 2 + 1];
        if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) {
            fprintf(stderr, "invalid EE shared vertex: (%u, %u)\n", e0, e1);
            return 1;
        }
        for (uint32_t j = i + 1; j < ee_count; ++j) {
            if (ee_0[j] == e0 && ee_1[j] == e1) {
                fprintf(stderr, "duplicate EE pair: (%u, %u)\n", e0, e1);
                return 1;
            }
        }
    }
    return 0;
}

// Test 1: A single NaN vertex on a 2-layer 8x8 cloth (64 verts/layer -> 2 clusters/layer)
// must NOT wipe out contacts of the other 31 healthy vertices in its cluster or superbox.
static int test_single_nan_isolation_and_recovery(uint32_t high_recall) {
    const int gridN = 8;
    const int vertsPerLayer = gridN * gridN;
    const uint32_t vCount = (uint32_t)(vertsPerLayer * 2);
    const uint32_t fCount = (uint32_t)((gridN - 1) * (gridN - 1) * 4);
    const float size = 0.08f;
    const float gap = 0.0040f;
    const float radius = 0.0075f;

    float* rest = (float*)malloc((size_t)vCount * 3 * sizeof(float));
    float* pos  = (float*)malloc((size_t)vCount * 3 * sizeof(float));
    uint32_t* faces = (uint32_t*)malloc((size_t)fCount * 3 * sizeof(uint32_t));
    FcdDetector* det = NULL;
    uint32_t* edges = NULL;
    uint32_t* vtV = NULL;
    uint32_t* vtF = NULL;
    uint32_t* ee0 = NULL;
    uint32_t* ee1 = NULL;
    int status = 2;
    if (!rest || !pos || !faces) goto cleanup;

    size_t fp = 0;
    for (int layer = 0; layer < 2; ++layer) {
        float y = (float)layer * gap;
        for (int j = 0; j < gridN; ++j) {
            for (int i = 0; i < gridN; ++i) {
                int v = layer * vertsPerLayer + j * gridN + i;
                rest[v * 3 + 0] = ((float)i / (float)(gridN - 1) - 0.5f) * size;
                rest[v * 3 + 1] = y;
                rest[v * 3 + 2] = ((float)j / (float)(gridN - 1) - 0.5f) * size;
            }
        }
        uint32_t vOff = (uint32_t)(layer * vertsPerLayer);
        for (int j = 0; j < gridN - 1; ++j) {
            for (int i = 0; i < gridN - 1; ++i) {
                uint32_t a = vOff + (uint32_t)(j * gridN + i);
                uint32_t b = a + 1u;
                uint32_t c = a + (uint32_t)gridN;
                uint32_t d = c + 1u;
                faces[fp++] = a; faces[fp++] = c; faces[fp++] = b;
                faces[fp++] = b; faces[fp++] = c; faces[fp++] = d;
            }
        }
    }

    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_MESHLET_KNN, radius, &cfg);
    cfg.meshlet_high_recall = high_recall;
    det = fcd_create(rest, vCount, faces, fCount, &cfg);
    if (!det) goto cleanup;

    uint32_t eCount = fcd_edge_count(det);
    uint32_t maxVt = 0, maxEe = 0;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);
    edges = (uint32_t*)malloc((size_t)eCount * 2 * sizeof(uint32_t));
    vtV   = (uint32_t*)malloc((size_t)(maxVt ? maxVt : 1u) * sizeof(uint32_t));
    vtF   = (uint32_t*)malloc((size_t)(maxVt ? maxVt : 1u) * sizeof(uint32_t));
    ee0   = (uint32_t*)malloc((size_t)(maxEe ? maxEe : 1u) * sizeof(uint32_t));
    ee1   = (uint32_t*)malloc((size_t)(maxEe ? maxEe : 1u) * sizeof(uint32_t));
    if (!edges || !vtV || !vtF || !ee0 || !ee1) goto cleanup;
    fcd_get_edges(det, edges);
    status = 0;

    // Step 0: clean baseline
    for (uint32_t i = 0; i < vCount * 3u; ++i) pos[i] = rest[i];
    FcdDetectStats st0 = {0, 0, 0.0};
    if (fcd_detect(det, pos, radius, vtV, vtF, ee0, ee1, &st0) != 0 ||
        check_valid_pairs(vCount, fCount, eCount, faces, edges, st0.vt_count, vtV, vtF, st0.ee_count, ee0, ee1) != 0) {
        status = 1;
        goto cleanup;
    }
    if (st0.vt_count < 200u || st0.ee_count < 200u) {
        fprintf(stderr, "baseline too few pairs (high=%u): vt=%u ee=%u\n", high_recall, st0.vt_count, st0.ee_count);
        status = 1;
        goto cleanup;
    }

    // Step 1: poison ONE single vertex (vertex 0) with NaN.
    // Healthy vertices in the same cluster & superbox must retain the vast majority of contacts (>80%).
    pos[0] = (float)NAN;
    FcdDetectStats st1 = {0, 0, 0.0};
    if (fcd_detect(det, pos, radius, vtV, vtF, ee0, ee1, &st1) != 0 ||
        check_valid_pairs(vCount, fCount, eCount, faces, edges, st1.vt_count, vtV, vtF, st1.ee_count, ee0, ee1) != 0) {
        status = 1;
        goto cleanup;
    }
    // Verify vertex 0 itself emitted no VT contacts and healthy neighbors were NOT wiped out.
    for (uint32_t i = 0; i < st1.vt_count; ++i) {
        if (vtV[i] == 0u) {
            fprintf(stderr, "NaN vertex 0 unexpectedly emitted VT pair\n");
            status = 1;
            goto cleanup;
        }
    }
    if (st1.vt_count < (st0.vt_count * 8u) / 10u) {
        fprintf(stderr, "single NaN vertex poisoned cluster/superbox (high=%u): clean=%u vs nan_frame=%u\n",
                high_recall, st0.vt_count, st1.vt_count);
        status = 1;
        goto cleanup;
    }

    // Step 2: restore vertex 0 to finite position -> must fully recover baseline contacts (#101).
    pos[0] = rest[0];
    FcdDetectStats st2 = {0, 0, 0.0};
    if (fcd_detect(det, pos, radius, vtV, vtF, ee0, ee1, &st2) != 0 ||
        check_valid_pairs(vCount, fCount, eCount, faces, edges, st2.vt_count, vtV, vtF, st2.ee_count, ee0, ee1) != 0) {
        status = 1;
        goto cleanup;
    }
    if (st2.vt_count != st0.vt_count || st2.ee_count != st0.ee_count) {
        fprintf(stderr, "post-NaN recovery mismatch (high=%u): baseline=(%u,%u) recovered=(%u,%u)\n",
                high_recall, st0.vt_count, st0.ee_count, st2.vt_count, st2.ee_count);
        status = 1;
        goto cleanup;
    }

cleanup:
    free(edges); free(vtV); free(vtF); free(ee0); free(ee1);
    if (det) fcd_destroy(det);
    free(rest); free(pos); free(faces);
    return status;
}

// Test 2: Two opposing 8-spoke wheel discs (valence-8 center vertices) gently shearing
// across consecutive frames, exercising valence-8 reuse VT and reuse EE paths.
static int test_valence8_and_reuse_steps(uint32_t high_recall) {
    const uint32_t spokes = 8u;
    const uint32_t vertsPerDisc = 1u + spokes;
    const uint32_t vCount = vertsPerDisc * 2u;
    const uint32_t fCount = spokes * 2u;
    const float rDisc = 0.015f;
    const float gap = 0.0035f;
    const float radius = 0.0075f;

    float* rest = (float*)malloc((size_t)vCount * 3 * sizeof(float));
    float* pos  = (float*)malloc((size_t)vCount * 3 * sizeof(float));
    uint32_t* faces = (uint32_t*)malloc((size_t)fCount * 3 * sizeof(uint32_t));
    FcdDetector* det = NULL;
    uint32_t* edges = NULL;
    uint32_t* vtV = NULL;
    uint32_t* vtF = NULL;
    uint32_t* ee0 = NULL;
    uint32_t* ee1 = NULL;
    int status = 2;
    if (!rest || !pos || !faces) goto cleanup;

    for (uint32_t layer = 0; layer < 2u; ++layer) {
        uint32_t vOff = layer * vertsPerDisc;
        float y = (float)layer * gap;
        rest[vOff * 3 + 0] = 0.0f;
        rest[vOff * 3 + 1] = y;
        rest[vOff * 3 + 2] = 0.0f;
        for (uint32_t s = 0; s < spokes; ++s) {
            float ang = (float)s * (2.0f * 3.14159265f / (float)spokes) + (float)layer * 0.2f;
            rest[(vOff + 1u + s) * 3 + 0] = rDisc * cosf(ang);
            rest[(vOff + 1u + s) * 3 + 1] = y;
            rest[(vOff + 1u + s) * 3 + 2] = rDisc * sinf(ang);
            uint32_t fIdx = layer * spokes + s;
            faces[fIdx * 3 + 0] = vOff;
            faces[fIdx * 3 + 1] = vOff + 1u + s;
            faces[fIdx * 3 + 2] = vOff + 1u + ((s + 1u) % spokes);
        }
    }

    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_MESHLET_KNN, radius, &cfg);
    cfg.meshlet_high_recall = high_recall;
    det = fcd_create(rest, vCount, faces, fCount, &cfg);
    if (!det) goto cleanup;

    uint32_t eCount = fcd_edge_count(det);
    uint32_t maxVt = 0, maxEe = 0;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);
    edges = (uint32_t*)malloc((size_t)eCount * 2 * sizeof(uint32_t));
    vtV   = (uint32_t*)malloc((size_t)(maxVt ? maxVt : 1u) * sizeof(uint32_t));
    vtF   = (uint32_t*)malloc((size_t)(maxVt ? maxVt : 1u) * sizeof(uint32_t));
    ee0   = (uint32_t*)malloc((size_t)(maxEe ? maxEe : 1u) * sizeof(uint32_t));
    ee1   = (uint32_t*)malloc((size_t)(maxEe ? maxEe : 1u) * sizeof(uint32_t));
    if (!edges || !vtV || !vtF || !ee0 || !ee1) goto cleanup;
    fcd_get_edges(det, edges);
    status = 0;

    for (int step = 0; step < 8 && status == 0; ++step) {
        float dx = 0.0004f * (float)step; // Small per-step shear within CFL budget to exercise reuse steps
        for (uint32_t layer = 0; layer < 2u; ++layer) {
            float sign = (layer == 0u) ? 1.0f : -1.0f;
            for (uint32_t i = 0; i < vertsPerDisc; ++i) {
                uint32_t v = layer * vertsPerDisc + i;
                pos[v * 3 + 0] = rest[v * 3 + 0] + sign * dx;
                pos[v * 3 + 1] = rest[v * 3 + 1];
                pos[v * 3 + 2] = rest[v * 3 + 2];
            }
        }
        FcdDetectStats st = {0, 0, 0.0};
        if (fcd_detect(det, pos, radius, vtV, vtF, ee0, ee1, &st) != 0 ||
            check_valid_pairs(vCount, fCount, eCount, faces, edges, st.vt_count, vtV, vtF, st.ee_count, ee0, ee1) != 0) {
            status = 1;
            break;
        }
        if (st.vt_count == 0u || st.ee_count == 0u) {
            fprintf(stderr, "valence-8 reuse missed contacts (high=%u step=%d): vt=%u ee=%u\n",
                    high_recall, step, st.vt_count, st.ee_count);
            status = 1;
            break;
        }
    }

cleanup:
    free(edges); free(vtV); free(vtF); free(ee0); free(ee1);
    if (det) fcd_destroy(det);
    free(rest); free(pos); free(faces);
    return status;
}

// Test 3: Degenerate collapsed face (a == b) in builder + long crossing edges (vCnt > 0, wingLim == 4)
// across high-recall discovery and reuse steps.
static int test_degenerate_face_and_long_edges(void) {
    const float radius = 0.0075f;
    const float basePos[18] = {
        -0.04f,  0.00f,  0.000f,
         0.04f,  0.00f,  0.000f,
         0.00f,  0.04f,  0.020f,
         0.00f, -0.04f,  0.002f,
         0.00f,  0.04f,  0.002f,
         0.04f,  0.00f,  0.022f
    };
    // Include one degenerate triangle {0, 0, 1} alongside the two orthogonal crossing triangles.
    const uint32_t faces[9] = { 0, 1, 2, 3, 4, 5, 0, 0, 1 };

    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_MESHLET_KNN, radius, &cfg);
    cfg.meshlet_high_recall = 1u;
    FcdDetector* det = fcd_create(basePos, 6, faces, 3, &cfg);
    if (!det) return 2;

    uint32_t eCount = fcd_edge_count(det);
    uint32_t maxVt = 0, maxEe = 0;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);
    uint32_t* edges = (uint32_t*)malloc((size_t)eCount * 2 * sizeof(uint32_t));
    uint32_t* vtV   = (uint32_t*)malloc((size_t)(maxVt ? maxVt : 1u) * sizeof(uint32_t));
    uint32_t* vtF   = (uint32_t*)malloc((size_t)(maxVt ? maxVt : 1u) * sizeof(uint32_t));
    uint32_t* ee0   = (uint32_t*)malloc((size_t)(maxEe ? maxEe : 1u) * sizeof(uint32_t));
    uint32_t* ee1   = (uint32_t*)malloc((size_t)(maxEe ? maxEe : 1u) * sizeof(uint32_t));
    int status = 2;
    if (!edges || !vtV || !vtF || !ee0 || !ee1) goto cleanup;
    fcd_get_edges(det, edges);
    status = 0;

    for (int step = 0; step < 8 && status == 0; ++step) {
        float pos[18];
        float dx = 0.0005f * (float)step;
        for (int v = 0; v < 6; ++v) {
            pos[v * 3 + 0] = basePos[v * 3 + 0] + ((v < 3) ? dx : -dx);
            pos[v * 3 + 1] = basePos[v * 3 + 1];
            pos[v * 3 + 2] = basePos[v * 3 + 2];
        }
        FcdDetectStats st = {0, 0, 0.0};
        if (fcd_detect(det, pos, radius, vtV, vtF, ee0, ee1, &st) != 0 ||
            check_valid_pairs(6, 3, eCount, faces, edges, st.vt_count, vtV, vtF, st.ee_count, ee0, ee1) != 0) {
            status = 1;
            break;
        }
        if (st.ee_count == 0u) {
            fprintf(stderr, "long-edge crossing missed on step %d\n", step);
            status = 1;
            break;
        }
    }

cleanup:
    free(edges); free(vtV); free(vtF); free(ee0); free(ee1);
    fcd_destroy(det);
    return status;
}

// Test 4: Exact regression for ms_reuse_ee skip bug ignoring .z/.w cached endpoint faces.
// F0, F1, F2 (low-ID edges 0..8) occupy vtTop4.x/y/z for query triangle F4 (v12..14, edges 12..14),
// while high-ID F5 (v15..17, edges 15..17) occupies vtTop4.w. On Step 3 (odd reuse step), F5 slides
// into EE contact (< 0.45r displacement) with all 3 edges of F4. Unpatched main drops 1 of 3 pairs
// because skip checks only .x/.y; the fix checks .z/.w and recovers all 3 pairs in both modes.
static int test_reuse_ee_z_w_skip_bug(uint32_t high_recall) {
    const float radius = 0.0075f;
    const float basePos[18 * 3] = {
        -0.012f,  0.000f, 0.0000f,   0.010f, -0.006f, 0.0010f,   0.010f,  0.008f, 0.0010f, // F0 (e0..2)
        -0.012f,  0.000f, 0.0000f,   0.010f, -0.006f, 0.0020f,   0.010f,  0.008f, 0.0020f, // F1 (e3..5)
        -0.012f,  0.000f, 0.0000f,   0.010f, -0.006f, 0.0030f,   0.010f,  0.008f, 0.0030f, // F2 (e6..8)
         0.500f,  0.000f, 0.0000f,   0.504f,  0.000f, 0.0000f,   0.502f,  0.004f, 0.0000f, // F3 dummy (e9..11)
         0.000f,  0.000f, 0.0000f,   0.004f,  0.000f, 0.0000f,   0.002f,  0.004f, 0.0000f, // F4 query (v12..14)
         0.0082f, -0.012f, 0.0065f,  0.0082f,  0.016f, 0.0065f, -0.0070f,  0.002f, 0.0065f  // F5 high-ID (v15..17)
    };
    const uint32_t faces[6 * 3] = {
        0, 1, 2,  3, 4, 5,  6, 7, 8,  9, 10, 11,  12, 13, 14,  15, 16, 17
    };

    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_MESHLET_KNN, radius, &cfg);
    cfg.meshlet_high_recall = high_recall;
    FcdDetector* det = fcd_create(basePos, 18, faces, 6, &cfg);
    if (!det) return 2;

    uint32_t eCount = fcd_edge_count(det);
    uint32_t maxVt = 0, maxEe = 0;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);
    uint32_t* edges = (uint32_t*)malloc((size_t)eCount * 2 * sizeof(uint32_t));
    uint32_t* vtV   = (uint32_t*)malloc((size_t)(maxVt ? maxVt : 1u) * sizeof(uint32_t));
    uint32_t* vtF   = (uint32_t*)malloc((size_t)(maxVt ? maxVt : 1u) * sizeof(uint32_t));
    uint32_t* ee0   = (uint32_t*)malloc((size_t)(maxEe ? maxEe : 1u) * sizeof(uint32_t));
    uint32_t* ee1   = (uint32_t*)malloc((size_t)(maxEe ? maxEe : 1u) * sizeof(uint32_t));
    int status = 2;
    if (!edges || !vtV || !vtF || !ee0 || !ee1) goto cleanup;
    fcd_get_edges(det, edges);
    status = 0;

    float pos[18 * 3];
    for (int i = 0; i < 54; ++i) pos[i] = basePos[i];
    FcdDetectStats st = {0, 0, 0.0};
    for (int step = 0; step < 3 && status == 0; ++step) {
        if (fcd_detect(det, pos, radius, vtV, vtF, ee0, ee1, &st) != 0 ||
            check_valid_pairs(18, 6, eCount, faces, edges, st.vt_count, vtV, vtF, st.ee_count, ee0, ee1) != 0) {
            status = 1;
        }
    }
    if (status == 0) {
        for (int v = 15; v <= 17; ++v) pos[v * 3 + 0] -= 0.0028f; // < 0.45 * radius -> odd reuse step 3
        if (fcd_detect(det, pos, radius, vtV, vtF, ee0, ee1, &st) != 0 ||
            check_valid_pairs(18, 6, eCount, faces, edges, st.vt_count, vtV, vtF, st.ee_count, ee0, ee1) != 0) {
            status = 1;
        } else {
            uint32_t f4f5 = 0u;
            for (uint32_t i = 0; i < st.ee_count; ++i) {
                uint32_t a0 = edges[ee0[i] * 2u], b0 = edges[ee1[i] * 2u];
                if (a0 >= 12u && a0 <= 14u && b0 >= 15u) f4f5++;
            }
            if (f4f5 < 3u) {
                fprintf(stderr, "ms_reuse_ee .z/.w skip bug (high=%u): expected 3 F4-vs-F5 EE pairs, got %u\n",
                        high_recall, f4f5);
                status = 1;
            }
        }
    }

cleanup:
    free(edges); free(vtV); free(vtF); free(ee0); free(ee1);
    fcd_destroy(det);
    return status;
}

int main(void) {
    int failures = 0;
    failures += test_single_nan_isolation_and_recovery(0u);
    failures += test_single_nan_isolation_and_recovery(1u);
    failures += test_valence8_and_reuse_steps(0u);
    failures += test_valence8_and_reuse_steps(1u);
    failures += test_degenerate_face_and_long_edges();
    failures += test_reuse_ee_z_w_skip_bug(0u);
    failures += test_reuse_ee_z_w_skip_bug(1u);
    if (failures == 0) {
        printf("PASS: test_meshlet_knn_correctness\n");
    }
    return failures != 0;
}
