// Build the shared library first, then link this C99 test against FastCollisionC (Metal) or
// FastCollisionCUDA.
//
// Regression tests for non-finite vertex isolation in meshlet-knn:
//   1. Cached non-finite faces/edges on warm frames (and NaN/Inf candidates on cold or warm
//      frames) must emit zero pairs touching the blown-up vertex and must not evict valid
//      finite VT or EE contacts from finite neighbors.
//   2. Two-sheet non-finite isolation and next-frame recovery across fast and high-recall modes
//      (and Top-8 where supported by fcd_set_top_k).
#include "fast_collision.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_passed = 0;
static int g_failed = 0;

static void record_case(int ok, const char* label, const char* detail) {
    if (ok) {
        g_passed++;
    } else {
        g_failed++;
        fprintf(stderr, "FAIL [%s]: %s\n", label, detail);
    }
}

static int has_pair_u32(const uint32_t* a, const uint32_t* b, uint32_t n, uint32_t x, uint32_t y) {
    for (uint32_t i = 0; i < n; ++i) {
        if (a[i] == x && b[i] == y) return 1;
    }
    return 0;
}

static int has_ee_pair(const uint32_t* e0, const uint32_t* e1, uint32_t n, uint32_t a, uint32_t b) {
    uint32_t lo = a < b ? a : b;
    uint32_t hi = a < b ? b : a;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t x = e0[i] < e1[i] ? e0[i] : e1[i];
        uint32_t y = e0[i] < e1[i] ? e1[i] : e0[i];
        if (x == lo && y == hi) return 1;
    }
    return 0;
}

// Test 1: Minimal 6-triangle fixture where 4 triangles sharing v3 (at z = 1 mm, outer vertices
// at z = 2.5 mm) sit closer than a completely finite opposing triangle 5 (z = 1.5 mm, inside
// r = 7.5 mm). Frame 0 warms the Top-4 caches with the 4 v3-incident faces and edges. On frame 1,
// v3 becomes NaN/+Inf/-Inf:
//   - zero VT or EE pairs may involve v3, its 4 incident faces, or its incident edges;
//   - all 3 vertices of triangle 0 must still find finite face 5 in VT;
//   - all 9 EE pairs between triangle 0 and triangle 5 must still be found;
//   - frame 2 restores v3 and must recover the finite baseline counts.
static void test_cached_eviction_fixture(uint32_t high_recall, int top_k) {
    static const float rest[11 * 3] = {
        // Face 0 (query triangle at z = 0)
        0.000f, 0.000f, 0.000f,
        0.010f, 0.000f, 0.000f,
        0.005f, 0.010f, 0.000f,
        // Faces 1..4 sharing v3 at z = 0.001 (closer than face 5), outer ring at z = 0.0025
        0.005f, 0.002f, 0.0010f, // v3 (poisoned on frame 1)
        0.000f, 0.001f, 0.0025f, // v4
        0.010f, 0.001f, 0.0025f, // v5
        0.002f, 0.004f, 0.0025f, // v6
        0.008f, 0.004f, 0.0025f, // v7
        // Face 5 (completely finite opposing triangle at z = 0.0015)
        0.000f, 0.000f, 0.0015f, // v8
        0.010f, 0.000f, 0.0015f, // v9
        0.005f, 0.010f, 0.0015f, // v10
    };
    static const uint32_t faces[6 * 3] = {
        0, 1, 2,
        3, 4, 6,
        3, 6, 7,
        3, 7, 5,
        3, 5, 4,
        8, 9, 10,
    };
    const uint32_t bad_v = 3u;
    const float radius = 0.0075f;

    const char* case_names[5] = {"nan_all", "nan_z", "pinf_all", "pinf_z", "ninf_z"};
    const float case_vals[5]  = {(float)NAN, (float)NAN, (float)INFINITY, (float)INFINITY, -(float)INFINITY};
    const int   case_masks[5] = {7, 4, 7, 4, 4};

    for (int ci = 0; ci < 5; ++ci) {
        char label[128];
        snprintf(label, sizeof label, "eviction high=%u k=%d %s", high_recall, top_k, case_names[ci]);

        FcdConfig cfg;
        fcd_default_config(FCD_BACKEND_MESHLET_KNN, radius, &cfg);
        cfg.meshlet_high_recall = high_recall;
        FcdDetector* det = fcd_create(rest, 11u, faces, 6u, &cfg);
        if (!det) {
            record_case(0, label, "fcd_create failed");
            continue;
        }
        if (top_k == 8 && fcd_set_top_k(det, 8) != 0) {
            fcd_destroy(det);
            continue;
        }

        uint32_t e_count = fcd_edge_count(det);
        uint32_t max_vt = 0u, max_ee = 0u;
        fcd_get_pair_capacity(det, &max_vt, &max_ee);
        uint32_t* edges = (uint32_t*)malloc((size_t)e_count * 2u * sizeof(uint32_t));
        uint32_t* vt_v  = (uint32_t*)malloc((size_t)(max_vt ? max_vt : 1u) * sizeof(uint32_t));
        uint32_t* vt_f  = (uint32_t*)malloc((size_t)(max_vt ? max_vt : 1u) * sizeof(uint32_t));
        uint32_t* ee_0  = (uint32_t*)malloc((size_t)(max_ee ? max_ee : 1u) * sizeof(uint32_t));
        uint32_t* ee_1  = (uint32_t*)malloc((size_t)(max_ee ? max_ee : 1u) * sizeof(uint32_t));
        fcd_get_edges(det, edges);

        uint8_t bad_f[6] = {0};
        for (uint32_t f = 0u; f < 6u; ++f) {
            if (faces[3u * f] == bad_v || faces[3u * f + 1u] == bad_v || faces[3u * f + 2u] == bad_v) {
                bad_f[f] = 1u;
            }
        }
        uint8_t* bad_e = (uint8_t*)calloc(e_count, 1u);
        uint32_t tri0_e[3] = {0}, tri5_e[3] = {0};
        int n0 = 0, n5 = 0;
        for (uint32_t e = 0u; e < e_count; ++e) {
            uint32_t a = edges[2u * e], b = edges[2u * e + 1u];
            if (a == bad_v || b == bad_v) bad_e[e] = 1u;
            if (a <= 2u && b <= 2u && n0 < 3) tri0_e[n0++] = e;
            if (a >= 8u && b >= 8u && n5 < 3) tri5_e[n5++] = e;
        }

        FcdDetectStats st0 = {0, 0, 0.0}, st1 = {0, 0, 0.0}, st2 = {0, 0, 0.0};
        int rc0 = fcd_detect(det, rest, radius, vt_v, vt_f, ee_0, ee_1, &st0);

        float broken[11 * 3];
        memcpy(broken, rest, sizeof broken);
        for (int ax = 0; ax < 3; ++ax) {
            if (case_masks[ci] & (1 << ax)) broken[3u * bad_v + (uint32_t)ax] = case_vals[ci];
        }
        int rc1 = fcd_detect(det, broken, radius, vt_v, vt_f, ee_0, ee_1, &st1);

        uint32_t bad_vt_hits = 0u, bad_ee_hits = 0u;
        for (uint32_t i = 0u; i < st1.vt_count; ++i) {
            if (vt_v[i] == bad_v || bad_f[vt_f[i]]) bad_vt_hits++;
        }
        for (uint32_t i = 0u; i < st1.ee_count; ++i) {
            if (bad_e[ee_0[i]] || bad_e[ee_1[i]]) bad_ee_hits++;
        }

        int missing_vt5 = 0;
        for (uint32_t v = 0u; v < 3u; ++v) {
            if (!has_pair_u32(vt_v, vt_f, st1.vt_count, v, 5u)) missing_vt5++;
        }
        int missing_ee05 = 0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                if (!has_ee_pair(ee_0, ee_1, st1.ee_count, tri0_e[i], tri5_e[j])) missing_ee05++;
            }
        }

        int rc2 = fcd_detect(det, rest, radius, vt_v, vt_f, ee_0, ee_1, &st2);

        char detail[256];
        snprintf(detail, sizeof detail,
                 "rc=%d/%d/%d bad_vt=%u bad_ee=%u missing_vt5=%d missing_ee05=%d rec=(%u,%u) base=(%u,%u)",
                 rc0, rc1, rc2, bad_vt_hits, bad_ee_hits, missing_vt5, missing_ee05,
                 st2.vt_count, st2.ee_count, st0.vt_count, st0.ee_count);
        int ok = (rc0 == 0 && rc1 == 0 && rc2 == 0 &&
                  bad_vt_hits == 0u && bad_ee_hits == 0u &&
                  missing_vt5 == 0 && missing_ee05 == 0 &&
                  st2.vt_count == st0.vt_count && st2.ee_count == st0.ee_count);
        record_case(ok, label, detail);

        free(edges); free(bad_e); free(vt_v); free(vt_f); free(ee_0); free(ee_1);
        fcd_destroy(det);
    }
}

// Test 2: Two 10x10 sheets with slight per-vertex jitter (including z) so distances have no
// exact ties. Poison one vertex on each sheet on cold and warm frames; verify zero pairs touch
// any non-finite vertex/face/edge, every clean finite VT/EE contact is preserved, and the next
// finite frame recovers cleanly.
static void test_two_sheets_isolation(uint32_t high_recall, int top_k) {
    const int n = 10;
    const float h = 0.01f;
    const float radius = 0.0075f;
    const uint32_t nv = (uint32_t)(2 * (n + 1) * (n + 1));
    const uint32_t nf = (uint32_t)(4 * n * n);

    float* rest = (float*)malloc((size_t)nv * 3u * sizeof(float));
    uint32_t* faces = (uint32_t*)malloc((size_t)nf * 3u * sizeof(uint32_t));
    uint32_t vi = 0u, fi = 0u;
    for (int layer = 0; layer < 2; ++layer) {
        uint32_t base = vi;
        for (int j = 0; j <= n; ++j) {
            for (int i = 0; i <= n; ++i) {
                float jx = (float)((i * 7 + j * 13 + layer * 3) % 11) * 1.0e-5f;
                float jy = (float)((i * 11 + j * 5 + layer * 7) % 13) * 1.0e-5f;
                float jz = (float)((i * 3 + j * 17 + layer * 5) % 17) * 2.0e-5f;
                rest[3u * vi + 0u] = (float)i * h + (layer ? 0.003f : 0.0f) + jx;
                rest[3u * vi + 1u] = (float)j * h + (layer ? 0.004f : 0.0f) + jy;
                rest[3u * vi + 2u] = (layer ? 0.002f : 0.0f) + jz;
                vi++;
            }
        }
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                uint32_t a = base + (uint32_t)(j * (n + 1) + i);
                uint32_t b = a + 1u;
                uint32_t c = a + (uint32_t)(n + 1);
                uint32_t d = c + 1u;
                faces[3u * fi + 0u] = a; faces[3u * fi + 1u] = b; faces[3u * fi + 2u] = d; fi++;
                faces[3u * fi + 0u] = a; faces[3u * fi + 1u] = d; faces[3u * fi + 2u] = c; fi++;
            }
        }
    }

    const uint32_t bad_v[2] = {60u, 180u};
    uint8_t* bad_f = (uint8_t*)calloc(nf, 1u);
    for (uint32_t f = 0u; f < nf; ++f) {
        for (int k = 0; k < 3; ++k) {
            uint32_t v = faces[3u * f + (uint32_t)k];
            if (v == bad_v[0] || v == bad_v[1]) bad_f[f] = 1u;
        }
    }

    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_MESHLET_KNN, radius, &cfg);
    cfg.meshlet_high_recall = high_recall;
    FcdDetector* ref = fcd_create(rest, nv, faces, nf, &cfg);
    if (!ref) {
        record_case(0, "sheets setup", "fcd_create failed");
        free(rest); free(faces); free(bad_f);
        return;
    }
    if (top_k == 8 && fcd_set_top_k(ref, 8) != 0) {
        fcd_destroy(ref);
        free(rest); free(faces); free(bad_f);
        return;
    }

    uint32_t ne = fcd_edge_count(ref);
    uint32_t* edges = (uint32_t*)malloc((size_t)ne * 2u * sizeof(uint32_t));
    fcd_get_edges(ref, edges);
    uint8_t* bad_e = (uint8_t*)calloc(ne, 1u);
    for (uint32_t e = 0u; e < ne; ++e) {
        uint32_t a = edges[2u * e], b = edges[2u * e + 1u];
        if (a == bad_v[0] || a == bad_v[1] || b == bad_v[0] || b == bad_v[1]) bad_e[e] = 1u;
    }

    uint32_t max_vt = 0u, max_ee = 0u;
    fcd_get_pair_capacity(ref, &max_vt, &max_ee);
    uint32_t* cvt_v0 = (uint32_t*)malloc((size_t)max_vt * sizeof(uint32_t));
    uint32_t* cvt_f0 = (uint32_t*)malloc((size_t)max_vt * sizeof(uint32_t));
    uint32_t* cee_00 = (uint32_t*)malloc((size_t)max_ee * sizeof(uint32_t));
    uint32_t* cee_10 = (uint32_t*)malloc((size_t)max_ee * sizeof(uint32_t));
    uint32_t* cvt_v1 = (uint32_t*)malloc((size_t)max_vt * sizeof(uint32_t));
    uint32_t* cvt_f1 = (uint32_t*)malloc((size_t)max_vt * sizeof(uint32_t));
    uint32_t* cee_01 = (uint32_t*)malloc((size_t)max_ee * sizeof(uint32_t));
    uint32_t* cee_11 = (uint32_t*)malloc((size_t)max_ee * sizeof(uint32_t));
    FcdDetectStats cst0 = {0, 0, 0.0}, cst1 = {0, 0, 0.0};
    fcd_detect(ref, rest, radius, cvt_v0, cvt_f0, cee_00, cee_10, &cst0);
    fcd_detect(ref, rest, radius, cvt_v1, cvt_f1, cee_01, cee_11, &cst1);
    fcd_destroy(ref);

    uint32_t* vt_v = (uint32_t*)malloc((size_t)max_vt * sizeof(uint32_t));
    uint32_t* vt_f = (uint32_t*)malloc((size_t)max_vt * sizeof(uint32_t));
    uint32_t* ee_0 = (uint32_t*)malloc((size_t)max_ee * sizeof(uint32_t));
    uint32_t* ee_1 = (uint32_t*)malloc((size_t)max_ee * sizeof(uint32_t));
    float* broken = (float*)malloc((size_t)nv * 3u * sizeof(float));

    const char* case_names[5] = {"nan_all", "nan_z", "pinf_all", "pinf_z", "ninf_z"};
    const float case_vals[5]  = {(float)NAN, (float)NAN, (float)INFINITY, (float)INFINITY, -(float)INFINITY};
    const int   case_masks[5] = {7, 4, 7, 4, 4};

    for (int warm = 0; warm < 2; ++warm) {
        const uint32_t* exp_vtv = warm ? cvt_v1 : cvt_v0;
        const uint32_t* exp_vtf = warm ? cvt_f1 : cvt_f0;
        const uint32_t* exp_ee0 = warm ? cee_01 : cee_00;
        const uint32_t* exp_ee1 = warm ? cee_11 : cee_10;
        const uint32_t exp_vt_n = warm ? cst1.vt_count : cst0.vt_count;
        const uint32_t exp_ee_n = warm ? cst1.ee_count : cst0.ee_count;

        for (int ci = 0; ci < 5; ++ci) {
            char label[128];
            snprintf(label, sizeof label, "sheets high=%u k=%d %s %s",
                     high_recall, top_k, warm ? "warm" : "cold", case_names[ci]);

            FcdDetector* det = fcd_create(rest, nv, faces, nf, &cfg);
            if (!det) {
                record_case(0, label, "fcd_create failed");
                continue;
            }
            if (top_k == 8) (void)fcd_set_top_k(det, 8);

            FcdDetectStats st = {0, 0, 0.0}, rec = {0, 0, 0.0};
            if (warm) fcd_detect(det, rest, radius, vt_v, vt_f, ee_0, ee_1, &st);

            memcpy(broken, rest, (size_t)nv * 3u * sizeof(float));
            for (int b = 0; b < 2; ++b) {
                for (int ax = 0; ax < 3; ++ax) {
                    if (case_masks[ci] & (1 << ax)) broken[3u * bad_v[b] + (uint32_t)ax] = case_vals[ci];
                }
            }
            int rc1 = fcd_detect(det, broken, radius, vt_v, vt_f, ee_0, ee_1, &st);

            uint32_t bad_vt_hits = 0u, bad_ee_hits = 0u, lost_vt = 0u, lost_ee = 0u;
            for (uint32_t i = 0u; i < st.vt_count; ++i) {
                if (vt_v[i] == bad_v[0] || vt_v[i] == bad_v[1] || bad_f[vt_f[i]]) bad_vt_hits++;
            }
            for (uint32_t i = 0u; i < st.ee_count; ++i) {
                if (bad_e[ee_0[i]] || bad_e[ee_1[i]]) bad_ee_hits++;
            }
            for (uint32_t i = 0u; i < exp_vt_n; ++i) {
                if (exp_vtv[i] == bad_v[0] || exp_vtv[i] == bad_v[1] || bad_f[exp_vtf[i]]) continue;
                if (!has_pair_u32(vt_v, vt_f, st.vt_count, exp_vtv[i], exp_vtf[i])) lost_vt++;
            }
            for (uint32_t i = 0u; i < exp_ee_n; ++i) {
                if (bad_e[exp_ee0[i]] || bad_e[exp_ee1[i]]) continue;
                if (!has_ee_pair(ee_0, ee_1, st.ee_count, exp_ee0[i], exp_ee1[i])) lost_ee++;
            }

            int rc2 = fcd_detect(det, rest, radius, vt_v, vt_f, ee_0, ee_1, &rec);

            char detail[256];
            snprintf(detail, sizeof detail,
                     "rc=%d/%d bad_vt=%u bad_ee=%u lost_vt=%u lost_ee=%u rec=(%u,%u) base=(%u,%u)",
                     rc1, rc2, bad_vt_hits, bad_ee_hits, lost_vt, lost_ee,
                     rec.vt_count, rec.ee_count, cst1.vt_count, cst1.ee_count);
            int ok = (rc1 == 0 && rc2 == 0 &&
                      bad_vt_hits == 0u && bad_ee_hits == 0u &&
                      lost_vt == 0u && lost_ee == 0u &&
                      rec.vt_count == cst1.vt_count && rec.ee_count == cst1.ee_count);
            record_case(ok, label, detail);
            fcd_destroy(det);
        }
    }

    free(rest); free(faces); free(bad_f); free(edges); free(bad_e);
    free(cvt_v0); free(cvt_f0); free(cee_00); free(cee_10);
    free(cvt_v1); free(cvt_f1); free(cee_01); free(cee_11);
    free(vt_v); free(vt_f); free(ee_0); free(ee_1); free(broken);
}

int main(void) {
    const int top_ks[2] = {4, 8};
    for (int ki = 0; ki < 2; ++ki) {
        for (uint32_t high = 0u; high <= 1u; ++high) {
            test_cached_eviction_fixture(high, top_ks[ki]);
            test_two_sheets_isolation(high, top_ks[ki]);
        }
    }
    printf("test_meshlet_nonfinite: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
