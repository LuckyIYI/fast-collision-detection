// Asserting C99 regression suite for Float32 precision in `fcd_detect_ccd`:
//  1. Nearly-parallel EE & sliver non-degenerate VT counterexamples (geometry-check.c)
//  2. All 6 vertex permutations (3 cyclic x 2 orientations) of sliver triangles
//  3. Intersecting, inside-gap, and outside-gap negative controls
//  4. Scale transformations across 5 decades (1e-3x .. 100x)
//  5. Endpoints-separated mid-step crossing at asymmetric interior time t* = 0.37
#include "fast_collision.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void check_ee_static(float length, float side, float z, float rad, float scale, int expected) {
    float p[] = {
        0.0f,          0.0f,         0.0f,
        length*scale,  0.0f,         0.0f,
        length*0.25f*scale, 0.07f*scale,  0.13f*scale,
        0.0f,         -side*scale,   z*scale,
        length*scale,  side*scale,   z*scale,
        length*0.75f*scale, -0.09f*scale, 0.16f*scale
    };
    uint32_t faces[] = {0, 1, 2, 3, 4, 5};
    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_ST_KNN, rad * scale, &cfg);
    FcdDetector* d = fcd_create(p, 6, faces, 2, &cfg);
    assert(d != NULL && fcd_edge_count(d) == 6);
    uint32_t edges[12], vv[128], vf[128], e0[128], e1[128];
    fcd_get_edges(d, edges);
    uint32_t a = 99, b = 99;
    for (uint32_t i = 0; i < 6; ++i) {
        uint32_t u = edges[2*i], v = edges[2*i+1];
        if ((u == 0 && v == 1) || (v == 0 && u == 1)) a = i;
        if ((u == 3 && v == 4) || (v == 3 && u == 4)) b = i;
    }
    assert(a < 6 && b < 6);
    FcdDetectStats s;
    int rc = fcd_detect_ccd(d, p, p, rad * scale, vv, vf, e0, e1, 128, 128, &s);
    assert(rc == FCD_STATUS_OK);
    int found = 0;
    for (uint32_t i = 0; i < s.ee_count; ++i) {
        if ((e0[i] == a && e1[i] == b) || (e0[i] == b && e1[i] == a)) found = 1;
    }
    if (found != expected) {
        fprintf(stderr, "FAIL EE static: len=%g side=%g z=%g r=%g scale=%g expected=%d got=%d\n",
                length, side, z, rad, scale, expected, found);
        exit(1);
    }
    fcd_destroy(d);
}

static void check_vt_static(float len, float height, float z, float rad, float scale, int perm, int expected) {
    static const uint32_t perms[6][3] = {
        {0, 1, 2}, {1, 2, 0}, {2, 0, 1},
        {0, 2, 1}, {2, 1, 0}, {1, 0, 2}
    };
    float p[] = {
        0.0f, 0.0f, 0.0f,
        len*scale, 0.0f, 0.0f,
        len*scale, height*scale, 0.0f,
        0.75f*len*scale, 0.30f*height*scale, z*scale
    };
    uint32_t faces[3] = {perms[perm][0], perms[perm][1], perms[perm][2]};
    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_ST_KNN, rad * scale, &cfg);
    FcdDetector* d = fcd_create(p, 4, faces, 1, &cfg);
    assert(d != NULL);
    FcdDetectStats s;
    uint32_t vv[32], vf[32], e0[32], e1[32];
    int rc = fcd_detect_ccd(d, p, p, rad * scale, vv, vf, e0, e1, 32, 32, &s);
    assert(rc == FCD_STATUS_OK);
    int found = 0;
    for (uint32_t i = 0; i < s.vt_count; ++i) {
        if (vv[i] == 3 && vf[i] == 0) found = 1;
    }
    if (found != expected) {
        fprintf(stderr, "FAIL VT static: len=%g h=%g z=%g r=%g scale=%g perm=%d expected=%d got=%d\n",
                len, height, z, rad, scale, perm, expected, found);
        exit(1);
    }
    fcd_destroy(d);
}

// Endpoints well-separated at t=0 and t=1, crossing at asymmetric interior time t* = 0.37
static void check_midstep_crossing(float scale) {
    // 1) Sliver non-degenerate VT crossing at t* = 0.37 (r = 0 and r = 1e-4*scale)
    float vt0[] = {
        0.0f, 0.0f, 0.0f,
        2.0f*scale, 0.0f, 0.0f,
        2.0f*scale, 2.0e-4f*scale, 0.0f,
        1.5f*scale, 0.6e-4f*scale, -0.37f*scale
    };
    float vt1[] = {
        0.0f, 0.0f, 0.0f,
        2.0f*scale, 0.0f, 0.0f,
        2.0f*scale, 2.0e-4f*scale, 0.0f,
        1.5f*scale, 0.6e-4f*scale, +0.63f*scale
    };
    // Miss control: same motion shifted outside sliver in Y by +5e-4*scale (> r)
    float vt0_miss[12], vt1_miss[12];
    for (int i = 0; i < 12; ++i) { vt0_miss[i] = vt0[i]; vt1_miss[i] = vt1[i]; }
    vt0_miss[10] += 5.0e-4f * scale;
    vt1_miss[10] += 5.0e-4f * scale;

    uint32_t f1[] = {0, 1, 2};
    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_ST_KNN, 0.002f * scale, &cfg);
    FcdDetector* d = fcd_create(vt0, 4, f1, 1, &cfg);
    assert(d != NULL);
    uint32_t vv[32], vf[32], e0[32], e1[32];
    FcdDetectStats s;
    assert(fcd_detect_ccd(d, vt0, vt1, 0.0f, vv, vf, e0, e1, 32, 32, &s) == FCD_STATUS_OK);
    assert(s.vt_count == 1 && vv[0] == 3 && vf[0] == 0);
    assert(fcd_detect_ccd(d, vt0, vt1, 1.0e-4f * scale, vv, vf, e0, e1, 32, 32, &s) == FCD_STATUS_OK);
    assert(s.vt_count == 1 && vv[0] == 3 && vf[0] == 0);
    assert(fcd_detect_ccd(d, vt0_miss, vt1_miss, 0.0f, vv, vf, e0, e1, 32, 32, &s) == FCD_STATUS_OK);
    assert(s.vt_count == 0);
    fcd_destroy(d);

    // 2) Nearly-parallel EE crossing at t* = 0.37 (endpoints separated by 0.37*scale and 0.63*scale in Z)
    float ee0[] = {
        0.0f, 0.0f, 0.0f,
        2.0f*scale, 0.0f, 0.0f,
        0.5f*scale, 0.3f*scale, -0.5f*scale,
        0.0f, -2.0e-4f*scale, -0.37f*scale,
        2.0f*scale, +2.0e-4f*scale, -0.37f*scale,
        1.5f*scale, -0.3f*scale, -0.87f*scale
    };
    float ee1[] = {
        0.0f, 0.0f, 0.0f,
        2.0f*scale, 0.0f, 0.0f,
        0.5f*scale, 0.3f*scale, -0.5f*scale,
        0.0f, -2.0e-4f*scale, +0.63f*scale,
        2.0f*scale, +2.0e-4f*scale, +0.63f*scale,
        1.5f*scale, -0.3f*scale, +0.13f*scale
    };
    uint32_t f2[] = {0, 1, 2, 3, 4, 5};
    FcdDetector* de = fcd_create(ee0, 6, f2, 2, &cfg);
    assert(de != NULL && fcd_edge_count(de) == 6);
    uint32_t edges[12];
    fcd_get_edges(de, edges);
    uint32_t ea = 99, eb = 99;
    for (uint32_t i = 0; i < 6; ++i) {
        uint32_t u = edges[2*i], v = edges[2*i+1];
        if ((u == 0 && v == 1) || (v == 0 && u == 1)) ea = i;
        if ((u == 3 && v == 4) || (v == 3 && u == 4)) eb = i;
    }
    assert(ea < 6 && eb < 6);
    assert(fcd_detect_ccd(de, ee0, ee1, 0.0f, vv, vf, e0, e1, 32, 32, &s) == FCD_STATUS_OK);
    int found = 0;
    for (uint32_t i = 0; i < s.ee_count; ++i) {
        if ((e0[i] == ea && e1[i] == eb) || (e0[i] == eb && e1[i] == ea)) found = 1;
    }
    assert(found == 1);
    fcd_destroy(de);
}

// Regression for Sample-Queries @ a744562c:
// erleben-wedge-crack/edge-edge/data_0_0.csv, 0-based index 101 (rows 809-816).
// Even after rounding to IEEE-754 Float32, edges (0,1) and (3,4) strictly intersect
// at t* = 0.41554436502047193 (s ≈ 0.97435, u ≈ 0.16503).
static void check_erleben_wedge_crack_ee_101(void) {
    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_ST_KNN, 0.0f, &cfg);

    float v0[18] = {
        (float)(863189928579345.0 / 2251799813685248.0),
        (float)(3656043714753847.0 / 2251799813685248.0),
        (float)(6004799503160661.0 / 9007199254740992.0),

        (float)(6132771535142023.0 / 36028797018963968.0),
        (float)(2789060913763099.0 / 4503599627370496.0),
        (float)(6008067342946671.0 / 9007199254740992.0),

        // Auxiliary vertex 2 far away to form a valid disjoint triangle (0,1,2)
        10.0f, 10.0f, 10.0f,

        (float)(6004799504361621.0 / 36028797018963968.0),
        (float)(5516909543528857.0 / 9007199254740992.0),
        (float)(3752999689325293.0 / 4503599627370496.0),

        (float)(2627099782933029.0 / 9007199254740992.0),
        (float)(3321404725185741.0 / 4503599627370496.0),
        (float)(-3002399752180811.0 / 18014398509481984.0),

        // Auxiliary vertex 5 far away to form a valid disjoint triangle (3,4,5)
        -10.0f, -10.0f, -10.0f
    };
    float v1[18] = {
        (float)(863189928579345.0 / 2251799813685248.0),
        (float)(3656043714753847.0 / 2251799813685248.0),
        (float)(6004799503160661.0 / 9007199254740992.0),

        (float)(3582967122196109.0 / 18014398509481984.0),
        (float)(2656392776579573.0 / 4503599627370496.0),
        (float)(3018309630936007.0 / 4503599627370496.0),

        10.0f, 10.0f, 10.0f,

        (float)(6004799504361621.0 / 36028797018963968.0),
        (float)(5516909543528857.0 / 9007199254740992.0),
        (float)(3752999689325293.0 / 4503599627370496.0),

        (float)(2627099782933029.0 / 9007199254740992.0),
        (float)(3321404725185741.0 / 4503599627370496.0),
        (float)(-3002399752180811.0 / 18014398509481984.0),

        -10.0f, -10.0f, -10.0f
    };
    uint32_t f2[] = {0, 1, 2, 3, 4, 5};
    FcdDetector* de = fcd_create(v0, 6, f2, 2, &cfg);
    assert(de != NULL && fcd_edge_count(de) == 6);
    uint32_t edges[12];
    fcd_get_edges(de, edges);
    uint32_t ea = 99, eb = 99;
    for (uint32_t i = 0; i < 6; ++i) {
        uint32_t u = edges[2*i], v = edges[2*i+1];
        if ((u == 0 && v == 1) || (v == 0 && u == 1)) ea = i;
        if ((u == 3 && v == 4) || (v == 3 && u == 4)) eb = i;
    }
    assert(ea < 6 && eb < 6);
    uint32_t vv[32], vf[32], e0[32], e1[32];
    FcdDetectStats s;
    assert(fcd_detect_ccd(de, v0, v1, 0.0f, vv, vf, e0, e1, 32, 32, &s) == FCD_STATUS_OK);
    int found = 0;
    for (uint32_t i = 0; i < s.ee_count; ++i) {
        if ((e0[i] == ea && e1[i] == eb) || (e0[i] == eb && e1[i] == ea)) found = 1;
    }
    assert(found == 1);
    fcd_destroy(de);
}

int main(void) {
    // 1. Exact geometry-check.c counterexamples + outside-gap negative controls across scales
    const float scales[] = {1.0e-3f, 1.0e-2f, 1.0f, 10.0f, 100.0f};
    for (size_t si = 0; si < sizeof(scales)/sizeof(scales[0]); ++si) {
        float sc = scales[si];
        check_ee_static(1.0f, 1.0e-4f, 0.0f,      2.0e-5f, sc, 1);
        check_ee_static(1.0f, 1.0e-4f, 0.0f,      0.0f,    sc, 1);
        check_ee_static(2.0f, 2.0e-4f, 0.001999f, 0.002f,  sc, 1);
        check_ee_static(2.0f, 2.0e-4f, 0.0021f,   0.002f,  sc, 0);
        check_ee_static(2.0f, 2.0e-4f, 0.00202f,  0.002f,  sc, 0);
        check_ee_static(1.0f, 0.01f,   0.0f,      2.0e-5f, sc, 1);

        for (int perm = 0; perm < 6; ++perm) {
            check_vt_static(1.0f, 1.0e-4f, 0.0f,       1.0e-5f, sc, perm, 1);
            check_vt_static(1.0f, 1.0e-4f, 0.0f,       0.0f,    sc, perm, 1);
            check_vt_static(2.0f, 5.0e-4f, 0.001999f,  0.002f,  sc, perm, 1);
            check_vt_static(4.0f, 4.0e-4f, 0.0019999f, 0.002f,  sc, perm, 1);
            check_vt_static(4.0f, 4.0e-4f, 0.0021f,    0.002f,  sc, perm, 0);
            check_vt_static(4.0f, 4.0e-4f, 0.00202f,   0.002f,  sc, perm, 0);
            check_vt_static(1.0f, 0.01f,   0.0f,       1.0e-5f, sc, perm, 1);
        }
        check_midstep_crossing(sc);
    }
    check_erleben_wedge_crack_ee_101();
    printf("PASS: test_ccd_geometry_precision (all EE/VT counterexamples, 6 permutations, 5 scales, mid-step t*=0.37 crossing, erleben-wedge-crack EE #101)\n");
    return 0;
}
