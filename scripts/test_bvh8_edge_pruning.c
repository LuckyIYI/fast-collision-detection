// Build the shared library first, then link this C99 test against FastCollisionC (Metal) or
// FastCollisionCUDA. BVH8 edge queries skip children whose edges cannot own a pair:
//  1. two parallel sheets, where the probe edge (350,366) reaches several equally distant edges.
//     Dropping a pruned first child must not promote the next-lowest one, or the fourth Top-K
//     slot swaps edge (368,369) for (368,385).
//  2. two patches moved together and apart, far from the origin. Edge queries near the frame
//     origin use bounds relative to it; the rest use world bounds. Binary fractions keep every
//     separation exact, so each translation must report the same pairs as the rest pose.
#include "fast_collision.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void endpoints(const uint32_t* edges, uint32_t edge, uint32_t out[2]) {
    const uint32_t a = edges[2 * edge], b = edges[2 * edge + 1];
    out[0] = a < b ? a : b;
    out[1] = a < b ? b : a;
}

static unsigned fourthTiedEdge(void) {
    enum { n = 17 };
    float pos[2 * n * n * 3];
    uint32_t faces[2 * (n - 1) * (n - 1) * 6];
    size_t p = 0, f = 0;
    for (int sheet = 0; sheet < 2; ++sheet) {
        for (int z = 0; z < n; ++z) {
            for (int x = 0; x < n; ++x) {
                pos[p++] = ((float)x / 16 - 0.5f) * 0.07f;
                pos[p++] = (float)sheet * 0.0045f;
                pos[p++] = ((float)z / 16 - 0.5f) * 0.07f;
            }
        }
        for (int z = 0; z < n - 1; ++z) {
            for (int x = 0; x < n - 1; ++x) {
                const uint32_t a = (uint32_t)(sheet * n * n + z * n + x), c = a + n;
                const uint32_t quad[6] = {a, c, a + 1, a + 1, c, c + 1};
                for (int k = 0; k < 6; ++k) faces[f++] = quad[k];
            }
        }
    }
    FcdConfig config;
    fcd_default_config(FCD_BACKEND_BVH8, 0.0075f, &config);
    config.bvh_stride = 1;
    FcdDetector* detector = fcd_create(pos, 2 * n * n, faces, (uint32_t)(f / 3), &config);
    if (!detector) return 1;
    uint32_t maxVt = 0, maxEe = 0;
    fcd_get_pair_capacity(detector, &maxVt, &maxEe);
    const uint32_t edgeCount = fcd_edge_count(detector);
    uint32_t* edges = malloc(sizeof(uint32_t) * 2 * edgeCount);
    uint32_t* ee0 = malloc(sizeof(uint32_t) * maxEe);
    uint32_t* ee1 = malloc(sizeof(uint32_t) * maxEe);
    FcdDetectStats stats;
    unsigned failed = !edges || !ee0 || !ee1;
    if (!failed) {
        fcd_get_edges(detector, edges);
        failed = fcd_detect(detector, pos, 0.0075f, NULL, NULL, ee0, ee1, &stats) != 0;
    }
    unsigned partners = 0, kept = 0, promoted = 0;
    for (uint32_t i = 0; !failed && i < stats.ee_count; ++i) {
        uint32_t a[2], b[2];
        endpoints(edges, ee0[i], a);
        if (a[0] != 350 || a[1] != 366) continue;
        endpoints(edges, ee1[i], b);
        ++partners;
        kept += b[0] == 368 && b[1] == 369;
        promoted += b[0] == 368 && b[1] == 385;
    }
    if (!failed && (partners != 4 || kept != 1 || promoted != 0)) {
        fprintf(stderr, "probe (350,366): %u partners, (368,369) x%u, (368,385) x%u; expected 4, 1, 0\n",
                partners, kept, promoted);
        failed = 1;
    }
    free(edges);
    free(ee0);
    free(ee1);
    fcd_destroy(detector);
    return failed;
}

static int compareKeys(const void* a, const void* b) {
    const uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
    return (x > y) - (x < y);
}

// Packs and sorts pairs; returns the count, or -1 if more than 64.
static int sortedPairs(const uint32_t* a, const uint32_t* b, uint32_t count, uint64_t keys[64]) {
    if (count > 64) return -1;
    for (uint32_t i = 0; i < count; ++i) keys[i] = ((uint64_t)a[i] << 32) | b[i];
    qsort(keys, count, sizeof keys[0], compareKeys);
    return (int)count;
}

static void patches(float a, float b, float out[36]) {
    static const float patch[18] = {
        0, 0, 0,  0.25f, 0, 0,  0, 0.25f, 0,
        0.0625f, -0.0625f, 0.00390625f,  0.0625f, 0.1875f, 0.00390625f,  0.3125f, 0.1875f, 0.00390625f
    };
    for (int i = 0; i < 18; ++i) {
        out[i] = patch[i] + a;
        out[18 + i] = patch[i] + b;
    }
}

static unsigned movingPatches(void) {
    const float radius = 0.015625f;
    uint32_t faces[12];
    for (uint32_t i = 0; i < 12; ++i) faces[i] = i;
    float pos[36];
    patches(0, 2, pos);
    FcdConfig config;
    fcd_default_config(FCD_BACKEND_BVH8, radius, &config);
    config.bvh_stride = 1;
    FcdDetector* detector = fcd_create(pos, 12, faces, 4, &config);
    if (!detector) return 1;
    uint32_t maxVt = 0, maxEe = 0;
    fcd_get_pair_capacity(detector, &maxVt, &maxEe);
    uint32_t *vtV = malloc(sizeof(uint32_t) * maxVt), *vtF = malloc(sizeof(uint32_t) * maxVt);
    uint32_t *ee0 = malloc(sizeof(uint32_t) * maxEe), *ee1 = malloc(sizeof(uint32_t) * maxEe);
    uint64_t refVt[64], refEe[64], vt[64], ee[64];
    int refVtCount = -1, refEeCount = -1;
    FcdDetectStats stats;
    unsigned failed = !vtV || !vtF || !ee0 || !ee1;
    if (!failed && fcd_detect(detector, pos, radius, vtV, vtF, ee0, ee1, &stats) == 0) {
        refVtCount = sortedPairs(vtV, vtF, stats.vt_count, refVt);
        refEeCount = sortedPairs(ee0, ee1, stats.ee_count, refEe);
    }
    if (refVtCount <= 0 || refEeCount <= 0) {
        fprintf(stderr, "rest pose: expected some VT and EE pairs\n");
        failed = 1;
    }
    const float moves[][2] = {{64, 66}, {256, -256}, {-64, -62}, {0, 2}};
    for (size_t m = 0; !failed && m < sizeof moves / sizeof moves[0]; ++m) {
        patches(moves[m][0], moves[m][1], pos);
        if (fcd_detect(detector, pos, radius, vtV, vtF, ee0, ee1, &stats) != 0) {
            failed = 1;
            break;
        }
        const int vtCount = sortedPairs(vtV, vtF, stats.vt_count, vt);
        const int eeCount = sortedPairs(ee0, ee1, stats.ee_count, ee);
        if (vtCount != refVtCount || eeCount != refEeCount ||
            memcmp(vt, refVt, sizeof vt[0] * (size_t)vtCount) != 0 ||
            memcmp(ee, refEe, sizeof ee[0] * (size_t)eeCount) != 0) {
            fprintf(stderr, "patches at %g and %g: %d VT / %d EE pairs differ from the rest pose (%d / %d)\n",
                    moves[m][0], moves[m][1], vtCount, eeCount, refVtCount, refEeCount);
            failed = 1;
        }
    }
    free(vtV);
    free(vtF);
    free(ee0);
    free(ee1);
    fcd_destroy(detector);
    return failed;
}

// Open a hinge inside the query radius. Repeat the first pose to catch duplicate warm pairs.
static unsigned movingCrease(void) {
    float pos[] = {0, 0, 0,  0.03f, 0, 0,  0, 0.03f, 0,  0, 0, 0.001f};
    const uint32_t faces[] = {0, 1, 2,  2, 1, 3};
    const float gaps[] = {0.001f, 0.001f, 0.004f, 0.001f, 0.004f};
    FcdConfig config;
    fcd_default_config(FCD_BACKEND_BVH8, 0.0075f, &config);
    config.bvh_stride = 1;
    FcdDetector* detector = fcd_create(pos, 4, faces, 2, &config);
    if (!detector) return 1;
    unsigned failed = 0;
    for (size_t i = 0; i < sizeof gaps / sizeof gaps[0]; ++i) {
        pos[11] = gaps[i];
        FcdDetectStats stats = {0};
        const uint32_t expected = gaps[i] < 0.0024f ? 2u : 0u;
        if (fcd_detect(detector, pos, 0.0075f, NULL, NULL, NULL, NULL, &stats) != 0 ||
            stats.vt_count != expected || stats.ee_count != expected) {
            fprintf(stderr, "crease step %zu: %u VT / %u EE, expected %u each\n",
                    i, stats.vt_count, stats.ee_count, expected);
            failed = 1;
            break;
        }
    }
    fcd_destroy(detector);
    return failed;
}

int main(void) {
    unsigned failures = 0;
    failures += fourthTiedEdge();
    failures += movingPatches();
    failures += movingCrease();
    return failures != 0;
}
