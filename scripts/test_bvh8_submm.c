#include "fast_collision.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int testVtBoundary(float radius, float offset) {
    const uint32_t faces[3] = {0, 1, 2};
    const float edge = radius * 8.0f;
    float qInside = nextafterf(offset + radius, -INFINITY);
    while ((qInside - offset) * (qInside - offset) >= radius * radius) {
        qInside = nextafterf(qInside, -INFINITY);
    }
    float qOutside = nextafterf(offset + radius, INFINITY);
    while ((qOutside - offset) * (qOutside - offset) < radius * radius) {
        qOutside = nextafterf(qOutside, INFINITY);
    }
    const float qs[2] = {qInside, qOutside};
    const uint32_t expected[2] = {1u, 0u};

    for (int k = 0; k < 2; ++k) {
        const float pos[12] = {
            offset - edge, offset, offset,
            offset,        offset, offset,
            offset,        offset + edge, offset,
            qs[k],         offset, offset
        };
        FcdConfig cfg;
        fcd_default_config(FCD_BACKEND_BVH8, radius, &cfg);
        cfg.bvh_stride = 1;
        FcdDetector* det = fcd_create(pos, 4, faces, 1, &cfg);
        if (!det) return 1;
        FcdDetectStats st;
        int rc = fcd_detect(det, pos, radius, NULL, NULL, NULL, NULL, &st);
        fcd_destroy(det);
        if (rc != 0 || st.vt_count != expected[k]) {
            fprintf(stderr, "VT boundary fail r=%g off=%g q=%.9g: got %u expected %u\n",
                    radius, offset, qs[k], st.vt_count, expected[k]);
            return 1;
        }
    }
    return 0;
}

static int testEeBoundary(float radius, float offset) {
    const uint32_t faces[6] = {0, 1, 2, 3, 4, 5};
    const float span = radius * 6.0f;
    const float gaps[2] = {radius * 0.95f, radius * 1.05f};
    const int expected[2] = {1, 0};

    for (int k = 0; k < 2; ++k) {
        const float g = gaps[k];
        const float pos[18] = {
            offset,        offset,        offset,
            offset + span, offset,        offset,
            offset,        offset + span, offset,
            offset + span * 0.5f, offset - span * 0.5f, offset + g,
            offset + span * 0.5f, offset + span * 0.5f, offset + g,
            offset + span * 1.5f, offset + span * 0.5f, offset + g + span
        };
        FcdConfig cfg;
        fcd_default_config(FCD_BACKEND_BVH8, radius, &cfg);
        cfg.bvh_stride = 1;
        FcdDetector* det = fcd_create(pos, 6, faces, 2, &cfg);
        if (!det) return 1;

        const uint32_t eCount = fcd_edge_count(det);
        uint32_t edges[12], ee0[24], ee1[24];
        if (eCount != 6) { fcd_destroy(det); return 1; }
        fcd_get_edges(det, edges);
        uint32_t eA = 6, eB = 6;
        for (uint32_t i = 0; i < eCount; ++i) {
            if ((edges[2 * i] == 0 && edges[2 * i + 1] == 1) || (edges[2 * i] == 1 && edges[2 * i + 1] == 0)) eA = i;
            if ((edges[2 * i] == 3 && edges[2 * i + 1] == 4) || (edges[2 * i] == 4 && edges[2 * i + 1] == 3)) eB = i;
        }
        FcdDetectStats st;
        int rc = fcd_detect(det, pos, radius, NULL, NULL, ee0, ee1, &st);
        fcd_destroy(det);
        if (rc != 0 || eA >= 6 || eB >= 6) return 1;
        const uint32_t lo = eA < eB ? eA : eB;
        const uint32_t hi = eA < eB ? eB : eA;
        int found = 0;
        for (uint32_t i = 0; i < st.ee_count; ++i) {
            if (ee0[i] == lo && ee1[i] == hi) found = 1;
        }
        if (found != expected[k]) {
            fprintf(stderr, "EE boundary fail r=%g off=%g gap=%.9g: found=%d expected=%d\n",
                    radius, offset, g, found, expected[k]);
            return 1;
        }
    }
    return 0;
}

static int testWarmStartTightening(float offset) {
    enum { nTri = 16, vCount = nTri * 3 + 1 };
    float pos[vCount * 3];
    uint32_t faces[nTri * 3];
    const float radius = 0.0005f;
    for (int i = 0; i < nTri; ++i) {
        const float z = offset + 0.00004f * (float)(i + 1);
        const int b = i * 3;
        pos[(b + 0) * 3 + 0] = offset - 0.001f; pos[(b + 0) * 3 + 1] = offset - 0.001f; pos[(b + 0) * 3 + 2] = z;
        pos[(b + 1) * 3 + 0] = offset + 0.001f; pos[(b + 1) * 3 + 1] = offset - 0.001f; pos[(b + 1) * 3 + 2] = z;
        pos[(b + 2) * 3 + 0] = offset;          pos[(b + 2) * 3 + 1] = offset + 0.001f; pos[(b + 2) * 3 + 2] = z;
        faces[b + 0] = (uint32_t)(b + 0);
        faces[b + 1] = (uint32_t)(b + 1);
        faces[b + 2] = (uint32_t)(b + 2);
    }
    const uint32_t qv = nTri * 3;
    pos[qv * 3 + 0] = offset; pos[qv * 3 + 1] = offset; pos[qv * 3 + 2] = offset;

    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_BVH8, radius, &cfg);
    cfg.bvh_stride = 1;
    FcdDetector* det = fcd_create(pos, vCount, faces, nTri, &cfg);
    if (!det) return 1;

    uint32_t maxVt = 0, maxEe = 0;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);
    uint32_t* vtV = (uint32_t*)malloc((size_t)maxVt * sizeof(uint32_t));
    uint32_t* vtF = (uint32_t*)malloc((size_t)maxVt * sizeof(uint32_t));

    int failed = 0;
    for (int step = 0; step < 2 && !failed; ++step) {
        FcdDetectStats st;
        if (fcd_detect(det, pos, radius, vtV, vtF, NULL, NULL, &st) != 0) {
            failed = 1;
            break;
        }
        uint32_t seenMask = 0, qCount = 0;
        for (uint32_t i = 0; i < st.vt_count; ++i) {
            if (vtV[i] == qv) {
                ++qCount;
                if (vtF[i] < 4u) seenMask |= (1u << vtF[i]);
            }
        }
        if (qCount != 4u || seenMask != 0xFu) {
            fprintf(stderr, "warm-start submm off=%g step %d fail: qCount=%u mask=0x%x\n",
                    offset, step, qCount, seenMask);
            failed = 1;
        }
    }

    free(vtV);
    free(vtF);
    fcd_destroy(det);
    return failed;
}

int main(void) {
    static const float radii[] = {0.002f, 0.0005f, 0.00025f, 0.0001f, 0.00006f, 0.00001f};
    static const float offsets[] = {0.0f, 0.005f, -0.005f, 1.0f};
    int failures = 0;
    for (size_t i = 0; i < sizeof(radii) / sizeof(radii[0]); ++i) {
        for (size_t j = 0; j < sizeof(offsets) / sizeof(offsets[0]); ++j) {
            failures += testVtBoundary(radii[i], offsets[j]);
            failures += testEeBoundary(radii[i], offsets[j]);
        }
    }
    // Exercise localEdges + boxTest far from origin (64m) where FP32 still resolves sub-mm gaps.
    failures += testVtBoundary(0.0005f, 64.0f);
    failures += testEeBoundary(0.0005f, 64.0f);
    failures += testVtBoundary(0.002f, 64.0f);
    failures += testEeBoundary(0.002f, 64.0f);
    failures += testWarmStartTightening(0.0f);
    failures += testWarmStartTightening(64.0f);
    return failures != 0;
}
