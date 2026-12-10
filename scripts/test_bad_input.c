// Build the shared library first, then link this C99 test against FastCollisionC (Metal) or
// FastCollisionCUDA.
//
// Bad input must come back as an error or a bounded result, never a crash or a hang:
//  - fcd_create returns NULL when a rest position is NaN or infinite (the rest pose orders every
//    backend's primitives, and its Morton quantization has no cell for such a value);
//  - fcd_create accepts a finite rest pose with one vertex absurdly far away, on every backend;
//  - fcd_detect returns when one vertex of a scene that straddles the origin is flung to a huge
//    finite distance (a solver blow-up), and the next valid frame is unaffected. Before the fix
//    grid-hash never returned from that call, so a regression shows up as this test hanging.
#include "fast_collision.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { kSide = 12, kVertices = 2 * kSide * kSide, kFaces = 4 * (kSide - 1) * (kSide - 1), kOdd = 7 };
static float gRest[3 * kVertices];
static uint32_t gFaces[3 * kFaces];
static const FcdBackend kBackends[] = {FCD_BACKEND_ST_KNN, FCD_BACKEND_BVH8, FCD_BACKEND_GRID_HASH
#ifdef __APPLE__
                                       , FCD_BACKEND_MESHLET_KNN
#endif
};
enum { kBackendCount = sizeof kBackends / sizeof kBackends[0] };

// Two sheets 4.5 mm apart, centred on the origin so that cell coordinates take both signs.
static void buildMesh(void) {
    uint32_t k = 0;
    for (int layer = 0; layer < 2; ++layer) {
        for (int j = 0; j < kSide; ++j) {
            for (int i = 0; i < kSide; ++i) {
                float* p = gRest + 3 * (layer * kSide * kSide + j * kSide + i);
                p[0] = 0.01f * (float)(i - kSide / 2) + 0.002f * (float)layer;
                p[1] = 0.0045f * (float)layer - 0.002f;
                p[2] = 0.01f * (float)(j - kSide / 2);
            }
        }
        for (int j = 0; j < kSide - 1; ++j) {
            for (int i = 0; i < kSide - 1; ++i) {
                const uint32_t a = (uint32_t)(layer * kSide * kSide + j * kSide + i);
                const uint32_t quad[6] = {a, a + kSide, a + 1, a + 1, a + kSide, a + kSide + 1};
                memcpy(gFaces + k, quad, sizeof quad);
                k += 6;
            }
        }
    }
}

static int detect(FcdDetector* detector, const float* positions, FcdDetectStats* stats) {
    return fcd_detect(detector, positions, 0.0f, NULL, NULL, NULL, NULL, stats);
}

int main(void) {
    buildMesh();
    unsigned failures = 0;
    for (size_t b = 0; b < kBackendCount; ++b) {
        FcdConfig config;
        fcd_default_config(kBackends[b], 0.0075f, &config);
        config.hash_stride = 1;

        // The valid mesh first, so a machine without a GPU fails here and not below.
        FcdDetector* clean = fcd_create(gRest, kVertices, gFaces, kFaces, &config);
        if (!clean) return 2;
        FcdDetectStats expected;
        for (int frame = 0; frame < 4; ++frame) {
            if (detect(clean, gRest, &expected) != 0) return 2;
        }
        if (expected.vt_count == 0 || expected.ee_count == 0) return 2;

        const float nonFinite[] = {NAN, INFINITY, -INFINITY};
        for (size_t i = 0; i < sizeof nonFinite / sizeof nonFinite[0]; ++i) {
            for (int axis = 0; axis < 3; ++axis) {
                float rest[3 * kVertices];
                memcpy(rest, gRest, sizeof rest);
                rest[3 * kOdd + axis] = nonFinite[i];
                FcdDetector* detector = fcd_create(rest, kVertices, gFaces, kFaces, &config);
                if (detector) {
                    fprintf(stderr, "backend %d: fcd_create accepted rest value %f on axis %d\n",
                            (int)kBackends[b], (double)nonFinite[i], axis);
                    fcd_destroy(detector);
                    ++failures;
                }
            }
        }

        // A finite outlier in the rest pose is accepted (how well it is then handled is a
        // quality matter, not an error), including when the rest extent overflows a float.
        const float outliers[][2] = {{1.0e30f, 0.0f}, {3.0e38f, -3.0e38f}};
        for (size_t i = 0; i < sizeof outliers / sizeof outliers[0]; ++i) {
            float rest[3 * kVertices];
            memcpy(rest, gRest, sizeof rest);
            rest[3 * kOdd] = outliers[i][0];
            if (outliers[i][1] != 0.0f) rest[3 * (kOdd + 2)] = outliers[i][1];
            FcdDetector* detector = fcd_create(rest, kVertices, gFaces, kFaces, &config);
            FcdDetectStats stats;
            if (!detector || detect(detector, gRest, &stats) != 0) {
                fprintf(stderr, "backend %d: finite rest outlier %g was not accepted\n",
                        (int)kBackends[b], (double)outliers[i][0]);
                ++failures;
            }
            fcd_destroy(detector);
        }

        // One vertex flung away mid-run: the call returns, and the next valid frame is intact.
        const float flung[] = {1.0e12f, -1.0e12f, 1.0e30f, 3.0e38f};
        for (size_t i = 0; i < sizeof flung / sizeof flung[0]; ++i) {
            float positions[3 * kVertices];
            memcpy(positions, gRest, sizeof positions);
            positions[3 * kOdd] = positions[3 * kOdd + 1] = positions[3 * kOdd + 2] = flung[i];
            FcdDetectStats stats;
            int rc = detect(clean, positions, &stats);
            for (int frame = 0; frame < 4 && rc == 0; ++frame) rc = detect(clean, gRest, &stats);
            // st-knn is approximate and re-converges over a few frames; allow it 2%.
            const int intact = 50u * stats.vt_count >= 49u * expected.vt_count &&
                               50u * stats.ee_count >= 49u * expected.ee_count &&
                               stats.vt_count <= expected.vt_count && stats.ee_count <= expected.ee_count;
            if (rc != 0 || !intact) {
                fprintf(stderr, "backend %d: after a vertex at %g, VT %u (expected %u), EE %u (expected %u)\n",
                        (int)kBackends[b], (double)flung[i], (unsigned)stats.vt_count,
                        (unsigned)expected.vt_count, (unsigned)stats.ee_count, (unsigned)expected.ee_count);
                ++failures;
            }
        }
        fcd_destroy(clean);
    }
    return failures != 0;
}
