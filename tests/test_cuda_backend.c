#include "fast_collision.h"
#include <cuda_runtime_api.h>
#include <stdio.h>

/* Exercise the shared ABI directly, without the Python provider check. */
static const float positions[] = {
    0, 0, 0, 1, 0, 0, 0, 1, 0,
    0, 0, .001f, 1, 0, .001f, 0, 1, .001f
};
static const uint32_t faces[] = {0, 1, 2, 3, 4, 5};

static int detect(FcdDetector* detector) {
    FcdDetectStats stats = {0};
    return fcd_detect(detector, positions, .01f, NULL, NULL, NULL, NULL, &stats);
}

static int check_rejection(FcdBackend unsupported) {
    FcdConfig cfg;
    fcd_default_config(unsupported, .01f, &cfg);
    FcdDetector* rejected = fcd_create(positions, 6, faces, 2, &cfg);
    if (rejected != NULL) {
        fcd_destroy(rejected);
        fprintf(stderr, "CUDA accepted backend %d at creation\n", (int)unsupported);
        return 1;
    }

    /* Warm the workspace the old fallback would silently have reused. */
    fcd_default_config(FCD_BACKEND_ST_KNN, .01f, &cfg);
    FcdDetector* detector = fcd_create(positions, 6, faces, 2, &cfg);
    if (detector == NULL || detect(detector) != 0) {
        if (detector != NULL) fcd_destroy(detector);
        fprintf(stderr, "CUDA ST-kNN setup failed\n");
        return 1;
    }
    fcd_set_backend(detector, unsupported);
    const int failed = detect(detector) != 0;
    fcd_set_backend(detector, FCD_BACKEND_ST_KNN);
    const int recovered = detect(detector) == 0;
    fcd_destroy(detector);
    if (!failed || !recovered) {
        fprintf(stderr, "CUDA backend %d switch rejection or recovery failed\n", (int)unsupported);
        return 1;
    }
    return 0;
}

int main(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    if (check_rejection(FCD_BACKEND_SIGNED_TRANSPORT)) return 1;
    return check_rejection((FcdBackend)5);
}
