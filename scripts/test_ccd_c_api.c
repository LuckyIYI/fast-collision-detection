#include "fast_collision.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    /* Two triangles tunneling completely across each other between t=0 and t=1 */
    const float pos0[18] = {
        -0.05f,  0.00f, -0.05f,   0.05f,  0.00f, -0.05f,   0.00f,  0.00f,  0.06f,
        -0.04f,  0.04f, -0.03f,   0.04f,  0.04f, -0.03f,   0.00f,  0.04f,  0.05f
    };
    const float pos1[18] = {
        -0.05f,  0.00f, -0.05f,   0.05f,  0.00f, -0.05f,   0.00f,  0.00f,  0.06f,
        -0.04f, -0.04f, -0.03f,   0.04f, -0.04f, -0.03f,   0.00f, -0.04f,  0.05f
    };
    const uint32_t faces[6] = { 0, 1, 2, 3, 4, 5 };

    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_ST_KNN, 0.001f, &cfg);
    FcdDetector* det = fcd_create(pos0, 6, faces, 2, &cfg);
    assert(det != NULL);

    uint32_t vtV[64], vtF[64], ee0[64], ee1[64];
    FcdDetectStats dcdStats, ccdStats;

    /* Single-frame DCD at t=1 misses the mid-step tunneling completely */
    assert(fcd_detect(det, pos1, 0.001f, vtV, vtF, ee0, ee1, &dcdStats) == 0);
    assert(dcdStats.vt_count == 0 && dcdStats.ee_count == 0);

    /* GPU Meshlet-ST-CCD catches all 3 tunneling vertices & crossing edges */
    assert(fcd_detect_ccd(det, pos0, pos1, 0.001f, vtV, vtF, ee0, ee1, 64, 64, &ccdStats) == 0);
    assert(ccdStats.vt_count >= 3);
    printf("C99 fcd_detect_ccd test PASSED (vt=%u, ee=%u, gpu_ms=%.4f)\n",
           ccdStats.vt_count, ccdStats.ee_count, ccdStats.gpu_ms);

    fcd_destroy(det);
    return 0;
}
