// Dedicated CUDA stream & CUDA Graph regression test for `fcd_cuda_encode_detect_ccd`,
// `fcd_ccd_active_pair_capacity`, and `fcd_ccd_reserve_active_pairs`.
#include <cuda_runtime.h>
#include "fast_collision_cuda.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err__));                               \
            std::exit(2);                                                     \
        }                                                                     \
    } while (0)

int main() {
    char devName[256] = {0};
    assert(fcd_cuda_device_name(devName, sizeof(devName)) == 0);
    printf("Testing zero-copy CUDA CCD stream & CUDA Graph on: %s\n", devName);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    // 1. Winding ribbon at r = 0 via raw CUDA stream + CUDA Graph replay
    {
        float p[54], q[54];
        uint32_t f[48];
        const int dx[4] = {1, 0, -1, 0}, dy[4] = {0, 1, 0, -1};
        for (int j = 0; j <= 8; ++j) {
            for (int k = 0; k < 2; ++k) {
                int i = j * 2 + k;
                p[3 * i]     = q[3 * i]     = (0.10f + 0.02f * float(k)) * float(dx[j % 4]);
                p[3 * i + 1] = q[3 * i + 1] = (0.10f + 0.02f * float(k)) * float(dy[j % 4]);
                p[3 * i + 2] = 0.003f * float(j);
                q[3 * i + 2] = -p[3 * i + 2];
            }
        }
        for (int j = 0; j < 8; ++j) {
            uint32_t i = uint32_t(j * 2);
            uint32_t loc[6] = {i, i + 1, i + 2, i + 1, i + 3, i + 2};
            for (int k = 0; k < 6; ++k) f[6 * j + k] = loc[k];
        }

        FcdConfig cfg;
        fcd_default_config(FCD_BACKEND_ST_KNN, 0.002f, &cfg);
        FcdDetector* det = fcd_create(p, 18, f, 16, &cfg);
        assert(det != nullptr);
        assert(fcd_ccd_active_pair_capacity(det) >= 65536u);

        float *d_p0 = nullptr, *d_p1 = nullptr;
        uint32_t *d_vtV = nullptr, *d_vtF = nullptr, *d_ee0 = nullptr, *d_ee1 = nullptr, *d_cnt = nullptr;
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_p0), sizeof(p)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_p1), sizeof(q)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_vtV), 512 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_vtF), 512 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_ee0), 512 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_ee1), 512 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_cnt), 3 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemcpyAsync(d_p0, p, sizeof(p), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_p1, q, sizeof(q), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Capture into a CUDA Graph and launch
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graphExec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        int32_t rc = fcd_cuda_encode_detect_ccd(det, d_p0, d_p1, 0.0f, d_vtV, d_vtF, d_ee0, d_ee1, d_cnt, 512, 512, stream);
        assert(rc == 1);
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphLaunch(graphExec, stream));
        uint32_t hCnt[3] = {0, 0, 0};
        CHECK_CUDA(cudaMemcpyAsync(hCnt, d_cnt, sizeof(hCnt), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        assert(hCnt[0] == 60u && hCnt[1] == 130u);

        CHECK_CUDA(cudaGraphExecDestroy(graphExec));
        CHECK_CUDA(cudaGraphDestroy(graph));
        CHECK_CUDA(cudaFree(d_p0));
        CHECK_CUDA(cudaFree(d_p1));
        CHECK_CUDA(cudaFree(d_vtV));
        CHECK_CUDA(cudaFree(d_vtF));
        CHECK_CUDA(cudaFree(d_ee0));
        CHECK_CUDA(cudaFree(d_ee1));
        CHECK_CUDA(cudaFree(d_cnt));
        fcd_destroy(det);
    }

    // 2. Raw stream activePairs + output capacity overflow detection & retry (380 disconnected coincident triangles)
    {
        constexpr uint32_t N = 380;
        constexpr uint32_t expVt = 3u * N * (N - 1u);          // 432,060
        constexpr uint32_t expEe = 9u * N * (N - 1u) / 2u;     // 648,090
        std::vector<float> pos(N * 9, 0.0f);
        std::vector<uint32_t> faces(N * 3, 0u);
        for (uint32_t l = 0; l < N; ++l) {
            pos[9 * l + 3] = 0.125f;
            pos[9 * l + 7] = 0.125f;
            for (uint32_t k = 0; k < 3; ++k) faces[l * 3 + k] = l * 3 + k;
        }
        FcdConfig cfg;
        fcd_default_config(FCD_BACKEND_ST_KNN, 0.002f, &cfg);
        FcdDetector* det = fcd_create(pos.data(), N * 3, faces.data(), N, &cfg);
        assert(det != nullptr);
        assert(fcd_ccd_active_pair_capacity(det) == 65536u);

        float* d_pos = nullptr;
        uint32_t* d_cnt = nullptr;
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_pos), pos.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_cnt), 3 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemcpyAsync(d_pos, pos.data(), pos.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

        // Step A: Count-only pre-query (NULL output buffers, 0 capacities) -> detects activePairs overflow (72390 > 65536)
        assert(fcd_cuda_encode_detect_ccd(det, d_pos, d_pos, 0.002f, nullptr, nullptr, nullptr, nullptr, d_cnt, 0, 0, stream) == 1);
        uint32_t hCnt[3] = {0, 0, 0};
        CHECK_CUDA(cudaMemcpyAsync(hCnt, d_cnt, sizeof(hCnt), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        assert(hCnt[2] == 72390u && hCnt[2] > fcd_ccd_active_pair_capacity(det));

        // Step B: Reserve activePairs capacity and re-query exact VT/EE counts
        assert(fcd_ccd_reserve_active_pairs(det, hCnt[2]) == FCD_STATUS_OK);
        assert(fcd_ccd_active_pair_capacity(det) >= 72390u);
        assert(fcd_cuda_encode_detect_ccd(det, d_pos, d_pos, 0.002f, nullptr, nullptr, nullptr, nullptr, d_cnt, 0, 0, stream) == 1);
        CHECK_CUDA(cudaMemcpyAsync(hCnt, d_cnt, sizeof(hCnt), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        assert(hCnt[0] == expVt && hCnt[1] == expEe && hCnt[2] == 72390u);

        // Step C: Allocate exact device output buffers and run full capture
        uint32_t *d_vtV = nullptr, *d_vtF = nullptr, *d_ee0 = nullptr, *d_ee1 = nullptr;
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_vtV), hCnt[0] * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_vtF), hCnt[0] * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_ee0), hCnt[1] * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_ee1), hCnt[1] * sizeof(uint32_t)));
        assert(fcd_cuda_encode_detect_ccd(det, d_pos, d_pos, 0.002f, d_vtV, d_vtF, d_ee0, d_ee1, d_cnt, hCnt[0], hCnt[1], stream) == 1);
        CHECK_CUDA(cudaMemcpyAsync(hCnt, d_cnt, sizeof(hCnt), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        assert(hCnt[0] == expVt && hCnt[1] == expEe);

        CHECK_CUDA(cudaFree(d_vtV));
        CHECK_CUDA(cudaFree(d_vtF));
        CHECK_CUDA(cudaFree(d_ee0));
        CHECK_CUDA(cudaFree(d_ee1));
        CHECK_CUDA(cudaFree(d_cnt));
        CHECK_CUDA(cudaFree(d_pos));
        fcd_destroy(det);
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
    printf("PASS cuda/tests/test_cuda_ccd_stream.cpp\n");
    return 0;
}
