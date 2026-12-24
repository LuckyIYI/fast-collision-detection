// CUDA Signed Transport K4/K8 + STNC Exact/Fast + CUDA Graph replay tests (Issue #280).
#include "fast_collision.h"
#include "fast_collision_cuda.h"
#include "signed_transport_fixtures.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Index = uint32_t;
using Handle = std::unique_ptr<FcdDetector, decltype(&fcd_destroy)>;

void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

void verifyStandaloneAndStnc() {
    using namespace fcd_signed_fixtures;
    auto fixtures = buildCoreFixtures();
    for (const Fixture& fx : fixtures) {
        if (fx.faces.empty()) continue; // fcd_create requires triangle faces
        const Index nv = static_cast<Index>(fx.restPos.size() / 3);
        const Index nt = static_cast<Index>(fx.faces.size() / 3);
        const fcd::CollisionMesh mesh(fx.restPos.data(), nv, fx.faces.data(), nt);
        const Index ne = mesh.edgeCount;

        for (Index k : {4U, 8U}) {
            FcdConfig cfg{};
            fcd_default_config(FCD_BACKEND_SIGNED_TRANSPORT, fx.radius, &cfg);
            Handle cold(fcd_create(fx.restPos.data(), nv, fx.faces.data(), nt, &cfg), fcd_destroy);
            Handle warm(fcd_create(fx.restPos.data(), nv, fx.faces.data(), nt, &cfg), fcd_destroy);
            check(cold && warm, fx.name + " create");
            check(fcd_set_top_k(cold.get(), static_cast<int32_t>(k)) == 0, "set K cold");
            check(fcd_set_top_k(warm.get(), static_cast<int32_t>(k)) == 0, "set K warm");
            check(fcd_set_signed_transport_reuse(warm.get(), 1) == 0, "enable reuse");

            Index maxVt = 0, maxEe = 0;
            fcd_get_pair_capacity(cold.get(), &maxVt, &maxEe);
            std::vector<Index> vtV(maxVt), vtF(maxVt), ee0(maxEe), ee1(maxEe);

            for (std::size_t p = 0; p < fx.poses.size(); ++p) {
                const auto& pose = fx.poses[p];
                const float r = p < fx.poseRadii.size() ? fx.poseRadii[p] : fx.radius;
                const OracleResult oracle = evaluateExhaustive(pose, mesh.faces, mesh.edges, r, k);
                FcdDetectStats stCold{}, stWarm{};
                check(fcd_detect(cold.get(), pose.data(), r, vtV.data(), vtF.data(), ee0.data(), ee1.data(), &stCold) == 0,
                      fx.name + " cold detect");
                verifyChannel(vtV, vtF, stCold.vt_count, oracle.vt, oracle.vtAll, nt, false, false, 1e-10, 1e-4,
                              fx.name + " CUDA cold VT K=" + std::to_string(k));
                verifyChannel(ee0, ee1, stCold.ee_count, oracle.ee, oracle.eeAll, ne, true, false, 1e-10, 1e-4,
                              fx.name + " CUDA cold EE K=" + std::to_string(k));

                check(fcd_detect(warm.get(), pose.data(), r, vtV.data(), vtF.data(), ee0.data(), ee1.data(), &stWarm) == 0,
                      fx.name + " warm detect");
                verifyChannel(vtV, vtF, stWarm.vt_count, oracle.vt, oracle.vtAll, nt, false, false, 1e-10, 1e-4,
                              fx.name + " CUDA warm VT K=" + std::to_string(k));
                verifyChannel(ee0, ee1, stWarm.ee_count, oracle.ee, oracle.eeAll, ne, true, false, 1e-10, 1e-4,
                              fx.name + " CUDA warm EE K=" + std::to_string(k));
            }
        }

        // STNC + Signed Exact at compiled ST-kNN slot width (4 or 8)
        {
#ifdef FCD_ST_KNN_SLOTS
            constexpr Index stK = FCD_ST_KNN_SLOTS;
#else
            constexpr Index stK = 4;
#endif
            FcdConfig cfg{};
            fcd_default_config(FCD_BACKEND_ST_KNN, fx.radius, &cfg);
            cfg.hash_stride = 1;
            Handle exact(fcd_create(fx.restPos.data(), nv, fx.faces.data(), nt, &cfg), fcd_destroy);
            check(exact != nullptr, "stnc exact create");
            check(fcd_set_st_signed_discovery(exact.get(), 2) == 0, "enable stnc exact");
            Index maxVt = 0, maxEe = 0;
            fcd_get_pair_capacity(exact.get(), &maxVt, &maxEe);
            std::vector<Index> vtV(maxVt), vtF(maxVt), ee0(maxEe), ee1(maxEe);
            for (std::size_t p = 0; p < fx.poses.size(); ++p) {
                const auto& pose = fx.poses[p];
                const float r = p < fx.poseRadii.size() ? fx.poseRadii[p] : fx.radius;
                const OracleResult oracle = evaluateExhaustive(pose, mesh.faces, mesh.edges, r, stK);
                FcdDetectStats st{};
                check(fcd_detect(exact.get(), pose.data(), r, vtV.data(), vtF.data(), ee0.data(), ee1.data(), &st) == 0,
                      fx.name + " stnc exact detect");
                verifyChannel(vtV, vtF, st.vt_count, oracle.vt, oracle.vtAll, nt, false, false, 1e-10, 1e-4,
                              fx.name + " CUDA STNC Exact VT");
                verifyChannel(ee0, ee1, st.ee_count, oracle.ee, oracle.eeAll, ne, true, false, 1e-10, 1e-4,
                              fx.name + " CUDA STNC Exact EE");
            }
        }
    }
}

void verifyCudaGraphReplay() {
    using namespace fcd_signed_fixtures;
    const Fixture fx = makeStackedSheets(
        "graph_replay", {0.001f, 0.002f, 0.003f, 0.004f, 0.005f, 0.006f, 0.007f, 0.008f}, 0.01f);
    const Index nv = static_cast<Index>(fx.restPos.size() / 3);
    const Index nt = static_cast<Index>(fx.faces.size() / 3);
    const fcd::CollisionMesh mesh(fx.restPos.data(), nv, fx.faces.data(), nt);
    const Index ne = mesh.edgeCount;

    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream) == cudaSuccess, "stream create");
    float* d_pos = nullptr;
    Index *d_vtV = nullptr, *d_vtF = nullptr, *d_ee0 = nullptr, *d_ee1 = nullptr, *d_counts = nullptr;
    const Index capVt = nv * 8, capEe = ne * 8;
    check(cudaMalloc(&d_pos, fx.restPos.size() * sizeof(float)) == cudaSuccess, "malloc pos");
    check(cudaMalloc(&d_vtV, capVt * sizeof(Index)) == cudaSuccess, "malloc vtV");
    check(cudaMalloc(&d_vtF, capVt * sizeof(Index)) == cudaSuccess, "malloc vtF");
    check(cudaMalloc(&d_ee0, capEe * sizeof(Index)) == cudaSuccess, "malloc ee0");
    check(cudaMalloc(&d_ee1, capEe * sizeof(Index)) == cudaSuccess, "malloc ee1");
    check(cudaMalloc(&d_counts, 4 * sizeof(Index)) == cudaSuccess, "malloc counts");
    check(cudaMemcpy(d_pos, fx.restPos.data(), fx.restPos.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
          "upload pos");

    // Test CUDA Graph capture & replay on Standalone K=8 (reuse) and STNC Exact + Fast
    auto runGraph = [&](FcdDetector* det, Index expectedV0Hits, const char* tag) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess,
              std::string(tag) + ": begin capture");
        check(fcd_cuda_encode_detect(det, d_pos, 0.01f, d_vtV, d_vtF, d_ee0, d_ee1, d_counts, capVt, capEe, stream) == 1,
              std::string(tag) + ": encode inside capture");
        check(cudaStreamEndCapture(stream, &graph) == cudaSuccess, std::string(tag) + ": end capture");
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess,
              std::string(tag) + ": instantiate");

        for (int rep = 0; rep < 3; ++rep) {
            check(cudaGraphLaunch(exec, stream) == cudaSuccess, std::string(tag) + ": launch");
            check(cudaStreamSynchronize(stream) == cudaSuccess, std::string(tag) + ": sync");
            Index counts[2] = {0, 0};
            check(cudaMemcpy(counts, d_counts, 2 * sizeof(Index), cudaMemcpyDeviceToHost) == cudaSuccess, "read counts");
            std::vector<Index> vtV(counts[0]), vtF(counts[0]);
            if (counts[0] > 0) {
                check(cudaMemcpy(vtV.data(), d_vtV, counts[0] * sizeof(Index), cudaMemcpyDeviceToHost) == cudaSuccess, "vtV");
                check(cudaMemcpy(vtF.data(), d_vtF, counts[0] * sizeof(Index), cudaMemcpyDeviceToHost) == cudaSuccess, "vtF");
            }
            Index v0Hits = 0;
            for (Index i = 0; i < counts[0]; ++i)
                if (vtV[i] == 0) ++v0Hits;
            check(v0Hits == expectedV0Hits, std::string(tag) + ": replay v0Hits mismatch");
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    };

    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_SIGNED_TRANSPORT, 0.01f, &cfg);
    Handle st8(fcd_create(fx.restPos.data(), nv, fx.faces.data(), nt, &cfg), fcd_destroy);
    check(fcd_set_top_k(st8.get(), 8) == 0, "graph K8");
    check(fcd_set_signed_transport_reuse(st8.get(), 1) == 0, "graph reuse");
    runGraph(st8.get(), 8, "Standalone K8 Reuse");

#ifdef FCD_ST_KNN_SLOTS
    constexpr Index stK = FCD_ST_KNN_SLOTS;
#else
    constexpr Index stK = 4;
#endif
    fcd_default_config(FCD_BACKEND_ST_KNN, 0.01f, &cfg);
    cfg.hash_stride = 1;
    Handle stExact(fcd_create(fx.restPos.data(), nv, fx.faces.data(), nt, &cfg), fcd_destroy);
    check(fcd_set_st_signed_discovery(stExact.get(), 2) == 0, "graph stExact");
    runGraph(stExact.get(), stK, "STNC Signed Exact");

    Handle stFast(fcd_create(fx.restPos.data(), nv, fx.faces.data(), nt, &cfg), fcd_destroy);
    check(fcd_set_st_signed_discovery(stFast.get(), 1) == 0, "graph stFast");
    runGraph(stFast.get(), stK, "STNC Signed Fast");

    cudaFree(d_pos); cudaFree(d_vtV); cudaFree(d_vtF);
    cudaFree(d_ee0); cudaFree(d_ee1); cudaFree(d_counts);
    cudaStreamDestroy(stream);
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    try {
        verifyStandaloneAndStnc();
        verifyCudaGraphReplay();
        std::puts("CUDA Signed Transport passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "CUDA Signed Transport failed: %s\n", e.what());
        return 1;
    }
}
