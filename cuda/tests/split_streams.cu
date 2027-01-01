// Compare device submission with the synchronous API on the same frames.
#include "fast_collision_split.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <utility>

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

constexpr unsigned n = 12;
template <unsigned N> struct Pairs {
    unsigned v[N * 8], f[N * 8], a[N * 8], b[N * 8], counts[2];
    FcdContactPairs view() { return {v, f, a, b, counts}; }
    auto pairs(bool ee) const {
        assert(counts[ee] <= N * 8);
        std::set<std::pair<unsigned, unsigned>> result;
        for (unsigned i = 0; i < counts[ee]; ++i)
            result.emplace(ee ? a[i] : v[i], ee ? b[i] : f[i]);
        assert(result.size() == counts[ee]);
        return result;
    }
};
using Output = Pairs<n>;

// Regular high-recall meshlet searches with different K, stride, and radius, on a trajectory that mixes full
// discovery, VT-only refreshes, and reuse. Body 0 has a folding hinge and two triangles, body 1 two triangles.
static void highRecall(cudaStream_t primary, cudaStream_t other) {
    constexpr unsigned vertices = 16, triangles = 6, edgeCount = 17, steps = 9;
    constexpr float r = .0075f;
    const unsigned faces[3 * triangles] = {0, 1, 2, 2, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    unsigned ids[vertices], edges[2 * edgeCount];
    for (unsigned i = 0; i < vertices; ++i) ids[i] = i >= 10;
    // Heights of the four triangles in units of r.
    const float heights[5][4] = {{-.45f, .45f, -.30f, .30f}, {-.45f, .45f, -.30f, .30f}, {-.66f, .66f, -.66f, .66f},
                                 {-.45f, .45f, -.30f, .30f}, {-.24f, .24f, -.15f, .15f}};
    float poses[steps][3 * vertices];
    for (unsigned s = 0; s < steps; ++s) {
        const unsigned key = s < 5 ? s : 8 - s;  // forth and back
        const float hinge[12] = {0, 0, 0, .01f, 0, 0, 0, .01f, 0, 0, 0, s ? .0001f : .0027f};
        std::copy(hinge, hinge + 12, poses[s]);
        for (unsigned i = 0; i < 12; ++i) {
            float* q = poses[s] + 12 + 3 * i;
            q[0] = .05f + (i % 3 == 1 ? .003f : 0);
            q[1] = i % 3 == 2 ? .003f : 0;
            q[2] = heights[key][i / 3] * r;
        }
    }
    using Out = Pairs<edgeCount>;
    float* input;
    Out *gpu, *read;
    check(cudaMalloc(&input, sizeof(poses[0])));
    check(cudaMalloc(&gpu, 2 * sizeof(Out)));
    check(cudaMallocHost(&read, 2 * sizeof(Out)));
    FcdContactPairs a = gpu[0].view(), b = gpu[1].view();
    const FcdContactSearch self{FCD_BACKEND_MESHLET_KNN, 4, 6, r, 1};
    const FcdContactSearch cross{FCD_BACKEND_MESHLET_KNN, 8, 4, 1.2f * r, 1};
    auto create = [&](const FcdContactSearch* s, const FcdContactSearch* x) {
        auto* d = fcd_cuda_split_create(poses[0], vertices, faces, triangles, ids, s, x);
        assert(d && fcd_cuda_split_edges(d, edges) == edgeCount);
        return d;
    };
    // Each search must give the same pairs alone, so the two searches share no state.
    auto both = create(&self, &cross), onlySelf = create(&self, nullptr), onlyCross = create(nullptr, &cross);
    for (auto stream : {primary, other}) {
        for (auto d : {both, onlySelf, onlyCross}) assert(!fcd_cuda_split_reset(d));
        for (unsigned s = 0; s < steps; ++s) {
            Out host[2];
            auto h0 = host[0].view(), h1 = host[1].view();
            assert(!fcd_cuda_split_detect(onlySelf, poses[s], &h0, nullptr));
            assert(!fcd_cuda_split_detect(onlyCross, poses[s], nullptr, &h1));
            check(cudaMemcpyAsync(input, poses[s], sizeof(poses[s]), cudaMemcpyHostToDevice, primary));
            assert(!fcd_cuda_split_encode(both, input, &a, &b, primary, stream));
            check(cudaMemcpyAsync(read, gpu, 2 * sizeof(Out), cudaMemcpyDeviceToHost, primary));
            check(cudaStreamSynchronize(primary));
            for (bool external : {false, true}) {
                for (bool ee : {false, true}) {
                    const auto pairs = read[external].pairs(ee);
                    assert(pairs == host[external].pairs(ee));
                    unsigned row[edgeCount] = {};
                    for (auto [x, y] : pairs) {
                        const unsigned u = ee ? edges[2 * x] : x, w = ee ? edges[2 * y] : faces[3 * y];
                        assert((ids[u] != ids[w]) == external);
                        assert(++row[x] <= (external ? 8u : 4u));
                    }
                }
                // The fold is a crease of body 0: reuse finds it, and only in the self search.
                const auto vt = read[external].pairs(false);
                const bool folded = s > 0 && !external;
                assert(vt.count({0u, 1u}) == folded && vt.count({3u, 0u}) == folded);
            }
            // The triangles of body 0 are in contact again right after the separation.
            assert(read[0].pairs(false).count({4u, 3u}) == (heights[s < 5 ? s : 8 - s][1] < .5f));
        }
    }
    for (auto d : {both, onlySelf, onlyCross}) fcd_cuda_split_destroy(d);
    check(cudaFree(input));
    check(cudaFree(gpu));
    check(cudaFreeHost(read));
}

int main() {
    float p[3 * n]{};
    unsigned faces[n], ids[n];
    for (unsigned i = 0; i < n; ++i) {
        p[3 * i] = i % 3 == 1 ? .003f : 0;
        p[3 * i + 1] = i % 3 == 2 ? .003f : 0;
        p[3 * i + 2] = (i / 3) * .0003f;
        faces[i] = i;
        ids[i] = (i / 3) % 2;
    }
    cudaStream_t primary, other;
    check(cudaStreamCreateWithFlags(&primary, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking));
    float *input;
    Output *gpu, *read;
    check(cudaMalloc(&input, sizeof(p)));
    check(cudaMalloc(&gpu, 2 * sizeof(Output)));
    check(cudaMallocHost(&read, 2 * sizeof(Output)));
    FcdContactPairs a = gpu[0].view(), b = gpu[1].view();
    FcdContactSearch self{FCD_BACKEND_MESHLET_KNN, 4, 3, .0075f, 1};
    FcdContactSearch cross{FCD_BACKEND_ST_KNN, 8, 1, .0075f, 0};
    auto create = [&] { return fcd_cuda_split_create(p, n, faces, n / 3, ids, &self, &cross); };
    ids[0] = 99;
    assert(!create());
    ids[0] = 0;
    auto d = create(), ref = create();
    assert(d && ref && fcd_cuda_split_edges(d, nullptr) == n);
    assert(fcd_cuda_split_encode(d, input, &a, nullptr, primary, other) < 0);
    for (auto stream : {primary, other}) {
        assert(!fcd_cuda_split_reset(d));
        assert(!fcd_cuda_split_reset(ref));
        for (int frame = 0; frame < 8; ++frame) {
            // Alternate close and separated bodies. The secondary stream must
            // observe this frame's input and finish before the primary's copy.
            for (int i = 0; i < n; ++i)
                p[3 * i + 2] = (i / 3) * .0003f + ((frame % 4 >= 2 && ids[i]) ? .05f : 0.f);
            Output host[2];
            auto h0 = host[0].view(), h1 = host[1].view();
            assert(!fcd_cuda_split_detect(ref, p, &h0, &h1));
            check(cudaMemcpyAsync(input, p, sizeof(p), cudaMemcpyHostToDevice, primary));
            assert(!fcd_cuda_split_encode(d, input, &a, &b, primary, stream));
            check(cudaMemcpyAsync(read, gpu, 2 * sizeof(Output), cudaMemcpyDeviceToHost, primary));
            check(cudaStreamSynchronize(primary));
            for (bool ee : {false, true}) {
                assert(read[0].pairs(ee) == host[0].pairs(ee));
                assert(read[1].pairs(ee) == host[1].pairs(ee));
                assert(read[1].pairs(ee).empty() == (frame % 4 >= 2));
            }
        }
    }
    fcd_cuda_split_destroy(d);
    fcd_cuda_split_destroy(ref);
    highRecall(primary, other);
    check(cudaFree(input));
    check(cudaFree(gpu));
    check(cudaFreeHost(read));
    check(cudaStreamDestroy(primary));
    check(cudaStreamDestroy(other));
    std::puts("split streams passed");
}
