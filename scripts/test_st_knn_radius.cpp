// Link against FastCollisionC or FastCollisionCUDA and core/src/collision_mesh.cpp.
#include "fast_collision.h"
#include "../cuda/bench/oracle.hpp"
#include <cstdio>
#include <memory>

// Two disconnected triangles 6 mm apart. Their projections coincide, so all six
// vertex-face and nine edge-edge pairs enter range together when going from 5 to 7 mm.
static const std::vector<float> positions = {
    0, 0, -0.003f,  0.002f, 0, -0.003f,  0, 0.002f, -0.003f,
    0, 0,  0.003f,  0.002f, 0,  0.003f,  0, 0.002f,  0.003f
};

static bool matches(const std::unordered_set<uint64_t>& expected, uint32_t count,
                    const uint32_t* first, const uint32_t* second) {
    if (count != expected.size()) return false;
    std::unordered_set<uint64_t> found;
    for (uint32_t i = 0; i < count; ++i) {
        found.insert(fcd_bench::oracle::packKey(first[i], second[i]));
    }
    return found == expected;
}

int main() {
    constexpr uint32_t orders[][6] = {{0, 1, 2, 3, 4, 5}, {3, 4, 5, 0, 1, 2}};
    constexpr float radii[] = {0.005f, 0.007f};
    // Include single-step pulses, a held radius and a shrink followed by regrowth.
    constexpr int wide[] = {0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1};
    unsigned failed = 0, checked = 0;
    for (const auto& faces : orders) {
        for (uint32_t stride : {1u, 2u, 4u, 6u}) {
            for (int defaultWide : {0, 1}) {
                FcdConfig config;
                fcd_default_config(FCD_BACKEND_ST_KNN, radii[defaultWide], &config);
                config.hash_stride = stride;
                config.max_vt_pairs = config.max_ee_pairs = 24;
                std::unique_ptr<FcdDetector, decltype(&fcd_destroy)> detector(
                    fcd_create(positions.data(), 6, faces, 2, &config), fcd_destroy);
                if (!detector || fcd_edge_count(detector.get()) != 6) return 2;
                uint32_t edges[12];
                fcd_get_edges(detector.get(), edges);
                const fcd::CollisionMesh mesh(positions.data(), 6, faces, 2, edges, 6, true);
                unsigned step = 0;
                for (int isWide : wide) {
                    const float radius = radii[isWide];
                    const auto ref = fcd_bench::oracle::evaluate(mesh, positions, radius);
                    if (ref.vtAllCount != 6 * isWide || ref.eeAllCount != 9 * isWide) return 2;
                    const float overrideRadius = isWide == defaultWide ? 0.0f : radius;
                    uint32_t vertex[24], face[24], first[24], second[24];
                    FcdDetectStats stats{};
                    if (fcd_detect(detector.get(), positions.data(), overrideRadius,
                                   vertex, face, first, second, &stats) != 0) return 2;
                    if (!matches(ref.vtTopK, stats.vt_count, vertex, face) ||
                        !matches(ref.eeTopK, stats.ee_count, first, second)) {
                        std::fprintf(stderr, "first vertex %u, stride %u, default %.0f mm, step %u, "
                                     "radius %.0f mm: got %u VT and %u EE, expected %d and %d\n",
                                     faces[0], stride, 1000 * config.query_radius, step, 1000 * radius,
                                     stats.vt_count, stats.ee_count, ref.vtAllCount, ref.eeAllCount);
                        ++failed;
                    }
                    ++step;
                    ++checked;
                }
            }
        }
    }
    std::printf("%u of %u frames differed from the CPU oracle\n", failed, checked);
    return failed != 0;
}
