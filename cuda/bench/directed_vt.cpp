// Synthetic multi-environment directed point-set -> triangle-mesh (VT-only) benchmark.
//
// Models the workload of probe-based multi-body contact solvers in batched GPU simulation:
//   - A deformable target surface mesh (45x45 grid -> 2,025 vertices, 3,872 faces)
//   - An external probe cloud of 6,400 points (representing probes from adjacent bodies)
//   - Smooth multi-substep compression + lateral shear over 24 substeps (4 frames x 6 substeps)
//   - Swept across W in {1, 32, 128, 1024} parallel environments with heterogeneous per-world
//     phase offsets.
//
// Compares:
//   1. general-bvh8      : legacy workaround packing unreferenced probes + target into mega-mesh
//                          chunks via fcd_create (pays for unused EE tree + target self-queries
//                          + spatial world packing)
//   2. directed-bvh8     : fcd_create_directed_vt (BVH8, world-local, VT-only, shared topology)
//   3. directed-meshlet  : fcd_create_directed_vt (Meshlet-kNN s=6, world-local, per-world CFL)
//   4. directed-ms-high  : fcd_create_directed_vt (Meshlet-kNN high_recall, conservative CFL)
//   5. directed-ms-mask  : directed-meshlet + coarse AABB active-query mask (skipping distant probes)
//
// Also validates VT critical recall (< 0.5r) and Top-4 recall against an exact CPU spatial-hash
// oracle on W=1 and heterogeneous W=32.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include "fast_collision.h"
#include "fast_collision_cuda.h"

namespace {

constexpr uint32_t GRID_N = 45u;           // 2,025 target vertices, 3,872 triangles
constexpr uint32_t PROBE_N = 80u;          // 6,400 external probe points
constexpr float SHEET_LEN = 0.20f;         // 20 cm x 20 cm deformable surface
constexpr float QUERY_RADIUS = 0.006f;     // 6 mm proximity band
constexpr uint32_t NUM_STEPS = 24u;        // 4 cycles of s=6
constexpr uint32_t WARMUP_REPEATS = 1u;
constexpr uint32_t TIMED_REPEATS = 5u;

struct Vec3 {
    float x, y, z;
};

static inline float triDistSq(Vec3 a, Vec3 b, Vec3 c, Vec3 p) {
    const Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z};
    const Vec3 ac{c.x - a.x, c.y - a.y, c.z - a.z};
    const Vec3 ap{p.x - a.x, p.y - a.y, p.z - a.z};
    const float d1 = ab.x * ap.x + ab.y * ap.y + ab.z * ap.z;
    const float d2 = ac.x * ap.x + ac.y * ap.y + ac.z * ap.z;
    if (d1 <= 0.0f && d2 <= 0.0f) return ap.x * ap.x + ap.y * ap.y + ap.z * ap.z;

    const Vec3 bp{p.x - b.x, p.y - b.y, p.z - b.z};
    const float d3 = ab.x * bp.x + ab.y * bp.y + ab.z * bp.z;
    const float d4 = ac.x * bp.x + ac.y * bp.y + ac.z * bp.z;
    if (d3 >= 0.0f && d4 <= d3) return bp.x * bp.x + bp.y * bp.y + bp.z * bp.z;

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / (d1 - d3);
        const Vec3 q{a.x + v * ab.x - p.x, a.y + v * ab.y - p.y, a.z + v * ab.z - p.z};
        return q.x * q.x + q.y * q.y + q.z * q.z;
    }

    const Vec3 cp{p.x - c.x, p.y - c.y, p.z - c.z};
    const float d5 = ab.x * cp.x + ab.y * cp.y + ab.z * cp.z;
    const float d6 = ac.x * cp.x + ac.y * cp.y + ac.z * cp.z;
    if (d6 >= 0.0f && d5 <= d6) return cp.x * cp.x + cp.y * cp.y + cp.z * cp.z;

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float w = d2 / (d2 - d6);
        const Vec3 q{a.x + w * ac.x - p.x, a.y + w * ac.y - p.y, a.z + w * ac.z - p.z};
        return q.x * q.x + q.y * q.y + q.z * q.z;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        const Vec3 q{b.x + w * (c.x - b.x) - p.x, b.y + w * (c.y - b.y) - p.y, b.z + w * (c.z - b.z) - p.z};
        return q.x * q.x + q.y * q.y + q.z * q.z;
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    const Vec3 q{
        a.x + ab.x * v + ac.x * w - p.x,
        a.y + ab.y * v + ac.y * w - p.y,
        a.z + ab.z * v + ac.z * w - p.z
    };
    return q.x * q.x + q.y * q.y + q.z * q.z;
}

void buildRestScene(
    std::vector<float>& targetRest,
    std::vector<uint32_t>& faces,
    std::vector<float>& queryRest
) {
    targetRest.clear();
    faces.clear();
    queryRest.clear();

    const float dxT = SHEET_LEN / static_cast<float>(GRID_N - 1u);
    for (uint32_t j = 0u; j < GRID_N; ++j) {
        for (uint32_t i = 0u; i < GRID_N; ++i) {
            targetRest.push_back(static_cast<float>(i) * dxT - 0.5f * SHEET_LEN);
            targetRest.push_back(static_cast<float>(j) * dxT - 0.5f * SHEET_LEN);
            targetRest.push_back(0.0f);
        }
    }
    for (uint32_t j = 0u; j < GRID_N - 1u; ++j) {
        for (uint32_t i = 0u; i < GRID_N - 1u; ++i) {
            const uint32_t v00 = j * GRID_N + i;
            const uint32_t v10 = j * GRID_N + i + 1u;
            const uint32_t v01 = (j + 1u) * GRID_N + i;
            const uint32_t v11 = (j + 1u) * GRID_N + i + 1u;
            faces.push_back(v00); faces.push_back(v10); faces.push_back(v11);
            faces.push_back(v00); faces.push_back(v11); faces.push_back(v01);
        }
    }

    // External probes sit on a curved upper shell (center ~25% of probes enter contact;
    // outer probes remain 10-40 mm above the target surface, reflecting realistic sparse contact).
    const float dxQ = SHEET_LEN / static_cast<float>(PROBE_N - 1u);
    for (uint32_t j = 0u; j < PROBE_N; ++j) {
        for (uint32_t i = 0u; i < PROBE_N; ++i) {
            const float x = static_cast<float>(i) * dxQ - 0.5f * SHEET_LEN;
            const float y = static_cast<float>(j) * dxQ - 0.5f * SHEET_LEN;
            const float r2 = x * x + y * y;
            const float domeZ = 0.0020f + 2.2f * r2; // center 2 mm above, rim ~46 mm above
            queryRest.push_back(x);
            queryRest.push_back(y);
            queryRest.push_back(domeZ);
        }
    }
}

// Fill target + query positions for `worlds` at `step` (smooth compression + lateral shear).
// `motionScale = 0.35f` models fine-substep contact (~0.06r/step, full s=6 reuse);
// `motionScale = 1.0f` models fast lateral shear (~0.18r/step, triggering CFL every ~3 steps).
// Also writes a coarse AABB active mask (true iff query is within 1.5*r of target's Z-band).
void evalStepPositions(
    uint32_t step,
    uint32_t worlds,
    float motionScale,
    const std::vector<float>& targetRest,
    const std::vector<float>& queryRest,
    std::vector<float>& targetOut,
    std::vector<float>& queryOut,
    std::vector<uint8_t>& activeMask
) {
    const uint32_t vCount = static_cast<uint32_t>(targetRest.size() / 3u);
    const uint32_t qCount = static_cast<uint32_t>(queryRest.size() / 3u);
    targetOut.resize(static_cast<size_t>(worlds) * vCount * 3u);
    queryOut.resize(static_cast<size_t>(worlds) * qCount * 3u);
    activeMask.resize(static_cast<size_t>(worlds) * qCount);

    const float t = static_cast<float>(step) / static_cast<float>(NUM_STEPS);
    for (uint32_t w = 0u; w < worlds; ++w) {
        // Distinct phase and world-origin shift per world.
        const float phase = 0.15f * static_cast<float>(w % 17u);
        const float ox = 0.5f * static_cast<float>(w % 32u);
        const float oy = 0.5f * static_cast<float>(w / 32u);
        const float waveAmp = 0.0018f;
        const float shearX = 0.0040f * motionScale * std::sin(2.0f * 3.14159265f * t + phase);
        const float shearY = 0.0030f * motionScale * std::cos(2.0f * 3.14159265f * t + phase);
        const float pressZ = -0.0014f * t;

        for (uint32_t i = 0u; i < vCount; ++i) {
            const float x = targetRest[i * 3u + 0u];
            const float y = targetRest[i * 3u + 1u];
            const float z = waveAmp * std::sin(18.0f * x + 2.0f * motionScale * t + phase) * std::cos(18.0f * y);
            const size_t dst = (static_cast<size_t>(w) * vCount + i) * 3u;
            targetOut[dst + 0u] = x + ox;
            targetOut[dst + 1u] = y + oy;
            targetOut[dst + 2u] = z;
        }
        // Coarse broad-phase AABB mask evaluated on per-patch bounds (with 2r hysteresis so
        // probes entering the proximity band are already enabled before reaching radius r).
        const float coarseZCutoff = waveAmp + 2.0f * QUERY_RADIUS;
        for (uint32_t i = 0u; i < qCount; ++i) {
            const float x = queryRest[i * 3u + 0u] + shearX;
            const float y = queryRest[i * 3u + 1u] + shearY;
            const float z = queryRest[i * 3u + 2u] + pressZ;
            const size_t dst = (static_cast<size_t>(w) * qCount + i) * 3u;
            queryOut[dst + 0u] = x + ox;
            queryOut[dst + 1u] = y + oy;
            queryOut[dst + 2u] = z;
            activeMask[static_cast<size_t>(w) * qCount + i] = (queryRest[i * 3u + 2u] <= coarseZCutoff) ? 1u : 0u;
        }
    }
}

struct OracleMetrics {
    double critRecall = 100.0;
    double top4Recall = 100.0;
    uint32_t illegalPairs = 0u;
    uint32_t totalCrit = 0u;
    uint32_t totalTop4 = 0u;
};

// Exact spatial-hash CPU oracle for directed VT recall on a single step across `worlds`.
OracleMetrics scoreAgainstOracle(
    uint32_t worlds,
    uint32_t vCount,
    uint32_t fCount,
    uint32_t qCount,
    const std::vector<uint32_t>& faces,
    const std::vector<float>& targetXyz,
    const std::vector<float>& queryXyz,
    const std::vector<uint32_t>& gotQ,
    const std::vector<uint32_t>& gotF,
    uint32_t gotCount,
    float r
) {
    const float r2 = r * r;
    const float critR2 = 0.25f * r2;
    const float cell = r;
    const float invCell = 1.0f / cell;

    // Group reported faces by global query index.
    std::vector<std::vector<uint32_t>> reported(static_cast<size_t>(worlds) * qCount);
    OracleMetrics m{};
    for (uint32_t i = 0u; i < gotCount; ++i) {
        const uint32_t gq = gotQ[i];
        const uint32_t gf = gotF[i];
        if (gq >= worlds * qCount || gf >= worlds * fCount || (gq / qCount) != (gf / fCount)) {
            ++m.illegalPairs;
            continue;
        }
        const uint32_t w = gq / qCount;
        const uint32_t fl = gf % fCount;
        const uint32_t* tri = &faces[fl * 3u];
        const Vec3 p{queryXyz[gq * 3u + 0u], queryXyz[gq * 3u + 1u], queryXyz[gq * 3u + 2u]};
        const Vec3 a{targetXyz[(w * vCount + tri[0]) * 3u + 0u], targetXyz[(w * vCount + tri[0]) * 3u + 1u], targetXyz[(w * vCount + tri[0]) * 3u + 2u]};
        const Vec3 b{targetXyz[(w * vCount + tri[1]) * 3u + 0u], targetXyz[(w * vCount + tri[1]) * 3u + 1u], targetXyz[(w * vCount + tri[1]) * 3u + 2u]};
        const Vec3 c{targetXyz[(w * vCount + tri[2]) * 3u + 0u], targetXyz[(w * vCount + tri[2]) * 3u + 1u], targetXyz[(w * vCount + tri[2]) * 3u + 2u]};
        if (triDistSq(a, b, c, p) > 1.001f * r2) {
            ++m.illegalPairs;
            continue;
        }
        reported[gq].push_back(fl);
    }

    auto hashKey = [](int ix, int iy, int iz) -> int64_t {
        return (static_cast<int64_t>(ix) * 73856093LL) ^
               (static_cast<int64_t>(iy) * 19349663LL) ^
               (static_cast<int64_t>(iz) * 83492791LL);
    };

    uint32_t hitCrit = 0u, hitTop4 = 0u;
    for (uint32_t w = 0u; w < worlds; ++w) {
        std::unordered_map<int64_t, std::vector<uint32_t>> grid;
        grid.reserve(fCount * 2u);
        for (uint32_t f = 0u; f < fCount; ++f) {
            const uint32_t* tri = &faces[f * 3u];
            float loX = 1e9f, loY = 1e9f, loZ = 1e9f;
            float hiX = -1e9f, hiY = -1e9f, hiZ = -1e9f;
            for (int k = 0; k < 3; ++k) {
                const size_t idx = (static_cast<size_t>(w) * vCount + tri[k]) * 3u;
                loX = std::min(loX, targetXyz[idx + 0u]); hiX = std::max(hiX, targetXyz[idx + 0u]);
                loY = std::min(loY, targetXyz[idx + 1u]); hiY = std::max(hiY, targetXyz[idx + 1u]);
                loZ = std::min(loZ, targetXyz[idx + 2u]); hiZ = std::max(hiZ, targetXyz[idx + 2u]);
            }
            const int x0 = static_cast<int>(std::floor((loX - r) * invCell));
            const int x1 = static_cast<int>(std::floor((hiX + r) * invCell));
            const int y0 = static_cast<int>(std::floor((loY - r) * invCell));
            const int y1 = static_cast<int>(std::floor((hiY + r) * invCell));
            const int z0 = static_cast<int>(std::floor((loZ - r) * invCell));
            const int z1 = static_cast<int>(std::floor((hiZ + r) * invCell));
            for (int iz = z0; iz <= z1; ++iz)
                for (int iy = y0; iy <= y1; ++iy)
                    for (int ix = x0; ix <= x1; ++ix)
                        grid[hashKey(ix, iy, iz)].push_back(f);
        }

        std::vector<uint32_t> seenStamp(fCount, 0u);
        uint32_t stamp = 0u;
        std::vector<std::pair<float, uint32_t>> hits;
        for (uint32_t q = 0u; q < qCount; ++q) {
            const uint32_t gq = w * qCount + q;
            const Vec3 p{queryXyz[gq * 3u + 0u], queryXyz[gq * 3u + 1u], queryXyz[gq * 3u + 2u]};
            const int ix = static_cast<int>(std::floor(p.x * invCell));
            const int iy = static_cast<int>(std::floor(p.y * invCell));
            const int iz = static_cast<int>(std::floor(p.z * invCell));
            auto it = grid.find(hashKey(ix, iy, iz));
            if (it == grid.end()) continue;
            ++stamp;
            hits.clear();
            for (uint32_t f : it->second) {
                if (seenStamp[f] == stamp) continue;
                seenStamp[f] = stamp;
                const uint32_t* tri = &faces[f * 3u];
                const Vec3 a{targetXyz[(w * vCount + tri[0]) * 3u + 0u], targetXyz[(w * vCount + tri[0]) * 3u + 1u], targetXyz[(w * vCount + tri[0]) * 3u + 2u]};
                const Vec3 b{targetXyz[(w * vCount + tri[1]) * 3u + 0u], targetXyz[(w * vCount + tri[1]) * 3u + 1u], targetXyz[(w * vCount + tri[1]) * 3u + 2u]};
                const Vec3 c{targetXyz[(w * vCount + tri[2]) * 3u + 0u], targetXyz[(w * vCount + tri[2]) * 3u + 1u], targetXyz[(w * vCount + tri[2]) * 3u + 2u]};
                const float d2 = triDistSq(a, b, c, p);
                if (d2 < r2) hits.emplace_back(d2, f);
            }
            if (hits.empty()) continue;
            std::sort(hits.begin(), hits.end());
            const auto& rep = reported[gq];
            const size_t kLim = std::min<size_t>(4u, hits.size());
            // Allow tie tolerance at the k-th distance boundary.
            const float kTieD2 = hits[kLim - 1u].first * 1.0005f + 1.0e-10f;
            for (size_t k = 0u; k < kLim; ++k) {
                ++m.totalTop4;
                const uint32_t tf = hits[k].second;
                const bool found = std::find(rep.begin(), rep.end(), tf) != rep.end();
                if (found) {
                    ++hitTop4;
                } else {
                    // Check if all reported faces are within tie distance of k-th oracle hit.
                    if (rep.size() >= 4u) {
                        bool allAsClose = true;
                        for (uint32_t rf : rep) {
                            const uint32_t* tri = &faces[rf * 3u];
                            const Vec3 a{targetXyz[(w * vCount + tri[0]) * 3u + 0u], targetXyz[(w * vCount + tri[0]) * 3u + 1u], targetXyz[(w * vCount + tri[0]) * 3u + 2u]};
                            const Vec3 b{targetXyz[(w * vCount + tri[1]) * 3u + 0u], targetXyz[(w * vCount + tri[1]) * 3u + 1u], targetXyz[(w * vCount + tri[1]) * 3u + 2u]};
                            const Vec3 c{targetXyz[(w * vCount + tri[2]) * 3u + 0u], targetXyz[(w * vCount + tri[2]) * 3u + 1u], targetXyz[(w * vCount + tri[2]) * 3u + 2u]};
                            if (triDistSq(a, b, c, p) > kTieD2) { allAsClose = false; break; }
                        }
                        if (allAsClose) ++hitTop4;
                    }
                }
            }
            if (hits[0].first < critR2) {
                ++m.totalCrit;
                const float bestAllowed = hits[0].first * 1.001f + 1.0e-9f;
                bool critOk = false;
                for (uint32_t rf : rep) {
                    const uint32_t* tri = &faces[rf * 3u];
                    const Vec3 a{targetXyz[(w * vCount + tri[0]) * 3u + 0u], targetXyz[(w * vCount + tri[0]) * 3u + 1u], targetXyz[(w * vCount + tri[0]) * 3u + 2u]};
                    const Vec3 b{targetXyz[(w * vCount + tri[1]) * 3u + 0u], targetXyz[(w * vCount + tri[1]) * 3u + 1u], targetXyz[(w * vCount + tri[1]) * 3u + 2u]};
                    const Vec3 c{targetXyz[(w * vCount + tri[2]) * 3u + 0u], targetXyz[(w * vCount + tri[2]) * 3u + 1u], targetXyz[(w * vCount + tri[2]) * 3u + 2u]};
                    if (triDistSq(a, b, c, p) <= bestAllowed) { critOk = true; break; }
                }
                if (critOk) ++hitCrit;
            }
        }
    }
    m.critRecall = m.totalCrit ? (100.0 * hitCrit / m.totalCrit) : 100.0;
    m.top4Recall = m.totalTop4 ? (100.0 * hitTop4 / m.totalTop4) : 100.0;
    return m;
}

static size_t usedVramBytes() {
    size_t freeB = 0, totalB = 0;
    cudaMemGetInfo(&freeB, &totalB);
    return totalB - freeB;
}

struct BenchResult {
    double gpuMsPerStep = 0.0;
    double usPerWorld = 0.0;
    double vramMiB = 0.0;
    uint32_t lastVtCount = 0u;
    double critRecall = -1.0;
    double top4Recall = -1.0;
    uint32_t illegal = 0u;
};

BenchResult runDirectedArm(
    FcdBackend backend,
    uint32_t highRecall,
    bool useActiveMask,
    uint32_t worlds,
    const std::vector<float>& targetRest,
    const std::vector<uint32_t>& faces,
    const std::vector<float>& queryRest,
    const std::vector<std::vector<float>>& stepTargets,
    const std::vector<std::vector<float>>& stepQueries,
    const std::vector<std::vector<uint8_t>>& stepMasks,
    bool runOracle
) {
    const uint32_t vCount = static_cast<uint32_t>(targetRest.size() / 3u);
    const uint32_t fCount = static_cast<uint32_t>(faces.size() / 3u);
    const uint32_t qCount = static_cast<uint32_t>(queryRest.size() / 3u);

    cudaDeviceSynchronize();
    const size_t vramBefore = usedVramBytes();

    FcdConfig cfg{};
    fcd_default_config(backend, QUERY_RADIUS, &cfg);
    cfg.meshlet_high_recall = highRecall;
    FcdDetector* det = fcd_create_directed_vt(
        targetRest.data(), vCount, faces.data(), fCount,
        queryRest.data(), qCount, worlds, &cfg
    );
    if (!det) {
        std::fprintf(stderr, "fcd_create_directed_vt failed (backend=%d, W=%u)\n", static_cast<int>(backend), worlds);
        std::exit(1);
    }

    uint32_t maxVt = 0u, maxEe = 0u;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);

    // Pre-upload all NUM_STEPS device buffers so timing measures pure detector GPU compute.
    std::vector<float*> dTargets(NUM_STEPS, nullptr);
    std::vector<float*> dQueries(NUM_STEPS, nullptr);
    std::vector<uint8_t*> dMasks(NUM_STEPS, nullptr);
    for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
        cudaMalloc(reinterpret_cast<void**>(&dTargets[s]), stepTargets[s].size() * sizeof(float));
        cudaMalloc(reinterpret_cast<void**>(&dQueries[s]), stepQueries[s].size() * sizeof(float));
        cudaMemcpy(dTargets[s], stepTargets[s].data(), stepTargets[s].size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dQueries[s], stepQueries[s].data(), stepQueries[s].size() * sizeof(float), cudaMemcpyHostToDevice);
        if (useActiveMask) {
            cudaMalloc(reinterpret_cast<void**>(&dMasks[s]), stepMasks[s].size() * sizeof(uint8_t));
            cudaMemcpy(dMasks[s], stepMasks[s].data(), stepMasks[s].size() * sizeof(uint8_t), cudaMemcpyHostToDevice);
        }
    }

    uint32_t* dVtQ = nullptr;
    uint32_t* dVtF = nullptr;
    uint32_t* dCounts = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&dVtQ), static_cast<size_t>(maxVt) * sizeof(uint32_t));
    cudaMalloc(reinterpret_cast<void**>(&dVtF), static_cast<size_t>(maxVt) * sizeof(uint32_t));
    cudaMalloc(reinterpret_cast<void**>(&dCounts), 2u * sizeof(uint32_t));

    // Measure detector VRAM delta (excluding pre-uploaded step trajectory copies).
    const size_t trajBytes = static_cast<size_t>(NUM_STEPS) * (
        stepTargets[0].size() * sizeof(float) +
        stepQueries[0].size() * sizeof(float) +
        (useActiveMask ? stepMasks[0].size() * sizeof(uint8_t) : 0u)
    );
    const size_t outBytes = static_cast<size_t>(maxVt) * 2u * sizeof(uint32_t) + 8u;
    cudaDeviceSynchronize();
    const size_t vramAfter = usedVramBytes();
    const double detectorVramMiB = (vramAfter > vramBefore + trajBytes + outBytes)
        ? static_cast<double>(vramAfter - vramBefore - trajBytes - outBytes) / (1024.0 * 1024.0)
        : 0.0;

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    cudaEvent_t evStart = nullptr, evStop = nullptr;
    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);

    // Warmup
    for (uint32_t r = 0u; r < WARMUP_REPEATS; ++r) {
        fcd_reset(det);
        for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
            fcd_cuda_encode_directed_vt(det, dTargets[s], dQueries[s], dMasks[s], QUERY_RADIUS, dVtQ, dVtF, dCounts, 0u, stream);
        }
        cudaStreamSynchronize(stream);
    }

    // Optional oracle check across the final s=6 cycle (steps 18..23).
    BenchResult res{};
    res.vramMiB = detectorVramMiB;
    if (runOracle) {
        fcd_reset(det);
        double sumCrit = 0.0, sumTop4 = 0.0;
        uint32_t scoredSteps = 0u;
        std::vector<uint32_t> hQ(maxVt), hF(maxVt);
        for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
            fcd_cuda_encode_directed_vt(det, dTargets[s], dQueries[s], dMasks[s], QUERY_RADIUS, dVtQ, dVtF, dCounts, 0u, stream);
            if (s >= 18u) {
                uint32_t hCnt[2] = {0u, 0u};
                cudaMemcpyAsync(hCnt, dCounts, 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                const uint32_t n = std::min(hCnt[0], maxVt);
                cudaMemcpy(hQ.data(), dVtQ, n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                cudaMemcpy(hF.data(), dVtF, n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                const OracleMetrics om = scoreAgainstOracle(
                    worlds, vCount, fCount, qCount, faces,
                    stepTargets[s], stepQueries[s], hQ, hF, n, QUERY_RADIUS
                );
                sumCrit += om.critRecall;
                sumTop4 += om.top4Recall;
                res.illegal += om.illegalPairs;
                ++scoredSteps;
            }
        }
        res.critRecall = sumCrit / scoredSteps;
        res.top4Recall = sumTop4 / scoredSteps;
    }

    // Timed device-only loop (median of TIMED_REPEATS full 24-step trajectories).
    std::vector<double> times;
    for (uint32_t rep = 0u; rep < TIMED_REPEATS; ++rep) {
        fcd_reset(det);
        cudaStreamSynchronize(stream);
        cudaEventRecord(evStart, stream);
        for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
            fcd_cuda_encode_directed_vt(det, dTargets[s], dQueries[s], dMasks[s], QUERY_RADIUS, dVtQ, dVtF, dCounts, 0u, stream);
        }
        cudaEventRecord(evStop, stream);
        cudaEventSynchronize(evStop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, evStart, evStop);
        times.push_back(static_cast<double>(ms) / static_cast<double>(NUM_STEPS));
    }
    std::sort(times.begin(), times.end());
    res.gpuMsPerStep = times[times.size() / 2u];
    res.usPerWorld = (res.gpuMsPerStep * 1000.0) / static_cast<double>(worlds);

    uint32_t hCnt[2] = {0u, 0u};
    cudaMemcpy(hCnt, dCounts, 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    res.lastVtCount = hCnt[0];

    cudaEventDestroy(evStart);
    cudaEventDestroy(evStop);
    cudaStreamDestroy(stream);
    for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
        cudaFree(dTargets[s]);
        cudaFree(dQueries[s]);
        if (dMasks[s]) cudaFree(dMasks[s]);
    }
    cudaFree(dVtQ);
    cudaFree(dVtF);
    cudaFree(dCounts);
    fcd_destroy(det);
    return res;
}

// Legacy workaround baseline: pack unreferenced probes + target into a mega-mesh via fcd_create
// (chunked to <= 32 worlds per instance to bound memory and tree depth, matching real callers).
BenchResult runGeneralMegaMeshArm(
    FcdBackend backend,
    uint32_t worlds,
    const std::vector<float>& targetRest,
    const std::vector<uint32_t>& faces,
    const std::vector<float>& queryRest,
    const std::vector<std::vector<float>>& stepTargets,
    const std::vector<std::vector<float>>& stepQueries
) {
    const uint32_t vCount = static_cast<uint32_t>(targetRest.size() / 3u);
    const uint32_t fCount = static_cast<uint32_t>(faces.size() / 3u);
    const uint32_t qCount = static_cast<uint32_t>(queryRest.size() / 3u);
    const uint32_t width = qCount + vCount;
    const uint32_t chunk = std::min<uint32_t>(worlds, std::max<uint32_t>(1u, 262144u / width));
    const uint32_t numChunks = (worlds + chunk - 1u) / chunk;
    const uint32_t side = static_cast<uint32_t>(std::ceil(std::cbrt(static_cast<double>(chunk))));
    const float packSpacing = 0.60f;

    std::vector<float> megaRest(static_cast<size_t>(chunk) * width * 3u);
    std::vector<uint32_t> megaFaces(static_cast<size_t>(chunk) * fCount * 3u);
    for (uint32_t c = 0u; c < chunk; ++c) {
        const float gx = static_cast<float>(c % side) * packSpacing;
        const float gy = static_cast<float>((c / side) % side) * packSpacing;
        const float gz = static_cast<float>(c / (side * side)) * packSpacing;
        for (uint32_t q = 0u; q < qCount; ++q) {
            const size_t dst = (static_cast<size_t>(c) * width + q) * 3u;
            megaRest[dst + 0u] = queryRest[q * 3u + 0u] + gx;
            megaRest[dst + 1u] = queryRest[q * 3u + 1u] + gy;
            megaRest[dst + 2u] = queryRest[q * 3u + 2u] + gz;
        }
        for (uint32_t v = 0u; v < vCount; ++v) {
            const size_t dst = (static_cast<size_t>(c) * width + qCount + v) * 3u;
            megaRest[dst + 0u] = targetRest[v * 3u + 0u] + gx;
            megaRest[dst + 1u] = targetRest[v * 3u + 1u] + gy;
            megaRest[dst + 2u] = targetRest[v * 3u + 2u] + gz;
        }
        const uint32_t vBase = c * width + qCount;
        for (uint32_t f = 0u; f < fCount; ++f) {
            const size_t dst = (static_cast<size_t>(c) * fCount + f) * 3u;
            megaFaces[dst + 0u] = faces[f * 3u + 0u] + vBase;
            megaFaces[dst + 1u] = faces[f * 3u + 1u] + vBase;
            megaFaces[dst + 2u] = faces[f * 3u + 2u] + vBase;
        }
    }

    cudaDeviceSynchronize();
    const size_t vramBefore = usedVramBytes();

    FcdConfig cfg{};
    fcd_default_config(backend, QUERY_RADIUS, &cfg);
    FcdDetector* det = fcd_create(megaRest.data(), chunk * width, megaFaces.data(), chunk * fCount, &cfg);
    if (!det) {
        std::fprintf(stderr, "general fcd_create failed (backend=%d, chunk=%u)\n", static_cast<int>(backend), chunk);
        std::exit(1);
    }

    uint32_t maxVt = 0u, maxEe = 0u;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);

    // Pre-build packed device positions for all steps x chunks (excluding upload/packing time,
    // which makes this a conservative lower bound on the general-API workaround).
    std::vector<std::vector<float*>> dPacked(NUM_STEPS, std::vector<float*>(numChunks, nullptr));
    std::vector<float> hPack(static_cast<size_t>(chunk) * width * 3u);
    for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
        for (uint32_t ch = 0u; ch < numChunks; ++ch) {
            const uint32_t wStart = std::min(ch * chunk, worlds - chunk);
            for (uint32_t c = 0u; c < chunk; ++c) {
                const uint32_t w = wStart + c;
                const float gx = static_cast<float>(c % side) * packSpacing;
                const float gy = static_cast<float>((c / side) % side) * packSpacing;
                const float gz = static_cast<float>(c / (side * side)) * packSpacing;
                const float ox = stepTargets[s][static_cast<size_t>(w) * vCount * 3u + 0u] - targetRest[0];
                const float oy = stepTargets[s][static_cast<size_t>(w) * vCount * 3u + 1u] - targetRest[1];
                for (uint32_t q = 0u; q < qCount; ++q) {
                    const size_t src = (static_cast<size_t>(w) * qCount + q) * 3u;
                    const size_t dst = (static_cast<size_t>(c) * width + q) * 3u;
                    hPack[dst + 0u] = stepQueries[s][src + 0u] - ox + gx;
                    hPack[dst + 1u] = stepQueries[s][src + 1u] - oy + gy;
                    hPack[dst + 2u] = stepQueries[s][src + 2u] + gz;
                }
                for (uint32_t v = 0u; v < vCount; ++v) {
                    const size_t src = (static_cast<size_t>(w) * vCount + v) * 3u;
                    const size_t dst = (static_cast<size_t>(c) * width + qCount + v) * 3u;
                    hPack[dst + 0u] = stepTargets[s][src + 0u] - ox + gx;
                    hPack[dst + 1u] = stepTargets[s][src + 1u] - oy + gy;
                    hPack[dst + 2u] = stepTargets[s][src + 2u] + gz;
                }
            }
            cudaMalloc(reinterpret_cast<void**>(&dPacked[s][ch]), hPack.size() * sizeof(float));
            cudaMemcpy(dPacked[s][ch], hPack.data(), hPack.size() * sizeof(float), cudaMemcpyHostToDevice);
        }
    }

    uint32_t *dVtV = nullptr, *dVtF = nullptr, *dEe0 = nullptr, *dEe1 = nullptr, *dCounts = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&dVtV), static_cast<size_t>(maxVt) * sizeof(uint32_t));
    cudaMalloc(reinterpret_cast<void**>(&dVtF), static_cast<size_t>(maxVt) * sizeof(uint32_t));
    cudaMalloc(reinterpret_cast<void**>(&dEe0), static_cast<size_t>(maxEe) * sizeof(uint32_t));
    cudaMalloc(reinterpret_cast<void**>(&dEe1), static_cast<size_t>(maxEe) * sizeof(uint32_t));
    cudaMalloc(reinterpret_cast<void**>(&dCounts), 2u * sizeof(uint32_t));

    const size_t trajBytes = static_cast<size_t>(NUM_STEPS) * numChunks * hPack.size() * sizeof(float);
    const size_t outBytes = (static_cast<size_t>(maxVt) + maxEe) * 2u * sizeof(uint32_t) + 8u;
    cudaDeviceSynchronize();
    const size_t vramAfter = usedVramBytes();
    const double detectorVramMiB = (vramAfter > vramBefore + trajBytes + outBytes)
        ? static_cast<double>(vramAfter - vramBefore - trajBytes - outBytes) / (1024.0 * 1024.0)
        : 0.0;

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    cudaEvent_t evStart = nullptr, evStop = nullptr;
    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);

    for (uint32_t r = 0u; r < WARMUP_REPEATS; ++r) {
        fcd_reset(det);
        for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
            for (uint32_t ch = 0u; ch < numChunks; ++ch) {
                fcd_cuda_encode_detect(det, dPacked[s][ch], QUERY_RADIUS, dVtV, dVtF, dEe0, dEe1, dCounts, 0u, 0u, stream);
            }
        }
        cudaStreamSynchronize(stream);
    }

    std::vector<double> times;
    for (uint32_t rep = 0u; rep < TIMED_REPEATS; ++rep) {
        fcd_reset(det);
        cudaStreamSynchronize(stream);
        cudaEventRecord(evStart, stream);
        for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
            for (uint32_t ch = 0u; ch < numChunks; ++ch) {
                fcd_cuda_encode_detect(det, dPacked[s][ch], QUERY_RADIUS, dVtV, dVtF, dEe0, dEe1, dCounts, 0u, 0u, stream);
            }
        }
        cudaEventRecord(evStop, stream);
        cudaEventSynchronize(evStop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, evStart, evStop);
        times.push_back(static_cast<double>(ms) / static_cast<double>(NUM_STEPS));
    }
    std::sort(times.begin(), times.end());

    BenchResult res{};
    res.gpuMsPerStep = times[times.size() / 2u];
    res.usPerWorld = (res.gpuMsPerStep * 1000.0) / static_cast<double>(worlds);
    res.vramMiB = detectorVramMiB;

    cudaEventDestroy(evStart);
    cudaEventDestroy(evStop);
    cudaStreamDestroy(stream);
    for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
        for (uint32_t ch = 0u; ch < numChunks; ++ch) {
            cudaFree(dPacked[s][ch]);
        }
    }
    cudaFree(dVtV);
    cudaFree(dVtF);
    cudaFree(dEe0);
    cudaFree(dEe1);
    cudaFree(dCounts);
    fcd_destroy(det);
    return res;
}

} // namespace

int main() {
    char devName[256] = {};
    if (fcd_cuda_device_name(devName, sizeof(devName)) != 0) {
        std::fprintf(stderr, "No CUDA GPU available\n");
        return 1;
    }

    std::vector<float> targetRest, queryRest;
    std::vector<uint32_t> faces;
    buildRestScene(targetRest, faces, queryRest);
    const uint32_t vCount = static_cast<uint32_t>(targetRest.size() / 3u);
    const uint32_t fCount = static_cast<uint32_t>(faces.size() / 3u);
    const uint32_t qCount = static_cast<uint32_t>(queryRest.size() / 3u);

    std::printf("# Directed VT Multi-Environment Benchmark\n");
    std::printf("GPU: %s\n", devName);
    std::printf("Scene: target=%u verts (%u faces), probes=%u external points, radius=%.4f m, steps=%u\n\n",
                vCount, fCount, qCount, QUERY_RADIUS, NUM_STEPS);

    const uint32_t worldCounts[] = {1u, 32u, 128u, 1024u};
    const struct { const char* name; float motionScale; } regimes[] = {
        { "Sub-CFL fine-substep contact (~0.06r/step, full s=6 reuse)", 0.35f },
        { "Fast lateral shear (~0.18r/step, frequent CFL resets)",        1.00f },
    };

    for (const auto& reg : regimes) {
        std::printf("\n## %s\n\n", reg.name);
        std::printf("| Backend | Worlds | GPU ms/step | us/world | Detector VRAM (MiB) | VT Crit | VT Top-4 | Illegal |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        for (uint32_t W : worldCounts) {
            std::vector<std::vector<float>> stepTargets(NUM_STEPS), stepQueries(NUM_STEPS);
            std::vector<std::vector<uint8_t>> stepMasks(NUM_STEPS);
            uint64_t activeSum = 0u;
            for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
                evalStepPositions(s, W, reg.motionScale, targetRest, queryRest, stepTargets[s], stepQueries[s], stepMasks[s]);
                if (s == NUM_STEPS - 1u) {
                    for (uint8_t b : stepMasks[s]) activeSum += b;
                }
            }
            const double activePct = 100.0 * static_cast<double>(activeSum) / (static_cast<double>(W) * qCount);
            std::fprintf(stderr, "[%s] Running W=%u (coarse-AABB active probes = %.1f%%)...\n", reg.name, W, activePct);

            const bool doOracle = (W <= 32u);

            auto printRow = [&](const char* label, const BenchResult& r, bool hasOracle) {
                if (hasOracle) {
                    std::printf("| %s | %u | %.3f | %.2f | %.1f | %.2f%% | %.2f%% | %u |\n",
                                label, W, r.gpuMsPerStep, r.usPerWorld, r.vramMiB, r.critRecall, r.top4Recall, r.illegal);
                } else {
                    std::printf("| %s | %u | %.3f | %.2f | %.1f | — | — | — |\n",
                                label, W, r.gpuMsPerStep, r.usPerWorld, r.vramMiB);
                }
            };

            printRow("`general-bvh8` (mega-mesh)",
                     runGeneralMegaMeshArm(FCD_BACKEND_BVH8, W, targetRest, faces, queryRest, stepTargets, stepQueries), false);
            printRow("`general-meshlet` (mega-mesh)",
                     runGeneralMegaMeshArm(FCD_BACKEND_MESHLET_KNN, W, targetRest, faces, queryRest, stepTargets, stepQueries), false);
            printRow("`directed-bvh8`",
                     runDirectedArm(FCD_BACKEND_BVH8, 0u, false, W, targetRest, faces, queryRest, stepTargets, stepQueries, stepMasks, doOracle), doOracle);
            printRow("`directed-bvh8` + AABB mask",
                     runDirectedArm(FCD_BACKEND_BVH8, 0u, true, W, targetRest, faces, queryRest, stepTargets, stepQueries, stepMasks, doOracle), doOracle);
            printRow("`directed-meshlet` (s=6)",
                     runDirectedArm(FCD_BACKEND_MESHLET_KNN, 0u, false, W, targetRest, faces, queryRest, stepTargets, stepQueries, stepMasks, doOracle), doOracle);
            printRow("`directed-meshlet` (high)",
                     runDirectedArm(FCD_BACKEND_MESHLET_KNN, 1u, false, W, targetRest, faces, queryRest, stepTargets, stepQueries, stepMasks, doOracle), doOracle);
            printRow("`directed-meshlet` + AABB mask",
                     runDirectedArm(FCD_BACKEND_MESHLET_KNN, 0u, true, W, targetRest, faces, queryRest, stepTargets, stepQueries, stepMasks, doOracle), doOracle);
            std::fflush(stdout);
        }
    }

    return 0;
}
