#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include "fast_collision.h"
#include "fast_collision_cuda.h"
#include "../src/collision_mesh.hpp"
#include "oracle.hpp"

using namespace fcd_bench;

struct Scenario {
    std::string name;
    std::vector<float> restPos;
    std::vector<uint32_t> faces;
    float queryRadius = 0.0075f;
    int steps = 30;
    std::vector<int> evalSteps;
    std::function<std::vector<float>(int)> makeFrame;
};

static std::pair<std::vector<float>, std::vector<uint32_t>> makeTwoLayerCloth(
    int gridN, float size = 0.6f, float gap = 0.0045f
) {
    std::vector<float> pos;
    std::vector<uint32_t> faces;
    const int vertsPerLayer = gridN * gridN;
    pos.reserve(static_cast<size_t>(vertsPerLayer) * 2 * 3);
    faces.reserve(static_cast<size_t>(gridN - 1) * (gridN - 1) * 4 * 3);

    for (int layer = 0; layer < 2; ++layer) {
        const float yBase = static_cast<float>(layer) * gap;
        for (int j = 0; j < gridN; ++j) {
            for (int i = 0; i < gridN; ++i) {
                const float u = static_cast<float>(i) / static_cast<float>(gridN - 1) - 0.5f;
                const float v = static_cast<float>(j) / static_cast<float>(gridN - 1) - 0.5f;
                pos.push_back(u * size);
                pos.push_back(yBase);
                pos.push_back(v * size);
            }
        }
        const uint32_t vOff = static_cast<uint32_t>(layer * vertsPerLayer);
        for (int j = 0; j < gridN - 1; ++j) {
            for (int i = 0; i < gridN - 1; ++i) {
                const uint32_t a = vOff + static_cast<uint32_t>(j * gridN + i);
                const uint32_t b = a + 1u;
                const uint32_t c = a + static_cast<uint32_t>(gridN);
                const uint32_t d = c + 1u;
                faces.insert(faces.end(), {a, c, b, b, c, d});
            }
        }
    }
    return {std::move(pos), std::move(faces)};
}

static std::pair<std::vector<float>, std::vector<uint32_t>> makeSingleLayerCloth(
    int gridN, float size = 0.6f
) {
    std::vector<float> pos;
    std::vector<uint32_t> faces;
    pos.reserve(static_cast<size_t>(gridN) * gridN * 3);
    faces.reserve(static_cast<size_t>(gridN - 1) * (gridN - 1) * 2 * 3);
    for (int j = 0; j < gridN; ++j) {
        for (int i = 0; i < gridN; ++i) {
            const float u = static_cast<float>(i) / static_cast<float>(gridN - 1) - 0.5f;
            const float v = static_cast<float>(j) / static_cast<float>(gridN - 1) - 0.5f;
            pos.push_back(u * size);
            pos.push_back(0.0f);
            pos.push_back(v * size);
        }
    }
    for (int j = 0; j < gridN - 1; ++j) {
        for (int i = 0; i < gridN - 1; ++i) {
            const uint32_t a = static_cast<uint32_t>(j * gridN + i);
            const uint32_t b = a + 1u;
            const uint32_t c = a + static_cast<uint32_t>(gridN);
            const uint32_t d = c + 1u;
            faces.insert(faces.end(), {a, c, b, b, c, d});
        }
    }
    return {std::move(pos), std::move(faces)};
}

static std::vector<Scenario> makeScenarios() {
    const float dt = 1.0f / 300.0f;
    std::vector<Scenario> out;

    // S1: 8K Two-Layer Shear
    auto [r8, f8] = makeTwoLayerCloth(64, 0.6f, 0.0045f);
    out.push_back(Scenario{
        "8K Two-Layer Shear", r8, f8, 0.0075f, 30, {15, 20, 25, 29},
        [r8, dt](int step) {
            std::vector<float> p = r8;
            const float t = static_cast<float>(step) * dt;
            const int n = 64 * 64;
            for (int layer = 0; layer < 2; ++layer) {
                const float sign = (layer == 0) ? 1.0f : -1.0f;
                for (int idx = 0; idx < n; ++idx) {
                    const int v = layer * n + idx;
                    const float x = r8[v * 3], z = r8[v * 3 + 2];
                    p[v * 3 + 0] = x + sign * 0.15f * t;
                    p[v * 3 + 1] = r8[v * 3 + 1] + 0.0032f * std::sin(12.0f * x + 18.0f * t * sign) * std::cos(10.0f * z);
                    p[v * 3 + 2] = z + sign * 0.08f * std::sin(6.0f * t);
                }
            }
            return p;
        }
    });

    // S2: 8K Folding Impact
    out.push_back(Scenario{
        "8K Folding Impact", r8, f8, 0.0075f, 30, {18, 22, 26, 29},
        [r8, dt](int step) {
            std::vector<float> p = r8;
            const float t = static_cast<float>(step) * dt;
            const int n = 64 * 64;
            const float drop = std::max(0.0f, 0.016f - 0.35f * t);
            for (int idx = 0; idx < n; ++idx) {
                const int v = n + idx;
                const float x = r8[v * 3], z = r8[v * 3 + 2];
                p[v * 3 + 1] = r8[v * 3 + 1] + drop + 0.0022f * std::sin(14.0f * x + 22.0f * t) * std::cos(10.0f * z);
            }
            return p;
        }
    });

    // S3: 8K Single-Layer Fold (sharp 2.2mm U-crease)
    auto [rFold, fFold] = makeSingleLayerCloth(90, 0.6f);
    out.push_back(Scenario{
        "8K Single-Layer Fold", rFold, fFold, 0.0075f, 30, {15, 20, 25, 29},
        [rFold, dt](int step) {
            std::vector<float> p = rFold;
            const float t = static_cast<float>(step) * dt;
            const int vCnt = 90 * 90;
            const float bendR = 0.0022f;
            const float slide = 0.06f * std::sin(10.0f * t);
            const float pi = 3.14159265358979323846f;
            for (int v = 0; v < vCnt; ++v) {
                const float x = rFold[v * 3];
                const float z = rFold[v * 3 + 2];
                if (x < -bendR) {
                    p[v * 3 + 0] = -x - bendR;
                    p[v * 3 + 1] = 0.0f;
                } else if (x <= bendR) {
                    const float ang = ((x + bendR) / (2.0f * bendR)) * pi;
                    p[v * 3 + 0] = -std::sin(ang) * bendR;
                    p[v * 3 + 1] = (1.0f - std::cos(ang)) * bendR;
                } else {
                    p[v * 3 + 0] = (x - bendR) + slide;
                    p[v * 3 + 1] = 2.0f * bendR + 0.0018f * std::sin(14.0f * x + 16.0f * t) * std::cos(10.0f * z);
                }
                p[v * 3 + 2] = z;
            }
            return p;
        }
    });

    // S4: 8K Rotated Crossing
    auto [rRotBase, fRot] = makeTwoLayerCloth(64, 0.42f, 0.0032f);
    const float cosA = 0.70710678f, sinA = 0.70710678f;
    const float cosB = 0.86602540f, sinB = 0.5f;
    auto rotPoint = [cosA, sinA, cosB, sinB](float x, float y, float z, float& ox, float& oy, float& oz) {
        const float x1 = x * cosA - y * sinA;
        const float y1 = x * sinA + y * cosA;
        const float y2 = y1 * cosB - z * sinB;
        const float z2 = y1 * sinB + z * cosB;
        ox = x1; oy = y2; oz = z2;
    };
    std::vector<float> rRot = rRotBase;
    for (size_t v = 0; v < rRotBase.size() / 3; ++v) {
        rotPoint(rRotBase[v * 3], rRotBase[v * 3 + 1], rRotBase[v * 3 + 2],
                 rRot[v * 3], rRot[v * 3 + 1], rRot[v * 3 + 2]);
    }
    out.push_back(Scenario{
        "8K Rotated Crossing", rRot, fRot, 0.0050f, 30, {15, 20, 25, 29},
        [rRotBase, rRot, dt, rotPoint](int step) {
            std::vector<float> p = rRot;
            const float t = static_cast<float>(step) * dt;
            const int n = 64 * 64;
            for (int layer = 0; layer < 2; ++layer) {
                const float sign = (layer == 0) ? 1.0f : -1.0f;
                for (int idx = 0; idx < n; ++idx) {
                    const int v = layer * n + idx;
                    const float bx = rRotBase[v * 3], by = rRotBase[v * 3 + 1], bz = rRotBase[v * 3 + 2];
                    const float lx = bx + sign * 0.24f * t;
                    const float ly = by + 0.0022f * std::sin(18.0f * bx + 26.0f * t * sign) * std::cos(14.0f * bz);
                    const float lz = bz - sign * 0.16f * t;
                    rotPoint(lx, ly, lz, p[v * 3], p[v * 3 + 1], p[v * 3 + 2]);
                }
            }
            return p;
        }
    });

    // S5: 32K Two-Layer Shear
    auto [r32, f32] = makeTwoLayerCloth(128, 0.6f, 0.0045f);
    out.push_back(Scenario{
        "32K Two-Layer Shear", r32, f32, 0.0075f, 25, {15, 20, 24},
        [r32, dt](int step) {
            std::vector<float> p = r32;
            const float t = static_cast<float>(step) * dt;
            const int n = 128 * 128;
            for (int layer = 0; layer < 2; ++layer) {
                const float sign = (layer == 0) ? 1.0f : -1.0f;
                for (int idx = 0; idx < n; ++idx) {
                    const int v = layer * n + idx;
                    const float x = r32[v * 3], z = r32[v * 3 + 2];
                    p[v * 3 + 0] = x + sign * 0.15f * t;
                    p[v * 3 + 1] = r32[v * 3 + 1] + 0.0032f * std::sin(12.0f * x + 18.0f * t * sign) * std::cos(10.0f * z);
                    p[v * 3 + 2] = z + sign * 0.08f * std::sin(6.0f * t);
                }
            }
            return p;
        }
    });

    // S6: 32K Single-Layer Fold (high-res single-component self-fold & sharp crease test)
    auto [rFold32, fFold32] = makeSingleLayerCloth(180, 0.6f);
    out.push_back(Scenario{
        "32K Single-Layer Fold", rFold32, fFold32, 0.0075f, 25, {15, 20, 24},
        [rFold32, dt](int step) {
            std::vector<float> p = rFold32;
            const float t = static_cast<float>(step) * dt;
            const int vCnt = 180 * 180;
            const float bendR = 0.0022f;
            const float slide = 0.06f * std::sin(10.0f * t);
            const float pi = 3.14159265358979323846f;
            for (int v = 0; v < vCnt; ++v) {
                const float x = rFold32[v * 3];
                const float z = rFold32[v * 3 + 2];
                if (x < -bendR) {
                    p[v * 3 + 0] = -x - bendR;
                    p[v * 3 + 1] = 0.0f;
                } else if (x <= bendR) {
                    const float ang = ((x + bendR) / (2.0f * bendR)) * pi;
                    p[v * 3 + 0] = -std::sin(ang) * bendR;
                    p[v * 3 + 1] = (1.0f - std::cos(ang)) * bendR;
                } else {
                    p[v * 3 + 0] = (x - bendR) + slide;
                    p[v * 3 + 1] = 2.0f * bendR + 0.0018f * std::sin(14.0f * x + 16.0f * t) * std::cos(10.0f * z);
                }
                p[v * 3 + 2] = z;
            }
            return p;
        }
    });

    // S7: 8K Tight Twist (multi-layer pleated wringing — dense bucket pileup & heavy EE scissoring)
    out.push_back(Scenario{
        "8K Tight Twist", rFold, fFold, 0.0075f, 30, {18, 22, 26, 29},
        [rFold, dt](int step) {
            std::vector<float> p = rFold;
            const float t = static_cast<float>(step) * dt;
            const int vCnt = 90 * 90;
            const float twistRate = 14.0f * t;
            for (int v = 0; v < vCnt; ++v) {
                const float x = rFold[v * 3];
                const float z = rFold[v * 3 + 2];
                const float u = (x + 0.3f) / 0.15f;
                const int pleat = std::min(3, std::max(0, static_cast<int>(std::floor(u))));
                const float frac = u - static_cast<float>(pleat);
                const float localX = (((pleat & 1) == 0) ? (frac - 0.5f) : (0.5f - frac)) * 0.14f;
                const float localY = (static_cast<float>(pleat) - 1.5f) * 0.0038f + 0.0012f * std::sin(20.0f * z + 15.0f * t);
                const float ang = twistRate * (z / 0.3f);
                const float c = std::cos(ang), s = std::sin(ang);
                const float pinch = 1.0f - 0.18f * (1.0f - (z / 0.3f) * (z / 0.3f)) * std::min(1.0f, t * 10.0f);
                p[v * 3 + 0] = (c * localX - s * localY) * pinch;
                p[v * 3 + 1] = (s * localX + c * localY) * pinch;
                p[v * 3 + 2] = z;
            }
            return p;
        }
    });

    // S8: 8K Fast Flick (high relative speed v*dt > queryRadius)
    out.push_back(Scenario{
        "8K Fast Flick", r8, f8, 0.0075f, 30, {15, 20, 25, 29},
        [r8, dt](int step) {
            std::vector<float> p = r8;
            const float t = static_cast<float>(step) * dt;
            const int n = 64 * 64;
            for (int layer = 0; layer < 2; ++layer) {
                const float sign = (layer == 0) ? 1.0f : -1.0f;
                for (int idx = 0; idx < n; ++idx) {
                    const int v = layer * n + idx;
                    const float x = r8[v * 3], z = r8[v * 3 + 2];
                    p[v * 3 + 0] = x + sign * 1.2f * t;
                    p[v * 3 + 1] = r8[v * 3 + 1] + 0.0030f * std::sin(16.0f * x + 65.0f * t * sign) * std::cos(12.0f * z);
                    p[v * 3 + 2] = z + sign * 0.45f * std::sin(28.0f * t);
                }
            }
            return p;
        }
    });

    // S9: Coarse X-Crossing (avgEdgeLen ~3.5x queryRadius, 45-deg rotated layers)
    auto [rCoarse, fCoarse] = makeTwoLayerCloth(24, 0.6f, 0.0035f);
    out.push_back(Scenario{
        "Coarse X-Crossing", rCoarse, fCoarse, 0.0075f, 30, {15, 20, 25, 29},
        [rCoarse, dt](int step) {
            std::vector<float> p = rCoarse;
            const float t = static_cast<float>(step) * dt;
            const int n = 24 * 24;
            const float c45 = 0.70710678f, s45 = 0.70710678f;
            for (int layer = 0; layer < 2; ++layer) {
                for (int idx = 0; idx < n; ++idx) {
                    const int v = layer * n + idx;
                    const float x = rCoarse[v * 3], z = rCoarse[v * 3 + 2];
                    if (layer == 0) {
                        p[v * 3 + 0] = x + 0.18f * t;
                        p[v * 3 + 1] = rCoarse[v * 3 + 1] + 0.0016f * std::sin(10.0f * x + 16.0f * t);
                        p[v * 3 + 2] = z;
                    } else {
                        const float rx = c45 * x - s45 * z;
                        const float rz = s45 * x + c45 * z;
                        p[v * 3 + 0] = rx - 0.18f * t;
                        p[v * 3 + 1] = rCoarse[v * 3 + 1] + 0.0016f * std::cos(10.0f * rz - 16.0f * t);
                        p[v * 3 + 2] = rz;
                    }
                }
            }
            return p;
        }
    });

    // Deterministic LCG helper (identical across Swift & C++ for 1:1 Suite v3 parity)
    auto nextRand = [](uint64_t& state) -> uint32_t {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(state >> 32);
    };
    auto nextFloat = [&nextRand](uint64_t& state) -> float {
        return static_cast<float>(nextRand(state) >> 8) / static_cast<float>(1u << 24);
    };

    auto makeUnstructuredSheet = [&nextRand, &nextFloat](int nx, int nz, float size, float yBase, uint64_t seed)
        -> std::pair<std::vector<float>, std::vector<uint32_t>> {
        uint64_t rng = seed;
        std::vector<float> pos;
        std::vector<uint32_t> faces;
        pos.reserve(static_cast<size_t>(nx) * nz * 3);
        faces.reserve(static_cast<size_t>(nx - 1) * (nz - 1) * 6);
        const float dx = size / static_cast<float>(nx - 1);
        const float dz = size / static_cast<float>(nz - 1);
        for (int j = 0; j < nz; ++j) {
            const float stagger = ((j & 1) == 1) ? 0.5f * dx : 0.0f;
            for (int i = 0; i < nx; ++i) {
                float x = (static_cast<float>(i) / static_cast<float>(nx - 1) - 0.5f) * size + stagger;
                float z = (static_cast<float>(j) / static_cast<float>(nz - 1) - 0.5f) * size;
                if (i > 0 && i < nx - 1 && j > 0 && j < nz - 1) {
                    x += (nextFloat(rng) - 0.5f) * 0.44f * dx;
                    z += (nextFloat(rng) - 0.5f) * 0.44f * dz;
                }
                pos.push_back(x); pos.push_back(yBase); pos.push_back(z);
            }
        }
        for (int j = 0; j < nz - 1; ++j) {
            for (int i = 0; i < nx - 1; ++i) {
                const uint32_t a = static_cast<uint32_t>(j * nx + i);
                const uint32_t b = a + 1u;
                const uint32_t c = a + static_cast<uint32_t>(nx);
                const uint32_t d = c + 1u;
                if ((nextRand(rng) & 1u) == 0u) {
                    faces.insert(faces.end(), {a, c, b, b, c, d});
                } else {
                    faces.insert(faces.end(), {a, c, d, a, d, b});
                }
            }
        }
        return {std::move(pos), std::move(faces)};
    };

    struct ShuffledMesh {
        std::vector<float> pos;
        std::vector<uint32_t> faces;
        std::vector<int> vPerm;
    };
    auto shuffleMesh = [&nextRand](const std::vector<float>& pos, const std::vector<uint32_t>& faces, uint64_t seed)
        -> ShuffledMesh {
        uint64_t rng = seed;
        const int vCnt = static_cast<int>(pos.size() / 3);
        const int fCnt = static_cast<int>(faces.size() / 3);
        std::vector<int> vPerm(vCnt);
        for (int i = 0; i < vCnt; ++i) vPerm[i] = i;
        for (int i = vCnt - 1; i >= 1; --i) {
            const int j = static_cast<int>(nextRand(rng) % static_cast<uint32_t>(i + 1));
            std::swap(vPerm[i], vPerm[j]);
        }
        std::vector<int> oldToNew(vCnt);
        std::vector<float> newPos(pos.size());
        for (int newId = 0; newId < vCnt; ++newId) {
            const int oldId = vPerm[newId];
            oldToNew[oldId] = newId;
            newPos[newId * 3 + 0] = pos[oldId * 3 + 0];
            newPos[newId * 3 + 1] = pos[oldId * 3 + 1];
            newPos[newId * 3 + 2] = pos[oldId * 3 + 2];
        }
        std::vector<int> fPerm(fCnt);
        for (int i = 0; i < fCnt; ++i) fPerm[i] = i;
        for (int i = fCnt - 1; i >= 1; --i) {
            const int j = static_cast<int>(nextRand(rng) % static_cast<uint32_t>(i + 1));
            std::swap(fPerm[i], fPerm[j]);
        }
        std::vector<uint32_t> newFaces(faces.size());
        for (int newF = 0; newF < fCnt; ++newF) {
            const int oldF = fPerm[newF];
            newFaces[newF * 3 + 0] = static_cast<uint32_t>(oldToNew[faces[oldF * 3 + 0]]);
            newFaces[newF * 3 + 1] = static_cast<uint32_t>(oldToNew[faces[oldF * 3 + 1]]);
            newFaces[newF * 3 + 2] = static_cast<uint32_t>(oldToNew[faces[oldF * 3 + 2]]);
        }
        return {std::move(newPos), std::move(newFaces), std::move(vPerm)};
    };

    // S10: 10K Unstructured Fold
    auto [rU10Raw, fU10Raw] = makeUnstructuredSheet(100, 100, 0.6f, 0.0f, 0x51A00010ULL);
    auto u10 = shuffleMesh(rU10Raw, fU10Raw, 0x51A01010ULL);
    auto rU10 = u10.pos;
    out.push_back(Scenario{
        "10K Unstructured Fold", u10.pos, u10.faces, 0.0075f, 30, {15, 20, 25, 29},
        [rU10, dt](int step) {
            std::vector<float> p = rU10;
            const float t = static_cast<float>(step) * dt;
            const int vCnt = static_cast<int>(rU10.size() / 3);
            const float bendR = 0.0024f;
            const float slide = 0.07f * std::sin(11.0f * t);
            const float pi = 3.14159265358979323846f;
            for (int v = 0; v < vCnt; ++v) {
                const float x = rU10[v * 3], z = rU10[v * 3 + 2];
                if (x < -bendR) {
                    p[v * 3 + 0] = -x - bendR;
                    p[v * 3 + 1] = 0.0010f * std::sin(12.0f * x - 14.0f * t) * std::cos(9.0f * z);
                } else if (x <= bendR) {
                    const float ang = ((x + bendR) / (2.0f * bendR)) * pi;
                    p[v * 3 + 0] = -std::sin(ang) * bendR;
                    p[v * 3 + 1] = (1.0f - std::cos(ang)) * bendR;
                } else {
                    p[v * 3 + 0] = (x - bendR) + slide;
                    p[v * 3 + 1] = 2.0f * bendR + 0.0020f * std::sin(15.0f * x + 18.0f * t) * std::cos(11.0f * z);
                }
                p[v * 3 + 2] = z + 0.015f * std::sin(8.0f * t);
            }
            return p;
        }
    });

    // S11: 12K Irregular Sleeve
    {
        const int sleeveNPhi = 120, sleeveNZ = 100;
        const float pi = 3.14159265358979323846f;
        uint64_t rng = 0x51A00011ULL;
        const float radius = 0.055f, length = 0.42f;
        const float dPhi = 2.0f * pi / static_cast<float>(sleeveNPhi);
        const float dZ = length / static_cast<float>(sleeveNZ - 1);
        std::vector<float> rSleeveRaw, sleeveTheta, sleeveZ;
        rSleeveRaw.reserve(static_cast<size_t>(sleeveNPhi) * sleeveNZ * 3);
        sleeveTheta.reserve(static_cast<size_t>(sleeveNPhi) * sleeveNZ);
        sleeveZ.reserve(static_cast<size_t>(sleeveNPhi) * sleeveNZ);
        for (int j = 0; j < sleeveNZ; ++j) {
            const float stagger = ((j & 1) == 1) ? 0.5f * dPhi : 0.0f;
            for (int i = 0; i < sleeveNPhi; ++i) {
                float phi = static_cast<float>(i) * dPhi + stagger;
                float z = (static_cast<float>(j) / static_cast<float>(sleeveNZ - 1) - 0.5f) * length;
                if (j > 0 && j < sleeveNZ - 1) {
                    phi += (nextFloat(rng) - 0.5f) * 0.40f * dPhi;
                    z += (nextFloat(rng) - 0.5f) * 0.40f * dZ;
                }
                sleeveTheta.push_back(phi);
                sleeveZ.push_back(z);
                rSleeveRaw.push_back(radius * std::cos(phi));
                rSleeveRaw.push_back(radius * std::sin(phi));
                rSleeveRaw.push_back(z);
            }
        }
        std::vector<uint32_t> fSleeveRaw;
        fSleeveRaw.reserve(static_cast<size_t>(sleeveNPhi) * (sleeveNZ - 1) * 6);
        for (int j = 0; j < sleeveNZ - 1; ++j) {
            for (int i = 0; i < sleeveNPhi; ++i) {
                const int iNext = (i + 1) % sleeveNPhi;
                const uint32_t a = static_cast<uint32_t>(j * sleeveNPhi + i);
                const uint32_t b = static_cast<uint32_t>(j * sleeveNPhi + iNext);
                const uint32_t c = static_cast<uint32_t>((j + 1) * sleeveNPhi + i);
                const uint32_t d = static_cast<uint32_t>((j + 1) * sleeveNPhi + iNext);
                if ((nextRand(rng) & 1u) == 0u) {
                    fSleeveRaw.insert(fSleeveRaw.end(), {a, c, b, b, c, d});
                } else {
                    fSleeveRaw.insert(fSleeveRaw.end(), {a, c, d, a, d, b});
                }
            }
        }
        auto sh = shuffleMesh(rSleeveRaw, fSleeveRaw, 0x51A01011ULL);
        auto rSleeve = sh.pos;
        auto sleevePerm = sh.vPerm;
        out.push_back(Scenario{
            "12K Irregular Sleeve", sh.pos, sh.faces, 0.0075f, 30, {15, 20, 25, 29},
            [rSleeve, sleevePerm, sleeveTheta, sleeveZ, dt](int step) {
                std::vector<float> p = rSleeve;
                const float t = static_cast<float>(step) * dt;
                const int vCnt = static_cast<int>(rSleeve.size() / 3);
                const float collapse = std::min(1.0f, t * 12.0f);
                for (int newV = 0; newV < vCnt; ++newV) {
                    const int oldV = sleevePerm[newV];
                    const float phi0 = sleeveTheta[oldV];
                    const float z0 = sleeveZ[oldV];
                    const float zNorm = z0 / 0.21f;
                    const float phi = phi0 + 5.5f * t * zNorm;
                    const float env = 1.0f - 0.65f * zNorm * zNorm;
                    const float pinchX = 1.0f - 0.92f * collapse * env;
                    const float pinchY = 1.0f + 0.35f * collapse * env;
                    const float ripple = 0.0028f * std::sin(24.0f * z0 + 18.0f * t) * std::cos(3.0f * phi0);
                    const float rx = (0.055f * std::cos(phi0) * pinchX) + ripple * std::cos(phi0);
                    const float ry = (0.055f * std::sin(phi0) * pinchY) + ripple * std::sin(phi0);
                    const float c = std::cos(phi - phi0), s = std::sin(phi - phi0);
                    p[newV * 3 + 0] = c * rx - s * ry;
                    p[newV * 3 + 1] = s * rx + c * ry;
                    p[newV * 3 + 2] = z0 * (1.0f - 0.18f * collapse) + 0.003f * std::sin(2.0f * phi0 + 10.0f * t);
                }
                return p;
            }
        });
    }

    // S12: Coarse-on-Fine Contact (heterogeneous multi-scale unstructured mesh)
    {
        auto [rCoarseL0, fCoarseL0] = makeUnstructuredSheet(28, 28, 0.6f, 0.0f, 0x51A00012ULL);
        auto [rFineL1, fFineL1] = makeUnstructuredSheet(90, 90, 0.6f, 0.0038f, 0x51A00013ULL);
        const int coarseVertCount = static_cast<int>(rCoarseL0.size() / 3);
        std::vector<float> rMixedRaw = rCoarseL0;
        rMixedRaw.insert(rMixedRaw.end(), rFineL1.begin(), rFineL1.end());
        std::vector<uint32_t> fMixedRaw = fCoarseL0;
        fMixedRaw.reserve(fCoarseL0.size() + fFineL1.size());
        for (uint32_t idx : fFineL1) fMixedRaw.push_back(idx + static_cast<uint32_t>(coarseVertCount));
        auto sh = shuffleMesh(rMixedRaw, fMixedRaw, 0x51A01012ULL);
        auto rMixed = sh.pos;
        auto mixedPerm = sh.vPerm;
        out.push_back(Scenario{
            "Coarse-on-Fine Contact", sh.pos, sh.faces, 0.0075f, 30, {15, 20, 25, 29},
            [rMixed, mixedPerm, coarseVertCount, dt](int step) {
                std::vector<float> p = rMixed;
                const float t = static_cast<float>(step) * dt;
                const int vCnt = static_cast<int>(rMixed.size() / 3);
                for (int newV = 0; newV < vCnt; ++newV) {
                    const int oldV = mixedPerm[newV];
                    const float sign = (oldV < coarseVertCount) ? 1.0f : -1.0f;
                    const float x = rMixed[newV * 3], z = rMixed[newV * 3 + 2];
                    p[newV * 3 + 0] = x + sign * 0.16f * t;
                    p[newV * 3 + 1] = rMixed[newV * 3 + 1] + 0.0024f * std::sin(12.0f * x + 18.0f * t * sign) * std::cos(10.0f * z);
                    p[newV * 3 + 2] = z + sign * 0.09f * std::sin(7.0f * t);
                }
                return p;
            }
        });
    }

    return out;
}

struct AlgoSpec {
    std::string label;
    FcdBackend backend;
    uint32_t hashStride;
    uint32_t bvhStride;
    uint32_t meshletHighRecall = 0u;
    bool fastBudget = false;
};

struct AlgoScore {
    std::string label;
    double totalMs = 0.0;
    double vtCritSum = 0.0;
    double eeCritSum = 0.0;
    double vtRecSum = 0.0;
    double eeRecSum = 0.0;
    double bloatSum = 0.0;
    int invalidCount = 0;
    int sceneCount = 0;
};

// Fraction of oracle Top-K slots matched by pairs emitted within the window. A tie group's
// slots can be filled by any of its members, so the oracle's sort order among exactly tied
// targets does not decide the score.
static double windowRecall(
    const std::vector<TieGroup>& groups,
    const std::deque<std::unordered_set<uint64_t>>& window
) {
    int slots = 0;
    int hit = 0;
    for (const TieGroup& g : groups) {
        slots += g.slots;
        int found = 0;
        for (uint64_t key : g.members) {
            for (const auto& s : window) {
                if (s.find(key) != s.end()) {
                    ++found;
                    break;
                }
            }
            if (found == g.slots) break;
        }
        hit += found;
    }
    if (slots == 0) return 1.0;
    return static_cast<double>(hit) / static_cast<double>(slots);
}

static std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (static_cast<unsigned char>(c) < 0x20) {
            char escaped[7];
            std::snprintf(escaped, sizeof(escaped), "\\u%04x", static_cast<unsigned int>(c));
            out += escaped;
        } else out += c;
    }
    return out;
}

// Benchmark interchange format v1 (little-endian; u32 indices/counts, IEEE floats).
// FCD-FRM1: u32 scene count, then for each scene: u32 name length, name bytes,
// u32 vertex/face/edge/step counts, f32 radius, f32 rest xyz triples,
// u32 face triples, u32 edge endpoint pairs in CollisionMesh order, f32 frame
// xyz triples (all vertices per step). No padding or terminators.
// FCD-PR01: in the same scene and step order, each step has VT (vertex, face)
// then EE (edge, edge), each as u32 count, count u32 first indices, count u32
// second indices. Both formats start with the listed eight ASCII magic bytes.
// Each scene ends with its timing as f64 median milliseconds per step.
static bool exportFrames(const std::string& path, const std::vector<Scenario>& scenarios) {
    std::ofstream out(path, std::ios::binary);
    out.write("FCD-FRM1", 8);
    auto write = [&out](const auto* data, size_t count) {
        out.write(reinterpret_cast<const char*>(data), count * sizeof(*data));
    };
    const uint32_t sceneCount = static_cast<uint32_t>(scenarios.size());
    write(&sceneCount, 1);
    for (const auto& sc : scenarios) {
        const uint32_t vCount = static_cast<uint32_t>(sc.restPos.size() / 3);
        const uint32_t fCount = static_cast<uint32_t>(sc.faces.size() / 3);
        const fcd::CollisionMesh mesh(sc.restPos.data(), vCount, sc.faces.data(), fCount);
        const uint32_t nameSize = static_cast<uint32_t>(sc.name.size());
        const uint32_t counts[]{vCount, fCount, mesh.edgeCount, static_cast<uint32_t>(sc.steps)};
        write(&nameSize, 1);
        write(sc.name.data(), sc.name.size());
        write(counts, 4);
        write(&sc.queryRadius, 1);
        write(sc.restPos.data(), sc.restPos.size());
        write(sc.faces.data(), sc.faces.size());
        write(mesh.edges.data(), mesh.edges.size());
        for (int step = 0; step < sc.steps; ++step) {
            const auto frame = sc.makeFrame(step);
            write(frame.data(), frame.size());
        }
    }
    out.close();
    return static_cast<bool>(out);
}

static bool readPairs(std::istream& in, std::streamoff end, uint32_t& count,
                      std::vector<uint32_t>& first, std::vector<uint32_t>& second) {
    if (!in.read(reinterpret_cast<char*>(&count), sizeof(count))) return false;
    const auto bytes = static_cast<std::streamoff>(count) * static_cast<std::streamoff>(sizeof(uint32_t));
    if (end - in.tellg() < 2 * bytes) return false;
    first.resize(count);
    second.resize(count);
    if (!count) return true;
    return static_cast<bool>(in.read(reinterpret_cast<char*>(first.data()), bytes)
                               .read(reinterpret_cast<char*>(second.data()), bytes));
}

int main(int argc, char** argv) {
    std::string jsonOutPath, framesPath, pairsPath, externalLabel = "external";
    int deviceId = -1;
    bool deviceOnly = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            jsonOutPath = argv[++i];
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            deviceId = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--device-only") == 0) {
            deviceOnly = true;
        } else if (std::strcmp(argv[i], "--export-frames") == 0 ||
                   std::strcmp(argv[i], "--score-pairs") == 0 ||
                   std::strcmp(argv[i], "--label") == 0) {
            const std::string option = argv[i];
            if (i + 1 == argc || std::strncmp(argv[i + 1], "--", 2) == 0) {
                std::fprintf(stderr, "ERROR: Missing value for %s.\n", option.c_str());
                return 2;
            }
            if (option == "--export-frames") framesPath = argv[++i];
            else if (option == "--score-pairs") pairsPath = argv[++i];
            else externalLabel = argv[++i];
        }
    }

    if (!framesPath.empty()) {
        if (!pairsPath.empty() || !exportFrames(framesPath, makeScenarios())) {
            std::fprintf(stderr, "ERROR: Frame export failed.\n");
            return 2;
        }
        return 0;
    }

    const bool external = !pairsPath.empty();
    std::ifstream pairInput;
    std::streamoff pairEnd = 0;
    char devName[256] = "Unknown CUDA GPU";
    if (external) {
        pairInput.open(pairsPath, std::ios::binary | std::ios::ate);
        pairEnd = pairInput.tellg();
        pairInput.seekg(0);
        char magic[8];
        if (!pairInput.read(magic, sizeof(magic)) || std::memcmp(magic, "FCD-PR01", 8) != 0) {
            std::fprintf(stderr, "ERROR: Invalid pair stream header.\n");
            return 2;
        }
        std::strcpy(devName, "External detector");
    } else {
        if (deviceId >= 0) {
            if (fcd_cuda_set_device(deviceId) != 0) {
                std::fprintf(stderr, "ERROR: Failed to select CUDA device %d.\n", deviceId);
                return 2;
            }
        }

        if (fcd_cuda_device_name(devName, sizeof(devName)) != 0) {
            std::fprintf(stderr, "ERROR: No CUDA device available.\n");
            return 2;
        }
    }

    std::printf("# FastCollision CUDA Benchmark Scoreboard (`%s`%s)\n",
                devName, (deviceOnly && !external) ? ", zero-copy device stream" : "");
    if (external) std::printf("Independent frozen CPU spatial-hash oracle | External timing | 3-substep temporal recall | VT + EE\n\n");
    else std::printf("Independent frozen CPU spatial-hash oracle | Warmup + Median-of-3 GPU timing | 3-substep temporal recall | VT + EE\n\n");

    const auto scenarios = makeScenarios();
    std::vector<AlgoSpec> algoSpecs = {
        {"bvh8 (exact, s=1)",       FCD_BACKEND_BVH8,        2u, 1u, 0u, false},
        {"bvh8 (amort, s=2)",       FCD_BACKEND_BVH8,        2u, 2u, 0u, false},
        {"st-knn (hash s=2)",       FCD_BACKEND_ST_KNN,      2u, 1u, 0u, false},
        {"st-knn (fast, s=6)",      FCD_BACKEND_ST_KNN,      6u, 1u, 0u, true},
        {"st-knn (hash s=1)",       FCD_BACKEND_ST_KNN,      1u, 1u, 0u, false},
        {"meshlet-knn (s=6)",       FCD_BACKEND_MESHLET_KNN, 1u, 1u, 0u, false},
        {"meshlet-knn (s=6, high)", FCD_BACKEND_MESHLET_KNN, 1u, 1u, 1u, false},
        {"grid-hash (exact)",       FCD_BACKEND_GRID_HASH,   1u, 1u, 0u, false},
    };
    if (external) algoSpecs = {{externalLabel, FCD_BACKEND_ST_KNN, 0u, 0u, 0u, false}};
    std::vector<AlgoScore> totals(algoSpecs.size());
    for (size_t i = 0; i < algoSpecs.size(); ++i) totals[i].label = algoSpecs[i].label;

    std::ostringstream jsonScenes;
    jsonScenes << "[\n";

    for (size_t sIdx = 0; sIdx < scenarios.size(); ++sIdx) {
        const auto& sc = scenarios[sIdx];
        const uint32_t vCount = static_cast<uint32_t>(sc.restPos.size() / 3);
        const uint32_t fCount = static_cast<uint32_t>(sc.faces.size() / 3);
        fcd::CollisionMesh mesh(sc.restPos.data(), vCount, sc.faces.data(), fCount);

        std::vector<std::vector<float>> frames(sc.steps);
        for (int s = 0; s < sc.steps; ++s) frames[s] = sc.makeFrame(s);

        std::unordered_map<int, ExactOracleResult> oracles;
        for (int es : sc.evalSteps) {
            oracles.emplace(es, oracle::evaluate(mesh, frames[es], sc.queryRadius, 4));
        }

        std::printf("### %s (`%uV`, `%uF`, `%uE`, `qR=%.4f`)\n",
                    sc.name.c_str(), mesh.vertexCount, mesh.faceCount, mesh.edgeCount, sc.queryRadius);
        std::printf("| Backend | GPU ms/step | VT crit (<0.5r) | EE crit (<0.5r) | VT Top-4 | EE Top-4 | Bloat | Invalid |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        if (sIdx > 0) jsonScenes << ",\n";
        jsonScenes << "    {\"name\": \"" << jsonEscape(sc.name) << "\", \"results\": [\n";

        for (size_t aIdx = 0; aIdx < algoSpecs.size(); ++aIdx) {
            const auto& spec = algoSpecs[aIdx];
            const uint32_t kPerQuery = (spec.backend == FCD_BACKEND_BVH8)
                ? std::min<uint32_t>(16u, std::max<uint32_t>(4u, 4u * spec.bvhStride))
                : 4u;
            const uint32_t maxVt = external ? 0u : std::max<uint32_t>(64u, mesh.vertexCount * kPerQuery);
            const uint32_t maxEe = external ? 0u : std::max<uint32_t>(64u, mesh.edgeCount * kPerQuery);
            FcdDetector* det = nullptr;
            if (!external) {
                FcdConfig cfg{};
                fcd_default_config(spec.backend, sc.queryRadius, &cfg);
                cfg.hash_stride = spec.hashStride;
                cfg.bvh_stride = spec.bvhStride;
                cfg.meshlet_high_recall = spec.meshletHighRecall;
                cfg.max_vt_pairs = maxVt;
                cfg.max_ee_pairs = maxEe;
                det = fcd_create(sc.restPos.data(), vCount, sc.faces.data(), fCount, &cfg);
                if (!det) {
                    std::fprintf(stderr, "ERROR: fcd_create failed for %s\n", spec.label.c_str());
                    return 3;
                }
                if (spec.fastBudget) {
                    fcd_set_fast_budget(det, 1);
                }
            }

            std::vector<uint32_t> vtV(maxVt), vtF(maxVt), ee0(maxEe), ee1(maxEe);
            auto getPairs = [&](int step, FcdDetectStats& stats) {
                if (external) {
                    return readPairs(pairInput, pairEnd, stats.vt_count, vtV, vtF)
                        && readPairs(pairInput, pairEnd, stats.ee_count, ee0, ee1);
                }
                return fcd_detect(det, frames[step].data(), sc.queryRadius,
                                  vtV.data(), vtF.data(), ee0.data(), ee1.data(), &stats) == 0;
            };
            std::vector<double> runAvgMs;
            double vtCritSum = 0.0, eeCritSum = 0.0, vtRecSum = 0.0, eeRecSum = 0.0, bloatSum = 0.0;
            int evalN = 0;
            int invalidCnt = 0;

            // Run 0: exact oracle quality check on the detected or replayed pairs.
            {
                if (det) fcd_reset(det);
                std::deque<std::unordered_set<uint64_t>> recentVt;
                std::deque<std::unordered_set<uint64_t>> recentEe;

                for (int s = 0; s < sc.steps; ++s) {
                    FcdDetectStats stats{};
                    if (!getPairs(s, stats)) {
                        if (external) {
                            std::fprintf(stderr, "ERROR: Pair stream read failed on %s step %d\n",
                                         sc.name.c_str(), s);
                        } else {
                            std::fprintf(stderr, "ERROR: fcd_detect failed on %s step %d\n",
                                         spec.label.c_str(), s);
                            fcd_destroy(det);
                        }
                        return 3;
                    }

                    std::unordered_set<uint64_t> vtSet;
                    vtSet.reserve(stats.vt_count);
                    for (uint32_t k = 0; k < stats.vt_count; ++k) {
                        const uint32_t v = vtV[k], f = vtF[k];
                        if (v >= mesh.vertexCount || f >= mesh.faceCount) { ++invalidCnt; continue; }
                        const uint32_t f0 = mesh.faces[f * 3 + 0];
                        const uint32_t f1 = mesh.faces[f * 3 + 1];
                        const uint32_t f2 = mesh.faces[f * 3 + 2];
                        if (v == f0 || v == f1 || v == f2) { ++invalidCnt; continue; }
                        vtSet.insert(oracle::packKey(v, f));
                    }

                    std::unordered_set<uint64_t> eeSet;
                    eeSet.reserve(stats.ee_count);
                    for (uint32_t k = 0; k < stats.ee_count; ++k) {
                        const uint32_t a = ee0[k], b = ee1[k];
                        if (a >= mesh.edgeCount || b >= mesh.edgeCount || a == b) { ++invalidCnt; continue; }
                        const uint32_t lo = std::min(a, b), hi = std::max(a, b);
                        const uint32_t u0 = mesh.edges[lo * 2 + 0], u1 = mesh.edges[lo * 2 + 1];
                        const uint32_t v0 = mesh.edges[hi * 2 + 0], v1 = mesh.edges[hi * 2 + 1];
                        if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) { ++invalidCnt; continue; }
                        eeSet.insert(oracle::packKey(lo, hi));
                    }

                    recentVt.push_back(std::move(vtSet));
                    if (recentVt.size() > 3) recentVt.pop_front();
                    recentEe.push_back(std::move(eeSet));
                    if (recentEe.size() > 3) recentEe.pop_front();

                    auto orcIt = oracles.find(s);
                    if (orcIt != oracles.end()) {
                        const auto& orc = orcIt->second;
                        vtCritSum += windowRecall(orc.vtCritGroups, recentVt);
                        eeCritSum += windowRecall(orc.eeCritGroups, recentEe);
                        vtRecSum  += windowRecall(orc.vtTopKGroups, recentVt);
                        eeRecSum  += windowRecall(orc.eeTopKGroups, recentEe);
                        const int denom = std::max(1, orc.vtAllCount + orc.eeAllCount);
                        bloatSum += static_cast<double>(stats.vt_count + stats.ee_count) / static_cast<double>(denom);
                        ++evalN;
                    }
                }
            }

            double medianMs = 0.0;
            if (external) {
                if (!pairInput.read(reinterpret_cast<char*>(&medianMs), sizeof(medianMs)) ||
                    !std::isfinite(medianMs) || medianMs < 0.0) {
                    std::fprintf(stderr, "ERROR: Invalid pair stream timing for %s.\n", sc.name.c_str());
                    return 3;
                }
            } else if (deviceOnly) {
                // Zero-copy GPU-resident stream timing (mirrors solver-integrated encodeDetect)
                const size_t posBytes = static_cast<size_t>(vCount) * 3u * sizeof(float);
                std::vector<float*> dFrames(sc.steps, nullptr);
                for (int s = 0; s < sc.steps; ++s) {
                    cudaMalloc(reinterpret_cast<void**>(&dFrames[s]), posBytes);
                    cudaMemcpy(dFrames[s], frames[s].data(), posBytes, cudaMemcpyHostToDevice);
                }
                uint32_t *dVtV = nullptr, *dVtF = nullptr, *dEe0 = nullptr, *dEe1 = nullptr, *dCnt = nullptr;
                cudaMalloc(reinterpret_cast<void**>(&dVtV), maxVt * sizeof(uint32_t));
                cudaMalloc(reinterpret_cast<void**>(&dVtF), maxVt * sizeof(uint32_t));
                cudaMalloc(reinterpret_cast<void**>(&dEe0), maxEe * sizeof(uint32_t));
                cudaMalloc(reinterpret_cast<void**>(&dEe1), maxEe * sizeof(uint32_t));
                cudaMalloc(reinterpret_cast<void**>(&dCnt), 2 * sizeof(uint32_t));
                cudaStream_t stream = nullptr;
                cudaEvent_t evS = nullptr, evE = nullptr;
                cudaStreamCreate(&stream);
                cudaEventCreate(&evS);
                cudaEventCreate(&evE);

                // Warm up GPU boost clocks with back-to-back trajectories
                for (int w = 0; w < 6; ++w) {
                    fcd_reset(det);
                    for (int s = 0; s < sc.steps; ++s) {
                        fcd_cuda_encode_detect(det, dFrames[s], sc.queryRadius, dVtV, dVtF, dEe0, dEe1, dCnt, maxVt, maxEe, stream);
                    }
                }
                cudaStreamSynchronize(stream);

                // Median-of-3 runs, each averaged over steps 5..<steps (5 repeats per run to stay in P0)
                constexpr int kReps = 5;
                for (int runIdx = 0; runIdx < 3; ++runIdx) {
                    double totalElapsedMs = 0.0;
                    int totalSteps = 0;
                    for (int r = 0; r < kReps; ++r) {
                        fcd_reset(det);
                        for (int s = 0; s < 5 && s < sc.steps; ++s) {
                            fcd_cuda_encode_detect(det, dFrames[s], sc.queryRadius, dVtV, dVtF, dEe0, dEe1, dCnt, maxVt, maxEe, stream);
                        }
                        cudaEventRecord(evS, stream);
                        for (int s = 5; s < sc.steps; ++s) {
                            fcd_cuda_encode_detect(det, dFrames[s], sc.queryRadius, dVtV, dVtF, dEe0, dEe1, dCnt, maxVt, maxEe, stream);
                            ++totalSteps;
                        }
                        cudaEventRecord(evE, stream);
                        cudaStreamSynchronize(stream);
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, evS, evE);
                        totalElapsedMs += static_cast<double>(ms);
                    }
                    runAvgMs.push_back(totalElapsedMs / static_cast<double>(std::max(1, totalSteps)));
                }

                cudaEventDestroy(evS);
                cudaEventDestroy(evE);
                cudaStreamDestroy(stream);
                cudaFree(dCnt);
                cudaFree(dEe1);
                cudaFree(dEe0);
                cudaFree(dVtF);
                cudaFree(dVtV);
                for (float* p : dFrames) cudaFree(p);
            } else {
                // Standalone synchronous C ABI timing: 1 warmup pass + median-of-3 runs
                for (int runIdx = 0; runIdx < 4; ++runIdx) {
                    fcd_reset(det);
                    double msSum = 0.0;
                    int msCount = 0;
                    for (int s = 0; s < sc.steps; ++s) {
                        FcdDetectStats stats{};
                        const int32_t rc = fcd_detect(
                            det, frames[s].data(), sc.queryRadius,
                            nullptr, nullptr, nullptr, nullptr, &stats
                        );
                        if (rc != 0) {
                            std::fprintf(stderr, "ERROR: fcd_detect failed on %s step %d\n", spec.label.c_str(), s);
                            fcd_destroy(det);
                            return 3;
                        }
                        if (runIdx >= 1 && s >= 5) {
                            msSum += stats.gpu_ms;
                            ++msCount;
                        }
                    }
                    if (runIdx >= 1) {
                        runAvgMs.push_back(msSum / static_cast<double>(std::max(1, msCount)));
                    }
                }
            }

            if (det) {
                fcd_destroy(det);
                std::sort(runAvgMs.begin(), runAvgMs.end());
                medianMs = runAvgMs[1];
            }
            const double vtCrit = 100.0 * vtCritSum / static_cast<double>(std::max(1, evalN));
            const double eeCrit = 100.0 * eeCritSum / static_cast<double>(std::max(1, evalN));
            const double vtRec  = 100.0 * vtRecSum  / static_cast<double>(std::max(1, evalN));
            const double eeRec  = 100.0 * eeRecSum  / static_cast<double>(std::max(1, evalN));
            const double bloat  = bloatSum / static_cast<double>(std::max(1, evalN));

            std::printf("| %-18s | %6.3f | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %4.2fx | %d |\n",
                        spec.label.c_str(), medianMs, vtCrit, eeCrit, vtRec, eeRec, bloat, invalidCnt);

            if (aIdx > 0) jsonScenes << ",\n";
            jsonScenes << std::fixed << std::setprecision(4)
                       << "      {\"backend\": \"" << jsonEscape(spec.label) << "\""
                       << ", \"gpu_ms\": " << medianMs
                       << ", \"vt_crit\": " << vtCrit
                       << ", \"ee_crit\": " << eeCrit
                       << ", \"vt_top4\": " << vtRec
                       << ", \"ee_top4\": " << eeRec
                       << ", \"bloat\": " << bloat
                       << ", \"invalid\": " << invalidCnt << "}";

            totals[aIdx].totalMs += medianMs;
            totals[aIdx].vtCritSum += vtCrit;
            totals[aIdx].eeCritSum += eeCrit;
            totals[aIdx].vtRecSum += vtRec;
            totals[aIdx].eeRecSum += eeRec;
            totals[aIdx].bloatSum += bloat;
            totals[aIdx].invalidCount += invalidCnt;
            totals[aIdx].sceneCount += 1;
        }
        jsonScenes << "\n    ]}";
        std::printf("\n");
    }
    if (external && pairInput.tellg() != pairEnd) {
        std::fprintf(stderr, "ERROR: Trailing data in pair stream.\n");
        return 3;
    }
    jsonScenes << "\n  ]";

    std::printf("### Overall PR Summary (CUDA — Suite v3, %zu scenes)\n", scenarios.size());
    std::printf("| Backend | Sum GPU ms (%zu scenes) | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |\n", scenarios.size());
    std::printf("|---|---:|---:|---:|---:|---:|---:|---|\n");

    bool anyFail = false;
    std::ostringstream jsonSummary;
    jsonSummary << "[\n";
    for (size_t i = 0; i < totals.size(); ++i) {
        const auto& t = totals[i];
        const double n = static_cast<double>(std::max(1, t.sceneCount));
        const double vtC = t.vtCritSum / n, eeC = t.eeCritSum / n;
        const double vtR = t.vtRecSum / n,  eeR = t.eeRecSum / n;
        const double bl  = t.bloatSum / n;
        const bool isFail = (t.invalidCount > 0 || bl > 2.5 || vtC < 50.0 || eeC < 20.0);
        const bool isPass = (!isFail && vtC >= 90.0 && eeC >= 80.0);
        if (isFail) anyFail = true;
        const char* statusStr = isFail ? "FAIL" : (isPass ? "PASS" : "WARN");

        std::printf("| %-18s | **%6.3f ms** | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %4.2fx | %s |\n",
                    t.label.c_str(), t.totalMs, vtC, eeC, vtR, eeR, bl, statusStr);

        if (i > 0) jsonSummary << ",\n";
        jsonSummary << std::fixed << std::setprecision(4)
                    << "    {\"backend\": \"" << jsonEscape(t.label) << "\""
                    << ", \"sum_gpu_ms\": " << t.totalMs
                    << ", \"avg_vt_crit\": " << vtC
                    << ", \"avg_ee_crit\": " << eeC
                    << ", \"avg_vt_top4\": " << vtR
                    << ", \"avg_ee_top4\": " << eeR
                    << ", \"avg_bloat\": " << bl
                    << ", \"invalid\": " << t.invalidCount
                    << ", \"status\": \"" << statusStr << "\"}";
    }
    jsonSummary << "\n  ]";

    if (!jsonOutPath.empty()) {
        std::ofstream ofs(jsonOutPath);
        if (ofs) {
            ofs << "{\n"
                << "  \"device\": \"" << jsonEscape(devName) << "\",\n"
                << "  \"scenes\": " << jsonScenes.str() << ",\n"
                << "  \"summary\": " << jsonSummary.str() << "\n"
                << "}\n";
        }
    }

    if (anyFail) {
        std::fprintf(stderr, "\nERROR: One or more backends returned FAIL.\n");
        return 1;
    }
    return 0;
}
