#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fcd {

struct Vec3f {
    float x, y, z;
};

/// Pure triangle-mesh topology & spatial ordering shared by both Metal and CUDA backends.
struct CollisionMesh {
    uint32_t vertexCount = 0;
    uint32_t faceCount = 0;
    uint32_t edgeCount = 0;
    std::vector<float> restPositions;     // [V * 3]
    std::vector<uint32_t> faces;          // [F * 3]
    std::vector<uint32_t> edges;          // [E * 2]
    float avgEdgeLen = 0.01f;

    // Graph-JFA + 1-ring exclusion tables
    std::vector<uint32_t> vertGraph8;     // [V * 8]: up to 6 1-ring + 2 multi-hop jump neighbors
    std::vector<uint32_t> vertAdj8;       // [V * 8]: pure 1-ring neighbors (used by BVH8 lazy leaf exclusion)
    std::vector<uint32_t> vertAdjFull;    // vertAdj8 for the GPU; past 8 neighbors slot 7 = 0x80000000 | offset of (count, rest)
    std::vector<uint32_t> faceAdj4;       // [F * 4]: 3 edge-adjacent + 1 2-hop face
    std::vector<uint32_t> vertFace2;      // [V * 2]: up to 2 incident face IDs per vertex (for reverse-neighbor feedback)
    std::vector<uint32_t> faceEdges;      // [F * 3]: 3 edge IDs per face (for VT-derived EE)
    std::vector<uint32_t> edgeAdj8;       // [E * 8]: up to 6 vertex-adjacent + 2 2-hop edges
    std::vector<uint32_t> compIds;        // [V]: connected component ID per vertex

    /// Whether every index in `facesPtr[0 .. fCount * 3)` names one of `vCount` vertices,
    /// as the constructor requires (it reads and writes past its vertex arrays otherwise).
    static bool facesAreInRange(const uint32_t* facesPtr, uint32_t fCount, uint32_t vCount);
    static bool positionsAreFinite(const float* positions, uint32_t vCount);

    CollisionMesh() = default;
    CollisionMesh(
        const float* restPosPtr,
        uint32_t vCount,
        const uint32_t* facesPtr,
        uint32_t fCount,
        const uint32_t* explicitEdgesPtr = nullptr,
        uint32_t explicitEdgeCount = 0,
        bool useExplicitEdges = false
    );

    /// Fill `vertFace2` and `edgeAdj8` from the rest geometry, independent of how the caller numbered
    /// vertices, faces and edges. `buildEdgeAdj8` reads `faceEdges`; pass whether the edge list came
    /// from the caller (and may repeat an edge).
    void buildVertFace2();
    void buildEdgeAdj8(bool edgesMayRepeat, size_t wideDegree = 32);

    /// Build component-aware spatial-median 8-way BVH8 primitive ordering.
    static std::vector<uint32_t> buildBvh8Order(
        const std::vector<Vec3f>& centroids,
        const std::vector<uint32_t>& compIds,
        int numLevels
    );
};

} // namespace fcd
