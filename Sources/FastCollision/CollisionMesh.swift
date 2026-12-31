import Foundation
import simd
import FastCollisionCore

/// Pure triangle-mesh topology & spatial ordering required by both `st-knn` and `bvh8`.
/// Backed by the shared C++17 `FastCollisionCore` implementation used identically by CUDA.
public struct CollisionMesh {
    public let vertexCount: Int
    public let faceCount: Int
    public let edgeCount: Int
    public let restPositions: [Float]   // [V * 3]
    public let faces: [UInt32]          // [F * 3]
    public let edges: [UInt32]          // [E * 2]
    public let avgEdgeLen: Float

    // Graph-JFA + 1-ring exclusion tables
    public let vertGraph8: [UInt32]     // [V * 8]: up to 6 1-ring + 2 multi-hop jump neighbors
    public let vertAdj8: [UInt32]       // [V * 8]: pure 1-ring neighbors (used by BVH8 lazy leaf exclusion)
    /// `vertAdj8` for the GPU. A vertex with more than 8 neighbors has 0x80000000 | offset in slot 7; at
    /// that offset are the number of neighbors left and their IDs. Without one it equals `vertAdj8`.
    public let vertAdjFull: [UInt32]
    /// Whether some vertex has more than 8 neighbors.
    public var hasVertAdjOverflow: Bool { vertAdjFull.count > vertAdj8.count }
    public let faceAdj4: [UInt32]       // [F * 4]: 3 edge-adjacent + 1 2-hop face
    public let vertFace2: [UInt32]      // [V * 2]: up to 2 incident face IDs per vertex (for reverse-neighbor feedback)
    public let faceEdges: [UInt32]      // [F * 3]: 3 edge IDs per face (for VT-derived EE)
    public let edgeAdj8: [UInt32]       // [E * 8]: up to 6 vertex-adjacent + 2 2-hop edges
    public let compIds: [UInt32]        // [V]: connected component ID per vertex

    /// Whether every index in `faces` names one of `vertexCount` vertices, as `init` requires.
    public static func facesAreInRange(_ faces: [UInt32], vertexCount: Int) -> Bool {
        faces.allSatisfy { Int($0) < vertexCount }
    }

    /// Whether every coordinate is finite. The engine cannot be built from a rest pose with a NaN or
    /// an infinity (`FastCollisionEngine.init` throws); check untrusted positions with this first.
    public static func positionsAreFinite(_ positions: [Float]) -> Bool {
        positions.allSatisfy { $0.isFinite }
    }

    /// `vertAdjFull` with vertex `perm[i]` renumbered to `i`; `inverse` maps old IDs to new.
    func remappedVertAdjFull(perm: [UInt32], inverse: [UInt32]) -> [UInt32] {
        let v = vertexCount
        var out = [UInt32](repeating: UInt32.max, count: v * 8)
        out.reserveCapacity(vertAdjFull.count)
        for i in 0..<v {
            let src = Int(perm[i]) * 8
            for k in 0..<8 {
                let id = vertAdjFull[src + k]
                if id == UInt32.max { continue }
                if k < 7 || id & 0x8000_0000 == 0 {
                    out[i * 8 + k] = inverse[Int(id)]
                } else {
                    let list = Int(id & 0x7FFF_FFFF), count = Int(vertAdjFull[list])
                    out[i * 8 + 7] = 0x8000_0000 | UInt32(out.count)
                    out.append(UInt32(count))
                    for j in 1...count { out.append(inverse[Int(vertAdjFull[list + j])]) }
                }
            }
        }
        while out.count % 4 != 0 { out.append(UInt32.max) }
        return out
    }

    private static func copyU32(_ ptr: UnsafePointer<UInt32>?, count: Int) -> [UInt32] {
        guard let ptr = ptr, count > 0 else { return [] }
        return Array(UnsafeBufferPointer(start: ptr, count: count))
    }

    /// Build all topology tables automatically from raw triangle mesh `(restPositions, faces)`.
    /// Every face index must be below `restPositions.count / 3` (an out-of-range index traps);
    /// check untrusted topology with `facesAreInRange(_:vertexCount:)` first.
    public init(restPositions: [Float], faces: [UInt32], edges explicitEdges: [UInt32]? = nil) {
        let vCount = restPositions.count / 3
        let fCount = faces.count / 3
        self.vertexCount = vCount
        self.faceCount = fCount
        self.restPositions = restPositions
        self.faces = faces

        for idx in faces.prefix(fCount * 3) {
            precondition(Int(idx) < vCount, "CollisionMesh face vertex index \(idx) out of range (vertexCount=\(vCount))")
        }
        if let explicit = explicitEdges {
            for idx in explicit.prefix((explicit.count / 2) * 2) {
                precondition(Int(idx) < vCount, "CollisionMesh edge vertex index \(idx) out of range (vertexCount=\(vCount))")
            }
        }

        let rawMesh: OpaquePointer? = restPositions.withUnsafeBufferPointer { posBuf in
            faces.withUnsafeBufferPointer { faceBuf in
                if let explicit = explicitEdges {
                    return explicit.withUnsafeBufferPointer { edgeBuf in
                        fcd_core_mesh_create(
                            posBuf.baseAddress, UInt32(vCount),
                            faceBuf.baseAddress, UInt32(fCount),
                            edgeBuf.baseAddress, UInt32(explicit.count / 2),
                            1
                        )
                    }
                } else {
                    return fcd_core_mesh_create(
                        posBuf.baseAddress, UInt32(vCount),
                        faceBuf.baseAddress, UInt32(fCount),
                        nil, 0,
                        0
                    )
                }
            }
        }
        defer { fcd_core_mesh_destroy(rawMesh) }

        let view = fcd_core_mesh_view(rawMesh)
        let eCount = Int(view.edge_count)
        self.edgeCount  = eCount
        self.avgEdgeLen = view.avg_edge_len
        self.edges      = Self.copyU32(view.edges, count: eCount * 2)
        self.vertGraph8 = Self.copyU32(view.vert_graph8, count: vCount * 8)
        self.vertAdj8   = Self.copyU32(view.vert_adj8, count: vCount * 8)
        self.vertAdjFull = Self.copyU32(view.vert_adj_full, count: Int(view.vert_adj_full_count))
        self.faceAdj4   = Self.copyU32(view.face_adj4, count: fCount * 4)
        self.vertFace2  = Self.copyU32(view.vert_face2, count: vCount * 2)
        self.faceEdges  = Self.copyU32(view.face_edges, count: fCount * 3)
        self.edgeAdj8   = Self.copyU32(view.edge_adj8, count: eCount * 8)
        self.compIds    = Self.copyU32(view.comp_ids, count: vCount)
    }

    /// Build component-aware spatial-median 8-way BVH8 primitive ordering.
    public static func buildBvh8Order(centroids: [SIMD3<Float>], compIds: [UInt32], numLevels: Int) -> [UInt32] {
        let n = centroids.count
        guard n > 0 else { return [] }
        precondition(
            compIds.isEmpty || compIds.count >= n,
            "CollisionMesh.buildBvh8Order compIds count (\(compIds.count)) must be empty or >= centroids count (\(n))"
        )
        var flat = [Float](repeating: 0, count: n * 3)
        for i in 0..<n {
            flat[i * 3 + 0] = centroids[i].x
            flat[i * 3 + 1] = centroids[i].y
            flat[i * 3 + 2] = centroids[i].z
        }
        var order = [UInt32](repeating: 0, count: n)
        flat.withUnsafeBufferPointer { cBuf in
            compIds.withUnsafeBufferPointer { compBuf in
                order.withUnsafeMutableBufferPointer { outBuf in
                    fcd_core_build_bvh8_order(
                        cBuf.baseAddress,
                        compBuf.baseAddress,
                        UInt32(clamping: n),
                        Int32(clamping: numLevels),
                        outBuf.baseAddress
                    )
                }
            }
        }
        return order
    }

    static func buildEdgeAdj8(
        restPositions: [Float],
        faces: [UInt32],
        edges: [UInt32],
        faceEdges: [UInt32],
        vertexCount: Int,
        edgesMayRepeat: Bool,
        wideDegree: Int = 32
    ) -> [UInt32] {
        let eCount = edges.count / 2
        guard eCount > 0 else { return [] }
        let fCount = faces.count / 3
        let wd = UInt32(clamping: max(0, wideDegree))
        var out = [UInt32](repeating: UInt32.max, count: eCount * 8)
        restPositions.withUnsafeBufferPointer { posBuf in
            faces.withUnsafeBufferPointer { faceBuf in
                edges.withUnsafeBufferPointer { edgeBuf in
                    faceEdges.withUnsafeBufferPointer { feBuf in
                        out.withUnsafeMutableBufferPointer { outBuf in
                            fcd_core_build_edge_adj8(
                                posBuf.baseAddress, UInt32(vertexCount),
                                faceBuf.baseAddress, UInt32(fCount),
                                edgeBuf.baseAddress, UInt32(eCount),
                                feBuf.baseAddress,
                                edgesMayRepeat ? 1 : 0,
                                wd,
                                outBuf.baseAddress
                            )
                        }
                    }
                }
            }
        }
        return out
    }
}
