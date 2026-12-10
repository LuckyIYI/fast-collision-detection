import Foundation
import Metal
import FastCollisionCore

/// The mesh owns the most recently used device's immutable BVH ordering. Mutable
/// bounds, poses and candidate lists stay with each detector.
final class Bvh8TopologyCache {
    private let lock = NSLock()
    private var topology: Bvh8Topology?

    private var medianEdgeLengthSquared: Float?

    /// Cached across detectors sharing this rest mesh. Long stitches do not skew the median.
    func medianRestEdgeLengthSquared(mesh: CollisionMesh) -> Float {
        lock.lock()
        defer { lock.unlock() }
        if let medianEdgeLengthSquared { return medianEdgeLengthSquared }
        let positions = mesh.restPositions
        var lengths = (0..<mesh.edgeCount).map { i -> Float in
            let a = 3 * Int(mesh.edges[2 * i]), b = 3 * Int(mesh.edges[2 * i + 1])
            let x = positions[a] - positions[b], y = positions[a + 1] - positions[b + 1]
            let z = positions[a + 2] - positions[b + 2]
            let squared = x * x + y * y + z * z
            return squared.isFinite ? squared : .infinity
        }
        lengths.sort()
        let median = lengths.isEmpty ? Float.infinity : lengths[lengths.count / 2]
        medianEdgeLengthSquared = median
        return median
    }

    func load(device: MTLDevice, mesh: CollisionMesh,
              faceU: FcdBvh8Params, edgeU: FcdBvh8Params) -> Bvh8Topology {
        lock.lock()
        defer { lock.unlock() }
        if let topology, topology.faceVerts.device === device { return topology }
        let result = Bvh8Topology(device: device, mesh: mesh, faceU: faceU, edgeU: edgeU)
        topology = result
        return result
    }
}

struct Bvh8Topology {
    let faceVerts, edgeVerts, edgeChildMaxIDs, vertOrder: MTLBuffer

    fileprivate init(device: MTLDevice, mesh: CollisionMesh,
                     faceU: FcdBvh8Params, edgeU: FcdBvh8Params) {
        let v = mesh.vertexCount, f = mesh.faceCount, e = mesh.edgeCount
        // The edge records are followed by two uint4s per leaf, containing its
        // eight original IDs. Zero padding can never own a pair.
        let idVectors = 2 * Int(edgeU.levelCount.0)
        var edgeUCopy = edgeU
        let childMaxCount = Int(fcd_core_bvh8_edge_child_max_count(&edgeUCopy))
        var faceVerts = [UInt32](repeating: 0, count: f * 4)
        var edgeVerts = [UInt32](repeating: 0, count: (e + idVectors) * 4)
        var vertOrder = [UInt32](repeating: 0, count: v)
        var childMaxIDs = [UInt32](repeating: 0, count: childMaxCount)

        mesh.restPositions.withUnsafeBufferPointer { posBuf in
            mesh.faces.withUnsafeBufferPointer { faceBuf in
                mesh.edges.withUnsafeBufferPointer { edgeBuf in
                    mesh.compIds.withUnsafeBufferPointer { compBuf in
                        faceVerts.withUnsafeMutableBufferPointer { fvBuf in
                            edgeVerts.withUnsafeMutableBufferPointer { evBuf in
                                vertOrder.withUnsafeMutableBufferPointer { voBuf in
                                    childMaxIDs.withUnsafeMutableBufferPointer { cmBuf in
                                        let faceRecords = fvBuf.baseAddress
                                        let edgeRecords = evBuf.baseAddress
                                        let leafIDs = edgeRecords?.advanced(by: e * 4)
                                        let vertexOrder = voBuf.baseAddress
                                        let childMaxima = cmBuf.baseAddress
                                        func build(faces: Bool, edges: Bool, vertices: Bool) {
                                            fcd_core_build_bvh8_geometry_raw(
                                                posBuf.baseAddress, UInt32(v),
                                                faceBuf.baseAddress, UInt32(f),
                                                edgeBuf.baseAddress, UInt32(e),
                                                compBuf.baseAddress, faceU.numLevels, edgeU.numLevels,
                                                faces ? faceRecords : nil, edges ? edgeRecords : nil,
                                                vertices ? vertexOrder : nil, edges ? leafIDs : nil,
                                                edges ? childMaxima : nil
                                            )
                                        }
                                        if min(f, e) >= 8192 {
                                            // Each operation reads the same immutable rest mesh and
                                            // fills a disjoint output. All three finish before upload.
                                            DispatchQueue.concurrentPerform(iterations: 3) { i in
                                                build(faces: i == 0, edges: i == 1, vertices: i == 2)
                                            }
                                        } else {
                                            build(faces: true, edges: true, vertices: true)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        self.faceVerts    = FastCollisionEngine.makeBuf(device, faceVerts)
        self.edgeVerts    = FastCollisionEngine.makeBuf(device, edgeVerts)
        edgeChildMaxIDs   = FastCollisionEngine.makeBuf(device, childMaxIDs)
        self.vertOrder    = FastCollisionEngine.makeBuf(device, vertOrder)
    }
}
