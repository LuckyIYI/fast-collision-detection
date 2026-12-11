import FastCollision
import Metal
import XCTest

final class Bvh8NonFiniteQueryTests: XCTestCase {
    /// One NaN or Inf vertex (a solver blow-up) must yield no pair with that vertex or with a face
    /// it belongs to, and must keep every other VT pair of the finite run. Padded BVH children
    /// used to pass the distance test for a NaN query and the traversal read past the node array.
    func testNonFiniteVertexYieldsNoPairsAndKeepsTheRest() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let n = 10, h: Float = 0.01
        var positions: [Float] = []
        var faces: [UInt32] = []
        for layer in 0..<2 {
            let base = UInt32(positions.count / 3)
            for j in 0...n { for i in 0...n {
                positions += layer == 0 ? [Float(i) * h, Float(j) * h, 0]
                                        : [Float(i) * h + 0.003, Float(j) * h + 0.004, 0.002]
            } }
            for j in 0..<n { for i in 0..<n {
                let a = base + UInt32(j * (n + 1) + i), b = a + 1, c = a + UInt32(n + 1), d = c + 1
                faces += [a, b, d, a, d, c]
            } }
        }
        let mesh = CollisionMesh(restPositions: positions, faces: faces)
        let bad = UInt32(60), badLower = UInt32(5)
        let incident = Set(faces.indices.filter { [bad, badLower].contains(faces[$0]) }.map { UInt32($0 / 3) })
        func kept(_ r: CollisionResult) -> Set<SIMD2<UInt32>> {
            Set(zip(r.vtV, r.vtF).filter { v, f in
                v != bad && v != badLower && !incident.contains(f)
            }.map { SIMD2($0, $1) })
        }
        // -Inf on z alone keeps a face near the queries; without the candidate check its distance
        // test returned a finite value.
        for (value, axes): (Float, [Int]) in [(.nan, [0, 1, 2]), (.infinity, [0, 1, 2]), (-.infinity, [2])] {
            let config = CollisionConfig(backend: .bvh8, queryRadius: 0.0075, bvhStride: 1)
            let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
            let clean = try FastCollisionEngine(device: device, mesh: mesh, config: config)
            _ = engine.detect(positions: positions)
            _ = clean.detect(positions: positions)
            var broken = positions
            for vertex in [bad, badLower] { for axis in axes { broken[Int(vertex) * 3 + axis] = value } }
            let result = engine.detect(positions: broken)
            let expected = clean.detect(positions: positions)
            XCTAssertFalse(expected.vtV.isEmpty)
            XCTAssertFalse(result.vtV.contains(bad) || result.vtV.contains(badLower), "\(value)")
            XCTAssertTrue(result.vtF.allSatisfy { !incident.contains($0) }, "\(value)")
            // The per-vertex top-K list may refill from the freed slots, so the finite run's pairs
            // stay and others may join.
            XCTAssertTrue(kept(expected).isSubset(of: kept(result)), "\(value)")
        }
    }
}
