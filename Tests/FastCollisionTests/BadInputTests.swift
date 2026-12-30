import FastCollision
import Metal
import XCTest

final class BadInputTests: XCTestCase {
    private func sheets(side n: Int) -> (positions: [Float], faces: [UInt32]) {
        var positions: [Float] = []
        var faces: [UInt32] = []
        for layer in 0..<2 {
            let base = UInt32(layer * n * n)
            for j in 0..<n {
                for i in 0..<n {
                    positions += [0.01 * Float(i - n / 2) + 0.002 * Float(layer), 0.0045 * Float(layer) - 0.002,
                                  0.01 * Float(j - n / 2)]
                }
            }
            for j in 0..<(n - 1) {
                for i in 0..<(n - 1) {
                    let a = base + UInt32(j * n + i), b = a + 1, c = a + UInt32(n), d = c + 1
                    faces += [a, c, b, b, c, d]
                }
            }
        }
        return (positions, faces)
    }

    /// A NaN or infinite rest position is an error from `init`, not a trap or an empty result.
    func testEngineInitThrowsForANonFiniteRestPose() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let (rest, faces) = sheets(side: 12)
        for bad: Float in [.nan, .infinity, -.infinity] {
            var positions = rest
            positions[3 * 7 + 1] = bad
            XCTAssertFalse(CollisionMesh.positionsAreFinite(positions))
            let mesh = CollisionMesh(restPositions: positions, faces: faces)
            for backend: CollisionBackend in [.stKnn, .bvh8, .gridHash, .meshletKnn] {
                XCTAssertThrowsError(
                    try FastCollisionEngine(device: device, mesh: mesh,
                                            config: CollisionConfig(backend: backend, queryRadius: 0.0075)),
                    "\(backend), rest value \(bad)")
            }
        }
        XCTAssertTrue(CollisionMesh.positionsAreFinite(rest))
    }

    /// A finite rest pose is accepted even when one vertex is absurdly far away or the rest
    /// extent overflows a Float (meshlet-knn and grid-hash used to trap building their orderings).
    func testEngineAcceptsAFiniteRestOutlier() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let (rest, faces) = sheets(side: 12)
        for outlier: (Float, Float) in [(1.0e30, 0), (3.0e38, -3.0e38)] {
            var positions = rest
            positions[3 * 7] = outlier.0
            if outlier.1 != 0 { positions[3 * 9] = outlier.1 }
            let mesh = CollisionMesh(restPositions: positions, faces: faces)
            for backend: CollisionBackend in [.stKnn, .bvh8, .gridHash, .meshletKnn] {
                let engine = try FastCollisionEngine(device: device, mesh: mesh,
                                                     config: CollisionConfig(backend: backend, queryRadius: 0.0075))
                _ = engine.detect(positions: rest)
            }
        }
    }

    /// One vertex of a scene that straddles the origin flung to a huge finite distance: grid-hash
    /// used to overflow its cell span and never return. The next valid frame must be intact.
    func testGridHashReturnsWhenAVertexIsFlungFarAway() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let (rest, faces) = sheets(side: 12)
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        let engine = try FastCollisionEngine(device: device, mesh: mesh,
                                             config: CollisionConfig(backend: .gridHash, queryRadius: 0.0075))
        let expected = engine.detect(positions: rest)
        XCTAssertFalse(expected.vtV.isEmpty)
        for flung: Float in [1.0e12, -1.0e12, 1.0e30, 3.0e38] {
            var positions = rest
            for axis in 0..<3 { positions[3 * 7 + axis] = flung }
            _ = engine.detect(positions: positions)
            let after = engine.detect(positions: rest)
            XCTAssertEqual(after.vtV.count, expected.vtV.count, "vertex at \(flung)")
            XCTAssertEqual(after.ee0.count, expected.ee0.count, "vertex at \(flung)")
        }
    }

    /// Two vertices, one edge and no face. The vertex queries used to read the zero-filled face root
    /// and take every slot of its first leaf for a face at the origin.
    func testBvh8FindsNoFaceContactInAMeshWithoutFaces() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let rest: [Float] = [0, 0, 0, 0, 1.0 / 1024, 0]
        let mesh = CollisionMesh(restPositions: rest, faces: [], edges: [0, 1])
        for radius in [1.0 / 512, 1.0 / 128] as [Float] {
            let config = CollisionConfig(backend: .bvh8, queryRadius: radius)
            let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
            XCTAssertTrue(engine.detect(positions: rest).vtV.isEmpty, "radius \(radius)")
        }
    }
}
