import FastCollision
import Metal
import XCTest

final class NonFiniteFrameTests: XCTestCase {
    /// A frame with NaN or Inf positions (a solver blow-up) must count as motion. Otherwise the
    /// temporal backends reuse candidates built from it, and the next valid frames lose contacts.
    func testFirstValidFrameAfterANonFiniteFrameMatchesACleanDetector() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Two 10x10 sheets 5 mm apart; the upper one slides 0.4 mm per frame.
        let n = 10
        func frame(_ k: Int) -> [Float] {
            var positions: [Float] = []
            for layer in 0..<2 {
                for j in 0...n {
                    for i in 0...n {
                        positions += [0.01 * Float(i) + (layer == 1 ? 0.003 + 0.0004 * Float(k) : 0),
                                      0.01 * Float(j) + (layer == 1 ? 0.004 : 0),
                                      layer == 1 ? 0.005 : 0]
                    }
                }
            }
            return positions
        }
        var faces: [UInt32] = []
        for layer in 0..<2 {
            let base = UInt32(layer * (n + 1) * (n + 1))
            for j in 0..<n {
                for i in 0..<n {
                    let a = base + UInt32(j * (n + 1) + i), b = a + 1, c = a + UInt32(n + 1), d = c + 1
                    faces += [a, b, d, a, d, c]
                }
            }
        }
        let mesh = CollisionMesh(restPositions: frame(0), faces: faces)

        for backend: CollisionBackend in [.stKnn, .meshletKnn] {
            for bad: Float in [.nan, .infinity] {
                let config = CollisionConfig(backend: backend, queryRadius: 0.0075)
                let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
                let clean = try FastCollisionEngine(device: device, mesh: mesh, config: config)
                for k in 0..<2 {
                    _ = engine.detect(positions: frame(k))
                    _ = clean.detect(positions: frame(k))
                }
                _ = engine.detect(positions: [Float](repeating: bad, count: frame(2).count))
                let result = engine.detect(positions: frame(3))
                let expected = clean.detect(positions: frame(3))
                let label = "\(backend), \(bad) frame"
                XCTAssertFalse(expected.vtV.isEmpty, label)
                // Without the fix this frame reports no VT pairs at all. The margin allows for
                // st-knn's run-to-run tie-breaking.
                XCTAssertGreaterThanOrEqual(10 * result.vtV.count, 9 * expected.vtV.count, label)
            }
        }
    }
}
