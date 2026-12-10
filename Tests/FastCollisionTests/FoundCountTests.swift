import FastCollision
import Metal
import XCTest

final class FoundCountTests: XCTestCase {
    /// With a pair capacity below the real contact count, the result is clamped to the
    /// capacity, but lastFound*Count still reports every pair the frame found.
    func testFoundCountsExceedASmallPairCapacity() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Two 16x16 sheets 4 mm apart.
        let n = 16
        var positions: [Float] = []
        var faces: [UInt32] = []
        for layer in 0..<2 {
            let base = UInt32(layer * n * n)
            for j in 0..<n {
                for i in 0..<n {
                    positions += [0.01 * Float(i), 0.01 * Float(j), layer == 1 ? 0.004 : 0]
                }
            }
            for j in 0..<(n - 1) {
                for i in 0..<(n - 1) {
                    let a = base + UInt32(j * n + i), b = a + 1, c = a + UInt32(n), d = c + 1
                    faces += [a, b, d, a, d, c]
                }
            }
        }
        let mesh = CollisionMesh(restPositions: positions, faces: faces)
        let cap = 16

        for backend: CollisionBackend in [.stKnn, .bvh8, .gridHash, .meshletKnn] {
            let full = try FastCollisionEngine(device: device, mesh: mesh,
                                               config: CollisionConfig(backend: backend, queryRadius: 0.01))
            let expected = full.detect(positions: positions)
            XCTAssertEqual(full.lastFoundVtCount, expected.vtV.count, "\(backend)")
            XCTAssertEqual(full.lastFoundEeCount, expected.ee0.count, "\(backend)")

            let capped = try FastCollisionEngine(
                device: device, mesh: mesh,
                config: CollisionConfig(backend: backend, queryRadius: 0.01, maxVtPairs: cap, maxEePairs: cap))
            let result = capped.detect(positions: positions)
            let label = "\(backend): found \(capped.lastFoundVtCount)/\(capped.lastFoundEeCount), " +
                        "uncapped \(expected.vtV.count)/\(expected.ee0.count)"
            XCTAssertGreaterThan(expected.vtV.count, cap, label)
            XCTAssertGreaterThan(expected.ee0.count, cap, label)
            XCTAssertEqual(result.vtV.count, cap, label)
            XCTAssertEqual(result.ee0.count, cap, label)
            // st-knn and meshlet-knn break ties run to run, so allow a small margin there.
            XCTAssertGreaterThanOrEqual(10 * capped.lastFoundVtCount, 9 * expected.vtV.count, label)
            XCTAssertGreaterThanOrEqual(10 * capped.lastFoundEeCount, 9 * expected.ee0.count, label)
            XCTAssertLessThanOrEqual(9 * capped.lastFoundVtCount, 10 * expected.vtV.count, label)
            XCTAssertLessThanOrEqual(9 * capped.lastFoundEeCount, 10 * expected.ee0.count, label)

            capped.reset()
            XCTAssertEqual(capped.lastFoundVtCount, 0, label)
            XCTAssertEqual(capped.lastFoundEeCount, 0, label)
        }
    }
}
