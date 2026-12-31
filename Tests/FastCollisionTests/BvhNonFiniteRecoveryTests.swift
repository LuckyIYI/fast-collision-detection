import FastCollision
import Metal
import XCTest

final class BvhNonFiniteRecoveryTests: XCTestCase {
    /// An amortized BVH8 search extrapolates each vertex from its previous position. A vertex whose
    /// previous position was NaN or infinite must be searched where it is now.
    func testAmortizedBvhFindsEveryPairOncePositionsAreFiniteAgain() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Two still triangles 6 mm apart, all six vertex-face and nine edge-edge pairs in range. The
        // positions are bad for one full stride, so the first finite step searches and has bad history.
        let positions: [Float] = [
            0, 0, -0.003, 0.002, 0, -0.003, 0, 0.002, -0.003,
            0, 0, 0.003, 0.002, 0, 0.003, 0, 0.002, 0.003
        ]
        let mesh = CollisionMesh(restPositions: positions, faces: [0, 1, 2, 3, 4, 5])
        for highRecall in [false, true] {
            for stride in [1, 2, 4, 6] {
                for bad: Float in [.nan, .infinity, -.infinity] {
                    for badFloats in [1, positions.count] {
                        var config = CollisionConfig(backend: .bvh8, queryRadius: 0.007, bvhStride: stride)
                        config.bvhHighRecall = highRecall
                        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
                        var badPositions = positions
                        for i in 0..<badFloats { badPositions[i] = bad }
                        for step in 0..<(5 * stride) {
                            let isBad = step / stride == 1
                            let result = engine.detect(positions: isBad ? badPositions : positions)
                            guard !isBad else { continue }
                            let label = "stride \(stride), high recall \(highRecall), \(badFloats) floats at \(bad), step \(step)"
                            XCTAssertEqual(result.vtV.count, 6, label)
                            XCTAssertEqual(result.ee0.count, 9, label)
                        }
                    }
                }
            }
        }
    }

    /// The upper triangle moves too little to count as fast, but its extrapolated position is out of
    /// range. Only the corrective pass finds the pairs, and only the recovering vertex asks for it.
    func testRecoveringVertexKeepsTheCorrectivePass() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        func pose(_ gap: Float) -> [Float] {
            let lower: [Float] = [0, 0, 0, 0.002, 0, 0, 0, 0.002, 0]
            let upper: [Float] = [0, 0, gap, 0.002, 0, gap, 0, 0.002, gap]
            return lower + upper
        }
        for highRecall in [false, true] {
            let before: [Float] = pose(highRecall ? 0.0035 : 0.0086)
            let after: [Float] = pose(highRecall ? 0.0060 : 0.0074)
            let mesh = CollisionMesh(restPositions: before, faces: [0, 1, 2, 3, 4, 5])
            for bad: Float in [.nan, .infinity, -.infinity] {
                var config = CollisionConfig(backend: .bvh8, queryRadius: 0.007, bvhStride: 2)
                config.bvhHighRecall = highRecall
                let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
                var badBefore = before
                badBefore[3] = bad
                for positions in [before, before, badBefore, badBefore] {
                    _ = engine.detect(positions: positions)
                }
                let result = engine.detect(positions: after)
                let label = "high recall \(highRecall), vertex at \(bad)"
                XCTAssertEqual(result.vtV.count, 6, label)
                XCTAssertEqual(result.ee0.count, 9, label)
            }
        }
    }
}
