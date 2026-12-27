import FastCollision
import Metal
import XCTest

final class BvhRadiusGrowthTests: XCTestCase {
    /// An amortized BVH8 step between two searches returns the previous pairs. A search with a
    /// smaller radius cannot supply them, so a wider query must search on that step.
    func testAmortizedBvhSearchesWhenTheRadiusGrows() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Two still triangles 6 mm apart. All six vertex-face and nine edge-edge pairs enter range
        // together when the radius goes from 5 to 7 mm.
        let positions: [Float] = [
            0, 0, -0.003, 0.002, 0, -0.003, 0, 0.002, -0.003,
            0, 0, 0.003, 0.002, 0, 0.003, 0, 0.002, 0.003
        ]
        let faces: [UInt32] = [0, 1, 2, 3, 4, 5]
        let mesh = CollisionMesh(restPositions: positions, faces: faces)
        let narrow: Float = 0.005, wide: Float = 0.007
        // Single-step pulses, a held radius and a shrink followed by regrowth.
        let radii: [Float] = [narrow, wide, narrow, wide, wide, narrow, narrow, wide, narrow, wide, wide, wide]

        for stride in [1, 2, 4, 6] {
            let engine = try FastCollisionEngine(
                device: device, mesh: mesh,
                config: CollisionConfig(backend: .bvh8, queryRadius: narrow, bvhStride: stride)
            )
            func check(_ radius: Float, _ label: String) {
                let result = engine.detect(positions: positions, queryRadius: radius)
                guard radius == wide else { return }
                XCTAssertEqual(result.vtV.count, 6, "stride \(stride), \(label)")
                XCTAssertEqual(result.ee0.count, 9, "stride \(stride), \(label)")
            }
            for (step, radius) in radii.enumerated() { check(radius, "step \(step)") }

            // The pairs of a detour through another backend can also be too narrow to reuse.
            engine.reset()
            check(wide, "before the detour")
            engine.config.backend = .stKnn
            check(narrow, "detour")
            engine.config.backend = .bvh8
            check(wide, "after the detour")
        }
    }
}
