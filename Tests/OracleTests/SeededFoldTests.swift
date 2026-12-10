import FastCollision
import Metal
import XCTest
@testable import fcd_bench

final class SeededFoldTests: XCTestCase {
    func testMotionTriggeredSearchFollowsSlidingFold() throws {
        try checkSlidingFold(hashStride: 2)
    }

    func testEveryStepSearchFollowsSlidingFold() throws {
        try checkSlidingFold(hashStride: 1)
    }

    func testWideShortEdgesFollowCurrentPoseAcrossRadiusChanges() throws {
        try checkWideFold(size: 0.092)   // Both side and diagonal fit inside the radius.
    }

    func testWideUniformFoldWithDiagonalBeyondRadius() throws {
        try checkWideFold(size: 0.1242)  // 5.4 mm sides, 7.64 mm diagonals.
    }

    private func checkWideFold(size: Float) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let radius: Float = 0.0075
        let (rest, faces) = makeSingleLayerCloth(gridN: 24, size: size)
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        for initialRadius: Float in [radius, 0.003] {
            let config = CollisionConfig(backend: .bvhSeededKnnWide, queryRadius: initialRadius,
                                         hashStride: 12, seedRefreshInterval: 12)
            let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
            var expected = 0
            for step in 0..<8 {
                var pose = rest
                for v in 0..<mesh.vertexCount {
                    let x = rest[3 * v]
                    pose[3 * v] = abs(x) + (x > 0 ? Float(step - 3) * 0.0063 : 0)
                    pose[3 * v + 1] = x > 0 ? 0.0032 : 0
                }
                let queryRadius = step == 4 ? Float(0.003) : radius
                let result = engine.detect(positions: pose, queryRadius: queryRadius)
                guard queryRadius == radius else { continue }
                let pairs = Set(zip(result.ee0, result.ee1).map { ExactCpuOracle.packKey($0.0, $0.1) })
                let oracle = ExactCpuOracle.evaluate(mesh: mesh, pos: pose, queryRadius: radius, topK: 4)
                var missed = 0
                for group in oracle.eeTopKGroups {
                    expected += group.slots
                    missed += max(0, group.slots - group.members.filter(pairs.contains).count)
                }
                XCTAssertEqual(missed, 0, "Frame \(step), initial radius \(initialRadius)")
            }
            XCTAssertGreaterThan(expected, 0)
        }
    }

    private func checkSlidingFold(hashStride: Int) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let radius: Float = 0.0075
        let (rest, faces) = makeSingleLayerCloth(gridN: 20, size: 0.0637)
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        let config = CollisionConfig(backend: .bvhSeededKnn, queryRadius: radius,
                                     hashStride: hashStride, seedRefreshInterval: 4)
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
        var pose = rest
        var pairs = Set<UInt64>()
        // One side slides 4 mm per step, just over the half-radius motion threshold.
        // The last step is between BVH refreshes for both hash schedules.
        for step in 0...11 {
            let slide = 0.01 + Float(step - 11) * 0.004
            for v in 0..<mesh.vertexCount {
                let x = rest[3 * v]
                pose[3 * v] = abs(x) + (x > 0 ? slide : 0)
                pose[3 * v + 1] = x > 0 ? 0.0032 : 0
            }
            let result = engine.detect(positions: pose)
            if step == 11 {
                pairs = Set(zip(result.ee0, result.ee1).map { ExactCpuOracle.packKey($0.0, $0.1) })
            }
        }

        func restMidX(_ edge: UInt32) -> Float {
            let i = 2 * Int(edge)
            return (rest[3 * Int(mesh.edges[i])] + rest[3 * Int(mesh.edges[i + 1])]) * 0.5
        }
        let oracle = ExactCpuOracle.evaluate(mesh: mesh, pos: pose, queryRadius: radius, topK: 4)
        var expected = 0, found = 0
        for group in oracle.eeCritGroups {
            let oppositeSides = group.members.allSatisfy { pair in
                let x = restMidX(UInt32(pair >> 32)), y = restMidX(UInt32(truncatingIfNeeded: pair))
                return x * y < 0 && abs(x - y) > radius
            }
            if oppositeSides {
                expected += group.slots
                found += min(group.slots, group.members.filter(pairs.contains).count)
            }
        }
        XCTAssertGreaterThan(expected, 0)
        // Reverse hints race for a bounded list. Allow 1% variation across GPUs.
        XCTAssertGreaterThanOrEqual(found, expected - expected / 100)
    }
}
