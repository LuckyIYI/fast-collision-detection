import FastCollision
import Metal
import XCTest

final class BvhSeededKnnTests: XCTestCase {
    private func triangles(_ gap: Float) -> [Float] {
        [0, 0, 0, 0.03, 0, 0, 0, 0.03, 0,
         0.002, 0.003, gap, 0.032, 0.003, gap, 0.002, 0.033, gap]
    }

    func testWideRefreshAndExactSixteenUseSeparateQueryOutputs() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        // At vertex zero, the other layers have distinct increasing distances.
        var positions: [Float] = []
        var faces: [UInt32] = []
        for layer in 0..<20 {
            let z = Float(layer) * 0.0005
            positions += [0, 0, z, 0.03, 0, z, 0, 0.03, z]
            let first = UInt32(3 * layer)
            faces += [first, first + 1, first + 2]
        }
        let mesh = CollisionMesh(restPositions: positions, faces: faces)
        // At 0.1 only the dense query pipelines are needed. Exercise transitions
        // in both directions, including an engine initialized without temporal kernels.
        for (initial, other): (Float, Float) in [(0.02, 0.1), (0.1, 0.02)] {
            let config = CollisionConfig(backend: .bvhSeededKnnWide, queryRadius: initial, bvhTopK: 16)
            let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
            for radius in [initial, other, initial] {
                engine.config.queryRadius = radius
                for backend in [CollisionBackend.bvhSeededKnnWide, .bvh8, .bvhSeededKnnWide] {
                    engine.config.backend = backend
                    let result = engine.detect(positions: positions)
                    let partners = zip(result.vtV, result.vtF).compactMap { $0 == 0 ? $1 : nil }
                    let count = backend == .bvh8 ? 16 : 4
                    XCTAssertEqual(partners.sorted(), (1...count).map(UInt32.init))
                }
            }
        }
    }

    func testDenseWideFindsNewNearParallelContactAtCurrentPose() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        // Two edges cross in projection, 20 micrometres apart. Their endpoints are
        // farther apart than the query radius; the closest points lie in the interiors.
        let pose: [Float] = [
            0, 0, 0, 1, 0, 0, 0.5, -0.5, 0,
            0, -0.0002, 0.00002, 1, 0.0002, 0.00002, 0.5, 0.5, 0.00002
        ]
        let mesh = CollisionMesh(restPositions: pose.map { $0 * 0.00001 }, faces: [0, 1, 2, 3, 4, 5])
        let engine = try FastCollisionEngine(device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvhSeededKnnWide, queryRadius: 0.0001, hashStride: 0))
        func id(_ a: UInt32, _ b: UInt32) throws -> UInt32 {
            let i = try XCTUnwrap((0..<mesh.edgeCount).first {
                let u = mesh.edges[2 * $0], v = mesh.edges[2 * $0 + 1]
                return min(u, v) == a && max(u, v) == b
            })
            return UInt32(i)
        }
        let a = try id(0, 1), b = try id(3, 4)
        var separated = pose
        for i in [11, 14, 17] { separated[i] += 0.1 }
        for (positions, expected) in [(separated, false), (pose, true), (separated, false)] {
            let result = engine.detect(positions: positions)
            XCTAssertEqual(zip(result.ee0, result.ee1).contains {
                $0 == min(a, b) && $1 == max(a, b)
            }, expected)
        }
    }

    func testDenseWideRanksNearIntersectingEdgesAcrossAFan() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        // A fold puts a fan vertex about 19 nm from the query segment. Two fan
        // edges pass slightly closer through their interiors than at that vertex.
        let pose: [Float] = [
            -0.00080404786, 0.0042478056, -0.16592179,
            -0.012657793,   0.0042595332, -0.16592179,
            -0.00080404786, 0.0042478056, -0.18592179,
            -0.009305818,   0.0042561982, -0.16592179,
            -0.009305818,   0.0042019174, -0.16927375,
            -0.005953879,   0.0041977596, -0.16927375,
            -0.005953879,   0.0042531793, -0.16592179,
            -0.012657793,   0.0043127127, -0.16256984,
            -0.009305818,   0.0043106400, -0.16256984
        ]
        let mesh = CollisionMesh(restPositions: pose.map { $0 * 0.01 },
                                 faces: [0, 1, 2, 3, 4, 5, 3, 5, 6, 3, 7, 8])
        func edge(_ a: UInt32, _ b: UInt32) throws -> UInt32 {
            let index = try XCTUnwrap((0..<mesh.edgeCount).first {
                let u = mesh.edges[2 * $0], v = mesh.edges[2 * $0 + 1]
                return min(u, v) == a && max(u, v) == b
            })
            return UInt32(index)
        }
        let owner = try edge(0, 1)
        let interiorA = try edge(3, 7), interiorB = try edge(3, 8)
        for (backend, interval) in [(CollisionBackend.bvhSeededKnnWide, 12), (.bvhSeededKnn, 1)] {
            let engine = try FastCollisionEngine(device: device, mesh: mesh,
                config: CollisionConfig(backend: backend, queryRadius: 0.0075, seedRefreshInterval: interval))
            let result = engine.detect(positions: pose)
            let partners = Set(zip(result.ee0, result.ee1).compactMap { $0 == owner ? $1 : nil })
            XCTAssertTrue(partners.contains(interiorA))
            XCTAssertTrue(partners.contains(interiorB))
        }
    }

    func testPerFrameQueryRanksInteriorContactAtRotatedFan() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        // The query starts roughly half a micrometre from a fan vertex. The
        // edge (3, 5) passes closer through its interior than two vertex ties.
        let pose: [Float] = [
            -0.102204882,   0.0079652667,   -0.214794353,
            -0.0973801091,  0.0119518489,   -0.212492689,
            -0.102204882,  -0.0420347333,   -0.214794353,
            -0.102170721,   0.0112690106,   -0.220584929,
            -0.0975254476,  0.0154110491,   -0.218193531,
            -0.102204509,   0.00796493888,  -0.214794531,
            -0.0975576267,  0.0121055841,   -0.212403938,
            -0.106919266,   0.000549741089, -0.21137768,
            -0.102250569,   0.00467149168,  -0.208997995
        ]
        let mesh = CollisionMesh(restPositions: pose, faces: [0, 1, 2, 5, 3, 4, 5, 4, 6, 5, 7, 8])
        let engine = try FastCollisionEngine(device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvhSeededKnnWide, queryRadius: 0.005, seedRefreshInterval: 1))
        let result = engine.detect(positions: pose)
        let edges = mesh.edges
        XCTAssertTrue(zip(result.ee0, result.ee1).contains { owner, partner in
            let i = 2 * Int(owner), j = 2 * Int(partner)
            return edges[i] == 0 && edges[i + 1] == 1 && edges[j] == 3 && edges[j + 1] == 5
        })
    }

    func testRadiusChangesResetAndBackendRoundTrip() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let mesh = CollisionMesh(restPositions: triangles(0.1), faces: [0, 1, 2, 3, 4, 5])
        let config = CollisionConfig(backend: .bvhSeededKnn, queryRadius: 0.0075, hashStride: 0)
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
        let pose = triangles(0.012)
        func compareWithFresh(file: StaticString = #filePath, line: UInt = #line) throws {
            let fresh = try FastCollisionEngine(device: device, mesh: mesh, config: engine.config)
            let expected = fresh.detect(positions: pose, queryRadius: 0.015)
            let actual = engine.detect(positions: pose, queryRadius: 0.015)
            func pairs(_ a: [UInt32], _ b: [UInt32]) -> Set<UInt64> {
                Set(zip(a, b).map { UInt64($0.0) << 32 | UInt64($0.1) })
            }
            XCTAssertFalse(expected.vtV.isEmpty, file: file, line: line)
            XCTAssertFalse(expected.ee0.isEmpty, file: file, line: line)
            XCTAssertEqual(pairs(actual.vtV, actual.vtF), pairs(expected.vtV, expected.vtF), file: file, line: line)
            XCTAssertEqual(pairs(actual.ee0, actual.ee1), pairs(expected.ee0, expected.ee1), file: file, line: line)
        }
        XCTAssertTrue(engine.detect(positions: pose).vtV.isEmpty)
        try compareWithFresh()
        for _ in 0..<7 {
            let separated = engine.detect(positions: triangles(0.12), queryRadius: 0.015)
            XCTAssertTrue(separated.vtV.isEmpty)
            XCTAssertTrue(separated.ee0.isEmpty)
        }
        engine.config.backend = .bvh8
        _ = engine.detect(positions: triangles(0.12))
        engine.config.backend = .bvhSeededKnn
        try compareWithFresh()
        // A different seed width must refresh, even with the same pose radius and a fresh shortlist.
        for backend in [CollisionBackend.bvhSeededKnnWide, .bvhSeededKnn, .bvhSeededKnnWide] {
            _ = engine.detect(positions: triangles(0.12), queryRadius: 0.015)
            engine.config.backend = backend
            try compareWithFresh()
        }
        for backend in [CollisionBackend.bvhSeededKnn, .bvhSeededKnnWide] {
            engine.config.backend = backend
            for interval in [1, 12, 0, 4] {
                engine.config.seedRefreshInterval = interval
                _ = engine.detect(positions: triangles(0.12), queryRadius: 0.015)
                try compareWithFresh()
            }
        }
        engine.reset()
        try compareWithFresh()
        XCTAssertEqual(engine.stepCounter, 1)
    }

    func testDetectorsSharingOneMeshKeepIndependentPoses() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let near = triangles(0.003), far = triangles(0.2)
        let mesh = CollisionMesh(restPositions: far, faces: [0, 1, 2, 3, 4, 5])
        let exact = try FastCollisionEngine(device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvh8, queryRadius: 0.015, bvhTopK: 8))
        let seeded = try FastCollisionEngine(device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvhSeededKnn, queryRadius: 0.01))
        for i in 0..<15 {
            if i == 4 { exact.reset() }
            let exactResult = exact.detect(positions: far)
            XCTAssertTrue(exactResult.ee0.isEmpty)
            XCTAssertTrue(exactResult.vtV.isEmpty)
            let seededResult = seeded.detect(positions: near)
            XCTAssertFalse(seededResult.ee0.isEmpty)
            XCTAssertFalse(seededResult.vtV.isEmpty)
        }
        XCTAssertFalse(exact.detect(positions: near).ee0.isEmpty)
        XCTAssertTrue(seeded.detect(positions: far).ee0.isEmpty)
    }

    func testSeparatedPiecesDiscoverTheirFirstContactBetweenRefreshes() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let mesh = CollisionMesh(restPositions: triangles(0.2), faces: [0, 1, 2, 3, 4, 5])
        let config = CollisionConfig(backend: .bvhSeededKnn, queryRadius: 0.01, hashStride: 0)
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
        for _ in 0..<3 {
            let distant = engine.detect(positions: triangles(0.2))
            XCTAssertTrue(distant.vtV.isEmpty)
            XCTAssertTrue(distant.ee0.isEmpty)
        }
        let close = engine.detect(positions: triangles(0.003))
        XCTAssertFalse(close.vtV.isEmpty)
        XCTAssertFalse(close.ee0.isEmpty)
    }

    func testGPUOutputLimitsOnRefreshAndPropagation() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let p = triangles(0.001)
        let mesh = CollisionMesh(restPositions: p, faces: [0, 1, 2, 3, 4, 5])
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: CollisionConfig(backend: .bvhSeededKnn))
        let positions = try XCTUnwrap(p.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count) })
        let sentinel = UInt32.max
        let pairBuffers = try (0..<4).map { _ in try XCTUnwrap(device.makeBuffer(length: 8, options: .storageModeShared)) }
        let counters = try XCTUnwrap(device.makeBuffer(length: 16, options: .storageModeShared))
        for _ in 0..<16 {
            for buffer in pairBuffers {
                buffer.contents().assumingMemoryBound(to: UInt32.self).initialize(repeating: sentinel, count: 2)
            }
            let cb = try XCTUnwrap(engine.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            XCTAssertTrue(engine.encodeDetect(encoder: enc, positions: positions, vtPairV: pairBuffers[0], vtPairF: pairBuffers[1],
                                              eePair0: pairBuffers[2], eePair1: pairBuffers[3], counters: counters,
                                              maxVtPairs: 1, maxEePairs: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            for buffer in pairBuffers {
                let words = buffer.contents().assumingMemoryBound(to: UInt32.self)
                XCTAssertNotEqual(words[0], sentinel)
                XCTAssertEqual(words[1], sentinel)
            }
        }
    }
}
