import FastCollision
import Metal
import XCTest

final class MeshletKnnTests: XCTestCase {
    func testNearParallelEdgeEdgeContactIsDetectedAccurately() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Two almost-parallel unit-length edges separated by 2mm in Z, with a 1e-3 rad tilt.
        // Without a cross-product fallback for small denom = a*e - b*b, float32 cancellation
        // shifts s toward an endpoint and inflates the reported edge-edge distance past r.
        let eps: Float = 1.0e-3
        let sep: Float = 0.002
        let positions: [Float] = [
            0.0, 0.0, 0.0,     1.0, 0.0, 0.0,     0.5, -0.5, 0.0,
            0.0, -eps, sep,    1.0,  eps, sep,    0.5,  0.5, sep,
        ]
        let faces: [UInt32] = [0, 1, 2, 3, 4, 5]
        let mesh = CollisionMesh(restPositions: positions, faces: faces)

        func edgeId(_ a: UInt32, _ b: UInt32) -> UInt32 {
            let lo = min(a, b), hi = max(a, b)
            for ei in 0..<mesh.edgeCount {
                let u = mesh.edges[ei * 2], v = mesh.edges[ei * 2 + 1]
                if min(u, v) == lo && max(u, v) == hi { return UInt32(ei) }
            }
            fatalError("Missing edge (\(a), \(b))")
        }
        let eA = edgeId(0, 1)
        let eB = edgeId(3, 4)
        let expectedLo = min(eA, eB), expectedHi = max(eA, eB)

        let config = CollisionConfig(backend: .meshletKnn, queryRadius: 0.005, maxVtPairs: 128, maxEePairs: 128)
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
        for _ in 0..<3 {
            let res = engine.detect(positions: positions)
            let found = zip(res.ee0, res.ee1).contains { $0 == expectedLo && $1 == expectedHi }
            XCTAssertTrue(found, "Expected near-parallel EE contact (\(expectedLo), \(expectedHi))")
        }
    }

    func testFarFromOriginEdgeEdgeMatchesOriginDetection() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Two crossing triangles separated by 2mm, translated far from the origin (+2048m).
        // Relative difference fma(d1, s, p1 - p2) - d2 * t avoids catastrophic cancellation.
        let base: [Float] = [
            0.000, 0.000, 0.000,   0.040, 0.000, 0.000,   0.000, 0.040, 0.000,
            0.005, 0.005, 0.002,   0.045, 0.005, 0.002,   0.005, 0.045, 0.002,
        ]
        let offset: Float = 2048.0
        let shifted = base.map { $0 + offset }
        let faces: [UInt32] = [0, 1, 2, 3, 4, 5]

        func run(_ pos: [Float]) throws -> [UInt64] {
            let mesh = CollisionMesh(restPositions: pos, faces: faces)
            let config = CollisionConfig(backend: .meshletKnn, queryRadius: 0.005, maxVtPairs: 128, maxEePairs: 128)
            let res = try FastCollisionEngine(device: device, mesh: mesh, config: config).detect(positions: pos)
            return zip(res.ee0, res.ee1).map { (UInt64($0) << 32) | UInt64($1) }.sorted()
        }

        let atOrigin = try run(base)
        let atFar = try run(shifted)
        XCTAssertFalse(atOrigin.isEmpty)
        XCTAssertEqual(atFar, atOrigin)
    }

    func testSharpOneRingCreaseEdgeEdgeDetection() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Two triangles sharing an interior spine (0-1) folded nearly 180 deg so opposite
        // 1-ring boundary edges (2-4) and (3-5) come within 1.5mm (< 2.4mm crease guard)
        // without sharing a vertex.
        let rest: [Float] = [
            0.000, 0.000, 0.000,   0.000, 0.020, 0.000,  // 0, 1: spine
           -0.015, 0.000, 0.000,   0.015, 0.000, 0.000,  // 2, 3: left/right bottom
           -0.015, 0.020, 0.000,   0.015, 0.020, 0.000,  // 4, 5: left/right top
        ]
        let faces: [UInt32] = [
            0, 1, 2,  1, 4, 2,  // left wing
            0, 3, 1,  1, 3, 5,  // right wing
        ]
        // Fold both wings upward until vertices (2,4) and (3,5) are 1.5mm apart in X.
        let folded: [Float] = [
            0.000,    0.000, 0.000,   0.000,    0.020, 0.000,
           -0.00075,  0.000, 0.015,   0.00075,  0.000, 0.015,
           -0.00075,  0.020, 0.015,   0.00075,  0.020, 0.015,
        ]
        let mesh = CollisionMesh(restPositions: rest, faces: faces)

        func edgeId(_ a: UInt32, _ b: UInt32) -> UInt32 {
            let lo = min(a, b), hi = max(a, b)
            for ei in 0..<mesh.edgeCount {
                let u = mesh.edges[ei * 2], v = mesh.edges[ei * 2 + 1]
                if min(u, v) == lo && max(u, v) == hi { return UInt32(ei) }
            }
            fatalError("Missing edge (\(a), \(b))")
        }
        let eLeft = edgeId(2, 4), eRight = edgeId(3, 5)
        let expLo = min(eLeft, eRight), expHi = max(eLeft, eRight)

        let config = CollisionConfig(backend: .meshletKnn, queryRadius: 0.0075, maxVtPairs: 128, maxEePairs: 128, meshletHighRecall: true)
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
        let res = engine.detect(positions: folded)
        for (a, b) in zip(res.ee0, res.ee1) {
            XCTAssertLessThan(a, b, "EE pairs must be canonical (a < b)")
            let a0 = mesh.edges[Int(a) * 2], a1 = mesh.edges[Int(a) * 2 + 1]
            let b0 = mesh.edges[Int(b) * 2], b1 = mesh.edges[Int(b) * 2 + 1]
            XCTAssertTrue(a0 != b0 && a0 != b1 && a1 != b0 && a1 != b1, "EE pairs must not share a vertex")
        }
        XCTAssertTrue(zip(res.ee0, res.ee1).contains { $0 == expLo && $1 == expHi },
                      "Expected 1-ring sharp crease EE pair (\(expLo), \(expHi))")

        // Verify toggling meshletHighRecall at runtime rebuilds cleanly and keeps valid output.
        engine.config.meshletHighRecall = false
        let fastRes = engine.detect(positions: folded)
        for (a, b) in zip(fastRes.ee0, fastRes.ee1) {
            XCTAssertLessThan(a, b)
        }
        engine.config.meshletHighRecall = true
        let highRes = engine.detect(positions: folded)
        XCTAssertTrue(zip(highRes.ee0, highRes.ee1).contains { $0 == expLo && $1 == expHi })
    }

    func testApproachingSheetsNeverTunnelThroughReuseWindow() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Two initially separated triangles (> r, empty cache on step 0) approaching symmetrically
        // at 0.20r/step each (0.40r/step relative closing). By step 3 gap is 0.20r (< 0.5r) while
        // cumulative per-vertex displacement is 0.60r: must trigger CFL discovery before tunneling.
        let qR: Float = 0.01
        func makeFrame(gap: Float) -> [Float] {
            let h = 0.5 * gap
            return [
                -0.02, -h, -0.02,   0.02, -h, -0.02,   0.0, -h, 0.02,
                -0.02,  h, -0.02,   0.02,  h, -0.02,   0.0,  h, 0.02,
            ]
        }
        let faces: [UInt32] = [0, 1, 2, 3, 4, 5]
        let mesh = CollisionMesh(restPositions: makeFrame(gap: 1.4 * qR), faces: faces)
        let config = CollisionConfig(backend: .meshletKnn, queryRadius: qR, maxVtPairs: 128, maxEePairs: 128)
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)

        let gaps: [Float] = [1.4 * qR, 1.0 * qR, 0.6 * qR, 0.2 * qR]
        var lastRes: CollisionResult?
        for g in gaps {
            lastRes = engine.detect(positions: makeFrame(gap: g), queryRadius: qR)
        }
        XCTAssertGreaterThan(lastRes?.vtV.count ?? 0, 0, "Expected VT contacts before approaching sheets cross")
        XCTAssertGreaterThan(lastRes?.ee0.count ?? 0, 0, "Expected EE contacts before approaching sheets cross")
    }

    func testBackendSwitchResetsMeshletTemporalState() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let qR: Float = 0.01
        let farPos: [Float] = [
            -0.02, -0.01, -0.02,   0.02, -0.01, -0.02,   0.0, -0.01, 0.02,
            -0.02,  0.01, -0.02,   0.02,  0.01, -0.02,   0.0,  0.01, 0.02,
        ]
        let nearPos: [Float] = [
            -0.02, -0.001, -0.02,  0.02, -0.001, -0.02,  0.0, -0.001, 0.02,
            -0.02,  0.001, -0.02,  0.02,  0.001, -0.02,  0.0,  0.001, 0.02,
        ]
        let faces: [UInt32] = [0, 1, 2, 3, 4, 5]
        let mesh = CollisionMesh(restPositions: farPos, faces: faces)
        let engine = try FastCollisionEngine(device: device, mesh: mesh,
                                             config: CollisionConfig(backend: .meshletKnn, queryRadius: qR, maxVtPairs: 128, maxEePairs: 128))
        _ = engine.detect(positions: farPos, queryRadius: qR)
        engine.config.backend = .stKnn
        _ = engine.detect(positions: nearPos, queryRadius: qR)
        engine.config.backend = .meshletKnn
        let res = engine.detect(positions: nearPos, queryRadius: qR)
        XCTAssertGreaterThan(res.vtV.count, 0, "Switching back to meshlet-knn must reset stale temporal state")
        XCTAssertGreaterThan(res.ee0.count, 0, "Switching back to meshlet-knn must reset stale temporal state")
    }

    func testK8UpperSlotVtSeedsEeDiscoveryAndReuse() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Query edge eQ (low edge ID) has 4 closer blocker triangles (faces 0..3 at z = 2..5mm < r = 10mm)
        // whose edge IDs are all < eQ, filling VT slots 0..3 of eQ's endpoints without seeding (eQ, eTarget).
        // A 5th triangle (face 5 at z = 6.5mm < r) carries opposing crossing edge eTarget > eQ and lands in
        // VT slot 4, while eTarget's own endpoints are > r from face 4 so reverse scatter cannot mask eQ.
        let qR: Float = 0.010
        let rest: [Float] = [
            // Faces 0..3: 4 closer triangles at z = 2, 3, 4, 5 mm (edges 0..11)
            -0.0060, -0.0060, 0.0020,   0.0060, -0.0060, 0.0020,   0.0000,  0.0080, 0.0020,
            -0.0060, -0.0060, 0.0030,   0.0060, -0.0060, 0.0030,   0.0000,  0.0080, 0.0030,
            -0.0060, -0.0060, 0.0040,   0.0060, -0.0060, 0.0040,   0.0000,  0.0080, 0.0040,
            -0.0060, -0.0060, 0.0050,   0.0060, -0.0060, 0.0050,   0.0000,  0.0080, 0.0050,
            // Face 4: query triangle carrying eQ = (12, 13) along Y at z = 0 (edges 12..14)
             0.0000, -0.0030, 0.0000,   0.0000,  0.0030, 0.0000,   0.0000,  0.0000, -0.0080,
            // Face 5: 5th triangle carrying opposing crossing edge eTarget = (15, 16) at z = 6.5 mm (edges 15..17)
            -0.0085,  0.0000, 0.0065,   0.0085,  0.0000, 0.0065,   0.0000,  0.0080,  0.0135,
        ]
        let faces: [UInt32] = [
             0,  1,  2,
             3,  4,  5,
             6,  7,  8,
             9, 10, 11,
            12, 13, 14,
            15, 16, 17,
        ]
        let mesh = CollisionMesh(restPositions: rest, faces: faces)

        func edgeId(_ a: UInt32, _ b: UInt32) -> UInt32 {
            let lo = min(a, b), hi = max(a, b)
            for ei in 0..<mesh.edgeCount {
                let u = mesh.edges[ei * 2], v = mesh.edges[ei * 2 + 1]
                if min(u, v) == lo && max(u, v) == hi { return UInt32(ei) }
            }
            fatalError("Missing edge (\(a), \(b))")
        }
        let eQ = edgeId(12, 13)
        let eTarget = edgeId(15, 16)
        XCTAssertLessThan(eQ, eTarget)
        for blockerFace in 0..<4 {
            for k in 0..<3 {
                XCTAssertLessThanOrEqual(mesh.faceEdges[blockerFace * 3 + k], eQ)
            }
        }

        // At K=4, slots 0..3 hold only faces 0..3 (edges <= eQ), so (eQ, eTarget) cannot be seeded.
        let k4Engine = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .meshletKnn, queryRadius: qR, maxVtPairs: 256, maxEePairs: 256, stTopK: 4)
        )
        let k4Res = k4Engine.detect(positions: rest, queryRadius: qR)
        XCTAssertFalse(zip(k4Res.ee0, k4Res.ee1).contains { $0 == eQ && $1 == eTarget })

        for highRecall in [false, true] {
            let config = CollisionConfig(
                backend: .meshletKnn,
                queryRadius: qR,
                maxVtPairs: 256,
                maxEePairs: 256,
                meshletHighRecall: highRecall,
                stTopK: 8
            )
            let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
            for step in 0..<4 {
                var pos = rest
                // Sub-CFL rigid shift of face 5 (< 0.45 * qR) so steps 1..3 stay on the reuse path.
                let dx = Float(step) * 0.0004
                for v in 15...17 {
                    pos[v * 3] += dx
                }
                let res = engine.detect(positions: pos, queryRadius: qR)
                let found = zip(res.ee0, res.ee1).contains { $0 == eQ && $1 == eTarget }
                XCTAssertTrue(found, "Expected K=8 upper-slot VT->EE pair (\(eQ), \(eTarget)) at step \(step), highRecall=\(highRecall)")
            }
        }
    }
}
