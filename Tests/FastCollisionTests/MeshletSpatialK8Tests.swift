import FastCollision
import Metal
import XCTest

final class MeshletSpatialK8Tests: XCTestCase {
    private static func makeMidEdgeCrossingScene(
        opposingZs: [Float],
        queryZ: Float = 0.0
    ) -> (positions: [Float], faces: [UInt32]) {
        // Query triangle (face 0): edge (0, 1) runs along X at y = 0, z = queryZ (length 19 mm < 2r = 20 mm).
        // Vertex 2 sits at z = queryZ - 11 mm so neither vertex 2 nor edges (0, 2), (1, 2) come within r = 10 mm
        // of the opposing triangles when opposingZs >= queryZ + 4.4 mm.
        var pos: [Float] = [
            -0.0095, 0.0, queryZ,
             0.0095, 0.0, queryZ,
             0.0000, 0.0, queryZ - 0.0110,
        ]
        var faces: [UInt32] = [0, 1, 2]
        // Each opposing triangle i contributes one crossing edge (a_i, b_i) along Y at x = 0, z = z_i;
        // its third vertex c_i sits at z_i + 11 mm so all endpoints and side edges stay > 10 mm from face 0.
        for (i, z) in opposingZs.enumerated() {
            let base = UInt32(3 + i * 3)
            pos += [
                0.0, -0.0095, z,
                0.0,  0.0095, z,
                0.0,  0.0000, z + 0.0110,
            ]
            faces += [base, base + 1, base + 2]
        }
        return (pos, faces)
    }

    private static func findEdge(_ mesh: CollisionMesh, _ a: UInt32, _ b: UInt32) -> UInt32 {
        let lo = min(a, b), hi = max(a, b)
        for ei in 0..<mesh.edgeCount {
            let u = mesh.edges[ei * 2], v = mesh.edges[ei * 2 + 1]
            if min(u, v) == lo && max(u, v) == hi { return UInt32(ei) }
        }
        fatalError("Missing edge (\(a), \(b))")
    }

    private static func pairKey(_ a: UInt32, _ b: UInt32) -> UInt64 {
        (UInt64(min(a, b)) << 32) | UInt64(max(a, b))
    }

    private static func queryPairs(in res: CollisionResult, for queryEdge: UInt32) -> Set<UInt64> {
        var out = Set<UInt64>()
        for (a, b) in zip(res.ee0, res.ee1) where a == queryEdge || b == queryEdge {
            out.insert(pairKey(a, b))
        }
        return out
    }

    func testColdUpperSlotMidEdgeCrossingsWithoutVtSeedsAndReuse() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let r: Float = 0.010
        // 8 opposing edges at 4.5, 5.0, ..., 8.0 mm (< r = 10 mm), all endpoints > 10.1 mm from face 0.
        let zs = (0..<8).map { 0.0045 + Float($0) * 0.0005 }
        let (rest, faces) = Self.makeMidEdgeCrossingScene(opposingZs: zs)
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        let eQ = Self.findEdge(mesh, 0, 1)
        let targets = (0..<8).map { i -> UInt32 in
            let base = UInt32(3 + i * 3)
            return Self.findEdge(mesh, base, base + 1)
        }
        for t in targets { XCTAssertLessThan(eQ, t) }

        let expected4 = Set(targets.prefix(4).map { Self.pairKey(eQ, $0) })
        let expected8 = Set(targets.map { Self.pairKey(eQ, $0) })

        // Confirm zero VT seeds touch face 0 (vertices 0..2 or face 0) using exact BVH8 at K=8.
        let bvh = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvh8, queryRadius: r, bvhStride: 1, bvhTopK: 8, stTopK: 8)
        )
        let exact = bvh.detect(positions: rest, queryRadius: r)
        let face0Vt = zip(exact.vtV, exact.vtF).filter { $0.0 < 3 || $0.1 == 0 }
        XCTAssertTrue(face0Vt.isEmpty, "Face 0 must have zero VT seeds in either direction")
        XCTAssertEqual(Self.queryPairs(in: exact, for: eQ), expected8)

        // VT-seeded Meshlet at K=8 (both fast and high-recall) finds 0 of the 8 mid-edge crossings.
        for high in [false, true] {
            let ordinary = try FastCollisionEngine(
                device: device, mesh: mesh,
                config: CollisionConfig(backend: .meshletKnn, queryRadius: r, meshletHighRecall: high,
                                        meshletSpatialDiscovery: false, stTopK: 8)
            )
            let res = ordinary.detect(positions: rest, queryRadius: r)
            XCTAssertTrue(Self.queryPairs(in: res, for: eQ).isEmpty, "highRecall=\(high)")
        }

        // Spatial K=4 finds only the nearest 4 crossings.
        let spatialK4 = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .meshletKnn, queryRadius: r, meshletSpatialDiscovery: true, stTopK: 4)
        )
        XCTAssertEqual(Self.queryPairs(in: spatialK4.detect(positions: rest, queryRadius: r), for: eQ), expected4)

        // Spatial K=8 finds all 8 on step 0 discovery, preserves all 8 across sub-CFL reuse steps 1..3
        // (< 0.125r relative displacement), and re-verifies all 8 across a relative-motion discovery refresh.
        let spatialK8 = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .meshletKnn, queryRadius: r, meshletSpatialDiscovery: true, stTopK: 8)
        )
        let shifts: [Float] = [0.0, 0.0002, 0.0004, 0.0006, 0.0020]
        for (step, dx) in shifts.enumerated() {
            var pos = rest
            for v in 3..<mesh.vertexCount { pos[v * 3] += dx }
            let res = spatialK8.detect(positions: pos, queryRadius: r)
            XCTAssertEqual(Self.queryPairs(in: res, for: eQ), expected8, "Spatial K=8 step \(step)")
        }
    }

    func testSlowOpposingClosingFoldRefreshAtK8() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let r: Float = 0.0075
        // Lower wing: 1 triangle (3 edges). Upper wing: 3-triangle pentagon fan from vertex 3 (7 edges).
        // Every pair on the pentagon shares hub vertex 3 in its 1-ring at >= 2.8mm > 2.4mm crease guard,
        // giving zero intra-wing contacts while giving each lower edge 7 (> 4, <= 8) exact opposing edges.
        let faces: [UInt32] = [
            0, 1, 2,
            3, 5, 4,
            3, 6, 5,
            3, 7, 6,
        ]
        let pentagonXY: [(Float, Float)] = (0..<5).map { k in
            let angle = Float(k) * (2.0 * .pi / 5.0)
            return (0.0040 * cos(angle), 0.0040 * sin(angle))
        }
        func pose(gapFactor: Float) -> [Float] {
            let z = 0.5 * gapFactor * r
            var p: [Float] = [
                -0.0030, -0.0020, -z,
                 0.0030, -0.0020, -z,
                 0.0000,  0.0032, -z,
            ]
            for (x, y) in pentagonXY {
                p += [x, y, z]
            }
            return p
        }

        // Steps 0..3 at gap 1.04r (empty caches). Step 4 -> 0.60r (0.22r/wing < 0.45r, 0.44r >= 0.125r relative).
        // Step 5 -> 0.16r (0.44r cumulative/wing < 0.45r; critical < 0.5r).
        let gaps: [Float] = [1.04, 1.04, 1.04, 1.04, 0.60, 0.16]
        let mesh = CollisionMesh(restPositions: pose(gapFactor: 1.04), faces: faces)

        let bvhK8 = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvh8, queryRadius: r, bvhStride: 1, bvhTopK: 8, stTopK: 8)
        )
        let nonSpatialK8 = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .meshletKnn, queryRadius: r, meshletHighRecall: true,
                                    meshletSpatialDiscovery: false, stTopK: 8)
        )
        let spatialK4 = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .meshletKnn, queryRadius: r, meshletSpatialDiscovery: true, stTopK: 4)
        )
        let spatialK8 = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .meshletKnn, queryRadius: r, meshletSpatialDiscovery: true, stTopK: 8)
        )

        // VT IDs are ordered (vertex, face), even when their index ranges overlap.
        func vtKeys(_ result: CollisionResult) -> Set<UInt64> {
            Set(zip(result.vtV, result.vtF).map { UInt64($0) << 32 | UInt64($1) })
        }
        for (step, gap) in gaps.enumerated() {
            let p = pose(gapFactor: gap)
            let exact = bvhK8.detect(positions: p, queryRadius: r)
            let ord = nonSpatialK8.detect(positions: p, queryRadius: r)
            let sp4 = spatialK4.detect(positions: p, queryRadius: r)
            let sp8 = spatialK8.detect(positions: p, queryRadius: r)

            let exactVt = vtKeys(exact)
            let exactEe = Set(zip(exact.ee0, exact.ee1).map { Self.pairKey($0, $1) })
            let sp8Vt = vtKeys(sp8)
            let sp8Ee = Set(zip(sp8.ee0, sp8.ee1).map { Self.pairKey($0, $1) })

            if step < 4 {
                XCTAssertTrue(exactVt.isEmpty && exactEe.isEmpty, "step \(step)")
                XCTAssertTrue(ord.vtV.isEmpty && ord.ee0.isEmpty, "step \(step)")
                XCTAssertTrue(sp8Vt.isEmpty && sp8Ee.isEmpty, "step \(step)")
            } else {
                // Regular high accumulates 0.44r, then 0.88r of relative travel.
                // Only the second step refreshes VT. Reuse EE must see its new slots.
                if step == 4 {
                    XCTAssertTrue(ord.vtV.isEmpty && ord.ee0.isEmpty)
                } else {
                    XCTAssertEqual(ord.vtV.count, 14)
                    XCTAssertEqual(ord.ee0.count, 21)
                    XCTAssertEqual(vtKeys(ord), exactVt)
                    XCTAssertEqual(Set(zip(ord.ee0, ord.ee1).map { Self.pairKey($0, $1) }), exactEe)
                }
                XCTAssertGreaterThan(sp8.ee0.count, sp4.ee0.count, "K=8 must emit upper-slot EE pairs beyond K=4 at step \(step)")
                XCTAssertEqual(sp8Vt, exactVt, "Spatial K=8 VT must match exact Top-8 at step \(step)")
                XCTAssertEqual(sp8Ee, exactEe, "Spatial K=8 EE must match exact Top-8 at step \(step)")
            }
        }
    }

    func testModeSwitchingBodyFilterAndNonFiniteUpperSlotEdgesAtK8() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let r: Float = 0.010

        // 1) Body filter (.all, .selfOnly, .externalOnly) with 12 opposing edges (6 same-body, 6 cross-body),
        // exercising upper slots 4..5 under each filter and slots 0..7 under .all.
        do {
            let zs12 = (0..<12).map { 0.0044 + Float($0) * 0.0004 } // 4.4 .. 8.8 mm (< 10 mm)
            let (rest12, faces12) = Self.makeMidEdgeCrossingScene(opposingZs: zs12)
            let mesh12 = CollisionMesh(restPositions: rest12, faces: faces12)
            let eQ = Self.findEdge(mesh12, 0, 1)
            let targets12 = (0..<12).map { i -> UInt32 in
                let base = UInt32(3 + i * 3)
                return Self.findEdge(mesh12, base, base + 1)
            }
            var bodyIds = [UInt32](repeating: 0, count: mesh12.vertexCount)
            for i in 0..<12 where (i & 1) == 1 {
                let base = 3 + i * 3
                bodyIds[base] = 1; bodyIds[base + 1] = 1; bodyIds[base + 2] = 1
            }

            let expectedAll = Set(targets12.prefix(8).map { Self.pairKey(eQ, $0) })
            let expectedSelf = Set((0..<12).filter { ($0 & 1) == 0 }.map { Self.pairKey(eQ, targets12[$0]) })
            let expectedExt = Set((0..<12).filter { ($0 & 1) == 1 }.map { Self.pairKey(eQ, targets12[$0]) })
            XCTAssertEqual(expectedSelf.count, 6)
            XCTAssertEqual(expectedExt.count, 6)

            for (filter, expected) in [
                (CollisionBodyFilter.all, expectedAll),
                (.selfOnly, expectedSelf),
                (.externalOnly, expectedExt),
            ] {
                let eng = try FastCollisionEngine(
                    device: device, mesh: mesh12,
                    config: CollisionConfig(backend: .meshletKnn, queryRadius: r, meshletSpatialDiscovery: true,
                                            stTopK: 8, bodyFilter: filter),
                    bodyIds: filter == .all ? nil : bodyIds
                )
                // Step 0 (discovery) and step 1 (sub-CFL reuse)
                for step in 0..<2 {
                    var pos = rest12
                    let dx = Float(step) * 0.0002
                    for v in 3..<mesh12.vertexCount { pos[v * 3] += dx }
                    let got = Self.queryPairs(in: eng.detect(positions: pos, queryRadius: r), for: eQ)
                    XCTAssertEqual(got, expected, "filter=\(filter), step=\(step)")
                }
            }
        }

        // 2) Toggling meshletSpatialDiscovery (false <-> true), K=4 <-> K=8 coexistence, reset, and
        // non-finite (.nan / .infinity) coordinates on cached upper-slot (4..7) edges and on query edge eQ.
        let zs8 = (0..<8).map { 0.0045 + Float($0) * 0.0005 }
        let (rest8, faces8) = Self.makeMidEdgeCrossingScene(opposingZs: zs8)
        let mesh8 = CollisionMesh(restPositions: rest8, faces: faces8)
        let eQ = Self.findEdge(mesh8, 0, 1)
        let targets8 = (0..<8).map { i -> UInt32 in
            let base = UInt32(3 + i * 3)
            return Self.findEdge(mesh8, base, base + 1)
        }
        let expected4 = Set(targets8.prefix(4).map { Self.pairKey(eQ, $0) })
        let expected8 = Set(targets8.map { Self.pairKey(eQ, $0) })

        let engK4 = try FastCollisionEngine(
            device: device, mesh: mesh8,
            config: CollisionConfig(backend: .meshletKnn, queryRadius: r, meshletHighRecall: true,
                                    meshletSpatialDiscovery: true, stTopK: 4)
        )
        let engK8 = try FastCollisionEngine(
            device: device, mesh: mesh8,
            config: CollisionConfig(backend: .meshletKnn, queryRadius: r, meshletHighRecall: true,
                                    meshletSpatialDiscovery: false, stTopK: 8)
        )

        for _ in 0..<2 {
            engK8.config.meshletSpatialDiscovery = false
            XCTAssertTrue(Self.queryPairs(in: engK8.detect(positions: rest8, queryRadius: r), for: eQ).isEmpty)
            XCTAssertEqual(Self.queryPairs(in: engK4.detect(positions: rest8, queryRadius: r), for: eQ), expected4)
            engK8.config.meshletSpatialDiscovery = true
            XCTAssertEqual(Self.queryPairs(in: engK8.detect(positions: rest8, queryRadius: r), for: eQ), expected8)
        }

        for bad: Float in [.nan, .infinity] {
            engK8.reset()
            // Step 0 caches targets8[0..3] in lower slots and targets8[4..7] in upper slots.
            XCTAssertEqual(Self.queryPairs(in: engK8.detect(positions: rest8, queryRadius: r), for: eQ), expected8)

            // Step 1: poison upper-slot cached edges i = 4 (slot 4 / oldHi.x) and i = 6 (slot 6 / oldHi.z).
            var poisonedUpper = rest8
            poisonedUpper[(3 + 4 * 3) * 3] = bad
            poisonedUpper[(3 + 6 * 3 + 1) * 3 + 1] = bad
            let expectedRemaining6 = Set([0, 1, 2, 3, 5, 7].map { Self.pairKey(eQ, targets8[$0]) })
            let resUpper = engK8.detect(positions: poisonedUpper, queryRadius: r)
            XCTAssertEqual(Self.queryPairs(in: resUpper, for: eQ), expectedRemaining6, "bad=\(bad) on upper slots")

            // Step 2: restore finite positions -> all 8 pairs recover cleanly.
            XCTAssertEqual(Self.queryPairs(in: engK8.detect(positions: rest8, queryRadius: r), for: eQ), expected8)

            // Step 3: poison query edge eQ itself while all 8 winners are cached -> 0 pairs for eQ,
            // clearing both winners[re * 2] and winners[re * 2 + 1].
            var poisonedQuery = rest8
            poisonedQuery[0] = bad
            XCTAssertTrue(Self.queryPairs(in: engK8.detect(positions: poisonedQuery, queryRadius: r), for: eQ).isEmpty)

            // Step 4: restore finite query edge -> all 8 pairs recover cleanly.
            XCTAssertEqual(Self.queryPairs(in: engK8.detect(positions: rest8, queryRadius: r), for: eQ), expected8)
        }
    }
}
