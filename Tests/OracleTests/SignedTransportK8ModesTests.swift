import Metal
import XCTest
@testable import FastCollision
@testable import fcd_bench

final class SignedTransportK8ModesTests: XCTestCase {
    private func device() throws -> MTLDevice {
        guard let d = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        return d
    }

    private func verifyExact(_ r: CollisionResult, _ mesh: CollisionMesh, _ pos: [Float],
                             _ radius: Float, topK: Int,
                             file: StaticString = #filePath, line: UInt = #line) {
        let oracle = ExactCpuOracle.evaluate(mesh: mesh, pos: pos, queryRadius: radius, topK: topK)
        func checkChannel(_ a: [UInt32], _ b: [UInt32], _ groups: [TieGroup], _ name: String) {
            XCTAssertEqual(a.count, b.count, name, file: file, line: line)
            let labels = Set(zip(a, b).map { ExactCpuOracle.packKey($0.0, $0.1) })
            XCTAssertEqual(labels.count, a.count, "\(name): duplicate result", file: file, line: line)
            XCTAssertEqual(labels.count, groups.reduce(0) { $0 + $1.slots }, "\(name): count mismatch", file: file, line: line)
            let absent = groups.filter { g in g.members.filter { labels.contains($0) }.count < g.slots }
            XCTAssertTrue(absent.isEmpty, "\(name): \(absent.count) missed groups", file: file, line: line)
        }
        checkChannel(r.vtV, r.vtF, oracle.vtTopKGroups, "VT K=\(topK)")
        checkChannel(r.ee0, r.ee1, oracle.eeTopKGroups, "EE K=\(topK)")
        XCTAssertTrue(zip(r.ee0, r.ee1).allSatisfy { $0.0 < $0.1 }, "EE canonical order", file: file, line: line)
    }

    private func verifyBodyFilter(_ r: CollisionResult, _ mesh: CollisionMesh, _ bodies: [UInt32],
                                  externalOnly: Bool, file: StaticString = #filePath, line: UInt = #line) {
        for (v, f) in zip(r.vtV, r.vtF) {
            let fv0 = mesh.faces[Int(f) * 3]
            let diff = bodies[Int(v)] != bodies[Int(fv0)]
            XCTAssertEqual(diff, externalOnly, "VT body filter mismatch", file: file, line: line)
        }
        for (e0, e1) in zip(r.ee0, r.ee1) {
            XCTAssertLessThan(e0, e1, "EE canonical order", file: file, line: line)
            let a = mesh.edges[Int(e0) * 2], c = mesh.edges[Int(e1) * 2]
            let diff = bodies[Int(a)] != bodies[Int(c)]
            XCTAssertEqual(diff, externalOnly, "EE body filter mismatch", file: file, line: line)
        }
    }

    private func makeStackedMesh(heights: [Float]) -> (CollisionMesh, [Float], [UInt32]) {
        var pos: [Float] = [0, 0, 0, 0.02, 0, 0, 0, 0.02, 0]
        var faces: [UInt32] = [0, 1, 2]
        var bodies: [UInt32] = [0, 0, 0]
        for (s, z) in heights.enumerated() {
            let base = UInt32(pos.count / 3)
            let dx = 0.0001 * Float(s % 3)
            pos += [-0.005 + dx, -0.005, z, 0.025 + dx, -0.005, z, -0.005 + dx, 0.025, z]
            faces += [base, base + 1, base + 2]
            let b = UInt32((s % 2) + 1)
            bodies += [b, b, b]
        }
        return (CollisionMesh(restPositions: pos, faces: faces), pos, bodies)
    }

    func testNearlyCollinearSeparatedEdgesK4AndK8() throws {
        let d = try device()
        // Regression from #278: coplanar nearly-parallel edges 5.22227 mm apart.
        let positions: [Float] = [
             0.0013, -0.026041936, 0, 0, -0.02377742, 0, 0.0018, -0.026141936, 0,
            -0.0026, -0.019248387, 0, -0.0039, -0.01698387, 0, -0.0011, -0.019348387, 0
        ]
        let mesh = CollisionMesh(restPositions: positions, faces: [0, 1, 2, 3, 4, 5])
        for k in [4, 8] {
            let configs = [
                CollisionConfig(backend: .signedTransport, stTopK: k, signedTransportReuse: false, signedTransportTopK: k),
                CollisionConfig(backend: .signedTransport, stTopK: k, signedTransportReuse: true, signedTransportTopK: k),
                CollisionConfig(backend: .stKnn, hashStride: 1, stTopK: k, stDiscovery: .signedTransportExact),
            ]
            for cfg in configs {
                let det = try FastCollisionEngine(device: d, mesh: mesh, config: cfg)
                for radius: Float in [0.005, 0.0053, 0.005] {
                    let r = det.detect(positions: positions, queryRadius: radius)
                    verifyExact(r, mesh, positions, radius, topK: k)
                    let found = zip(r.ee0, r.ee1).contains { $0 == 0 && $1 == 3 }
                    XCTAssertEqual(found, radius > 0.00522)
                }
            }
        }
    }

    func testStandaloneAndExactK4K8TiesAndBoundaries() throws {
        let d = try device()
        let cases: [(String, [Float], Float)] = [
            ("fewer_than_k", [0.002, 0.004], 0.01),
            ("exact_k4", [0.001, 0.002, 0.003, 0.004], 0.01),
            ("exact_k8", [0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008], 0.01),
            ("more_than_k8", [0.001, 0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.005, 0.0055, 0.006, 0.0065], 0.01),
            ("ties_4_5_and_8_9", Array(repeating: 0.003, count: 12), 0.01),
            ("radius_boundary", [0.001, 0.002, 0.004, 0.007999, 0.008, 0.008001, 0.003, 0.005, 0.006, 0.007], 0.008),
        ]
        for (name, heights, radius) in cases {
            let (mesh, pos, bodies) = makeStackedMesh(heights: heights)
            for k in [4, 8] {
                let standaloneCold = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(
                    backend: .signedTransport, queryRadius: radius, stTopK: k, signedTransportReuse: false, signedTransportTopK: k))
                let standaloneReuse = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(
                    backend: .signedTransport, queryRadius: radius, stTopK: k, signedTransportReuse: true, signedTransportTopK: k))
                let stExact = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(
                    backend: .stKnn, queryRadius: radius, hashStride: 1, stTopK: k, stDiscovery: .signedTransportExact))

                // Run two poses (rest, then slightly shifted, then back to rest) to exercise warm history/seeds.
                var shifted = pos
                for i in 3..<(pos.count / 3) { shifted[3 * i + 2] += 0.0005 }
                for pose in [pos, shifted, pos] {
                    let rCold = standaloneCold.detect(positions: pose, queryRadius: radius)
                    let rReuse = standaloneReuse.detect(positions: pose, queryRadius: radius)
                    let rExact = stExact.detect(positions: pose, queryRadius: radius)
                    verifyExact(rCold, mesh, pose, radius, topK: k)
                    verifyExact(rReuse, mesh, pose, radius, topK: k)
                    verifyExact(rExact, mesh, pose, radius, topK: k)

                    // Deterministic tie-breaking: exact same VT and EE pair sets across Cold, Reuse, and STNC Exact!
                    let vtCold = Set(zip(rCold.vtV, rCold.vtF).map { ExactCpuOracle.packKey($0.0, $0.1) })
                    let vtReuse = Set(zip(rReuse.vtV, rReuse.vtF).map { ExactCpuOracle.packKey($0.0, $0.1) })
                    let vtExact = Set(zip(rExact.vtV, rExact.vtF).map { ExactCpuOracle.packKey($0.0, $0.1) })
                    XCTAssertEqual(vtCold, vtReuse, "\(name) K=\(k) cold vs reuse VT")
                    XCTAssertEqual(vtCold, vtExact, "\(name) K=\(k) cold vs exact VT")
                }

                // Also verify split self/external filters on the same mesh.
                let split = try SplitCollisionEngine(
                    device: d, mesh: mesh, bodyIds: bodies,
                    selfSearch: SplitSearchConfig(backend: .signedTransport, topK: k, queryRadius: radius),
                    externalSearch: SplitSearchConfig(backend: .stKnn, topK: k, queryRadius: radius,
                                                      hashStride: 1, stDiscovery: .signedTransportExact)
                )
                let (selfRes, extRes) = split.detect(positions: pos)
                verifyBodyFilter(selfRes!, mesh, bodies, externalOnly: false)
                verifyBodyFilter(extRes!, mesh, bodies, externalOnly: true)
            }
        }
    }

    func testEdgeOnlyMeshK4AndK8() throws {
        let d = try device()
        var pos: [Float] = [0, 0, 0, 0.02, 0, 0]
        var edges: [UInt32] = [0, 1]
        for i in 1...11 {
            let base = UInt32(pos.count / 3)
            let z = Float(i) * 0.001
            pos += [0.01, -0.01, z, 0.01, 0.01, z]
            edges += [base, base + 1]
        }
        let mesh = CollisionMesh(restPositions: pos, faces: [], edges: edges)
        for k in [4, 8] {
            let det = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(
                backend: .signedTransport, queryRadius: 0.015, stTopK: k, signedTransportReuse: true, signedTransportTopK: k))
            for _ in 0..<2 {
                let r = det.detect(positions: pos, queryRadius: 0.015)
                XCTAssertTrue(r.vtV.isEmpty)
                verifyExact(r, mesh, pos, 0.015, topK: k)
                let e0Hits = zip(r.ee0, r.ee1).filter { $0.0 == 0 }.count
                XCTAssertEqual(e0Hits, k)
            }
        }
    }

    func testFastK8IsolatedOwnerGetsAllEightTargetsOnFirstRefresh() throws {
        let d = try device()
        // Issue #280 requirement:
        // "Do not funnel K8 through four reverse-hint slots. Test an isolated owner with
        // eight valid targets on its FIRST refresh."
        let heights: [Float] = [0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008]
        let (mesh, pos, _) = makeStackedMesh(heights: heights)
        let det = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(
            backend: .stKnn, queryRadius: 0.01, hashStride: 6, stTopK: 8, stDiscovery: .signedTransport))
        // First pose (step 0 = first refresh): vertex 0 must immediately receive all 8 targets!
        let r0 = det.detect(positions: pos, queryRadius: 0.01)
        let v0Targets = Set(zip(r0.vtV, r0.vtF).filter { $0.0 == 0 }.map { $0.1 })
        XCTAssertEqual(v0Targets, Set(UInt32(1)...UInt32(8)), "Isolated K8 owner must get all 8 targets on first refresh")

        // Also check EE on first refresh: edge 0 (between v0 and v1) should get 8 distinct targets.
        let e0Targets = Set(zip(r0.ee0, r0.ee1).filter { $0.0 == 0 }.map { $0.1 })
        XCTAssertEqual(e0Targets.count, 8, "Isolated K8 edge owner must get 8 targets on first refresh")

        // Quiet step (step 1, no motion): should retain all 8 targets via STNC cache.
        let r1 = det.detect(positions: pos, queryRadius: 0.01)
        let v0Quiet = Set(zip(r1.vtV, r1.vtF).filter { $0.0 == 0 }.map { $0.1 })
        XCTAssertEqual(v0Quiet, Set(UInt32(1)...UInt32(8)))

        // Reset + first refresh again: must immediately return all 8 targets.
        det.reset()
        let r2 = det.detect(positions: pos, queryRadius: 0.01)
        let v0AfterReset = Set(zip(r2.vtV, r2.vtF).filter { $0.0 == 0 }.map { $0.1 })
        XCTAssertEqual(v0AfterReset, Set(UInt32(1)...UInt32(8)))
    }

    func testStExactMatchesOracleOnClothMotionAndReset() throws {
        let d = try device()
        let (rest, faces) = makeTwoLayerCloth(gridN: 10, size: 0.10, gap: 0.0035)
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        for k in [4, 8] {
            let det = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(
                backend: .stKnn, queryRadius: 0.0075, hashStride: 1, stTopK: k, stDiscovery: .signedTransportExact))
            for step in 0..<6 {
                var pos = rest
                let shift: Float = [0, 0.002, -0.05, 0.2, -0.004, 0][step]
                for i in (mesh.vertexCount / 2)..<mesh.vertexCount { pos[3 * i] += shift }
                if step == 3 { det.reset() }
                let r: Float = step % 2 == 0 ? 0.0075 : 0.011
                let res = det.detect(positions: pos, queryRadius: r)
                verifyExact(res, mesh, pos, r, topK: k)
            }
        }
    }
}
