import Metal
import XCTest
@testable import FastCollision
@testable import fcd_bench

final class SignedTransportTests: XCTestCase {
    private func device() throws -> MTLDevice {
        guard let d = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        return d
    }

    // Same-step checks. Ties are defined by the unmodified CPU oracle.
    private func check(_ r: CollisionResult, _ mesh: CollisionMesh, _ pos: [Float], _ radius: Float,
                       oracle reference: ExactOracleResult? = nil) {
        func verify(_ a: [UInt32], _ b: [UInt32], _ groups: [TieGroup]) {
            XCTAssertEqual(a.count, b.count)
            let labels = Set(zip(a, b).map { ExactCpuOracle.packKey($0.0, $0.1) })
            XCTAssertEqual(labels.count, a.count, "duplicate result")
            XCTAssertEqual(labels.count, groups.reduce(0) { $0 + $1.slots })
            let absent = groups.filter { g in g.members.filter { labels.contains($0) }.count < g.slots }
            XCTAssertTrue(absent.isEmpty, "\(absent.count) missed groups")
        }
        let oracle = reference ?? ExactCpuOracle.evaluate(mesh: mesh, pos: pos, queryRadius: radius)
        verify(r.vtV, r.vtF, oracle.vtTopKGroups)
        verify(r.ee0, r.ee1, oracle.eeTopKGroups)
        XCTAssertTrue(zip(r.ee0, r.ee1).allSatisfy { $0.0 < $0.1 })
    }

    func testScaledPlaneDistancesWithAndWithoutHistory() throws {
        let d = try device()
        for s: Float in [0x1p-40, 0x1p-30, 1, 0x1p30] {
            // The perpendicular foot is strictly inside. At s = 2^-30,
            // |n|^2 = 2^-120 and the first height is twice the radius.
            var point: [Float] = [0, 0, 0, s, 0, 0, 0, s, 0, s/4, s/4, s/8]
            let triangle = CollisionMesh(restPositions: point, faces: [0, 1, 2])
            var edges: [Float] = [0, 0, 0, s, 0, 0, 0, s, 0,
                                  s/2, -s/2, s/8, s/2, s/2, s/8, s, s/2, s/8]
            let crossing = CollisionMesh(restPositions: edges, faces: [0, 1, 2, 3, 4, 5])
            func edge(_ a: UInt32, _ b: UInt32) throws -> UInt32 {
                let i = try XCTUnwrap((0..<crossing.edgeCount).first { i in
                    let u = crossing.edges[2*i], v = crossing.edges[2*i+1]
                    return (u == a && v == b) || (u == b && v == a)
                })
                return UInt32(i)
            }
            let first = try edge(0, 1), second = try edge(3, 4)
            for reuse in [false, true] {
                let config = CollisionConfig(backend: .signedTransport, queryRadius: s/16,
                                             signedTransportReuse: reuse)
                let vt = try FastCollisionEngine(device: d, mesh: triangle, config: config)
                let ee = try FastCollisionEngine(device: d, mesh: crossing, config: config)
                // Enter, then leave the radius with an actual previous label.
                // The last two cases exercise the compensated near-plane path.
                for (h, r) in [(s/8, s/16), (s/32, s/16), (s/8, s/16), (s/16, s/16),
                               (s/8192, s/4096), (s/2048, s/4096)] {
                    let context = "s=\(s) h=\(h) r=\(r) reuse=\(reuse)"
                    point[11] = h
                    let a = vt.detect(positions: point, queryRadius: r)
                    XCTAssertEqual(a.vtV, h < r ? [3] : [], context)
                    XCTAssertEqual(a.vtF, h < r ? [0] : [], context)
                    edges[11] = h
                    edges[14] = h
                    edges[17] = h
                    let b = ee.detect(positions: edges, queryRadius: r)
                    let hits = zip(b.ee0, b.ee1).filter {
                        $0.0 == min(first, second) && $0.1 == max(first, second)
                    }
                    XCTAssertEqual(hits.count, h < r ? 1 : 0, context)
                }
            }
        }
    }

    func testChangingRadiusAndTeleport() throws {
        let d = try device()
        let (rest, faces) = makeTwoLayerCloth(gridN: 12, size: 0.11, gap: 0.0035)
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        let engine = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(backend: .signedTransport))
        XCTAssertNotNil(try SignedTopology(mesh).view.rows)
        for (shift, radius) in [(0.002, 0.008), (0.08, 0.005), (0.0, 0.001), (-0.004, 0.012)] {
            var pos = rest
            for i in (mesh.vertexCount / 2)..<mesh.vertexCount { pos[3 * i] += Float(shift) }
            let r = engine.detect(positions: pos, queryRadius: Float(radius))
            check(r, mesh, pos, Float(radius))
        }
        engine.reset()
        check(engine.detect(positions: rest), mesh, rest, 0.0075)
    }

    func testReuseRechecksBothChannelsAndForgetsOnReset() throws {
        let (rest, faces) = makeTwoLayerCloth(gridN: 12, size: 0.11, gap: 0.0035)
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        let engine = try FastCollisionEngine(device: device(), mesh: mesh,
            config: CollisionConfig(backend: .signedTransport, signedTransportReuse: true))
        for step in 0..<12 {
            var pose = rest
            let shift: Float = [0, 0.001, -0.06, 0.25, -0.009, 0][step % 6]
            for i in (mesh.vertexCount / 2)..<mesh.vertexCount { pose[3 * i] += shift }
            if step == 5 { engine.reset() }
            if step == 6 { engine.config.signedTransportReuse = false }
            if step == 7 { engine.config.signedTransportReuse = true }
            if step == 9 {
                engine.config.backend = .bvh8
                _ = engine.detect(positions: rest)
                engine.config.backend = .signedTransport
            }
            let r: Float = step % 3 == 0 ? 0.005 : 0.012
            check(engine.detect(positions: pose, queryRadius: r), mesh, pose, r)
        }
    }

    func testSuiteV3() throws {
        guard ProcessInfo.processInfo.environment["FCD_SIGNED_SUITE"] == "1" else {
            throw XCTSkip("Set FCD_SIGNED_SUITE=1 to check every Suite v3 pose")
        }
        let d = try device()
        for sc in makeScenarios() {
            let mesh = CollisionMesh(restPositions: sc.restPos, faces: sc.faces)
            let engines = try [false, true].map { reuse in
                try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(
                    backend: .signedTransport, queryRadius: sc.queryRadius, signedTransportReuse: reuse))
            }
            for step in 0..<sc.steps {
                autoreleasepool {
                    let x = sc.makeFrame(step)
                    let oracle = ExactCpuOracle.evaluate(mesh: mesh, pos: x, queryRadius: sc.queryRadius)
                    for engine in engines {
                        check(engine.detect(positions: x), mesh, x, sc.queryRadius, oracle: oracle)
                    }
                }
            }
        }
    }

    func testParallelEdgesInShear() throws {
        // Coincident directions can get a spurious cross product if one
        // multiply is fused with the subtraction and the other rounds.
        let scenario = try XCTUnwrap(makeScenarios().first { $0.name == "8K Two-Layer Shear" })
        let mesh = CollisionMesh(restPositions: scenario.restPos, faces: scenario.faces)
        let engine = try FastCollisionEngine(device: device(), mesh: mesh,
                                             config: CollisionConfig(backend: .signedTransport))
        let pose = scenario.makeFrame(0)
        check(engine.detect(positions: pose, queryRadius: scenario.queryRadius), mesh, pose, scenario.queryRadius)
    }

    func testExplicitEdgesAndNoEdges() throws {
        let d = try device()
        let points: [Float] = [0,0,0, 0.02,0,0, 0,0.02,0, 0.005,0.004,0.001, 0.005,-0.01,0.001]
        for edges: [UInt32] in [[], [4,3,1,0]] {
            let mesh = CollisionMesh(restPositions: points, faces: [0,1,2], edges: edges)
            let engine = try FastCollisionEngine(device: d, mesh: mesh,
                                                  config: CollisionConfig(backend: .signedTransport))
            let r = engine.detect(positions: points)
            check(r, mesh, points, 0.0075)
            XCTAssertEqual(r.ee0, edges.isEmpty ? [] : [0])
            XCTAssertEqual(r.ee1, edges.isEmpty ? [] : [1])
        }
    }

    func testCutAndPartialPackets() throws {
        let d = try device()
        var (rest, faces) = makeTwoLayerCloth(gridN: 9, size: 0.128, gap: 0.0048)
        // Open part of an interior edge chain. The new vertices have
        // separate identities even while the two lips still coincide.
        for row in 4...8 {
            let previous = UInt32(row * 9 + 4)
            let next = UInt32(rest.count / 3)
            let i = Int(previous) * 3
            let old = Array(rest[i..<(i + 3)])
            rest += [old[0] + 0.0011, old[1] - 0.0003, old[2]]
            for j in stride(from: 0, to: 8 * 8 * 6, by: 3) {
                guard (j / 6) % 8 >= 4 else { continue }
                for k in j..<(j + 3) where faces[k] == previous { faces[k] = next }
            }
        }
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        let engine = try FastCollisionEngine(device: d, mesh: mesh,
            config: CollisionConfig(backend: .signedTransport, signedTransportReuse: true))
        check(engine.detect(positions: rest), mesh, rest, 0.0075)
        var translated = rest
        for i in translated.indices { translated[i] += 1024 }
        check(engine.detect(positions: translated), mesh, translated, 0.0075)
    }

    func testLargeStarPreservesTheWholeRing() throws {
        let d = try device()
        // Disconnected spokes avoid a high per-cell face count far from
        // the hub. Every endpoint is incident to the same center.
        var points: [Float] = [0, 0, 0]
        var faces: [UInt32] = []
        let n = 256
        for i in 0..<n {
            let x = 0.012 * Float(i) / Float(n)
            let a = UInt32(points.count / 3)
            points += [x, 0.009, 0, x + 0.00001, 0.009, 0.00004]
            faces += [0, a, a + 1]
        }
        // This probe is linked to the hub through a spoke beyond the
        // first eight neighbors. Its test face does not contain the hub.
        let k = UInt32(points.count / 3)
        points += [0, 0, 0.004, 0.001, 0, 0.004, 0, 0.001, 0.004, -0.01, 0, 0.005]
        faces += [0, k, k + 3, k, k + 1, k + 2]
        let mesh = CollisionMesh(restPositions: points, faces: faces)
        let engine = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(backend: .signedTransport))
        XCTAssertNil(try SignedTopology(mesh).view.rows)
        let result = engine.detect(positions: points)
        XCTAssertTrue(zip(result.ee0, result.ee1).allSatisfy { $0.0 < $0.1 })
        XCTAssertFalse(result.vtV.contains(0), "a 4 mm one-ring hit must be excluded")
        for i in 0..<3 { points[(Int(k) + i) * 3 + 2] = 0.001 }
        let near = engine.detect(positions: points)
        let target = UInt32(n + 1)
        XCTAssertTrue(zip(near.vtV, near.vtF).contains { $0.0 == 0 && $0.1 == target })
        for i in 0..<3 { points[(Int(k) + i) * 3 + 2] = 0.004 }
        let again = engine.detect(positions: points)
        XCTAssertFalse(again.vtV.contains(0), "a new pose must use its own crease distance")
        XCTAssertEqual(Set(zip(result.vtV, result.vtF).map { ExactCpuOracle.packKey($0.0, $0.1) }).count, result.vtV.count)
    }

    func testPointAndSegmentDegeneracies() throws {
        let d = try device()
        let p: [Float] = [0, 0, 0, 0, 0, 0, 0, 0, 0,
                          -0.009, 0.002, 0, 0.009, 0.002, 0, -0.009, 0.002, 0,
                          0.004, 0, 0.004, 0.004, 0, 0.009, 0.004, 0.001, 0.009]
        let mesh = CollisionMesh(restPositions: p, faces: [0, 1, 2, 3, 4, 5, 6, 7, 8])
        let e = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(backend: .signedTransport))
        check(e.detect(positions: p), mesh, p, 0.0075)
    }

    func testBadInputAndRecovery() throws {
        let d = try device()
        let (rest, faces) = makeTwoLayerCloth(gridN: 6, size: 0.07, gap: 0.003)
        var broken = rest
        broken[2] = .infinity
        let bad = CollisionMesh(restPositions: broken, faces: faces)
        XCTAssertThrowsError(try FastCollisionEngine(device: d, mesh: bad, config: CollisionConfig(backend: .signedTransport)))
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        let engine = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(backend: .signedTransport))
        let first = engine.detect(positions: rest)
        XCTAssertFalse(first.ee0.isEmpty)
        let partial = engine.detect(positions: broken)
        XCTAssertFalse(partial.vtV.contains(0))
        for f in partial.vtF {
            let begin = Int(f) * 3
            XCTAssertFalse(faces[begin..<(begin + 3)].contains(0))
        }
        for e in partial.ee0 + partial.ee1 {
            XCTAssertNotEqual(mesh.edges[2 * Int(e)], 0)
            XCTAssertNotEqual(mesh.edges[2 * Int(e) + 1], 0)
        }
        let empty = engine.detect(positions: [Float](repeating: .nan, count: rest.count))
        XCTAssertTrue(empty.vtV.isEmpty && empty.ee0.isEmpty)
        check(engine.detect(positions: rest), mesh, rest, 0.0075)
    }

    func testCallerBuffersReportAllFoundPairs() throws {
        let d = try device()
        let (rest, faces) = makeTwoLayerCloth(gridN: 9, size: 0.09, gap: 0.003)
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        let engine = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(backend: .signedTransport))
        let full = engine.detect(positions: rest)
        XCTAssertGreaterThan(full.vtV.count, 1)
        XCTAssertGreaterThan(full.ee0.count, 1)
        func allocate(_ length: Int) throws -> MTLBuffer {
            try XCTUnwrap(d.makeBuffer(length: length, options: .storageModeShared))
        }
        let input = try allocate(rest.count * 4)
        rest.withUnsafeBytes { src in input.contents().copyMemory(from: src.baseAddress!, byteCount: src.count) }
        let v = try allocate(4), t = try allocate(4), a = try allocate(4), b = try allocate(4)
        let counts = try allocate(8)
        memset(counts.contents(), 0xff, 8)
        let cmd = try XCTUnwrap(engine.queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder(dispatchType: .concurrent))
        engine.encodeDetect(encoder: enc, positions: input, queryRadius: 0.0075,
                                vtPairV: v, vtPairF: t, eePair0: a, eePair1: b, counters: counts)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertNil(cmd.error)
        let output = counts.contents().assumingMemoryBound(to: UInt32.self)
        XCTAssertEqual(Int(output[0]), full.vtV.count)
        XCTAssertEqual(Int(output[1]), full.ee0.count)
    }

    func testSphericalReachAcrossPackets() throws {
        // More than 32 packets, including a short last packet.
        let d = try device()
        let (rest, faces) = makeTwoLayerCloth(gridN: 21, size: 0.16, gap: 0.003)
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        let indexed = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(backend: .signedTransport))
        XCTAssertNotNil(try SignedTopology(mesh).view.rows)
        for i in 0..<9 {
            var x = rest
            let shift = Float(i - 4) * 0.00125
            for v in (mesh.vertexCount / 2)..<mesh.vertexCount {
                x[3 * v] += shift
                x[3 * v + 2] += 0.75 * shift
            }
            let r: Float = i % 3 == 0 ? 0.005 : 0.0075
            let result = indexed.detect(positions: x, queryRadius: r)
            check(result, mesh, x, r)
        }
    }

    func testInteriorHeightsUnderALargeTangentDisplacement() throws {
        let d = try device()
        // A long edge crosses the interiors of several tilted segments.
        // The four nearest normals have nanometre-scale differences.
        var p: [Float] = [-0.030, -0.016, -0.013, 0.025, 0.018, 0.017, 0.04, 0.01, -0.04]
        var faces: [UInt32] = [0, 1, 2]
        let a = SIMD3<Float>(p[0], p[1], p[2])
        let b = SIMD3<Float>(p[3], p[4], p[5])
        for j in 0..<8 {
            let k = UInt32(p.count / 3)
            let origin = a + (b - a) * (0.15 + 0.079 * Float(j))
            let direction = SIMD3<Float>(0.012, -0.016 + 0.001 * Float(j), -0.009)
            var hi = origin + direction
            let lo = origin - 1.7 * direction
            hi.z += Float((j * 5 + 3) % 8 + 1) * 1.75e-9
            p += [lo.x, lo.y, lo.z, hi.x, hi.y, hi.z, hi.x, hi.y, hi.z + 0.01]
            faces += [k, k+1, k+2]
        }
        let mesh = CollisionMesh(restPositions: p, faces: faces)
        let engine = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(backend: .signedTransport))
        let oracle = ExactCpuOracle.evaluate(mesh: mesh, pos: p, queryRadius: 0.0075)
        let groups = oracle.eeTopKGroups.filter { ($0.members[0] >> 32) == 0 }
        XCTAssertEqual(groups.reduce(0) { $0 + $1.slots }, 4)
        for _ in 0..<3 {
            let output = engine.detect(positions: p)
            let actual = Set(zip(output.ee0, output.ee1).map { ExactCpuOracle.packKey($0.0, $0.1) })
            for g in groups {
                XCTAssertEqual(g.members.filter { actual.contains($0) }.count, g.slots)
            }
        }
    }

    func testNearlyParallelInteriorCanBeatBothEnds() throws {
        let d = try device()
        // Edge 3 passes over edge 0 at its midpoint. The angle is about
        // 6.7e-7 radians. Substituting a parallel overlap gives an endpoint
        // separation ten times as large and fills all four slots elsewhere.
        var positions: [Float] = [
            0, 0, 0, 0.05, 0, 0, 0.025, -0.03, -0.01,
            0.01, 1e-8, 1e-9, 0.04, -1e-8, 1e-9, 0.025, 0, 0.02
        ]
        var faces: [UInt32] = [0, 1, 2, 3, 4, 5]
        for i in 2...6 {
            let v = UInt32(positions.count / 3)
            let z = Float(i) * 1e-9
            positions += [0.011, 0, z, 0.039, 0, z, 0.025, 0.01, 0.02]
            faces += [v, v + 1, v + 2]
        }
        for flip in [false, true] {
            if flip {
                for axis in 0..<3 { positions.swapAt(9 + axis, 12 + axis) }
            }
            let mesh = CollisionMesh(restPositions: positions, faces: faces)
            let detector = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(backend: .signedTransport))
            let exact = ExactCpuOracle.evaluate(mesh: mesh, pos: positions, queryRadius: 0.0075)
            let key = ExactCpuOracle.packKey(0, 3)
            XCTAssertTrue(exact.eeTopKGroups.contains { $0.members.contains(key) })
            for _ in 0..<2 {
                let output = detector.detect(positions: positions)
                let actual = Set(zip(output.ee0, output.ee1).map { ExactCpuOracle.packKey($0.0, $0.1) })
                XCTAssertTrue(actual.contains(key))
                for g in exact.eeTopKGroups where (g.members[0] >> 32) == 0 {
                    XCTAssertEqual(g.members.filter { actual.contains($0) }.count, g.slots)
                }
            }
        }
    }

    func testBodySelectionAndSwitch() throws {
        let d = try device()
        let (p, f) = makeTwoLayerCloth(gridN: 9, size: 0.16, gap: 0.002)
        let mesh = CollisionMesh(restPositions: p, faces: f)
        let labels = (0..<mesh.vertexCount).map { UInt32($0 / (mesh.vertexCount / 2)) }
        let all = try FastCollisionEngine(device: d, mesh: mesh,
            config: CollisionConfig(backend: .bvh8))
        try all.prepareSignedTransport()
        all.config.backend = .signedTransport
        check(all.detect(positions: p), mesh, p, 0.0075)
        all.config.backend = .bvh8
        _ = all.detect(positions: p)
        all.config.backend = .signedTransport
        check(all.detect(positions: p), mesh, p, 0.0075)
        for mode in [CollisionBodyFilter.selfOnly, .externalOnly] {
            let filtered = try FastCollisionEngine(device: d, mesh: mesh,
                config: CollisionConfig(backend: .signedTransport, bodyFilter: mode, signedTransportReuse: true), bodyIds: labels)
            for _ in 0..<2 {
                let r = filtered.detect(positions: p)
                XCTAssertEqual(r.vtV.isEmpty, mode == .selfOnly)
                XCTAssertEqual(r.ee0.isEmpty, mode == .selfOnly)
                for (v, t) in zip(r.vtV, r.vtF) {
                    XCTAssertNotEqual(labels[Int(v)], labels[Int(f[Int(t)*3])])
                }
                for (a, b) in zip(r.ee0, r.ee1) {
                    XCTAssertNotEqual(labels[Int(mesh.edges[Int(a)*2])], labels[Int(mesh.edges[Int(b)*2])])
                }
            }
        }
    }

    func testPrefixAcrossResetAndAppend() throws {
        let d = try device()
        let (p, f) = makeTwoLayerCloth(gridN: 7, size: 0.12, gap: 0.003)
        let mesh = CollisionMesh(restPositions: p, faces: f)
        let engine = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(backend: .signedTransport))
        engine.config.signedTransportReuse = true
        let full = engine.detect(positions: p)
        let input = try XCTUnwrap(d.makeBuffer(bytes: p, length: 4 * p.count, options: .storageModeShared))
        let outs = try (0..<4).map { _ in try XCTUnwrap(d.makeBuffer(length: 12, options: .storageModeShared)) }
        for b in outs { memset(b.contents(), 0xff, 12) }
        let counts = try XCTUnwrap(d.makeBuffer(length: 8, options: .storageModeShared))
        let n = counts.contents().assumingMemoryBound(to: UInt32.self)
        n[0] = 1
        n[1] = 1
        engine.reset()
        let cmd = try XCTUnwrap(engine.queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder(dispatchType: .concurrent))
        for _ in 0..<2 {
            XCTAssertTrue(engine.encodeDetect(encoder: enc, positions: input, vtPairV: outs[0], vtPairF: outs[1],
                eePair0: outs[2], eePair1: outs[3], counters: counts, maxVtPairs: 2, maxEePairs: 2, preserveCounters: true))
        }
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertNil(cmd.error)
        XCTAssertEqual(Int(n[0]), 1 + 2 * full.vtV.count)
        XCTAssertEqual(Int(n[1]), 1 + 2 * full.ee0.count)
        for b in outs {
            let values = b.contents().assumingMemoryBound(to: UInt32.self)
            XCTAssertEqual(values[0], .max)
            XCTAssertNotEqual(values[1], .max)
            XCTAssertEqual(values[2], .max)
        }
    }


    func testPermutedPerforatedStripWithSeveralFolds() throws {
        let d = try device()
        let cols = 9, rows = 5
        func id(_ i: Int, _ j: Int) -> Int { (17 * (i + cols * j) + 13) % (cols * rows) }
        var rest = [Float](repeating: 0, count: 3 * cols * rows)
        var folded = rest
        var faces = [UInt32]()
        for j in 0..<rows {
            for i in 0..<cols {
                let at = 3 * id(i, j)
                rest[at] = Float(i) * 0.017
                rest[at + 1] = Float(j) * 0.014
                folded[at] = Float(2 - abs(2 - i % 4)) * 0.0161 + Float(i * j) * 0.000043
                folded[at + 1] = rest[at + 1] + Float(i) * 0.00039
                folded[at + 2] = Float(i) * 0.00178 + Float(j) * 0.00021
                if i + 1 == cols || j + 1 == rows || (j == 2 && (i == 2 || i == 5)) { continue }
                let a = id(i, j), b = id(i + 1, j), c = id(i, j + 1), e = id(i + 1, j + 1)
                let cell = (i + j) % 2 == 0 ? [a,b,c,c,b,e] : [a,b,e,a,e,c]
                faces.append(contentsOf: cell.map(UInt32.init))
            }
        }
        let mesh = CollisionMesh(restPositions: rest, faces: Array(faces.reversed()))
        let engine = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(backend: .signedTransport))
        for x in [rest, folded, rest, folded] {
            let r = engine.detect(positions: x)
            if x == folded { XCTAssertFalse(r.vtV.isEmpty || r.ee0.isEmpty) }
            check(r, mesh, x, 0.0075)
        }
    }

    func testRawCopiesRespectBothOutputCapacities() throws {
        let d = try device()
        let (p, f) = makeTwoLayerCloth(gridN: 8, size: 0.14, gap: 0.003)
        let mesh = CollisionMesh(restPositions: p, faces: f)
        let engine = try FastCollisionEngine(device: d, mesh: mesh, config: CollisionConfig(backend: .signedTransport))
        var v = [UInt32](repeating: .max, count: 3), t = v, a = v, b = v
        let counts = p.withUnsafeBufferPointer { source in
            engine.detectRaw(positionsPtr: source.baseAddress!, queryRadius: 0.0075,
                             outVtV: &v, outVtF: &t, outEe0: &a, outEe1: &b,
                             vtOutputCapacity: 2, eeOutputCapacity: 1)
        }
        XCTAssertEqual(counts.vtCount, 2)
        XCTAssertEqual(counts.eeCount, 1)
        XCTAssertNotEqual(v[1], .max)
        XCTAssertNotEqual(t[1], .max)
        XCTAssertEqual(v[2], .max)
        XCTAssertEqual(t[2], .max)
        XCTAssertLessThan(a[0], b[0])
        XCTAssertEqual(a[1], .max)
        XCTAssertEqual(b[1], .max)
    }
}
