@testable import FastCollision
import Metal
import XCTest

final class MeshletHighRecallTests: XCTestCase {
    private let r: Float = 0.0075
    private let faces: [UInt32] = [0, 1, 2, 3, 4, 5]

    private func tri(_ z: Float, x: Float = 0) -> [Float] {
        [x, 0, z, x + 0.003, 0, z, x, 0.003, z]
    }

    private func layers(_ gap: Float) -> [Float] {
        let z = gap * r * 0.5
        return tri(-z) + tri(z)
    }

    private func detector(_ p: [Float], _ f: [UInt32], _ k: Int, radius: Float? = nil) throws -> FastCollisionEngine {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        return try FastCollisionEngine(device: device, mesh: CollisionMesh(restPositions: p, faces: f),
            config: CollisionConfig(backend: .meshletKnn, queryRadius: radius ?? r, bvhTopK: k,
                                    meshletHighRecall: true, stTopK: k))
    }

    // Inspect shared storage only after synchronous detect or command buffer completion.
    private func workspace(_ engine: FastCollisionEngine) throws -> MeshletKnn {
        try XCTUnwrap(Mirror(reflecting: engine).descendant("meshletKnn", "some") as? MeshletKnn)
    }

    private func buffer(_ engine: FastCollisionEngine, _ name: String) throws -> MTLBuffer {
        try XCTUnwrap(Mirror(reflecting: workspace(engine)).descendant(name) as? MTLBuffer, name)
    }

    private func state(_ engine: FastCollisionEngine) throws -> (mode: UInt32, age: UInt32, budget: Float) {
        let step = try XCTUnwrap(Mirror(reflecting: workspace(engine)).descendant("stepIdx") as? UInt32)
        let flags = try buffer(engine, "bufDoDiscFlag").contents().assumingMemoryBound(to: UInt32.self)
        return (flags[Int((step &- 1) & 1)], flags[4], Float(bitPattern: flags[5]))
    }

    private func pairs(_ a: [UInt32], _ b: [UInt32]) -> [UInt64] {
        zip(a, b).map { UInt64($0) << 32 | UInt64($1) }.sorted()
    }

    private func checkPairs(_ got: CollisionResult, _ expected: CollisionResult,
                            file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(pairs(got.vtV, got.vtF), pairs(expected.vtV, expected.vtF), file: file, line: line)
        XCTAssertEqual(pairs(got.ee0, got.ee1), pairs(expected.ee0, expected.ee1), file: file, line: line)
    }

    func testOpposingFirstContactAndSeparationReversal() throws {
        for k in [4, 8] {
            let engine = try detector(layers(1.10), faces, k)
            let reference = try detector(layers(1.10), faces, k)
            for gaps: [Float] in [[1.10, 0.40], [0.90, 1.32, 0.90, 0.48, 0.48, 0.48, 0.48]] {
                engine.reset()
                let modes: [UInt32] = gaps.count == 2 ? [1, 2] : [1, 0, 2, 0, 0, 0, 1]
                let grids: [[UInt32]] = [[0, 1, 0, 1, 0], [1, 0, 1, 0, 1], [1, 0, 1, 1, 0]]
                let anchor = try buffer(engine, "bufPrevPos4")
                let indirect = try buffer(engine, "bufIndirectArgs").contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
                var initial = Data()
                for (step, gap) in gaps.enumerated() {
                    let p = layers(gap)
                    reference.reset()
                    let expected = reference.detect(positions: p)
                    let got = engine.detect(positions: p)
                    XCTAssertEqual(got.vtV.count, gap < 1 ? 6 : 0)
                    XCTAssertEqual(got.ee0.count, gap < 1 ? 9 : 0)
                    checkPairs(got, expected)
                    let s = try state(engine)
                    XCTAssertEqual(s.mode, modes[step], "K=\(k), step \(step)")
                    XCTAssertEqual(s.age, UInt32(step % 6))
                    XCTAssertEqual(s.budget / r, modes[step] == 0 ? 0.42 : 0, accuracy: 1e-6)
                    for j in 0..<5 {
                        let groups = grids[Int(modes[step])][j]
                        XCTAssertEqual(indirect[5 * (step & 1) + j], SIMD4<UInt32>(groups, 1, 1, 0))
                    }
                    let full = Data(bytes: anchor.contents(), count: anchor.length)
                    if step == 0 { initial = full }
                    XCTAssertEqual(full == initial, step < 6, "Only full discovery moves the EE anchor")
                }
            }
        }
    }

    func testMotionReductionIgnoresVirtualSamplesAndPadding() throws {
        for k in [4, 8] {
            for n in [255, 256, 257, 513] {
                var rest = [Float](), f = [UInt32]()
                for i in 0..<n {
                    rest += [Float(i) * 0.05, Float(i & 1) * 0.01, 0]
                    if i >= 2 { f += [UInt32(i - 2), UInt32(i - 1), UInt32(i)] }
                }
                let engine = try detector(rest, f, k)
                let map = try buffer(engine, "bufReordToOrigV").contents().assumingMemoryBound(to: UInt32.self)
                let last = Int(map[n - 1])
                XCTAssertGreaterThan(try buffer(engine, "bufPos4").length, n * 16)
                XCTAssertEqual(try buffer(engine, "bufMotionPartials").length, ((n + 255) / 256) * 32)
                _ = engine.detect(positions: rest)
                for dz: Float in [0.15, 0, 0.25] {
                    var p = rest
                    for v in 0..<n { p[3 * v + 2] = dz * r }
                    if dz == 0.25 { p[3 * last + 2] = -dz * r }
                    _ = engine.detect(positions: p)
                    let s = try state(engine)
                    XCTAssertEqual(s.mode, dz == 0.25 ? 2 : 0, "V=\(n), K=\(k)")
                    XCTAssertEqual(s.budget, 0)
                }
            }
        }
    }

    func testMotionBoundsEqualityAndFullDiscoveryPriority() throws {
        let rest = [Float](repeating: 0, count: 12)
        let engine = try detector(rest, [], 4, radius: 1)
        for d in [Float(0.225).nextDown, 0.225, Float(0.225).nextUp] {
            engine.reset()
            _ = engine.detect(positions: rest)
            // The box diagonal exceeds the sphere diameter. Both include the origin.
            let p: [Float] = [-d, 0, 0, d, 0, 0, 0, -d, 0, 0, d, 0]
            _ = engine.detect(positions: p)
            let s = try state(engine)
            XCTAssertEqual(s.mode, d > 0.225 ? 2 : 0)
            XCTAssertEqual(s.budget, d > 0.225 ? 0 : 2 * d, accuracy: 1e-7)
        }
        engine.reset()
        _ = engine.detect(positions: rest)
        for dx: Float in [0.30, 0.45, 0.46] {
            var p = rest
            for v in 0..<4 { p[3 * v] = dx }
            _ = engine.detect(positions: p)
            let s = try state(engine)
            XCTAssertEqual(s.mode, dx > 0.45 ? 1 : 0)
            XCTAssertEqual(s.budget, 0)
        }
        _ = engine.detect(positions: rest)
        XCTAssertEqual(try state(engine).mode, 1)
        _ = engine.detect(positions: [-0.5, 0, 0, 0.5, 0, 0, 0, 0, 0, 0, 0, 0])
        XCTAssertEqual(try state(engine).mode, 1)
        XCTAssertEqual(try state(engine).age, 0)
    }

    func testRelativeTravelSpansMoreThanOneSIMDReductionPass() throws {
        // Group 32 is the second partial read by lane 0 of the finalizer.
        let n = 32 * 256 + 1
        let rest = [Float](repeating: 0, count: n * 3)
        let engine = try detector(rest, [], 4)
        let map = try buffer(engine, "bufReordToOrigV").contents().assumingMemoryBound(to: UInt32.self)
        var p = rest
        for v in 0..<n { p[3 * v + 2] = 0.26 * r }
        p[3 * Int(map[0])] = -0.18 * r
        p[3 * Int(map[n - 1]) + 1] = 0.24 * r
        _ = engine.detect(positions: rest)
        _ = engine.detect(positions: p)
        // The shared z translation cancels, leaving a 0.30r box diagonal.
        XCTAssertEqual(try state(engine).mode, 0)
        XCTAssertEqual(try state(engine).budget / r, 0.30, accuracy: 1e-6)
        _ = engine.detect(positions: rest)
        XCTAssertEqual(try state(engine).mode, 2)
        XCTAssertEqual(try state(engine).age, 2)
        XCTAssertEqual(try state(engine).budget, 0)
    }

    func testRadiusULPResetAndNonFiniteRecovery() throws {
        for k in [4, 8] {
            let p = layers(0.90)
            let engine = try detector(p, faces, k)
            let expected = engine.detect(positions: p)
            _ = engine.detect(positions: layers(1.10))
            XCTAssertGreaterThan(try state(engine).budget, 0)
            let mk = try workspace(engine)
            XCTAssertFalse(mk.radiusChanged(to: r, squared: r * r))
            XCTAssertTrue(mk.radiusChanged(to: r, squared: (r * r).nextUp))
            XCTAssertTrue(mk.radiusChanged(to: r.nextUp, squared: r * r))
            for radius in [r.nextUp, r, r.nextDown] {
                checkPairs(engine.detect(positions: p, queryRadius: radius), expected)
                let s = try state(engine)
                XCTAssertEqual(s.mode, 1)
                XCTAssertEqual(s.age, 0)
                XCTAssertEqual(s.budget, 0)
            }
            // A damaged history must force recovery even when all new positions are finite.
            for history in ["bufPos4", "bufPrevPos4"] {
                _ = engine.detect(positions: p)
                let stored = try buffer(engine, history).contents().assumingMemoryBound(to: Float.self)
                stored[1] = .nan
                checkPairs(engine.detect(positions: p), expected)
                XCTAssertEqual(try state(engine).mode, 1)
                XCTAssertEqual(try state(engine).budget, 0)
            }
            for bad: Float in [.nan, .infinity, -.infinity] {
                _ = engine.detect(positions: p)
                _ = engine.detect(positions: p)
                XCTAssertEqual(try state(engine).mode, 0)
                _ = engine.detect(positions: [Float](repeating: bad, count: p.count))
                XCTAssertEqual(try state(engine).mode, 1)
                checkPairs(engine.detect(positions: p), expected)
                XCTAssertEqual(try state(engine).mode, 1)
                XCTAssertEqual(try state(engine).budget, 0)
            }
        }
    }

    func testRadiusChangeDoesNotClearAnEarlierEncodedStep() throws {
        try checkPendingReversal(k: 4, middle: .meshletKnn, middleRadius: r.nextUp)
    }

    func testBackendDetourDoesNotClearAnEarlierEncodedStep() throws {
        for k in [4, 8] {
            try checkPendingReversal(k: k, middle: .bvh8, middleRadius: r)
        }
    }

    private func checkPendingReversal(k: Int, middle: CollisionBackend, middleRadius: Float) throws {
        let engine = try detector(layers(0.90), faces, k)
        _ = engine.detect(positions: layers(0.90))
        _ = engine.detect(positions: layers(1.32))
        XCTAssertEqual(try state(engine).mode, 0)
        XCTAssertEqual(try state(engine).age, 1)
        XCTAssertEqual(try state(engine).budget / r, 0.42, accuracy: 1e-6)

        // The first pending step needs that 0.42r to detect the reversal.
        // Neither a later radius change nor backend re-entry may erase it.
        let cmd = try XCTUnwrap(engine.queue.makeCommandBuffer())
        let p = layers(0.90)
        let pos = try XCTUnwrap(engine.device.makeBuffer(bytes: p, length: p.count * 4, options: .storageModeShared))
        func makeBuffer() throws -> MTLBuffer {
            try XCTUnwrap(engine.device.makeBuffer(length: 128, options: .storageModeShared))
        }
        let out = try (0..<4).map { _ in try makeBuffer() }
        var captures = [(MTLBuffer, MTLBuffer)]()
        let steps: [(CollisionBackend, Float)] = [(.meshletKnn, r), (middle, middleRadius), (.meshletKnn, r)]
        for (backend, radius) in steps {
            engine.config.backend = backend
            let counts = try makeBuffer(), captured = try makeBuffer()
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder(dispatchType: .concurrent))
            XCTAssertTrue(engine.encodeDetect(encoder: enc, positions: pos, queryRadius: radius,
                vtPairV: out[0], vtPairF: out[1], eePair0: out[2], eePair1: out[3], counters: counts,
                maxVtPairs: 32, maxEePairs: 32))
            enc.endEncoding()
            // Re-entry can replace the flags. Snapshot the actual storage for this step.
            let flags = try buffer(engine, "bufDoDiscFlag")
            let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
            blit.copy(from: flags, sourceOffset: 0, to: captured, destinationOffset: 0, size: flags.length)
            blit.endEncoding()
            captures.append((counts, captured))
        }
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertEqual(cmd.status, .completed)
        for (i, capture) in captures.enumerated() {
            let context = "K=\(k), step \(i), backend \(steps[i].0)"
            let counts = capture.0.contents().assumingMemoryBound(to: UInt32.self)
            XCTAssertEqual([counts[0], counts[1]], [6, 9], context)
            guard steps[i].0 == .meshletKnn else { continue }
            let state = capture.1.contents().assumingMemoryBound(to: UInt32.self)
            XCTAssertEqual(state[i & 1], i == 0 ? 2 : 1, context)
            XCTAssertEqual(state[4], i == 0 ? 2 : 0, context)
            XCTAssertEqual(state[5], 0, context)
        }
    }

    private func compactFaceSlot(_ engine: FastCollisionEngine, face: UInt16) throws -> UInt32 {
        let table = try buffer(engine, "bufMeshletFaceReordVerts")
        let fv = table.contents().assumingMemoryBound(to: UInt16.self)
        let count = table.length / (4 * MemoryLayout<UInt16>.stride)
        return UInt32(try XCTUnwrap((0..<count).first { fv[4 * $0 + 3] == face }))
    }

    // Keep the full-discovery anchor but isolate the seeds consumed by step 1.
    private func clearHistoryAfterDiscovery(_ engine: FastCollisionEngine, pose: [Float]) throws {
        engine.reset()
        _ = engine.detect(positions: pose)
        for name in ["bufVtTop4SlotB", "bufEeTop4B", "bufEeRevB"] {
            let history = try buffer(engine, name)
            memset(history.contents(), 0xff, history.length)
        }
    }

    func testCreaseProbeDuringReuseNeedsSeedOrRelativeTravel() throws {
        // Vertex 3 faces the opposite side of the hinge (face 0). Disconnected
        // face 2 can seed a warm row without exposing face 0 via adjacency.
        let p: [Float] = [0,0,0, 0.01,0,0, 0,0.01,0, 0,0,0.0001] + tri(0.004)
        let f: [UInt32] = [0,1,2, 2,1,3, 4,5,6]
        let cases: [(warm: Bool, dz: Float, expected: [UInt32])] = [
            (false, 0, []), (false, 0.0001, [0]),
            (true, 0, [0, 2]), (true, 0.0001, [0, 2])
        ]
        for k in [4, 8] {
            let engine = try detector(p, f, k)
            let ids = try buffer(engine, "bufReordToOrigV").contents().assumingMemoryBound(to: UInt32.self)
            let row = try XCTUnwrap((0..<engine.mesh.vertexCount).first { ids[$0] == 3 })
            let seed = try compactFaceSlot(engine, face: 2)
            for (warm, dz, expected) in cases {
                try clearHistoryAfterDiscovery(engine, pose: p)
                if warm {
                    let vt = try buffer(engine, "bufVtTop4SlotB").contents().assumingMemoryBound(to: UInt32.self)
                    vt[row * k] = seed
                }
                var next = p
                next[3 * 3 + 2] += dz
                let result = engine.detect(positions: next)
                let s = try state(engine)
                XCTAssertEqual(s.mode, 0)
                XCTAssertEqual(s.age, 1)
                XCTAssertEqual(s.budget, dz, accuracy: 1e-8)
                let hits = zip(result.vtV, result.vtF).compactMap { $0 == 3 ? $1 : nil }.sorted()
                XCTAssertEqual(hits, expected, "K=\(k), warm=\(warm), dz=\(dz)")
            }
        }
    }

    func testColdHingeAndThreeFaceFanDuringReuse() throws {
        for k in [4, 8] {
            for fan in [false, true] {
                var p: [Float] = fan
                    ? [0,0,0, 0.007,0,0, 0.007,0.007,0, 0.007,0.007,0.007, 0,0,0.0027]
                    : [0,0,0, 0.01,0,0, 0,0.01,0, 0,0,0.0027]
                let f: [UInt32] = fan ? [0,1,2, 2,1,3, 2,3,4] : [0,1,2, 2,1,3]
                let engine = try detector(p, f, k)
                let reference = try detector(p, f, k)
                let empty = engine.detect(positions: p)
                XCTAssertTrue(empty.vtV.isEmpty && empty.ee0.isEmpty)
                p[p.count - 1] = 0.0001
                let expected = reference.detect(positions: p)
                XCTAssertEqual(expected.vtV.count, 2)
                XCTAssertEqual(expected.ee0.count, fan ? 3 : 2)
                for step in 1...5 {
                    checkPairs(engine.detect(positions: p), expected)
                    let s = try state(engine)
                    XCTAssertEqual(s.mode, 0)
                    XCTAssertEqual(s.age, UInt32(step))
                    XCTAssertEqual(s.budget, 0.0026, accuracy: 1e-8)
                }
                // The face opposite the last vertex is horizontal. Its distance
                // is the z coordinate, including at the exact crease boundary.
                let last = UInt32(p.count / 3 - 1)
                for z in [Float(0.0024).nextDown, 0.0024, Float(0.0024).nextUp] {
                    engine.reset()
                    p[p.count - 1] = 0.0027
                    _ = engine.detect(positions: p)
                    p[p.count - 1] = 0.0023
                    _ = engine.detect(positions: p)
                    p[p.count - 1] = z
                    let result = engine.detect(positions: p)
                    XCTAssertEqual(try state(engine).mode, 0)
                    XCTAssertEqual(zip(result.vtV, result.vtF).contains { $0 == last && $1 == 0 }, z < 0.0024)
                }
            }
        }
    }

    // On odd step 1, extract the sole winning reverse hint and remove all
    // other history. On step 2 it must be consumed exactly once.
    private func isolateHint(_ engine: FastCollisionEngine, slot: Int, writer: UInt32, keep: Bool,
                             pose: [Float], full: Bool = false) throws {
        let map = try buffer(engine, "bufOrigToReordE").contents().assumingMemoryBound(to: UInt32.self)
        let row = Int(map[0]) * 4
        let hints = try buffer(engine, "bufEeRevA").contents().assumingMemoryBound(to: UInt32.self)
        let won = hints[row + slot]
        XCTAssertEqual(won, writer)
        for name in ["bufVtTop4SlotA", "bufEeTop4A", "bufEeRevA"] {
            let storage = try buffer(engine, name)
            memset(storage.contents(), 0xff, storage.length)
        }
        if keep { hints[row + slot] = won }
        let result = engine.detect(positions: pose)
        XCTAssertEqual(try state(engine).mode, full ? 1 : 0)
        if full { XCTAssertTrue(result.vtV.isEmpty) }
        XCTAssertEqual(zip(result.ee0, result.ee1).contains { $0 == 0 && $1 == writer }, keep)
        XCTAssertEqual(hints[row + slot], UInt32.max)
    }

    func testReverseHintCollisionUsesMinimumOriginalEdgeID() throws {
        var rest = [Float]()
        for i in 0..<12 {
            rest += tri(0, x: (2...10).contains(i) ? Float(i - 1) * 0.2 : 0)
        }
        // Put the smaller original edge in the last component, so minimizing
        // the reordered IDs would select the wrong writer.
        var f = (0..<36).map(UInt32.init)
        for i in 0..<3 { f.swapAt(3 + i, 33 + i) }
        var p0 = rest
        p0[9..<18] = ArraySlice(tri(-0.70 * r))
        p0[99..<108] = [-0.003, 0, 1.02 * r, 0, 0, 0.99 * r, 0, -0.003, 1.02 * r]
        var p1 = p0
        p1[101] = 0.60 * r
        p1[107] = 0.60 * r
        for k in [4, 8] {
            let engine = try detector(rest, f, k)
            let map = try buffer(engine, "bufOrigToReordE").contents().assumingMemoryBound(to: UInt32.self)
            XCTAssertGreaterThan(map[5], map[33])
            let hints = try buffer(engine, "bufEeRevA").contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
            var control = p0
            control[99..<108] = ArraySlice(tri(2 * r))
            _ = engine.detect(positions: control)
            _ = engine.detect(positions: control)
            XCTAssertEqual(hints[Int(map[0])][2], 33)
            // Edges 5 and 33 both target edge 0's slot (writer + 1) mod 4.
            for run in 0...5 {
                engine.reset()
                let first = engine.detect(positions: p0)
                XCTAssertFalse(zip(first.ee0, first.ee1).contains { $0 == 0 && $1 == 5 })
                _ = engine.detect(positions: p1)
                XCTAssertEqual(try state(engine).mode, 0)
                XCTAssertEqual(hints[Int(map[0])], SIMD4<UInt32>(3, 4, 5, 34))
                try isolateHint(engine, slot: 2, writer: 5, keep: run < 5, pose: p1)
            }

            // The same collision must also resolve on full discovery and
            // VT-only refresh. Move two distant triangles to trigger only T.
            engine.reset()
            _ = engine.detect(positions: p1)
            let full = try buffer(engine, "bufEeRevB").contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
            XCTAssertEqual(full[Int(map[0])][1], 5)
            var moved = p1
            for j in 6..<12 { moved[3 * j + 2] = (j < 9 ? 0.25 : -0.25) * r }
            _ = engine.detect(positions: moved)
            XCTAssertEqual(try state(engine).mode, 2)
            try isolateHint(engine, slot: 2, writer: 5, keep: true, pose: moved)

            // Force full discovery with only two long edges crossing in
            // projection. No VT seed or virtual sample can reveal the pair.
            var crossed = rest
            for v in 0...2 {
                crossed[3 * v] = UInt32(v) == engine.mesh.edges[1] ? 0.04 : -0.04
                crossed[3 * v + 1] = engine.mesh.edges.prefix(2).contains(UInt32(v)) ? 0.30 : 0.303
            }
            for v in 33...35 {
                crossed[3 * v] = engine.mesh.edges[10...11].contains(UInt32(v)) ? 0 : 0.003
                crossed[3 * v + 1] = UInt32(v) == engine.mesh.edges[11] ? 0.34 : 0.26
                crossed[3 * v + 2] = 0.003
            }
            for keep in [false, true] {
                engine.reset()
                _ = engine.detect(positions: p0)
                _ = engine.detect(positions: p1)
                try isolateHint(engine, slot: 2, writer: 5, keep: keep, pose: crossed, full: true)
            }
        }
    }

    func testOddReuseScattersSecondAndUpperHalfSlots() throws {
        // Owner face 0 is behind one, four or five closer blockers at the
        // writer's endpoint. The blockers are outside face 0's query radius.
        for (k, rank) in [(4, 1), (8, 1), (8, 4), (8, 5)] {
            let zs: [Float] = [0] + (0..<rank).map { 0.0105 + 0.0005 * Float($0) } + [0.0065]
            let p = zs.flatMap { tri($0) }
            let engine = try detector(p, (0..<(3 * zs.count)).map(UInt32.init), k, radius: 0.01)
            let writer = UInt32(3 * (rank + 1))
            _ = engine.detect(positions: p)
            let hits = engine.detect(positions: p)
            let vt = zip(hits.vtV, hits.vtF).compactMap { $0 == writer ? $1 : nil }
            XCTAssertEqual(vt.firstIndex(of: 0), rank)
            let slot = (Int(writer) + 1 + (rank & 3) + 2 * (rank / 4)) & 3
            try isolateHint(engine, slot: slot, writer: writer, keep: true, pose: p)
        }
    }

    func testSplitHighRecallIndependentBudgetsAndCombinedReplay() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue()
        else { throw XCTSkip("Requires Metal") }
        // A hinge and four stacked triangles. The last two triangles are a separate body.
        let f: [UInt32] = [0,1,2, 2,1,3] + (4..<16).map(UInt32.init)
        let ids = [UInt32](repeating: 0, count: 10) + [UInt32](repeating: 1, count: 6)
        func pose(_ hinge: Float, _ a: Float, _ b: Float) -> [Float] {
            var p: [Float] = [0,0,0, 0.01,0,0, 0,0.01,0, 0,0,hinge]
            for z in [-a, a, -b, b] { p += tri(z * r, x: 0.05) }
            return p
        }
        let frames = [pose(0.0027, 0.45, 0.30), pose(0.0001, 0.45, 0.30),
                      pose(0.0001, 0.66, 0.66), pose(0.0001, 0.45, 0.30), pose(0.0001, 0.20, 0.15)]
        let mesh = CollisionMesh(restPositions: frames[0], faces: f)
        let own = SplitSearchConfig(topK: 4, queryRadius: r, meshletHighRecall: true)
        let other = SplitSearchConfig(topK: 8, queryRadius: 1.2 * r, meshletHighRecall: true)
        let split = try SplitCollisionEngine(device: device, queue: queue, mesh: mesh, bodyIds: ids,
                                            selfSearch: own, externalSearch: other, maxVtPairs: 128, maxEePairs: 128)
        let selfOnly = try XCTUnwrap(split.selfEngine)
        let external = try XCTUnwrap(split.externalEngine)
        XCTAssertEqual(try buffer(selfOnly, "bufReordVertCrease8").length, 32 * mesh.vertexCount)
        XCTAssertNil(Mirror(reflecting: try workspace(external)).descendant("bufReordVertCrease8") as? MTLBuffer)
        var expected = [[[UInt64]]]()
        for (i, p) in frames.enumerated() {
            let result = split.detect(positions: p)
            let a = try XCTUnwrap(result.selfContacts), b = try XCTUnwrap(result.externalContacts)
            // On the last step 0.50r exceeds the self budget, but not 0.45 * 1.2r.
            XCTAssertEqual(try state(selfOnly).mode, [1, 0, 2, 2, 2][i])
            XCTAssertEqual(try state(external).mode, [1, 0, 2, 2, 0][i])
            XCTAssertEqual(zip(a.vtV, a.vtF).contains { $0 == 3 && $1 == 0 }, i > 0)
            for (res, cross, k) in [(a, false, 4), (b, true, 8)] {
                for (v, face) in zip(res.vtV, res.vtF) {
                    XCTAssertEqual(ids[Int(v)] != ids[Int(f[3 * Int(face)])], cross)
                }
                for (e, g) in zip(res.ee0, res.ee1) {
                    XCTAssertEqual(ids[Int(mesh.edges[2 * Int(e)])] != ids[Int(mesh.edges[2 * Int(g)])], cross)
                }
                for owners in [res.vtV, res.ee0] {
                    XCTAssertLessThanOrEqual(Dictionary(grouping: owners, by: { $0 }).values.map(\.count).max() ?? 0, k)
                }
            }
            let vt = pairs(a.vtV + b.vtV, a.vtF + b.vtF), ee = pairs(a.ee0 + b.ee0, a.ee1 + b.ee1)
            XCTAssertEqual(vt.count, Set(vt).count)
            XCTAssertEqual(ee.count, Set(ee).count)
            XCTAssertEqual([vt.count, ee.count], [[36,54], [38,56], [14,20], [38,56], [38,56]][i])
            expected.append([vt, ee])
        }

        for limit in [128, 1, 128] {
            split.reset()
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder(dispatchType: .concurrent))
            var outputs = [[MTLBuffer]]()
            for p in frames {
                let pos = try XCTUnwrap(device.makeBuffer(bytes: p, length: p.count * 4, options: .storageModeShared))
                let out = try (0..<5).map { _ in try XCTUnwrap(device.makeBuffer(length: 129 * 4, options: .storageModeShared)) }
                for b in out { memset(b.contents(), 0xff, b.length) }
                outputs.append(out)
                XCTAssertTrue(split.encodeCombinedDetect(encoder: enc, positions: pos,
                    vtPairV: out[0], vtPairF: out[1], eePair0: out[2], eePair1: out[3], counters: out[4],
                    maxVtPairs: limit, maxEePairs: limit))
                enc.memoryBarrier(scope: .buffers)
            }
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            XCTAssertEqual(cmd.status, .completed)
            for (i, out) in outputs.enumerated() {
                let counts = out[4].contents().assumingMemoryBound(to: UInt32.self)
                for kind in 0...1 {
                    let wanted = expected[i][kind]
                    XCTAssertEqual(Int(counts[kind]), wanted.count)
                    let n = min(limit, wanted.count)
                    func values(_ index: Int) -> [UInt32] {
                        let ptr = out[index].contents().assumingMemoryBound(to: UInt32.self)
                        XCTAssertEqual(ptr[n], UInt32.max)
                        return Array(UnsafeBufferPointer(start: ptr, count: n))
                    }
                    let got = pairs(values(2 * kind), values(2 * kind + 1))
                    if limit == 1 { XCTAssertTrue(wanted.contains(got[0])) }
                    else { XCTAssertEqual(got, wanted) }
                }
            }
        }
    }

    func testEmptyMotionAndVariantIsolation() throws {
        let empty = try detector([], [], 4)
        for step in 0...6 {
            let result = empty.detect(positions: [])
            let s = try state(empty)
            XCTAssertTrue(result.vtV.isEmpty && result.ee0.isEmpty)
            XCTAssertEqual(s.mode, step % 6 == 0 ? 1 : 0)
            XCTAssertEqual(s.age, UInt32(step % 6))
            XCTAssertEqual(s.budget, 0)
        }

        for k in [4, 8] {
            let engine = try detector(layers(1.1), faces, k)
            for (high, spatial) in [(false, false), (true, false), (true, true), (true, false), (false, false)] {
                engine.config.meshletHighRecall = high
                engine.config.meshletSpatialDiscovery = spatial
                engine.reset()
                _ = engine.detect(positions: layers(1.1))
                let mk = try workspace(engine)
                let regular = high && !spatial
                XCTAssertEqual(mk.regularHigh, regular)
                for key in ["bufMotionPartials", "bufOrigToReordE", "bufReordVertCrease8"] {
                    XCTAssertEqual(Mirror(reflecting: mk).descendant(key) as? MTLBuffer != nil, regular)
                }
                let result = engine.detect(positions: layers(0.4))
                XCTAssertEqual(try state(engine).mode, regular ? 2 : (spatial ? 1 : 0))
                XCTAssertEqual(result.vtV.count, high ? 6 : 0)
                XCTAssertEqual(result.ee0.count, high ? 9 : 0)
            }
        }
    }

    func testVirtualMidpointUsesFourEndpointAndFaceSlots() throws {
        // One long edge, one virtual midpoint. The fourth triangle is
        // farthest from that midpoint, but closest to the edge itself.
        var p: [Float] = [-0.01,0,0, 0.01,0,0, 0,-0.003,0]
        p += tri(0.001) + tri(0.002) + tri(0.003) + tri(0.0005, x: 0.005)
        for k in [4, 8] {
            let engine = try detector(p, (0..<15).map(UInt32.init), k)
            let mesh = engine.mesh
            let row = mesh.vertexCount * k
            let input = try buffer(engine, "bufVtTop4SlotB")
            let output = try buffer(engine, "bufVtTop4SlotA")
            XCTAssertEqual(input.length, (mesh.vertexCount + 1) * k * 4)
            let prev = input.contents().assumingMemoryBound(to: UInt32.self)
            let next = output.contents().assumingMemoryBound(to: UInt32.self)
            let sample = try buffer(engine, "bufVirtSampleInfo").contents().assumingMemoryBound(to: UInt32.self)
            let slots = try (1...4).map { try compactFaceSlot(engine, face: $0) }

            // Isolate z/w of either endpoint. Disconnected faces cannot
            // enter through face adjacency or through a local crease row.
            for endpoint in [sample[0], sample[1]] {
                for count in 2...4 {
                    try clearHistoryAfterDiscovery(engine, pose: p)
                    for i in 0..<count { prev[Int(endpoint) * k + i] = slots[i] }
                    _ = engine.detect(positions: p)
                    XCTAssertEqual(try state(engine).mode, 0)
                    XCTAssertEqual(Set((0..<count).map { next[row + $0] }), Set(slots.prefix(count)))
                    if count < k { XCTAssertEqual(next[row + count], UInt32.max) }
                }
            }

            // Now give only the virtual midpoint a history. Its fourth
            // physical face must seed forward EE even on odd K=4 reuse.
            let longEdge = mesh.faceEdges[0]
            let lastEdges = Set(mesh.faceEdges[12...14])
            for count in [3, 4] {
                try clearHistoryAfterDiscovery(engine, pose: p)
                for i in 0..<count { prev[row + i] = slots[i] }
                let result = engine.detect(positions: p)
                XCTAssertEqual(try state(engine).mode, 0)
                XCTAssertEqual(next[row + 3], count == 4 ? slots[3] : UInt32.max)
                XCTAssertEqual(zip(result.ee0, result.ee1).contains { $0 == longEdge && lastEdges.contains($1) }, count == 4)
            }
        }
    }

    func testOverflowEighthNeighborPropagatesOnlyItsLeader() throws {
        let n = 12
        var p: [Float] = [0, 0, 0]
        var f = [UInt32]()
        for i in 0..<n {
            let a = 2 * Float.pi * Float(i) / Float(n)
            p += [0.005 * cos(a), 0.005 * sin(a), 0]
            f += [0, UInt32(i + 1), UInt32((i + 1) % n + 1)]
        }
        p += tri(0.004)
        f += [13, 14, 15]
        for k in [4, 8] {
            let engine = try detector(p, f, k)
            XCTAssertTrue(engine.mesh.hasVertAdjOverflow)
            let ids = try buffer(engine, "bufReordToOrigV").contents().assumingMemoryBound(to: UInt32.self)
            let hub = try XCTUnwrap((0..<engine.mesh.vertexCount).first { ids[$0] == 0 })
            let ring = try buffer(engine, "bufReordVertAdj8").contents().assumingMemoryBound(to: UInt32.self)
            let marker = ring[hub * 8 + 7]
            XCTAssertEqual(marker >> 31, 1)
            let eighth = Int(ring[Int(marker & 0x7fff_ffff) + 1])
            XCTAssertFalse([1, 4].contains(hub ^ eighth))
            let history = try buffer(engine, "bufVtTop4SlotB")
            let slots = history.contents().assumingMemoryBound(to: UInt32.self)
            for rank in 0...1 {
                engine.reset()
                let first = engine.detect(positions: p)
                XCTAssertTrue(zip(first.vtV, first.vtF).contains { $0 == 0 && $1 == n })
                let target = slots[k * hub]
                memset(history.contents(), 0xff, history.length)
                slots[k * eighth + rank] = target
                let reuse = engine.detect(positions: p)
                XCTAssertEqual(try state(engine).mode, 0)
                XCTAssertEqual(zip(reuse.vtV, reuse.vtF).contains { $0 == 0 && $1 == n }, rank == 0)
            }
        }
    }
}
