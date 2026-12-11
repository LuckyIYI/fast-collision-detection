import XCTest
import Metal
@testable import FastCollision

final class MeshletCcdTests: XCTestCase {
    /// Two fast-moving sheets tunnel completely past each other between t=0 (y = +0.05)
    /// and t=1 (y = -0.05). Single-frame DCD at t=0 and t=1 reports 0 pairs;
    /// GPU Meshlet-ST-CCD must catch 100% of VT and EE tunneling contacts with 0 invalid pairs.
    func testHighSpeedTunnelingCaughtWithZeroInvalid() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let n = 12
        var rest = [Float](), faces = [UInt32]()
        for layer in 0..<2 {
            let y0: Float = (layer == 0) ? 0.0 : 0.05
            for j in 0..<n {
                for i in 0..<n {
                    rest += [(Float(i) / Float(n - 1) - 0.5) * 0.2, y0, (Float(j) / Float(n - 1) - 0.5) * 0.2]
                }
            }
            let off = UInt32(layer * n * n)
            for j in 0..<(n - 1) {
                for i in 0..<(n - 1) {
                    let a = off + UInt32(j * n + i), b = a + 1, c = a + UInt32(n), d = c + 1
                    faces += [a, c, b, b, c, d]
                }
            }
        }
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        var pos1 = rest
        for v in (n * n)..<mesh.vertexCount {
            pos1[v * 3 + 1] = -0.05
            pos1[v * 3 + 0] += 0.007
        }

        let engine = try FastCollisionEngine(device: device, mesh: mesh,
                                             config: CollisionConfig(backend: .meshletKnn, queryRadius: 0.002))
        let dcd0 = engine.detect(positions: rest, queryRadius: 0.002)
        let dcd1 = engine.detect(positions: pos1, queryRadius: 0.002)
        XCTAssertEqual(dcd0.vtV.count, 0)
        XCTAssertEqual(dcd1.vtV.count, 0)

        let ccdOurs    = engine.detectCCD(positions0: rest, positions1: pos1, queryRadius: 0.002, mode: .stHull)
        let ccdRootGjk = engine.detectCCD(positions0: rest, positions1: pos1, queryRadius: 0.002, mode: .rootGJK)

        XCTAssertGreaterThan(ccdOurs.vtV.count, 200)
        XCTAssertGreaterThan(ccdOurs.ee0.count, 200)

        func packSet(_ a: [UInt32], _ b: [UInt32]) -> Set<UInt64> {
            Set(zip(a, b).map { (UInt64($0.0) << 32) | UInt64($0.1) })
        }
        let vtOurs    = packSet(ccdOurs.vtV, ccdOurs.vtF)
        let vtRootGjk = packSet(ccdRootGjk.vtV, ccdRootGjk.vtF)
        let eeOurs    = packSet(ccdOurs.ee0, ccdOurs.ee1)
        let eeRootGjk = packSet(ccdRootGjk.ee0, ccdRootGjk.ee1)

        XCTAssertEqual(vtOurs.count, ccdOurs.vtV.count)
        XCTAssertEqual(eeOurs.count, ccdOurs.ee0.count)
        XCTAssertEqual(vtRootGjk, vtOurs)
        XCTAssertEqual(eeRootGjk, eeOurs)

        for k in 0..<ccdOurs.vtV.count {
            let v = ccdOurs.vtV[k], f = Int(ccdOurs.vtF[k])
            XCTAssertNotEqual(v, mesh.faces[f * 3])
            XCTAssertNotEqual(v, mesh.faces[f * 3 + 1])
            XCTAssertNotEqual(v, mesh.faces[f * 3 + 2])
        }
        for k in 0..<ccdOurs.ee0.count {
            let e0 = Int(ccdOurs.ee0[k]), e1 = Int(ccdOurs.ee1[k])
            XCTAssertLessThan(e0, e1)
            let u0 = mesh.edges[e0 * 2], u1 = mesh.edges[e0 * 2 + 1]
            let v0 = mesh.edges[e1 * 2], v1 = mesh.edges[e1 * 2 + 1]
            XCTAssertTrue(u0 != v0 && u0 != v1 && u1 != v0 && u1 != v1)
        }
    }

    /// Asynchronous path crossing (paths cross in 3D at t=0.2 vs t=0.8) must report 0 collisions.
    func testAsynchronousPathCrossingRejected() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let rest: [Float] = [
            -0.02, 0.0, -0.01,   -0.01, 0.0, -0.01,   -0.015, 0.0, 0.01,
            0.05, 0.001, -0.08,  0.06, 0.001, -0.08,  0.055, 0.001, -0.06
        ]
        let pos1: [Float] = [
            0.18, 0.0, -0.01,    0.19, 0.0, -0.01,    0.185, 0.0, 0.01,
            0.05, 0.001, 0.04,   0.06, 0.001, 0.04,   0.055, 0.001, 0.06
        ]
        let faces: [UInt32] = [0, 1, 2, 3, 4, 5]
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        let engine = try FastCollisionEngine(device: device, mesh: mesh)
        let res = engine.detectCCD(positions0: rest, positions1: pos1, queryRadius: 0.0005, mode: .stHull)
        XCTAssertEqual(res.vtV.count, 0)
        XCTAssertEqual(res.ee0.count, 0)
    }

    /// Fix 1: Connected multi-turn helical ribbon overlapping at t=0.5 must detect 60 VT / 130 EE even at r = 0.
    func testWindingRibbonZeroAndNearThreshold() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        var p = [Float](repeating: 0, count: 54)
        var q = [Float](repeating: 0, count: 54)
        var f = [UInt32]()
        let dx: [Float] = [1, 0, -1, 0], dy: [Float] = [0, 1, 0, -1]
        for j in 0...8 {
            for k in 0..<2 {
                let i = j * 2 + k
                p[3 * i] = (0.10 + 0.02 * Float(k)) * dx[j % 4]
                p[3 * i + 1] = (0.10 + 0.02 * Float(k)) * dy[j % 4]
                p[3 * i + 2] = 0.003 * Float(j)
                q[3 * i] = p[3 * i]
                q[3 * i + 1] = p[3 * i + 1]
                q[3 * i + 2] = -p[3 * i + 2]
            }
        }
        for j in 0..<8 {
            let i = UInt32(j * 2)
            f += [i, i + 1, i + 2, i + 1, i + 3, i + 2]
        }
        let mesh = CollisionMesh(restPositions: p, faces: f)
        let engine = try FastCollisionEngine(device: device, mesh: mesh)
        for r: Float in [0.0, 1.0e-6, 2.0e-5] {
            engine.reset()
            let res = engine.detectCCD(positions0: p, positions1: q, queryRadius: r)
            XCTAssertEqual(res.vtV.count, 60)
            XCTAssertEqual(res.ee0.count, 130)
        }
    }

    /// Fix 2 & Fix 5: Collapsed/collinear triangles and isolated crossing vertices.
    func testCollapsedTrianglesAndIsolatedVertices() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let perms: [[UInt32]] = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]]
        for tri in perms {
            let collapsed: [Float] = [0, 0, 0,  0, 0, 0,  0.1, 0, 0,  0.05, 0.001, 0]
            let mesh = CollisionMesh(restPositions: collapsed, faces: tri)
            let engine = try FastCollisionEngine(device: device, mesh: mesh)
            let res = engine.detectCCD(positions0: collapsed, positions1: collapsed, queryRadius: 0.002)
            XCTAssertEqual(res.vtV.count, 1)
            XCTAssertEqual(res.vtV.first, 3)
        }

        let s: [Float] = [0, 0, 0,  0.1, 0, 0,  0, 0.1, 0,  0.02, 0.02,  0.1]
        let t: [Float] = [0, 0, 0,  0.1, 0, 0,  0, 0.1, 0,  0.02, 0.02, -0.1]
        let isoMesh = CollisionMesh(restPositions: s, faces: [0, 1, 2])
        let isoEngine = try FastCollisionEngine(device: device, mesh: isoMesh)
        let isoRes = isoEngine.detectCCD(positions0: s, positions1: t, queryRadius: 0.002)
        XCTAssertEqual(isoRes.vtV.count, 1)
        XCTAssertEqual(isoRes.ee0.count, 0)
    }

    /// Fix 3: Dense coincident triangles auto-growth (`detectCCD`), overflow detection & retry (`detectCCDRaw`),
    /// and raw encoder active-pair queue growth (`encodeDetectCCD` + `reserveCcdActivePairs`).
    func testDenseCapacitiesAndEncoderRetry() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let n = 240
        let expVt = 3 * n * (n - 1)         // 172,080
        let expEe = 9 * n * (n - 1) / 2     // 258,120
        var pos = [Float](repeating: 0, count: n * 9)
        var faces = [UInt32](repeating: 0, count: n * 3)
        for l in 0..<n {
            pos[9 * l + 3] = 0.125
            pos[9 * l + 7] = 0.125
            for k in 0..<3 { faces[3 * l + k] = UInt32(3 * l + k) }
        }
        let mesh = CollisionMesh(restPositions: pos, faces: faces)
        let engine = try FastCollisionEngine(device: device, mesh: mesh)

        // 1. Swift detectCCD auto-grows beyond initial 65,536 / 131,072 caps
        let autoRes = engine.detectCCD(positions0: pos, positions1: pos, queryRadius: 0.002)
        XCTAssertEqual(autoRes.vtV.count, expVt)
        XCTAssertEqual(autoRes.ee0.count, expEe)

        // 2. detectCCDRaw detects small-capacity overflow and succeeds on exact retry
        let engineRaw = try FastCollisionEngine(device: device, mesh: mesh)
        var smallV = [UInt32](repeating: 0, count: 4096)
        var smallF = [UInt32](repeating: 0, count: 4096)
        var small0 = [UInt32](repeating: 0, count: 4096)
        var small1 = [UInt32](repeating: 0, count: 4096)
        let firstTry = pos.withUnsafeBufferPointer { p in
            engineRaw.detectCCDRaw(
                positions0Ptr: p.baseAddress!, positions1Ptr: p.baseAddress!,
                queryRadius: 0.002,
                outVtV: &smallV, outVtF: &smallF, outEe0: &small0, outEe1: &small1,
                vtOutputCapacity: 4096, eeOutputCapacity: 4096
            )
        }
        XCTAssertNotNil(firstTry)
        XCTAssertTrue(firstTry!.overflowed)
        XCTAssertEqual(firstTry!.vtCount, expVt)
        XCTAssertEqual(firstTry!.eeCount, expEe)
        XCTAssertEqual(firstTry!.writtenVtCount, 4096)

        var fullV = [UInt32](repeating: 0, count: firstTry!.vtCount)
        var fullF = [UInt32](repeating: 0, count: firstTry!.vtCount)
        var full0 = [UInt32](repeating: 0, count: firstTry!.eeCount)
        var full1 = [UInt32](repeating: 0, count: firstTry!.eeCount)
        let retry = pos.withUnsafeBufferPointer { p in
            engineRaw.detectCCDRaw(
                positions0Ptr: p.baseAddress!, positions1Ptr: p.baseAddress!,
                queryRadius: 0.002,
                outVtV: &fullV, outVtF: &fullF, outEe0: &full0, outEe1: &full1,
                vtOutputCapacity: firstTry!.vtCount, eeOutputCapacity: firstTry!.eeCount
            )
        }
        XCTAssertNotNil(retry)
        XCTAssertFalse(retry!.overflowed)
        XCTAssertEqual(retry!.writtenVtCount, expVt)
        XCTAssertEqual(retry!.writtenEeCount, expEe)

        // 3. Raw encodeDetectCCD + reserveCcdActivePairs on 380 disconnected triangles (72,390 > 65,536 active pairs)
        let n380 = 380
        var p380 = [Float](repeating: 0, count: n380 * 9)
        var f380 = [UInt32](repeating: 0, count: n380 * 3)
        for l in 0..<n380 {
            p380[9 * l + 3] = 0.125; p380[9 * l + 7] = 0.125
            for k in 0..<3 { f380[3 * l + k] = UInt32(3 * l + k) }
        }
        let engEnc = try FastCollisionEngine(device: device, mesh: CollisionMesh(restPositions: p380, faces: f380))
        XCTAssertEqual(engEnc.ccdActivePairCapacity, 65536)
        let bufP = p380.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        let dummyOut = device.makeBuffer(length: 16, options: .storageModeShared)!
        let bufCnt = device.makeBuffer(length: 16, options: .storageModeShared)!

        let cmd1 = engEnc.queue.makeCommandBuffer()!
        let enc1 = cmd1.makeComputeCommandEncoder()!
        engEnc.encodeDetectCCD(encoder: enc1, positions0: bufP, positions1: bufP, queryRadius: 0.002,
                               vtPairV: dummyOut, vtPairF: dummyOut, eePair0: dummyOut, eePair1: dummyOut,
                               counters: bufCnt, maxVtPairs: 0, maxEePairs: 0)
        enc1.endEncoding(); cmd1.commit(); cmd1.waitUntilCompleted()
        let c1 = bufCnt.contents().assumingMemoryBound(to: UInt32.self)
        XCTAssertEqual(c1[2], 72390)
        XCTAssertGreaterThan(Int(c1[2]), engEnc.ccdActivePairCapacity)

        XCTAssertTrue(engEnc.reserveCcdActivePairs(Int(c1[2])))
        XCTAssertGreaterThanOrEqual(engEnc.ccdActivePairCapacity, 72390)
        let cmd2 = engEnc.queue.makeCommandBuffer()!
        let enc2 = cmd2.makeComputeCommandEncoder()!
        engEnc.encodeDetectCCD(encoder: enc2, positions0: bufP, positions1: bufP, queryRadius: 0.002,
                               vtPairV: dummyOut, vtPairF: dummyOut, eePair0: dummyOut, eePair1: dummyOut,
                               counters: bufCnt, maxVtPairs: 0, maxEePairs: 0)
        enc2.endEncoding(); cmd2.commit(); cmd2.waitUntilCompleted()
        XCTAssertEqual(c1[0], UInt32(3 * n380 * (n380 - 1)))
        XCTAssertEqual(c1[1], UInt32(9 * n380 * (n380 - 1) / 2))
    }
}
