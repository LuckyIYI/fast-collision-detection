import FastCollision
import Metal
import XCTest

final class MeshletNonFiniteIsolationTests: XCTestCase {
    private static func key(_ a: UInt32, _ b: UInt32) -> UInt64 {
        (UInt64(a) << 32) | UInt64(b)
    }

    private static func eeKey(_ a: UInt32, _ b: UInt32) -> UInt64 {
        key(min(a, b), max(a, b))
    }

    private static let modes: [(name: String, highRecall: Bool, spatial: Bool, topK: Int)] = [
        ("fast-k4",    false, false, 4),
        ("high-k4",    true,  false, 4),
        ("spatial-k4", true,  true,  4),
        ("fast-k8",    false, false, 8),
        ("high-k8",    true,  false, 8),
        ("spatial-k8", true,  true,  8),
    ]

    private static let nonFiniteCases: [(name: String, value: Float, axes: [Int])] = [
        ("nan_all",  .nan,       [0, 1, 2]),
        ("nan_z",    .nan,       [2]),
        ("pinf_all", .infinity,  [0, 1, 2]),
        ("pinf_z",   .infinity,  [2]),
        ("ninf_z",   -.infinity, [2]),
    ]

    /// Cached faces and edges touching a vertex that becomes NaN or Inf must emit zero pairs
    /// and must not occupy Top-K slots that would evict valid finite VT or EE contacts.
    func testCachedNonFinitePrimitivesDoNotEvictFiniteContacts() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Requires a Metal device")
        }
        let rest: [Float] = [
            // Face 0 (query triangle at z = 0)
            0.000, 0.000, 0.000,
            0.010, 0.000, 0.000,
            0.005, 0.010, 0.000,
            // Faces 1..4 sharing v3 at z = 0.001 (closer than face 5), outer ring at z = 0.0025
            0.005, 0.002, 0.0010,
            0.000, 0.001, 0.0025,
            0.010, 0.001, 0.0025,
            0.002, 0.004, 0.0025,
            0.008, 0.004, 0.0025,
            // Face 5 (completely finite opposing triangle at z = 0.0015)
            0.000, 0.000, 0.0015,
            0.010, 0.000, 0.0015,
            0.005, 0.010, 0.0015,
        ]
        let faces: [UInt32] = [
            0, 1, 2,
            3, 4, 6,
            3, 6, 7,
            3, 7, 5,
            3, 5, 4,
            8, 9, 10,
        ]
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        let badV: UInt32 = 3
        var badFaces = Set<UInt32>()
        for f in 0..<mesh.faceCount {
            if faces[f * 3] == badV || faces[f * 3 + 1] == badV || faces[f * 3 + 2] == badV {
                badFaces.insert(UInt32(f))
            }
        }
        var badEdges = Set<UInt32>()
        var tri0Edges: [UInt32] = []
        var tri5Edges: [UInt32] = []
        for e in 0..<mesh.edgeCount {
            let a = mesh.edges[e * 2], b = mesh.edges[e * 2 + 1]
            if a == badV || b == badV { badEdges.insert(UInt32(e)) }
            if a <= 2 && b <= 2 { tri0Edges.append(UInt32(e)) }
            if a >= 8 && b >= 8 { tri5Edges.append(UInt32(e)) }
        }
        let radius: Float = 0.0075

        for mode in Self.modes {
            let cfg = CollisionConfig(
                backend: .meshletKnn, queryRadius: radius,
                meshletHighRecall: mode.highRecall,
                meshletSpatialDiscovery: mode.spatial,
                stTopK: mode.topK
            )
            for testCase in Self.nonFiniteCases {
                let label = "\(mode.name) \(testCase.name)"
                let engine = try FastCollisionEngine(device: device, mesh: mesh, config: cfg)
                let base = engine.detect(positions: rest, queryRadius: radius)

                var broken = rest
                for ax in testCase.axes { broken[Int(badV) * 3 + ax] = testCase.value }
                let res = engine.detect(positions: broken, queryRadius: radius)

                XCTAssertFalse(res.vtV.contains(badV), label)
                XCTAssertTrue(res.vtF.allSatisfy { !badFaces.contains($0) }, label)
                XCTAssertTrue(res.ee0.allSatisfy { !badEdges.contains($0) }, label)
                XCTAssertTrue(res.ee1.allSatisfy { !badEdges.contains($0) }, label)

                let vtSet = Set(zip(res.vtV, res.vtF).map { Self.key($0, $1) })
                for v: UInt32 in 0..<3 {
                    XCTAssertTrue(vtSet.contains(Self.key(v, 5)), "\(label) lost finite VT (\(v), 5)")
                }
                let eeSet = Set(zip(res.ee0, res.ee1).map { Self.eeKey($0, $1) })
                for a in tri0Edges {
                    for b in tri5Edges {
                        XCTAssertTrue(eeSet.contains(Self.eeKey(a, b)), "\(label) lost finite EE (\(a), \(b))")
                    }
                }

                let recovered = engine.detect(positions: rest, queryRadius: radius)
                XCTAssertEqual(recovered.vtV.count, base.vtV.count, "\(label) VT recovery")
                XCTAssertEqual(recovered.ee0.count, base.ee0.count, "\(label) EE recovery")
            }
        }
    }

    /// One NaN or Inf vertex per sheet must yield no VT or EE pairs touching that vertex or its
    /// incident faces/edges, preserve every clean finite VT and EE contact, and recover on the
    /// next finite frame across all six Meshlet-kNN modes.
    func testNonFiniteVertexYieldsNoPairsAndKeepsFiniteContacts() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Requires a Metal device")
        }
        let n = 10, h: Float = 0.01
        var rest: [Float] = []
        var faces: [UInt32] = []
        for layer in 0..<2 {
            let base = UInt32(rest.count / 3)
            for j in 0...n {
                for i in 0...n {
                    let jx = Float((i * 7 + j * 13 + layer * 3) % 11) * 1.0e-5
                    let jy = Float((i * 11 + j * 5 + layer * 7) % 13) * 1.0e-5
                    let jz = Float((i * 3 + j * 17 + layer * 5) % 17) * 2.0e-5
                    rest += [
                        Float(i) * h + (layer == 1 ? 0.003 : 0) + jx,
                        Float(j) * h + (layer == 1 ? 0.004 : 0) + jy,
                        (layer == 1 ? 0.002 : 0) + jz,
                    ]
                }
            }
            for j in 0..<n {
                for i in 0..<n {
                    let a = base + UInt32(j * (n + 1) + i), b = a + 1
                    let c = a + UInt32(n + 1), d = c + 1
                    faces += [a, b, d, a, d, c]
                }
            }
        }
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        let badVerts: Set<UInt32> = [60, 180]
        var badFaces = Set<UInt32>()
        for f in 0..<mesh.faceCount {
            if badVerts.contains(faces[f * 3]) || badVerts.contains(faces[f * 3 + 1]) || badVerts.contains(faces[f * 3 + 2]) {
                badFaces.insert(UInt32(f))
            }
        }
        var badEdges = Set<UInt32>()
        for e in 0..<mesh.edgeCount {
            if badVerts.contains(mesh.edges[e * 2]) || badVerts.contains(mesh.edges[e * 2 + 1]) {
                badEdges.insert(UInt32(e))
            }
        }

        func cleanVt(_ r: CollisionResult) -> Set<UInt64> {
            var out = Set<UInt64>()
            for (v, f) in zip(r.vtV, r.vtF) {
                if !badVerts.contains(v) && !badFaces.contains(f) {
                    out.insert(Self.key(v, f))
                }
            }
            return out
        }
        func cleanEe(_ r: CollisionResult) -> Set<UInt64> {
            var out = Set<UInt64>()
            for (a, b) in zip(r.ee0, r.ee1) {
                if !badEdges.contains(a) && !badEdges.contains(b) {
                    out.insert(Self.eeKey(a, b))
                }
            }
            return out
        }

        let radius: Float = 0.0075
        for mode in Self.modes {
            let cfg = CollisionConfig(
                backend: .meshletKnn, queryRadius: radius,
                meshletHighRecall: mode.highRecall,
                meshletSpatialDiscovery: mode.spatial,
                stTopK: mode.topK
            )
            let clean = try FastCollisionEngine(device: device, mesh: mesh, config: cfg)
            let expectedCold = clean.detect(positions: rest, queryRadius: radius)
            let expectedWarm = clean.detect(positions: rest, queryRadius: radius)
            XCTAssertFalse(expectedCold.vtV.isEmpty, mode.name)
            XCTAssertFalse(expectedCold.ee0.isEmpty, mode.name)

            for warm in [false, true] {
                let expVt = cleanVt(warm ? expectedWarm : expectedCold)
                let expEe = cleanEe(warm ? expectedWarm : expectedCold)
                for testCase in Self.nonFiniteCases {
                    let label = "\(mode.name) \(warm ? "warm" : "cold") \(testCase.name)"
                    let engine = try FastCollisionEngine(device: device, mesh: mesh, config: cfg)
                    if warm { _ = engine.detect(positions: rest, queryRadius: radius) }
                    var broken = rest
                    for v in badVerts {
                        for ax in testCase.axes { broken[Int(v) * 3 + ax] = testCase.value }
                    }
                    let res = engine.detect(positions: broken, queryRadius: radius)
                    XCTAssertTrue(res.vtV.allSatisfy { !badVerts.contains($0) }, label)
                    XCTAssertTrue(res.vtF.allSatisfy { !badFaces.contains($0) }, label)
                    XCTAssertTrue(res.ee0.allSatisfy { !badEdges.contains($0) }, label)
                    XCTAssertTrue(res.ee1.allSatisfy { !badEdges.contains($0) }, label)
                    XCTAssertTrue(expVt.isSubset(of: cleanVt(res)), "\(label) lost finite VT contacts")
                    XCTAssertTrue(expEe.isSubset(of: cleanEe(res)), "\(label) lost finite EE contacts")

                    let recovered = engine.detect(positions: rest, queryRadius: radius)
                    XCTAssertEqual(recovered.vtV.count, expectedWarm.vtV.count, "\(label) VT recovery")
                    XCTAssertEqual(recovered.ee0.count, expectedWarm.ee0.count, "\(label) EE recovery")
                }
            }
        }
    }

    /// Split-body Meshlet-kNN (MS_BODY_FILTER = 1 and 2) must also isolate non-finite vertices.
    func testSplitMeshletNonFiniteIsolation() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Requires a Metal device")
        }
        var rest: [Float] = []
        var faces: [UInt32] = []
        var bodyIds: [UInt32] = []
        for i in 0..<12 {
            let z = Float(i) * 0.0004
            rest.append(contentsOf: [0, 0, z, 0.005, 0, z, 0, 0.005, z])
            let base = UInt32(3 * i)
            faces.append(contentsOf: [base, base + 1, base + 2])
            let b = UInt32(i % 2)
            bodyIds.append(contentsOf: [b, b, b])
        }
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        let badV: UInt32 = 3
        let badFace: UInt32 = 1
        var badEdges = Set<UInt32>()
        for e in 0..<mesh.edgeCount {
            if mesh.edges[e * 2] == badV || mesh.edges[e * 2 + 1] == badV { badEdges.insert(UInt32(e)) }
        }
        for topK in [4, 8] {
            let engine = try SplitCollisionEngine(
                device: device, mesh: mesh, bodyIds: bodyIds,
                selfSearch: SplitSearchConfig(backend: .meshletKnn, topK: topK, queryRadius: 0.0075),
                externalSearch: SplitSearchConfig(backend: .meshletKnn, topK: topK, queryRadius: 0.0075)
            )
            let (baseSelf, baseExt) = engine.detect(positions: rest)
            XCTAssertFalse(baseSelf?.vtV.isEmpty ?? true, "k=\(topK) self baseline")
            XCTAssertFalse(baseExt?.vtV.isEmpty ?? true, "k=\(topK) ext baseline")

            for testCase in Self.nonFiniteCases {
                let label = "split k=\(topK) \(testCase.name)"
                var broken = rest
                for ax in testCase.axes { broken[Int(badV) * 3 + ax] = testCase.value }
                let (selfRes, extRes) = engine.detect(positions: broken)
                for res in [selfRes, extRes] {
                    guard let r = res else { XCTFail(label); continue }
                    XCTAssertFalse(r.vtV.contains(badV), label)
                    XCTAssertFalse(r.vtF.contains(badFace), label)
                    XCTAssertTrue(r.ee0.allSatisfy { !badEdges.contains($0) }, label)
                    XCTAssertTrue(r.ee1.allSatisfy { !badEdges.contains($0) }, label)
                }
                let (recSelf, recExt) = engine.detect(positions: rest)
                XCTAssertEqual(recSelf?.vtV.count, baseSelf?.vtV.count, "\(label) self VT recovery")
                XCTAssertEqual(recExt?.vtV.count, baseExt?.vtV.count, "\(label) ext VT recovery")
            }
        }
    }
}
