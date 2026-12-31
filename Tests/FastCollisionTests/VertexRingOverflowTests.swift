import FastCollision
import Metal
import XCTest
import simd

/// The crease filter drops pairs that join 1-ring neighbors at or beyond 2.4 mm. It must see every
/// neighbor of a vertex, not only the 8 that fit in a `vertAdj8` row.
final class VertexRingOverflowTests: XCTestCase {
    private static let radius: Float = 0.0075
    private static let modes: [(name: String, config: CollisionConfig)] = {
        var out: [(String, CollisionConfig)] = []
        for (name, backend) in [("st-knn", CollisionBackend.stKnn), ("bvh8", .bvh8),
                                ("grid-hash", .gridHash), ("meshlet-knn", .meshletKnn)] {
            out.append((name, CollisionConfig(backend: backend, queryRadius: radius, hashStride: 1)))
        }
        out.append(("st-knn K8", CollisionConfig(backend: .stKnn, queryRadius: radius, hashStride: 1, stTopK: 8)))
        var fast = CollisionConfig(backend: .bvh8, queryRadius: radius)
        fast.bvhStride = 2
        out.append(("bvh8 stride 2", fast))
        var high = CollisionConfig(backend: .meshletKnn, queryRadius: radius)
        high.meshletHighRecall = true
        out.append(("meshlet-knn high", high))
        var spatial = high
        spatial.meshletSpatialDiscovery = true
        out.append(("meshlet-knn spatial", spatial))
        return out
    }()

    /// Flat discs in the xz plane: a hub with `spokes` neighbors, a ring at `size` and one at 2 `size`.
    private static func discs(_ spokes: Int, copies: Int = 1, size: Float = 0.004, gap: Float = 0.003, shuffled: Bool = false)
        -> (mesh: CollisionMesh, hubs: Set<UInt32>) {
        var p = [Float](), faces = [UInt32](), hubs = [UInt32]()
        for c in 0..<copies {
            // Pairs of discs `gap` apart, so real contacts exist next to the filtered ones.
            let ox = Float(c / 2 % 8) * 5 * size, oz = Float(c / 16) * 5 * size, y = Float(c % 2) * gap
            let base = UInt32(p.count / 3), n = UInt32(spokes)
            hubs.append(base)
            p += [ox, y, oz]
            for (ring, phase) in [(Float(1), Float(0)), (2, 0.5)] {
                for k in 0..<spokes {
                    let a = 2 * Float.pi * (Float(k) + phase) / Float(spokes)
                    p += [ox + ring * size * cos(a), y, oz + ring * size * sin(a)]
                }
            }
            for k in 0..<n {
                let r0 = base + 1 + k, r1 = base + 1 + (k + 1) % n, o0 = r0 + n, o1 = r1 + n
                faces += [base, r0, r1, r0, o0, r1, r1, o0, o1]
            }
        }
        guard shuffled else { return (CollisionMesh(restPositions: p, faces: faces), Set(hubs)) }
        let v = p.count / 3, step = 617  // prime, so i * step % v is a permutation
        var q = p
        for i in 0..<v { for c in 0..<3 { q[i * step % v * 3 + c] = p[i * 3 + c] } }
        let id = { (i: UInt32) in UInt32(Int(i) * step % v) }
        return (CollisionMesh(restPositions: q, faces: faces.map(id)), Set(hubs.map(id)))
    }

    private static func pointTriangle(_ p: SIMD3<Double>, _ a: SIMD3<Double>, _ b: SIMD3<Double>, _ c: SIMD3<Double>) -> Double {
        let n = simd_cross(b - a, c - a)
        if [(a, b), (b, c), (c, a)].allSatisfy({ simd_dot(simd_cross($0.1 - $0.0, p - $0.0), n) >= 0 }) {
            return abs(simd_dot(p - a, n)) / simd_length(n)
        }
        return min(pointSegment(p, a, b), pointSegment(p, b, c), pointSegment(p, c, a))
    }

    private static func pointSegment(_ p: SIMD3<Double>, _ a: SIMD3<Double>, _ b: SIMD3<Double>) -> Double {
        let d = b - a
        return simd_length(p - a - d * min(1, max(0, simd_dot(p - a, d) / simd_dot(d, d))))
    }

    /// Emitted pairs that join 1-ring neighbors and do not come within the crease radius.
    private static func creasePairs(_ mesh: CollisionMesh, _ positions: [Float], _ r: CollisionResult) -> (vt: Int, ee: Int) {
        var ring = [Set<UInt32>](repeating: [], count: mesh.vertexCount)
        for e in 0..<mesh.edgeCount {
            let a = mesh.edges[2 * e], b = mesh.edges[2 * e + 1]
            ring[Int(a)].insert(b)
            ring[Int(b)].insert(a)
        }
        func at(_ v: UInt32) -> SIMD3<Double> {
            SIMD3(Double(positions[3 * Int(v)]), Double(positions[3 * Int(v) + 1]), Double(positions[3 * Int(v) + 2]))
        }
        let crease = 0.0024 * 1.001
        let vt = zip(r.vtV, r.vtF).filter { v, f in
            let t = (0..<3).map { mesh.faces[3 * Int(f) + $0] }
            return t.contains { ring[Int(v)].contains($0) } && pointTriangle(at(v), at(t[0]), at(t[1]), at(t[2])) > crease
        }.count
        // Within one flat disc, segments that do not cross are closest at an endpoint.
        let ee = zip(r.ee0, r.ee1).filter { e, g in
            let a = mesh.edges[2 * Int(e)], b = mesh.edges[2 * Int(e) + 1]
            let c = mesh.edges[2 * Int(g)], d = mesh.edges[2 * Int(g) + 1]
            guard [c, d].contains(where: { ring[Int(a)].contains($0) || ring[Int(b)].contains($0) }) else { return false }
            return min(pointSegment(at(a), at(c), at(d)), pointSegment(at(b), at(c), at(d)),
                       pointSegment(at(c), at(a), at(b)), pointSegment(at(d), at(a), at(b))) > crease
        }.count
        return (vt, ee)
    }

    /// Same disc as scripts/test_high_valence_crease.c, over every mode here.
    func testHubHasNoContactInItsOwnDisc() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        for spokes in [8, 9, 16, 24, 40] {
            let (mesh, hubs) = Self.discs(spokes)
            XCTAssertEqual(mesh.hasVertAdjOverflow, spokes > 8)
            for (name, config) in Self.modes {
                let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
                for step in 0..<3 {
                    let r = engine.detect(positions: mesh.restPositions)
                    XCTAssertEqual(r.vtV.filter(hubs.contains).count, 0, "\(name), \(spokes) spokes, step \(step)")
                }
            }
        }
    }

    /// Many discs, in order and with shuffled IDs (which ST-kNN renumbers). The far gap leaves slots open
    /// for wrong pairs; the 16 mm discs have edges long enough for Meshlet-kNN's virtual samples.
    func testNoCreasePairsAcrossManyHubs() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        for (spokes, size, gap, shuffled) in [(12, Float(0.004), Float(0.003), false), (12, 0.004, 0.003, true),
                                              (12, 0.004, 0.007, true), (40, 0.004, 0.007, true), (32, 0.016, 0.007, true)] {
            let (mesh, _) = Self.discs(spokes, copies: 48, size: size, gap: gap, shuffled: shuffled)
            XCTAssertTrue(mesh.hasVertAdjOverflow)
            for (name, config) in Self.modes {
                let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
                let label = "\(name), \(spokes) spokes, size \(size), gap \(gap), shuffled \(shuffled)"
                for step in 0..<8 {
                    let p = mesh.restPositions.map { $0 + Float(step) * 0.0002 }
                    let r = engine.detect(positions: p)
                    if config.backend == .stKnn && step == 0 { XCTAssertEqual(Self.remaps(engine), shuffled, label) }
                    XCTAssertGreaterThan(r.vtV.count, 0, label)
                    XCTAssertGreaterThan(r.ee0.count, 0, label)
                    let bad = Self.creasePairs(mesh, p, r)
                    XCTAssertEqual(bad.vt, 0, "VT, \(label), step \(step)")
                    XCTAssertEqual(bad.ee, 0, "EE, \(label), step \(step)")
                }
            }
        }
    }

    private static func remaps(_ engine: FastCollisionEngine) -> Bool? {
        guard let opt = Mirror(reflecting: engine).children.first(where: { $0.label == "stKnn" })?.value,
              let ws = Mirror(reflecting: opt).children.first?.value else { return nil }
        return Mirror(reflecting: ws).children.first { $0.label == "remap" }?.value as? Bool
    }
}
