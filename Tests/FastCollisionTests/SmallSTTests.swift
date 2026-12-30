import FastCollision
import Metal
import XCTest

final class SmallSTTests: XCTestCase {
    private let r: Float = 1 / 64

    func testDenseLayersAndReuse() throws {
        guard let gpu = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        for n in [8, 129] {
            // The projected triangles coincide. Distances are absolute height
            // differences. Exchange the fourth and fifth neighbors of v0.
            func frame(_ swap: Bool) -> [Float] {
                var x = [Float]()
                for i in 0..<n {
                    var t = (37 * i) % n
                    if swap && (t == 4 || t == 5) { t = 9 - t }
                    let h = Float(32 + 129*t + t*t) * (r / 65536)
                    x += [h,r/8,r/8, h,3*r/8,r/8, h,r/8,3*r/8]
                }
                return x
            }
            let rest = frame(false)
            let faces = (0..<(3*n)).map { UInt32($0) }
            let mesh = CollisionMesh(restPositions: rest, faces: faces)
            let cfg = CollisionConfig(backend: .stKnn, queryRadius: r, hashStride: 2, stTopK: 4)
            let engine = try FastCollisionEngine(device: gpu, mesh: mesh, config: cfg)
            for swap in [false, true] {
                let result = engine.detect(positions: swap ? frame(true) : rest)
                let vt = zip(result.vtV, result.vtF).compactMap { p in p.0 == 0 ? Int(p.1) : nil }
                let expected = (0..<n).filter { [1,2,3,swap ? 5 : 4].contains((37 * $0) % n) }
                XCTAssertEqual(vt.sorted(), expected, "n=\(n) swap=\(swap)")
                // Each edge owns four partners, except the last two layers
                // which own three and zero per edge, respectively.
                XCTAssertEqual(result.ee0.count, 12*n - 15, "n=\(n) swap=\(swap)")
            }
        }
    }

    func testLastEdgeAtCapacity() throws {
        guard let gpu = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        // Sharing one edge leaves exactly 512 edges. Only the last two
        // triangles are within range, so all nine cross pairs are required.
        var x: [Float] = [-6,-6,0, -4,-6,0, -6,-4,0, -4,-4,0]
        for i in 0..<169 {
            let cell = min(i, 167)
            let u = Float(3 * (cell % 13)), v = Float(3 * (cell / 13))
            let z: Float = i == 168 ? 0.25 : 0
            x += [u,v,z, u+0.25,v,z, u,v+0.25,z]
        }
        let pos = x.map { $0 * r }
        let faces: [UInt32] = [0,1,2, 2,1,3] + (4..<511).map { UInt32($0) }
        let mesh = CollisionMesh(restPositions: pos, faces: faces)
        XCTAssertEqual(mesh.edgeCount, 512)
        let cfg = CollisionConfig(backend: .stKnn, queryRadius: r, hashStride: 1, stTopK: 4)
        let engine = try FastCollisionEngine(device: gpu, mesh: mesh, config: cfg)
        let result = engine.detect(positions: pos)
        XCTAssertEqual(result.vtV.count, 6)
        XCTAssertEqual(result.ee0.count, 9)
        for e in 506...508 {
            let row = zip(result.ee0, result.ee1).compactMap { p in Int(p.0) == e ? Int(p.1) : nil }
            XCTAssertEqual(row.sorted(), [509,510,511], "edge \(e)")
        }
    }
}
