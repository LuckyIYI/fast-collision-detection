import FastCollision
import Metal
import XCTest

final class StKnnSpatialCoverageTests: XCTestCase {
    private func engine(_ rest: [Float], _ radius: Float, stride: Int = 1, k: Int = 4) throws -> FastCollisionEngine {
        guard let gpu = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let ids = (0..<(rest.count / 3)).map { UInt32($0) }
        let mesh = CollisionMesh(restPositions: rest, faces: ids)
        let cfg = CollisionConfig(backend: .stKnn, queryRadius: radius, hashStride: stride, stTopK: k)
        return try FastCollisionEngine(device: gpu, mesh: mesh, config: cfg)
    }

    private func contacts(_ result: CollisionResult, at vertex: Int) -> [UInt32] {
        zip(result.vtV, result.vtF).compactMap { pair in
            pair.0 == UInt32(vertex) ? pair.1 : nil
        }.sorted()
    }

    private func triangle(_ p: inout [Float], _ f: Int, _ x: Float, _ y: Float,
                          _ z: Float, _ w: Float, _ h: Float) {
        p.replaceSubrange((9*f)..<(9*f+9), with: [x,y,z, x+w,y,z, x,y+h,z])
    }

    // Each of these nine layers is needed by at least one query, so no
    // eight-slot sample can provide every answer.
    func testOverflowNearestFour() throws {
        let r: Float = 1/64
        func height(_ i: Int) -> Int { 32 + 64*i + i*i }
        var x = [Float](repeating: 0, count: 81)
        for i in 0..<9 {
            triangle(&x, i, r/8, r/8, Float(height(i)) * (r/1024), r/4, r/4)
        }
        let detector = try engine(x, r)
        let result = detector.detect(positions: x)
        for i in 0..<9 {
            let candidates = (0..<9).filter { $0 != i }
            let order = candidates.sorted { abs(height($0)-height(i)) < abs(height($1)-height(i)) }
            let expected = order.prefix(4).map { UInt32($0) }.sorted()
            XCTAssertEqual(contacts(result, at: 3*i), expected, "layer \(i)")
        }
    }

    // Nine separate targets share one eight-slot bucket. The second frame
    // moves less than r/2, so stride 2 must work without a spatial rebuild.
    func testOverflowBetweenBuildsAndCloneReset() throws {
        let r: Float = 1/128
        var rest = [Float](repeating: 0, count: 90)
        for f in 0..<10 { triangle(&rest, f, 100 + Float(f), 0, 0, 6*r, 8*r) }
        for k in [4,8] {
            let detector = try engine(rest, r, stride: 2, k: k)
            let clone = try FastCollisionEngine(cloning: detector)
            let first = (0..<k).map { UInt32($0) }
            let replaced = Array(first.dropLast()) + [UInt32(8)]
            var x = rest
            // Vertex 27 projects strictly inside each target with weights (1/2, 1/4, 1/4).
            for f in 0..<9 {
                triangle(&x, f, -r/8, -r/8, Float(f+6)*r/32, r/2, r/2)
            }
            triangle(&x, 9, 0, 0, 0, 6*r, 8*r)
            XCTAssertEqual(contacts(detector.detect(positions: x), at: 27), first)
            var y = x
            triangle(&y, 9, 0, 0, -7*r/8, 6*r, 8*r)
            XCTAssertEqual(contacts(clone.detect(positions: y), at: 27), [])
            triangle(&x, 8, -r/8, -r/8, r/32, r/2, r/2)
            XCTAssertEqual(contacts(detector.detect(positions: x), at: 27), replaced)
            detector.reset()
            triangle(&y, 9, 0, 0, -r/2, 6*r, 8*r)
            XCTAssertEqual(contacts(clone.detect(positions: y), at: 27), first)
            XCTAssertEqual(contacts(detector.detect(positions: rest), at: 27), [])
            XCTAssertEqual(contacts(clone.detect(positions: rest), at: 27), [])
        }
    }
}
