import FastCollision
import Metal
import XCTest

/// The BVH8 face tree keeps a second copy of its leaf bounds relative to a frame near vertex 0. A
/// vertex-face contact must be found whatever that frame is. Mirrors testBvhFaceFrameKeepsNearContacts
/// in tests/test_cuda.cpp.
final class Bvh8FaceFrameTests: XCTestCase {
    private let u: Float = 1.0 / 4096

    /// The true distance is inside the 2.4 mm crease radius, but the query's position relative to the
    /// frame is rounded: by up to 2^-9 at 49152 from the frame and by up to 2^-16 at 384.
    func testCreaseContactSurvivesRoundedRelativeQuery() throws {
        for (frameX, queryX) in [(49152, 9 * u), (384, 0.002398)] as [(Float, Float)] {
            let pose = [frameX, 60000, 0, queryX, 60000, 0] + triangle(x: 0, y: 60000, size: 20) + [60, 60050, 50]
            try expectContact("frame x \(frameX)", rest: pose, frames: [pose], faces: [2, 3, 4, 1, 2, 5], radius: 50)
        }
    }

    /// Eight warm faces at 11/4096 tighten the search before face 0 arrives at 9/4096. The far frame
    /// selects the world bounds and the near one the relative bounds.
    func testCloserFaceReplacesWarmFaces() throws {
        func pose(_ frameX: Float, _ x: Float) -> [Float] {
            var p: [Float] = [frameX, 60000, 0, 9 * u, 60000, 0]
            p += triangle(x: x, y: 60000, size: 20)
            for i in 0..<8 { p += triangle(x: 20 * u, y: 60000, size: 20 + Float(i)) }
            return p
        }
        for frameX in [49152, 384] as [Float] {
            let start = pose(frameX, -100)
            try expectContact("warm set, frame x \(frameX)", rest: start, frames: [start, pose(frameX, 0)],
                              faces: (0..<27).map { UInt32($0 + 2) }, radius: 50)
        }
    }

    /// The two radii select the FP16 box test and the distance test.
    func testNonFiniteVertexZeroDoesNotHideFaces() throws {
        for radius in [1.0 / 512, 1.0 / 128] as [Float] {
            let rest = [0, 128, 0, 0, 128, 0] + triangle(x: 1.0 / 1024, y: 128, size: 1)
            for value in [0, .nan, .infinity] as [Float] {
                var pose = rest
                pose[0] = value
                try expectContact("vertex 0 x \(value), radius \(radius)", rest: rest, frames: [pose],
                                  faces: [2, 3, 4], radius: radius)
            }
        }
    }

    private func triangle(x: Float, y: Float, size s: Float) -> [Float] {
        [x, y - s, -s, x, y + s, -s, x, y, 1.5 * s]
    }

    /// Vertex 0 sets the frame, vertex 1 queries, face 0 must be found. Each frame is searched twice
    /// because an amortized search can pick up a face that jumped one search late.
    private func expectContact(_ context: String, rest: [Float], frames: [[Float]], faces: [UInt32],
                               radius: Float, file: StaticString = #filePath, line: UInt = #line) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        for stride in [1, 2] {
            let config = CollisionConfig(backend: .bvh8, queryRadius: radius, bvhStride: stride)
            let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
            var found = false
            for frame in frames {
                for _ in 0..<(2 * stride) {
                    let result = engine.detect(positions: frame)
                    found = zip(result.vtV, result.vtF).contains { $0 == 1 && $1 == 0 }
                }
            }
            XCTAssertTrue(found, "stride \(stride), \(context)", file: file, line: line)
        }
    }
}
