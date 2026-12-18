import Metal
import XCTest
import FastCollision
@testable import FastCollisionC

final class SignedTransportBindingTests: XCTestCase {
    func testRejectedSwitchCanReturnToBVH8() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let xyz: [Float] = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0.25, 0.25, 0.001]
        // The Swift mesh counts complete triples. A trailing scalar leaves
        // BVH8's four vertices intact but fails SignedTopology's shape check.
        let mesh = CollisionMesh(restPositions: xyz + [0], faces: [0, 1, 2])
        let engine = try FastCollisionEngine(device: device, mesh: mesh,
                                              config: CollisionConfig(backend: .bvh8))
        XCTAssertThrowsError(try engine.prepareSignedTransport())
        let detector = Unmanaged.passRetained(FcdBox(engine)).toOpaque()
        defer { fcd_destroy(detector) }
        var vertex = UInt32.max, face = UInt32.max
        func detect() -> Int32 {
            fcd_detect_sized(detector, xyz, 0.01, &vertex, &face, nil, nil, 1, 0, nil)
        }
        XCTAssertEqual(detect(), 0)
        XCTAssertEqual(vertex, 3)
        XCTAssertEqual(face, 0)
        fcd_set_backend(detector, CollisionBackend.signedTransport.rawValue)
        vertex = .max
        face = .max
        let step = engine.stepCounter
        XCTAssertNotEqual(detect(), 0)
        XCTAssertNotEqual(fcd_detect(detector, xyz, 0.01, nil, nil, nil, nil, nil), 0)
        XCTAssertEqual(vertex, .max)
        XCTAssertEqual(face, .max)

        var buffers = [UnsafeMutableRawPointer]()
        defer { for buf in buffers { fcd_metal_buffer_destroy(buf) } }
        let pos = try xyz.withUnsafeBytes { try XCTUnwrap(fcd_metal_buffer_create(detector, $0.baseAddress, $0.count)) }
        buffers.append(pos)
        for _ in 0..<5 {
            buffers.append(try XCTUnwrap(fcd_metal_buffer_create(detector, nil, 16)))
        }
        let command = try XCTUnwrap(fcd_metal_command_buffer_create(detector))
        func encode() -> Int32 {
            fcd_metal_encode_detect(detector, command, pos, 0.01, buffers[1], buffers[2],
                                    buffers[3], buffers[4], buffers[5], 1, 1)
        }
        XCTAssertEqual(encode(), -1)
        XCTAssertEqual(engine.stepCounter, step)
        fcd_set_backend(detector, CollisionBackend.bvh8.rawValue)
        XCTAssertEqual(encode(), 1)
        XCTAssertEqual(fcd_metal_command_buffer_run(command, nil), 0)
        XCTAssertEqual(detect(), 0)
        XCTAssertEqual(vertex, 3)
        XCTAssertEqual(face, 0)
    }
}
