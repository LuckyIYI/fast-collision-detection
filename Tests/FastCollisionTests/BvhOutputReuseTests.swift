import FastCollision
import Metal
import XCTest

final class BvhOutputReuseTests: XCTestCase {
    func testAmortizedStepsRequireReusableOutput() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Every vertex is in range of the opposite face, and every pair of opposing edges is in range.
        let positions: [Float] = [
            0, 0, 0,     0.002, 0, 0,     0, 0.002, 0,
            0, 0, 0.003, 0.002, 0, 0.003, 0, 0.002, 0.003
        ]
        let mesh = CollisionMesh(restPositions: positions, faces: [0, 1, 2, 3, 4, 5])
        let engine = try FastCollisionEngine(device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvh8, queryRadius: 0.006, bvhStride: 4))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let pos = try XCTUnwrap(device.makeBuffer(bytes: positions, length: positions.count * 4, options: .storageModeShared))
        func outputs() -> [MTLBuffer] {
            (0..<5).map { _ in device.makeBuffer(length: 64 * 4, options: .storageModeShared)! }
        }
        func check(_ out: [MTLBuffer], encoded: Bool, append: Bool = false, capacity: Int = 64,
                   file: StaticString = #filePath, line: UInt = #line) {
            let command = queue.makeCommandBuffer()!
            let encoder = command.makeComputeCommandEncoder()!
            let didEncode = engine.encodeDetect(
                encoder: encoder, positions: pos, vtPairV: out[0], vtPairF: out[1],
                eePair0: out[2], eePair1: out[3], counters: out[4],
                maxVtPairs: capacity, maxEePairs: capacity, preserveCounters: append)
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed, file: file, line: line)
            XCTAssertEqual(didEncode, encoded, file: file, line: line)
            let counts = out[4].contents().assumingMemoryBound(to: UInt32.self)
            XCTAssertEqual(counts[0], append ? 7 : 6, file: file, line: line)
            XCTAssertEqual(counts[1], append ? 10 : 9, file: file, line: line)
        }

        let a = outputs(), b = outputs()
        let sentinel = UInt32.max
        let first = b[0].contents().assumingMemoryBound(to: UInt32.self)
        check(a, encoded: true)
        check(a, encoded: false)
        check(b, encoded: true)
        check(b, encoded: false)

        // Appending needs a search, and its prefix cannot become a standalone result.
        check(b, encoded: true)
        let counters = b[4].contents().assumingMemoryBound(to: UInt32.self)
        first[0] = sentinel
        counters[0] = 1
        counters[1] = 1
        check(b, encoded: true, append: true)
        XCTAssertEqual(first[0], sentinel)
        check(b, encoded: true)
        XCTAssertLessThan(first[0], 6)
        check(b, encoded: false)

        // The counters report all found pairs even when only one fit in each output.
        let vertices = a[0].contents().assumingMemoryBound(to: UInt32.self)
        vertices[5] = sentinel
        check(a, encoded: true, capacity: 1)
        XCTAssertEqual(vertices[5], sentinel)
        check(a, encoded: true)
        XCTAssertLessThan(vertices[5], 6)
        check(a, encoded: false)

        // Release the old counter buffer before allocating its replacement.
        // Metal may recycle its address. Every new buffer still needs a write.
        var rotating = outputs()
        for _ in 0..<32 {
            autoreleasepool {
                rotating.removeLast()
                let next = device.makeBuffer(length: 64 * 4, options: .storageModeShared)!
                memset(next.contents(), 0, next.length)
                rotating.append(next)
                check(rotating, encoded: true)
            }
        }
    }
}
