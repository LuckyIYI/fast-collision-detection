import XCTest
import FastCollision
@testable import fcd_bench

final class BenchInterchangeTests: XCTestCase {
    private func tempPath(_ name: String) -> String {
        FileManager.default.temporaryDirectory.appendingPathComponent("fcd-\(UUID().uuidString)-\(name)").path
    }

    func testPairStreamRoundTrip() throws {
        let path = tempPath("pairs.pr")
        defer { try? FileManager.default.removeItem(atPath: path) }
        let out = try XCTUnwrap(InterchangeWriter(path: path, magic: "FCD-PR01"))
        out.appendPairs([3, 7], [11, 13])
        out.appendPairs([], [])
        out.appendPairs([], [])
        out.appendPairs([1], [2])
        out.append(0.25)
        XCTAssertTrue(out.close())

        var input = try XCTUnwrap(PairStreamReader(path: path))
        let first = input.step("scene", 0)
        XCTAssertEqual(first.vtV, [3, 7])
        XCTAssertEqual(first.vtF, [11, 13])
        XCTAssertEqual(first.ee0, [])
        XCTAssertEqual(first.ee1, [])
        let second = input.step("scene", 1)
        XCTAssertEqual(second.vtV, [])
        XCTAssertEqual(second.ee0, [1])
        XCTAssertEqual(second.ee1, [2])
        XCTAssertEqual(input.sceneMs("scene"), 0.25)
        XCTAssertTrue(input.atEnd)
    }

    func testPairStreamRejectsOtherMagic() throws {
        let path = tempPath("frames.frm")
        defer { try? FileManager.default.removeItem(atPath: path) }
        let out = try XCTUnwrap(InterchangeWriter(path: path, magic: "FCD-FRM1"))
        XCTAssertTrue(out.close())
        XCTAssertNil(PairStreamReader(path: path))
    }

    func testFrameExportLayout() throws {
        let rest: [Float] = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]
        let faces: [UInt32] = [0, 1, 2, 2, 1, 3]
        let scene = Scenario(name: "quad", restPos: rest, faces: faces, queryRadius: 0.5, steps: 2, evalSteps: [1]) { step in
            rest.map { $0 + Float(step) }
        }
        let path = tempPath("frames.frm")
        defer { try? FileManager.default.removeItem(atPath: path) }
        XCTAssertTrue(exportFrames([scene], to: path) { CollisionMesh(restPositions: $0.restPos, faces: $0.faces).edges })

        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        func u32(_ at: Int) -> UInt32 { data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: at, as: UInt32.self) } }
        func f32(_ at: Int) -> Float { data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: at, as: Float.self) } }
        XCTAssertEqual(data.prefix(8), Data("FCD-FRM1".utf8))
        XCTAssertEqual(u32(8), 1)
        XCTAssertEqual(u32(12), 4)
        XCTAssertEqual(String(decoding: data[16..<20], as: UTF8.self), "quad")
        XCTAssertEqual([u32(20), u32(24), u32(28), u32(32)], [4, 2, 5, 2])
        XCTAssertEqual(f32(36), 0.5)
        let edgesAt = 40 + 12 * 4 + 6 * 4
        XCTAssertEqual((0..<10).map { u32(edgesAt + 4 * $0) }, CollisionMesh(restPositions: rest, faces: faces).edges)
        let framesAt = edgesAt + 10 * 4
        XCTAssertEqual(f32(framesAt + 12 * 4 + 12), rest[3] + 1)  // step 1, vertex 1, x
        XCTAssertEqual(data.count, framesAt + 2 * 12 * 4)
    }
}
