// Benchmark interchange format v1, shared with fcd-bench-cuda (cuda/bench/main.cpp, PR #68).
// Little-endian; u32 indices/counts, IEEE floats; no padding or terminators.
//
// FCD-FRM1: u32 scene count, then for each scene: u32 name length, name bytes, u32 vertex/face/edge/step
// counts, f32 radius, f32 rest xyz triples, u32 face triples, u32 edge endpoint pairs in CollisionMesh
// order, f32 frame xyz triples (all vertices per step).
// FCD-PR01: in the same scene and step order, each step has VT (vertex, face) then EE (edge, edge), each
// as u32 count, count u32 first indices, count u32 second indices. Each scene ends with its timing as
// f64 median milliseconds per step.
// Both formats start with their eight ASCII magic bytes.
//
// `fcd-bench --export-frames` writes FCD-FRM1 and `fcd-bench --score-pairs` grades FCD-PR01 with the
// frozen oracle; the Metal reference baselines write FCD-PR01 with `--pairs-out`.
//
// Foundation-only on purpose: the reference baselines compile this file standalone with
// `swiftc -parse-as-library`, like SuiteScenes.swift.

import Foundation

/// The value after `name` in the command line, or nil if `name` is absent. Exits like fcd-bench-cuda
/// when the value is missing.
func interchangeOption(_ name: String, in args: [String] = CommandLine.arguments) -> String? {
    guard let idx = args.firstIndex(of: name) else { return nil }
    guard idx + 1 < args.count, !args[idx + 1].hasPrefix("--") else {
        fputs("ERROR: Missing value for \(name).\n", stderr)
        exit(2)
    }
    return args[idx + 1]
}

/// Sequential little-endian file writer for both formats.
final class InterchangeWriter {
    private let handle: FileHandle
    private var pending = Data()
    private var failed = false

    init?(path: String, magic: String) {
        guard FileManager.default.createFile(atPath: path, contents: nil),
              let handle = FileHandle(forWritingAtPath: path) else { return nil }
        self.handle = handle
        pending.append(contentsOf: Array(magic.utf8))
    }

    func append<T>(_ values: [T]) {
        values.withUnsafeBytes { pending.append(contentsOf: $0) }
        if pending.count >= 1 << 24 { flush() }
    }

    func append<T>(_ value: T) { append([value]) }

    /// One step's VT or EE pairs (FCD-PR01).
    func appendPairs(_ first: [UInt32], _ second: [UInt32]) {
        precondition(first.count == second.count, "pair lists differ in length")
        append(UInt32(first.count))
        append(first)
        append(second)
    }

    private func flush() {
        guard !failed, !pending.isEmpty else { return }
        do { try handle.write(contentsOf: pending) } catch { failed = true }
        pending.removeAll(keepingCapacity: true)
    }

    /// Writes what is left and closes the file; false if any write failed.
    func close() -> Bool {
        flush()
        do { try handle.close() } catch { failed = true }
        return !failed
    }
}

/// Writes `scenarios` as FCD-FRM1, each with the edge list `edges` gives it (CollisionMesh order).
func exportFrames(_ scenarios: [Scenario], to path: String, edges: (Scenario) -> [UInt32]) -> Bool {
    guard let out = InterchangeWriter(path: path, magic: "FCD-FRM1") else { return false }
    out.append(UInt32(scenarios.count))
    for sc in scenarios {
        let sceneEdges = edges(sc)
        out.append(UInt32(sc.name.utf8.count))
        out.append(Array(sc.name.utf8))
        out.append([UInt32(sc.restPos.count / 3), UInt32(sc.faces.count / 3), UInt32(sceneEdges.count / 2), UInt32(sc.steps)])
        out.append(sc.queryRadius)
        out.append(sc.restPos)
        out.append(sc.faces)
        out.append(sceneEdges)
        for step in 0..<sc.steps { out.append(sc.makeFrame(step)) }
    }
    return out.close()
}

/// Sequential FCD-PR01 reader. The read functions exit with fcd-bench-cuda's messages on bad input.
struct PairStreamReader {
    private let data: Data
    private var offset = 8

    init?(path: String) {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path), options: .alwaysMapped),
              data.count >= 8, data.prefix(8) == Data("FCD-PR01".utf8) else { return nil }
        self.data = data
    }

    var atEnd: Bool { offset == data.count }

    private mutating func read<T>(_ count: Int, as _: T.Type) -> [T]? {
        let bytes = count * MemoryLayout<T>.stride
        guard data.count - offset >= bytes else { return nil }
        let start = offset
        offset += bytes
        return [T](unsafeUninitializedCapacity: count) { buffer, initialized in
            data.withUnsafeBytes { raw in
                UnsafeMutableRawBufferPointer(buffer).copyMemory(from: UnsafeRawBufferPointer(rebasing: raw[start..<(start + bytes)]))
            }
            initialized = count
        }
    }

    private mutating func readPairs() -> (first: [UInt32], second: [UInt32])? {
        guard let count = read(1, as: UInt32.self)?.first,
              let first = read(Int(count), as: UInt32.self),
              let second = read(Int(count), as: UInt32.self) else { return nil }
        return (first, second)
    }

    /// The VT and EE pairs of `scene`'s next step.
    mutating func step(_ scene: String, _ step: Int) -> (vtV: [UInt32], vtF: [UInt32], ee0: [UInt32], ee1: [UInt32]) {
        guard let vt = readPairs(), let ee = readPairs() else {
            fputs("ERROR: Pair stream read failed on \(scene) step \(step)\n", stderr)
            exit(3)
        }
        return (vt.first, vt.second, ee.first, ee.second)
    }

    /// `scene`'s timing in milliseconds per step, which follows its last step.
    mutating func sceneMs(_ scene: String) -> Double {
        guard let ms = read(1, as: Double.self)?.first, ms.isFinite, ms >= 0 else {
            fputs("ERROR: Invalid pair stream timing for \(scene).\n", stderr)
            exit(3)
        }
        return ms
    }
}
