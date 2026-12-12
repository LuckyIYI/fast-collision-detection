import Foundation
import Metal

let warmup = 4, steps = 48
let capacity: UInt32 = 262144
let paddings: [Float] = [0.002, 0.010]
let budgets: [UInt32] = [8, 256]
let recoveryBudget: UInt32 = 512

struct Sample: Encodable {
    let scene, motion, mode: String
    let frame: Int
    let padding: Float?
    let budget: UInt32?
    let groups, refreshed, bufferBytes: Int
    let gpuMs: Double
    let count: Int?
    let exactPairs, sameStrandPairs: Int
    let cpuChecked, overflow: Bool
    let fallbackMs: Double?
    let rebuiltBudget: UInt32?
    let discoverMs: Double?
}

func require(_ condition: Bool, _ why: String) throws {
    if !condition { throw BenchError(why) }
}

func run(_ device: MTLDevice, _ scene: Scene, motion: String) throws -> [Sample] {
    let dt = motion == "slow" ? 0.012 : 0.16
    let frames = (0..<(warmup + steps)).map { scene.positions(time: Double($0) * dt) }
    let verifyFrame = warmup + steps / 2
    let baseline = try scene.engine(device)
    var reference = [Set<UInt64>](), sameStrand = [Int](), samples = [Sample]()
    func record(_ mode: String, _ frame: Int, _ engine: SegmentCollisionEngine, _ ms: Double,
                _ count: Int?, padding: Float? = nil, budget: UInt32? = nil, fallback: Double? = nil,
                rebuilt: UInt32? = nil, discover: Double? = nil) throws {
        try require(ms.isFinite && ms > 0, "Missing GPU timestamps for \(mode)")
        samples.append(Sample(scene: scene.rawValue, motion: motion, mode: mode, frame: frame,
            padding: padding, budget: budget, groups: scene.count / 8, refreshed: engine.refreshedGroups,
            bufferBytes: engine.bufferBytes, gpuMs: ms, count: count, exactPairs: reference[frame].count,
            sameStrandPairs: sameStrand[frame], cpuChecked: frame == verifyFrame, overflow: count == nil,
            fallbackMs: fallback, rebuiltBudget: rebuilt, discoverMs: discover))
    }
    for (f, xyz) in frames.enumerated() {
        let r = baseline.detect(positions: xyz, capacity: capacity)
        let ref = try pairSet(r, count: scene.count)
        if f == verifyFrame {
            let oracle = cpuOracle(scene, xyz)
            try require(!oracle.isEmpty && oracle == ref,
                        "CPU mismatch or empty verification frame: \(scene), \(motion), CPU \(oracle.count), BVH \(ref.count)")
        }
        reference.append(ref)
        let length = UInt64(scene.segmentsPerStrand)
        sameStrand.append(ref.reduce(0) { $0 + (($1 >> 32) / length == ($1 & 0xffffffff) / length ? 1 : 0) })
        try record("bvh", f, baseline, r.gpuMs, ref.count)
    }
    for padding in paddings {
        for budget in budgets {
            // Separate replay pass. Timed pair and tile engines never see a profiling dispatch.
            let profiler = try scene.engine(device)
            try profiler.enableTemporal(padding: padding, budget: budget)
            var discoverMs = [Double](), refreshed = [Int]()
            for xyz in frames {
                _ = try profiler.detectCandidates(positions: xyz, capacity: 0)
                discoverMs.append(try profiler.replayDiscoverMs())
                refreshed.append(profiler.refreshedGroups)
            }
            for mode in ["pairs", "tiles"] {
                let engine = try scene.engine(device)
                try engine.enableTemporal(padding: padding, budget: budget)
                var recoveryTested = false
                for (f, xyz) in frames.enumerated() {
                    let ref = reference[f]
                    let ms: Double, count: Int?
                    if mode == "pairs" {
                        let r = try engine.detectTemporal(positions: xyz, capacity: capacity)
                        ms = r.gpuMs
                        count = r.overflowed ? nil : Int(r.totalCount)
                        if !r.overflowed {
                            try require(try pairSet(r, count: scene.count) == ref, "Temporal pair-set mismatch at frame \(f)")
                        }
                    } else {
                        let r = try engine.detectCandidates(positions: xyz, capacity: capacity)
                        ms = r.gpuMs
                        count = r.overflowed ? nil : Int(r.totalCount)
                        if !r.overflowed { try verifyTiles(r, reference: ref, count: scene.count) }
                    }
                    try require(refreshed[f] == engine.refreshedGroups, "Refresh mismatch on replay")
                    var fallbackMs: Double?, rebuilt: UInt32?
                    if count == nil {
                        // Discard the sentinel output; require a complete fallback pair set on every overflow.
                        let fallback = engine.detect(positions: xyz, capacity: capacity)
                        try require(try pairSet(fallback, count: scene.count) == ref, "Fallback mismatch")
                        fallbackMs = fallback.gpuMs
                        if !recoveryTested {
                            let recovery = try scene.engine(device)
                            try recovery.enableTemporal(padding: padding, budget: recoveryBudget)
                            let pairs = try recovery.detectTemporal(positions: xyz, capacity: capacity)
                            try require(try pairSet(pairs, count: scene.count) == ref, "Budget rebuild failed")
                            let tiles = try recovery.detectCandidates(positions: xyz, capacity: capacity)
                            try verifyTiles(tiles, reference: ref, count: scene.count)
                            rebuilt = recoveryBudget
                            recoveryTested = true
                        }
                    }
                    try record(mode, f, engine, ms, count, padding: padding, budget: budget,
                               fallback: fallbackMs, rebuilt: rebuilt, discover: discoverMs[f])
                }
            }
        }
    }
    return samples
}

struct Report: Encodable {
    let gpu, os: String
    let warmupFrames, timedFrames: Int
    let samples: [Sample]
}

do {
    guard CommandLine.arguments.count == 2 else { throw BenchError("Usage: segments-metal OUTPUT.json") }
    guard let device = MTLCreateSystemDefaultDevice() else { throw BenchError("No Metal device available") }
    var samples = [Sample]()
    for scene in Scene.allCases {
        for motion in ["slow", "aggressive"] {
            print("\(device.name) / \(scene.rawValue) / \(motion)")
            samples += try autoreleasepool { try run(device, scene, motion: motion) }
        }
    }
    let report = Report(gpu: device.name, os: ProcessInfo.processInfo.operatingSystemVersionString,
                        warmupFrames: warmup, timedFrames: steps, samples: samples)
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    try encoder.encode(report).write(to: URL(fileURLWithPath: CommandLine.arguments[1]), options: .atomic)
} catch {
    FileHandle.standardError.write(Data("segments-metal: \(error)\n".utf8))
    exit(1)
}
