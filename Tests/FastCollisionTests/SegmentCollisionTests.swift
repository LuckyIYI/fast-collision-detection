@testable import FastCollision
import Metal
import XCTest

final class SegmentCollisionTests: XCTestCase {
    private struct D3 {
        var x, y, z: Double
        static func - (a: D3, b: D3) -> D3 { D3(x: a.x - b.x, y: a.y - b.y, z: a.z - b.z) }
        func dot(_ b: D3) -> Double { x * b.x + y * b.y + z * b.z }
        func cross(_ b: D3) -> D3 {
            D3(x: y * b.z - z * b.y, y: z * b.x - x * b.z, z: x * b.y - y * b.x)
        }
    }

    private func endpointWithin(_ w: D3, _ u: D3, _ rr: Double) -> Bool {
        let t = w.dot(u)
        if t <= 0 { return w.dot(w) <= rr }
        let uu = u.dot(u)
        if t >= uu {
            let d = w - u
            return d.dot(d) <= rr
        }
        let area = w.cross(u)
        return area.dot(area) <= rr * uu
    }

    private func closeEnoughCPU(_ a: D3, _ b: D3, _ c: D3, _ d: D3, _ rad: Double) -> Bool {
        let u = b - a, v = d - c, w = c - a
        let rr = rad * rad
        if endpointWithin(w, u, rr) || endpointWithin(d - a, u, rr) ||
           endpointWithin(a - c, v, rr) || endpointWithin(b - c, v, rr) {
            return true
        }
        let n = u.cross(v)
        let den = n.dot(n)
        if den == 0 { return false }
        let s = w.cross(v).dot(n)
        let t = w.cross(u).dot(n)
        if s < 0 || s > den || t < 0 || t > den { return false }
        let h = w.dot(n)
        return h * h <= rr * den
    }

    private func cpuOracle(xyz: [Float], edges: [UInt32], radii: [Float], labels: [UInt32]?) -> Set<UInt64> {
        let n = radii.count
        func pt(_ i: UInt32) -> D3 {
            let k = Int(i) * 3
            return D3(x: Double(xyz[k]), y: Double(xyz[k + 1]), z: Double(xyz[k + 2]))
        }
        var out = Set<UInt64>()
        for i in 0..<n {
            let a = edges[2 * i], b = edges[2 * i + 1]
            let pa = pt(a), pb = pt(b)
            for j in (i + 1)..<n {
                let c = edges[2 * j], d = edges[2 * j + 1]
                if a == c || a == d || b == c || b == d { continue }
                if let labels, labels[i] == labels[j] { continue }
                if closeEnoughCPU(pa, pb, pt(c), pt(d), Double(radii[i]) + Double(radii[j])) {
                    out.insert((UInt64(i) << 32) | UInt64(j))
                }
            }
        }
        return out
    }

    private func verifyCase(
        device: MTLDevice,
        xyz initXyz: [Float],
        edges: [UInt32],
        radii: [Float],
        labels: [UInt32]?
    ) throws {
        var xyz = initXyz
        let vCount = xyz.count / 3
        let n = radii.count
        let engine = try SegmentCollisionEngine(
            device: device,
            vertexCount: vCount,
            endpoints: edges,
            radii: radii,
            bodyIds: labels
        )
        let fullCap = UInt32(min(n * n, 1_000_000))
        let groups = UInt32((n + 7) / 8)
        try engine.enableTemporal(padding: 0.25, budget: max(groups, 1))

        for frame in 0..<4 {
            if frame == 1 {
                // Small motion within padding envelope
                for k in stride(from: 0, to: xyz.count, by: 3) {
                    xyz[k] += Float((k % 5) - 2) * 0.02
                }
            } else if frame == 2 {
                // Large displacement forcing selective meshlet refreshes
                for k in stride(from: 0, to: xyz.count, by: 3) {
                    xyz[k] += Float((k % 7) - 3) * 0.35
                }
            } else if frame == 3 {
                // One-sided motion (only high-index vertices move, testing ownership handoff)
                let half = (xyz.count / 3) / 2
                for v in half..<(xyz.count / 3) {
                    xyz[v * 3] -= 0.5
                }
            }
            let expected = cpuOracle(xyz: xyz, edges: edges, radii: radii, labels: labels)

            // Verify both stateless and temporal pair queries
            for isTemporal in [false, true] {
                for cap in [fullCap, 1, 0] {
                    let res = isTemporal
                        ? try engine.detectTemporal(positions: xyz, capacity: cap)
                        : engine.detect(positions: xyz, capacity: cap)
                    XCTAssertFalse(res.overflowed, "Unexpected overflow for n=\(n) frame=\(frame)")
                    XCTAssertEqual(res.totalCount, UInt64(expected.count),
                                   "Mismatch (temporal=\(isTemporal)) for n=\(n) frame=\(frame) cap=\(cap)")
                    let written = Int(min(UInt64(cap), res.totalCount))
                    XCTAssertEqual(res.pairs.count, written * 2)
                    var seen = Set<UInt64>()
                    for k in 0..<written {
                        let a = res.pairs[2 * k], b = res.pairs[2 * k + 1]
                        XCTAssertLessThan(a, b)
                        let key = (UInt64(a) << 32) | UInt64(b)
                        XCTAssertTrue(expected.contains(key), "Unexpected pair (\(a), \(b))")
                        XCTAssertTrue(seen.insert(key).inserted, "Duplicate pair (\(a), \(b))")
                    }
                }
            }

            // Verify conservative candidate tiles cover every exact pair without duplicates
            let candCap = UInt32(max(1, Int(groups) * Int(groups)))
            let cand = try engine.detectCandidates(positions: xyz, capacity: candCap)
            XCTAssertFalse(cand.overflowed)
            XCTAssertEqual(cand.tiles.count, Int(cand.totalCount))
            var candPairs = Set<UInt64>()
            for tile in cand.tiles {
                XCTAssertNotEqual(tile.mask, 0)
                XCTAssertEqual(tile.first % 8, 0)
                XCTAssertEqual(tile.second % 8, 0)
                var m = tile.mask
                while m != 0 {
                    let bit = m.trailingZeroBitCount
                    m &= m - 1
                    let i = tile.first + UInt32(bit >> 3)
                    let j = tile.second + UInt32(bit & 7)
                    XCTAssertNotEqual(i, j)
                    let key = (UInt64(min(i, j)) << 32) | UInt64(max(i, j))
                    XCTAssertTrue(candPairs.insert(key).inserted, "Duplicate candidate pair (\(i), \(j))")
                }
            }
            for key in expected {
                XCTAssertTrue(candPairs.contains(key), "Candidate tiles missed expected pair \(key)")
            }
        }
    }

    func testSegmentOverlapMatchesCpuOracle() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }

        // Validation guards
        XCTAssertThrowsError(try SegmentCollisionEngine(device: device, vertexCount: 1, endpoints: [0, 1], radii: [0]))
        for bad: Float in [-1, .nan, .infinity] {
            XCTAssertThrowsError(try SegmentCollisionEngine(device: device, vertexCount: 2, endpoints: [0, 1], radii: [bad]))
        }

        // Single segment
        try verifyCase(device: device, xyz: [0, 0, 0, 1, 0, 0], edges: [0, 1], radii: [0], labels: nil)

        // Midpoint crossing, shared endpoint, parallel tangency, collapsed edge
        let edgeCasesXyz: [Float] = [
            -1, 0, 0,  1, 0, 0,
             0, -1, 0, 0, 1, 0,
            -1, 0.25, 0, 1, 0.25, 0,
             0, 0, 0
        ]
        let edgeCasesEdges: [UInt32] = [0, 1, 2, 3, 1, 3, 4, 5, 6, 6]
        let edgeCasesRadii: [Float] = [0, 0, 0, 0.25, 0]
        let allExpected = cpuOracle(xyz: edgeCasesXyz, edges: edgeCasesEdges, radii: edgeCasesRadii, labels: nil)
        XCTAssertTrue(allExpected.contains((0 << 32) | 1))
        XCTAssertTrue(allExpected.contains((0 << 32) | 3))
        XCTAssertTrue(allExpected.contains((0 << 32) | 4))
        XCTAssertFalse(allExpected.contains((0 << 32) | 2))
        try verifyCase(device: device, xyz: edgeCasesXyz, edges: edgeCasesEdges, radii: edgeCasesRadii, labels: nil)
        try verifyCase(device: device, xyz: edgeCasesXyz, edges: edgeCasesEdges, radii: edgeCasesRadii, labels: [0, 0, 1, 1, 2])

        // Deterministic PRNG random scenes + repeated Morton keys (all-zero collapse)
        var state: UInt64 = 1729
        func nextFloat() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let u = Double((state >> 11) & ((1 << 53) - 1)) / Double(1 << 53)
            return Float(u * 2.0 - 1.0)
        }
        for n in [3, 4, 5, 16, 17, 65, 257, 513] {
            var xyz: [Float] = []
            var edges: [UInt32] = []
            var radii: [Float] = []
            var labels: [UInt32] = []
            xyz.reserveCapacity(n * 6)
            edges.reserveCapacity(n * 2)
            for i in 0..<n {
                for _ in 0..<6 { xyz.append(nextFloat()) }
                edges.append(UInt32(2 * i))
                edges.append(UInt32(2 * i + 1))
                radii.append(0.05 * (1.0 + nextFloat()))
                labels.append(UInt32(i % 5))
            }
            try verifyCase(device: device, xyz: xyz, edges: edges, radii: radii, labels: labels)
            // Repeated Morton keys (all coordinates identical)
            let zeros = [Float](repeating: 0, count: xyz.count)
            try verifyCase(device: device, xyz: zeros, edges: edges, radii: radii, labels: nil)
        }
    }

    func testSegment16KBundlePerformance() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        // 64 parallel cables x 256 segments = 16,384 segments (representative multi-cable bundle)
        let cables = 64, segsPerCable = 256
        let vCount = cables * (segsPerCable + 1)
        var xyz = [Float](repeating: 0, count: vCount * 3)
        var edges: [UInt32] = []
        var radii: [Float] = []
        var labels: [UInt32] = []
        edges.reserveCapacity(cables * segsPerCable * 2)
        for c in 0..<cables {
            let row = c / 8, col = c % 8
            let x0 = Float(col) * 0.008
            let y0 = Float(row) * 0.008
            for s in 0...segsPerCable {
                let vid = c * (segsPerCable + 1) + s
                xyz[vid * 3 + 0] = x0 + 0.0015 * sin(Float(s) * 0.1 + Float(c))
                xyz[vid * 3 + 1] = y0 + 0.0015 * cos(Float(s) * 0.1 + Float(c))
                xyz[vid * 3 + 2] = Float(s) * 0.005
                if s < segsPerCable {
                    edges.append(UInt32(vid))
                    edges.append(UInt32(vid + 1))
                    radii.append(0.0042)
                    labels.append(UInt32(c))
                }
            }
        }
        let engine = try SegmentCollisionEngine(
            device: device,
            vertexCount: vCount,
            endpoints: edges,
            radii: radii,
            bodyIds: labels
        )
        // Warmup + 5 timed runs
        _ = engine.detect(positions: xyz, capacity: 200_000)
        var bestMs = Double.greatestFiniteMagnitude
        var count: UInt64 = 0
        for _ in 0..<5 {
            let r = engine.detect(positions: xyz, capacity: 200_000)
            bestMs = min(bestMs, r.gpuMs)
            count = r.totalCount
        }
        print(String(format: "[SegmentCollisionTests] 16,384 segments (64 cables): %.3f ms GPU, %llu cross-cable pairs", bestMs, count))
        XCTAssertGreaterThan(count, 0)
    }

    func testTemporalOverflowAndOwnership() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        // Overflow sentinel test (mirrors cuda/tests/segments.cu overflowTest)
        let n = 16
        let edges = (0..<(2 * n)).map { UInt32($0) }
        let radii = [Float](repeating: 0, count: n)
        let zeros = [Float](repeating: 0, count: 6 * n)
        let engine = try SegmentCollisionEngine(device: device, vertexCount: 2 * n, endpoints: edges, radii: radii)
        // Calling temporal before enableTemporal throws
        XCTAssertThrowsError(try engine.detectCandidates(positions: zeros, capacity: 0))
        XCTAssertThrowsError(try engine.enableTemporal(padding: -1, budget: 3))
        XCTAssertThrowsError(try engine.enableTemporal(padding: 0, budget: 0))
        try engine.enableTemporal(padding: 0, budget: 1)
        // Re-enabling throws
        XCTAssertThrowsError(try engine.enableTemporal(padding: 0, budget: 1))

        let cand = try engine.detectCandidates(positions: zeros, capacity: 0)
        XCTAssertTrue(cand.overflowed)
        XCTAssertEqual(cand.totalCount, UInt32.max)
        let temp = try engine.detectTemporal(positions: zeros, capacity: 0)
        XCTAssertTrue(temp.overflowed)
        XCTAssertEqual(temp.totalCount, UInt64.max)
        // Stateless fallback still produces exact count
        let stat = engine.detect(positions: zeros, capacity: 0)
        XCTAssertEqual(stat.totalCount, UInt64(n * (n - 1) / 2))

        // Ownership handoff test (mirrors cuda/tests/segments.cu motion case)
        var motionXyz: [Float] = []
        var motionEdges: [UInt32] = []
        var motionRadii: [Float] = []
        for i in 0..<17 {
            motionXyz.append(contentsOf: [Float(i * 4), 0, 0])
            motionEdges.append(contentsOf: [UInt32(i), UInt32(i)])
            motionRadii.append(0.125)
        }
        motionXyz[16 * 3] = 0.265625
        try verifyCase(device: device, xyz: motionXyz, edges: motionEdges, radii: motionRadii, labels: nil)
    }

    func testSegment23KLatticeAndStripesTiming() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        // 1. Exact 23,040-segment lattice benchmark matching cuda/tests/segments_timing.cu
        let width = 120, height = 96
        let n = 2 * width * height // 23,040 segments
        let frames = 120
        var edges = [UInt32](repeating: 0, count: 2 * n)
        var positions = [Float](repeating: 0, count: 6 * n)
        let radii = [Float](repeating: 0.01, count: n)
        for i in 0..<n {
            let x = 3.0 * Float((i / 2) % width)
            let y = 3.0 * Float(i / (2 * width))
            for k in 0..<2 {
                edges[2 * i + k] = UInt32(2 * i + k)
                let sign: Float = (k != 0) ? 1.0 : -1.0
                positions[6 * i + 3 * k]     = x + ((i % 2 != 0) ? 0.0 : sign)
                positions[6 * i + 3 * k + 1] = y + ((i % 2 != 0) ? sign : 0.0)
            }
        }

        let engine = try SegmentCollisionEngine(device: device, vertexCount: 2 * n, endpoints: edges, radii: radii)
        try engine.enableTemporal(padding: 0.125, budget: 4)

        let bufXyz = device.makeBuffer(bytes: positions, length: positions.count * 4, options: .storageModeShared)!
        let bufPairs = device.makeBuffer(length: n * 4, options: .storageModePrivate)!
        let bufTiles = device.makeBuffer(length: n * MemoryLayout<SegmentTile>.stride, options: .storageModePrivate)!
        let bufCounts64 = device.makeBuffer(length: (frames + 1) * 8, options: .storageModeShared)!
        let bufCounts32 = device.makeBuffer(length: (frames + 1) * 4, options: .storageModeShared)!

        // GPU-side row mover mirroring cuda/tests/segments_timing.cu so all 120 steps run in one async command buffer
        let moveSrc = """
        #include <metal_stdlib>
        using namespace metal;
        struct MoveParams { uint n, width, height, step; };
        kernel void move_lattice(constant MoveParams& p [[buffer(0)]], device float* xyz [[buffer(1)]], uint i [[thread_position_in_grid]]) {
            if (i >= p.n) return;
            uint row = i / (2u * p.width);
            float z = ((row + p.step) % p.height == 0u) ? 1.0f : 0.0f;
            xyz[6u * i + 2u] = z;
            xyz[6u * i + 5u] = z;
        }
        """
        let moveLib = try device.makeLibrary(source: moveSrc, options: nil)
        let movePso = try device.makeComputePipelineState(function: moveLib.makeFunction(name: "move_lattice")!)
        struct MoveParams { var n, width, height, step: UInt32 }

        enum LatticeMode: String { case stateless = "stateless pairs", temporal = "temporal pairs", candidates = "candidate tiles" }
        var latticeMs: [LatticeMode: Double] = [:]
        for mode in [LatticeMode.stateless, .temporal, .candidates] {
            // Warmup step 0
            do {
                let cmd = engine.queue.makeCommandBuffer()!
                let enc = cmd.makeComputeCommandEncoder()!
                var mp = MoveParams(n: UInt32(n), width: UInt32(width), height: UInt32(height), step: 0)
                enc.setComputePipelineState(movePso)
                enc.setBytes(&mp, length: MemoryLayout<MoveParams>.stride, index: 0)
                enc.setBuffer(bufXyz, offset: 0, index: 1)
                enc.dispatchThreadgroups(MTLSize(width: (n + 127) / 128, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
                switch mode {
                case .stateless:
                    engine.encodeDetect(encoder: enc, positions: bufXyz, pairs: bufPairs, capacity: UInt32(n / 2), countBuffer: bufCounts64)
                case .temporal:
                    try engine.encodeTemporalDetect(encoder: enc, positions: bufXyz, pairs: bufPairs, capacity: UInt32(n / 2), countBuffer: bufCounts64)
                case .candidates:
                    try engine.encodeCandidates(encoder: enc, positions: bufXyz, tiles: bufTiles, capacity: UInt32(n), countBuffer: bufCounts32)
                }
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
            }

            // Timed 120 steps in a single command buffer (matches CUDA async stream timing)
            let cmd = engine.queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            for step in 1...frames {
                var mp = MoveParams(n: UInt32(n), width: UInt32(width), height: UInt32(height), step: UInt32(step))
                enc.setComputePipelineState(movePso)
                enc.setBytes(&mp, length: MemoryLayout<MoveParams>.stride, index: 0)
                enc.setBuffer(bufXyz, offset: 0, index: 1)
                enc.dispatchThreadgroups(MTLSize(width: (n + 127) / 128, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
                switch mode {
                case .stateless:
                    engine.encodeDetect(encoder: enc, positions: bufXyz, pairs: bufPairs, capacity: UInt32(n / 2), countBuffer: bufCounts64)
                case .temporal:
                    try engine.encodeTemporalDetect(encoder: enc, positions: bufXyz, pairs: bufPairs, capacity: UInt32(n / 2), countBuffer: bufCounts64)
                case .candidates:
                    try engine.encodeCandidates(encoder: enc, positions: bufXyz, tiles: bufTiles, capacity: UInt32(n), countBuffer: bufCounts32)
                }
                enc.memoryBarrier(scope: .buffers)
            }
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            latticeMs[mode] = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0 / Double(frames)

            if mode == .candidates {
                let c = bufCounts32.contents().assumingMemoryBound(to: UInt32.self).pointee
                XCTAssertEqual(c, UInt32(n / 8), "Unexpected final tile count")
            } else {
                let c = bufCounts64.contents().assumingMemoryBound(to: UInt64.self).pointee
                XCTAssertEqual(c, UInt64(n / 2), "Unexpected final pair count")
            }
        }
        print(String(format: "[SegmentCollisionTests] 23,040-seg lattice (120 batched steps): stateless=%.4f ms, temporal=%.4f ms (%.2fx), candidates=%.4f ms (%.2fx)",
                     latticeMs[.stateless]!, latticeMs[.temporal]!, latticeMs[.stateless]! / latticeMs[.temporal]!,
                     latticeMs[.candidates]!, latticeMs[.stateless]! / latticeMs[.candidates]!))

        // 2. Long tangled spaghetti (16 strands x 1,024 segments = 16,384 segments, gentle oscillation)
        let strands = 16, segsPerStrand = 1024
        let spV = strands * (segsPerStrand + 1)
        let spN = strands * segsPerStrand
        var spXyz = [Float](repeating: 0, count: spV * 3)
        var spEdges = [UInt32]()
        let spRadii = [Float](repeating: 0.005, count: spN)
        spEdges.reserveCapacity(spN * 2)
        for st in 0..<strands {
            let phase = Float(st) * 0.39
            let rHelix: Float = 0.08 + Float(st % 4) * 0.012
            for s in 0...segsPerStrand {
                let vid = st * (segsPerStrand + 1) + s
                let theta = Float(s) * 0.08 + phase
                spXyz[vid * 3 + 0] = rHelix * cos(theta)
                spXyz[vid * 3 + 1] = rHelix * sin(theta)
                spXyz[vid * 3 + 2] = Float(s) * 0.002 + Float(st / 4) * 0.009
                if s < segsPerStrand {
                    spEdges.append(UInt32(vid))
                    spEdges.append(UInt32(vid + 1))
                }
            }
        }
        let spEngine = try SegmentCollisionEngine(device: device, vertexCount: spV, endpoints: spEdges, radii: spRadii)
        try spEngine.enableTemporal(padding: 0.012, budget: 64)
        let spStat0 = spEngine.detect(positions: spXyz, capacity: 300_000)
        _ = try spEngine.detectTemporal(positions: spXyz, capacity: 300_000) // warmup
        var spStatSum = 0.0, spTempSum = 0.0, spCandSum = 0.0
        for step in 1...10 {
            for v in 0..<spV {
                spXyz[v * 3 + 2] += 0.0005 * sin(Float(step + v))
            }
            let rS = spEngine.detect(positions: spXyz, capacity: 300_000)
            let rT = try spEngine.detectTemporal(positions: spXyz, capacity: 300_000)
            let rC = try spEngine.detectCandidates(positions: spXyz, capacity: 300_000)
            XCTAssertEqual(rT.totalCount, rS.totalCount)
            XCTAssertFalse(rT.overflowed)
            XCTAssertFalse(rC.overflowed)
            spStatSum += rS.gpuMs
            spTempSum += rT.gpuMs
            spCandSum += rC.gpuMs
        }
        print(String(format: "[SegmentCollisionTests] 16,384-seg long spaghetti (%llu pairs): stateless=%.4f ms, temporal=%.4f ms (%.2fx), candidates=%.4f ms (%.2fx)",
                     spStat0.totalCount, spStatSum / 10.0, spTempSum / 10.0, spStatSum / spTempSum, spCandSum / 10.0, spStatSum / spCandSum))

        // 2. Pile of small worms (2,048 worms x 8 segments = 16,384 segments, gentle wiggle)
        let worms = 2048, segsPerWorm = 8
        let wormV = worms * (segsPerWorm + 1)
        let wormN = worms * segsPerWorm
        var wXyz = [Float](repeating: 0, count: wormV * 3)
        var wEdges = [UInt32]()
        let wRadii = [Float](repeating: 0.006, count: wormN)
        wEdges.reserveCapacity(wormN * 2)
        for w in 0..<worms {
            let gx = w % 16, gy = (w / 16) % 16, gz = w / 256
            let bx = Float(gx) * 0.05, by = Float(gy) * 0.05, bz = Float(gz) * 0.05
            for s in 0...segsPerWorm {
                let vid = w * (segsPerWorm + 1) + s
                wXyz[vid * 3 + 0] = bx + Float(s) * 0.006
                wXyz[vid * 3 + 1] = by + 0.004 * sin(Float(s) * 0.8 + Float(w))
                wXyz[vid * 3 + 2] = bz + 0.004 * cos(Float(s) * 0.8 + Float(w))
                if s < segsPerWorm {
                    wEdges.append(UInt32(vid))
                    wEdges.append(UInt32(vid + 1))
                }
            }
        }
        let wormEngine = try SegmentCollisionEngine(device: device, vertexCount: wormV, endpoints: wEdges, radii: wRadii)
        try wormEngine.enableTemporal(padding: 0.015, budget: 32)
        let wStat0 = wormEngine.detect(positions: wXyz, capacity: 200_000)
        _ = try wormEngine.detectTemporal(positions: wXyz, capacity: 200_000) // warmup cache
        var statSum = 0.0, tempSum = 0.0, candSum = 0.0
        for step in 1...10 {
            for v in 0..<wormV {
                wXyz[v * 3 + 1] += 0.001 * sin(Float(step + v))
            }
            let rS = wormEngine.detect(positions: wXyz, capacity: 200_000)
            let rT = try wormEngine.detectTemporal(positions: wXyz, capacity: 200_000)
            let rC = try wormEngine.detectCandidates(positions: wXyz, capacity: 200_000)
            XCTAssertEqual(rT.totalCount, rS.totalCount)
            XCTAssertFalse(rT.overflowed)
            XCTAssertFalse(rC.overflowed)
            statSum += rS.gpuMs
            tempSum += rT.gpuMs
            candSum += rC.gpuMs
        }
        print(String(format: "[SegmentCollisionTests] 16,384-seg pile of 2,048 worms (%llu pairs): stateless=%.4f ms, temporal=%.4f ms (%.2fx), candidates=%.4f ms (%.2fx)",
                     wStat0.totalCount, statSum / 10.0, tempSum / 10.0, statSum / tempSum, candSum / 10.0, statSum / candSum))
    }
}
