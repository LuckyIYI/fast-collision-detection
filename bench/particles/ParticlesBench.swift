import Foundation
import Metal
import simd

// ============================================================================
// Standalone 3D Dynamic Particle / Point-Cloud STNC Benchmark (Issue #115)
// - Experiment 1: 4 non-cloth dynamic 3D particle scenarios (32K-64K particles)
//   comparing Exact Grid-Hash vs Topology-Free STNC (s=2, s=4, no-hash, no-rev).
// - Experiment 2: Local Packing Density x K in {4, 8, 16, 32} saturation sweep,
//   measuring Top-K recall, Critical (<0.5r) recall, All-Pairs recall, and GPU ms.
// - Graded against an independent exact CPU spatial-hash oracle (Invalid == 0).
// ============================================================================

struct ParticleParams {
    var count: UInt32 = 0
    var hashBuckets: UInt32 = 0
    var hashMask: UInt32 = 0
    var numBlocks: UInt32 = 0
    var invCell: Float = 1.0
    var invHashCell: Float = 0.5
    var radiusSq: Float = 0.0
    var stepIdx: UInt32 = 0
    var stride: UInt32 = 2
    var useReverse: UInt32 = 1
    var hashMode: UInt32 = 1
    var maxPairs: UInt32 = 0
}

// Deterministic SplitMix64 PRNG (mirrored 1:1 in CUDA particles_bench.cu)
struct SplitMix64 {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
    mutating func nextFloat() -> Float {
        return Float(next() >> 40) / Float(1 << 24)
    }
}

struct ParticleScenario {
    let name: String
    let count: Int
    let radius: Float
    let steps: Int
    let evalSteps: [Int]
    let splitIdx: Int   // >0 for two-body/two-cluster scenarios (tracks inter-cluster recall)
    let frames: [[SIMD4<Float>]]
}

func makeShearingClouds(count: Int = 32768, radius: Float = 0.032, steps: Int = 32) -> ParticleScenario {
    var rng = SplitMix64(state: 0x123456789ABCDEF0)
    let half = count / 2
    var base = [SIMD4<Float>](repeating: .zero, count: count)
    // Two 3D slabs of size 1.0 x 1.0 x 0.25 separated along z with slight overlap
    for i in 0..<half {
        base[i] = SIMD4<Float>(rng.nextFloat(), rng.nextFloat(), rng.nextFloat() * 0.24, 0)
    }
    for i in half..<count {
        base[i] = SIMD4<Float>(rng.nextFloat(), rng.nextFloat(), 0.22 + rng.nextFloat() * 0.24, 0)
    }
    var frames = [[SIMD4<Float>]]()
    let vStep: Float = 0.11 * radius
    for s in 0..<steps {
        var f = base
        let dx = Float(s) * vStep
        let dy = sin(Float(s) * 0.25) * 0.08 * radius
        for i in half..<count {
            f[i].x += dx
            f[i].y += dy
        }
        frames.append(f)
    }
    return ParticleScenario(name: "32K Shearing Clouds", count: count, radius: radius, steps: steps,
                            evalSteps: [8, 16, 24, 31], splitIdx: half, frames: frames)
}

func makeCollidingClusters(count: Int = 32768, radius: Float = 0.032, steps: Int = 32) -> ParticleScenario {
    var rng = SplitMix64(state: 0x2468ACE013579BDF)
    let half = count / 2
    var base = [SIMD4<Float>](repeating: .zero, count: count)
    // Two initially disjoint 3D balls approaching across an empty gap (~2.5r gap at step 0)
    let ballR: Float = 0.34
    func sampleBall(_ cx: Float) -> SIMD4<Float> {
        while true {
            let x = rng.nextFloat() * 2 - 1
            let y = rng.nextFloat() * 2 - 1
            let z = rng.nextFloat() * 2 - 1
            if x * x + y * y + z * z <= 1.0 {
                return SIMD4<Float>(cx + x * ballR, y * ballR, z * ballR, 0)
            }
        }
    }
    let gap = 2.5 * radius
    for i in 0..<half { base[i] = sampleBall(-(ballR + gap * 0.5)) }
    for i in half..<count { base[i] = sampleBall(+(ballR + gap * 0.5)) }
    var frames = [[SIMD4<Float>]]()
    // Each ball moves inward at 0.11r/step (relative closing speed 0.22r/step -> impact around step 11)
    let vStep: Float = 0.11 * radius
    for s in 0..<steps {
        var f = base
        let d = Float(s) * vStep
        for i in 0..<half { f[i].x += d }
        for i in half..<count { f[i].x -= d }
        frames.append(f)
    }
    return ParticleScenario(name: "32K Colliding Clusters", count: count, radius: radius, steps: steps,
                            evalSteps: [14, 20, 26, 31], splitIdx: half, frames: frames)
}

func makeSwirlingVortex(count: Int = 32768, radius: Float = 0.036, steps: Int = 32) -> ParticleScenario {
    var rng = SplitMix64(state: 0xCAFEBABE11223344)
    var base = [SIMD4<Float>](repeating: .zero, count: count)
    for i in 0..<count {
        base[i] = SIMD4<Float>(rng.nextFloat() - 0.5, rng.nextFloat() - 0.5, rng.nextFloat() - 0.5, 0)
    }
    var frames = [[SIMD4<Float>]]()
    var cur = base
    let dt: Float = 0.14 * radius
    for _ in 0..<steps {
        frames.append(cur)
        for i in 0..<count {
            let p = cur[i]
            let r2 = p.x * p.x + p.y * p.y + 0.04
            let omega = dt / sqrt(r2)
            let vx = -p.y * omega * 0.45
            let vy =  p.x * omega * 0.45
            let vz = sin(p.x * 6.0 + p.y * 6.0) * dt * 0.35
            cur[i] = SIMD4<Float>(p.x + vx, p.y + vy, p.z + vz, 0)
        }
    }
    return ParticleScenario(name: "32K Swirling Vortex", count: count, radius: radius, steps: steps,
                            evalSteps: [8, 16, 24, 31], splitIdx: 0, frames: frames)
}

func makeGranularPile(count: Int = 65536, radius: Float = 0.028, steps: Int = 32) -> ParticleScenario {
    var rng = SplitMix64(state: 0xDEADBEEF87654321)
    var base = [SIMD4<Float>](repeating: .zero, count: count)
    for i in 0..<count {
        base[i] = SIMD4<Float>(rng.nextFloat(), rng.nextFloat(), rng.nextFloat() * 0.85, 0)
    }
    var frames = [[SIMD4<Float>]]()
    var cur = base
    let settle: Float = 0.10 * radius
    for s in 0..<steps {
        frames.append(cur)
        let shear = cos(Float(s) * 0.3) * 0.08 * radius
        for i in 0..<count {
            var p = cur[i]
            p.z = max(0.0, p.z - settle * (0.2 + 0.8 * p.z))
            p.x += shear * p.z
            cur[i] = p
        }
    }
    return ParticleScenario(name: "64K Dense Granular Pile", count: count, radius: radius, steps: steps,
                            evalSteps: [8, 16, 24, 31], splitIdx: 0, frames: frames)
}

func makeDensityBox(count: Int = 32768, targetDegree: Float, radius: Float = 0.04, steps: Int = 24) -> ParticleScenario {
    // Expected neighbors inside sphere of radius r in box L^3: d = (N - 1) * (4/3 pi r^3) / L^3
    // => L = ((N * (4/3 pi r^3)) / targetDegree)^(1/3)
    let volSphere = (4.0 / 3.0) * Float.pi * radius * radius * radius
    let L = powf(Float(count) * volSphere / targetDegree, 1.0 / 3.0)
    var rng = SplitMix64(state: 0x55AA55AA00000000 ^ UInt64(Int(targetDegree * 100)))
    var cur = [SIMD4<Float>](repeating: .zero, count: count)
    var vel = [SIMD3<Float>](repeating: .zero, count: count)
    let speed = 0.11 * radius
    for i in 0..<count {
        cur[i] = SIMD4<Float>(rng.nextFloat() * L, rng.nextFloat() * L, rng.nextFloat() * L, 0)
        let vx = rng.nextFloat() * 2 - 1
        let vy = rng.nextFloat() * 2 - 1
        let vz = rng.nextFloat() * 2 - 1
        let inv = speed / max(1e-6, sqrt(vx * vx + vy * vy + vz * vz))
        vel[i] = SIMD3<Float>(vx * inv, vy * inv, vz * inv)
    }
    var frames = [[SIMD4<Float>]]()
    for _ in 0..<steps {
        frames.append(cur)
        for i in 0..<count {
            var p = SIMD3<Float>(cur[i].x, cur[i].y, cur[i].z) + vel[i]
            var v = vel[i]
            if p.x < 0 || p.x > L { v.x = -v.x; p.x = min(max(p.x, 0), L) }
            if p.y < 0 || p.y > L { v.y = -v.y; p.y = min(max(p.y, 0), L) }
            if p.z < 0 || p.z > L { v.z = -v.z; p.z = min(max(p.z, 0), L) }
            cur[i] = SIMD4<Float>(p.x, p.y, p.z, 0)
            vel[i] = v
        }
    }
    return ParticleScenario(name: String(format: "32K Box (target d=%.0f)", targetDegree),
                            count: count, radius: radius, steps: steps, evalSteps: [10, 16, 23], splitIdx: 0, frames: frames)
}

// ============================================================================
// Independent Exact CPU Spatial-Hash Oracle
// ============================================================================
struct OracleMetrics {
    let meanDegree: Double
    let maxDegree: Int
    let allPairs: Set<UInt64>          // canonical (i < j) pairs with d2 < r^2
    let critPairs: Set<UInt64>         // canonical (i < j) pairs with d2 < (0.5r)^2
    let topKPairs: Set<UInt64>         // canonical union of each particle's true Top-K within r
    let crossCritPairs: Set<UInt64>    // canonical inter-cluster critical pairs (a < split <= b)
}

@inline(__always) func packPair(_ a: UInt32, _ b: UInt32) -> UInt64 {
    let lo = min(a, b), hi = max(a, b)
    return (UInt64(lo) << 32) | UInt64(hi)
}

func evaluateOracle(pos: [SIMD4<Float>], radius: Float, K: Int, splitIdx: Int = 0) -> OracleMetrics {
    let n = pos.count
    let invCell = 1.0 / radius
    let r2 = radius * radius
    let critR2 = (0.5 * radius) * (0.5 * radius)

    var grid = [UInt64: [Int]]()
    grid.reserveCapacity(n)
    @inline(__always) func key(_ cx: Int32, _ cy: Int32, _ cz: Int32) -> UInt64 {
        let ux = UInt64(UInt32(bitPattern: cx)) & 0x1FFFFF
        let uy = UInt64(UInt32(bitPattern: cy)) & 0x1FFFFF
        let uz = UInt64(UInt32(bitPattern: cz)) & 0x1FFFFF
        return (ux << 42) | (uy << 21) | uz
    }
    for i in 0..<n {
        let p = pos[i]
        let k = key(Int32(floor(p.x * invCell)), Int32(floor(p.y * invCell)), Int32(floor(p.z * invCell)))
        grid[k, default: []].append(i)
    }

    var allPairs = Set<UInt64>()
    var critPairs = Set<UInt64>()
    var topKPairs = Set<UInt64>()
    var crossCritPairs = Set<UInt64>()
    var degSum = 0
    var maxDeg = 0
    var nbrs = [(Float, UInt32)]()
    nbrs.reserveCapacity(64)

    for i in 0..<n {
        let pi = pos[i]
        let cx = Int32(floor(pi.x * invCell))
        let cy = Int32(floor(pi.y * invCell))
        let cz = Int32(floor(pi.z * invCell))
        nbrs.removeAll(keepingCapacity: true)
        for dz: Int32 in -1...1 {
            for dy: Int32 in -1...1 {
                for dx: Int32 in -1...1 {
                    guard let bucket = grid[key(cx &+ dx, cy &+ dy, cz &+ dz)] else { continue }
                    for j in bucket where j != i {
                        let dxp = pos[j].x - pi.x
                        let dyp = pos[j].y - pi.y
                        let dzp = pos[j].z - pi.z
                        let d2 = dxp * dxp + dyp * dyp + dzp * dzp
                        if d2 < r2 {
                            nbrs.append((d2, UInt32(j)))
                            if j > i {
                                let pk = packPair(UInt32(i), UInt32(j))
                                allPairs.insert(pk)
                                if d2 < critR2 {
                                    critPairs.insert(pk)
                                    if splitIdx > 0 && i < splitIdx && j >= splitIdx {
                                        crossCritPairs.insert(pk)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        degSum += nbrs.count
        if nbrs.count > maxDeg { maxDeg = nbrs.count }
        if nbrs.count > K {
            nbrs.sort { $0.0 != $1.0 ? $0.0 < $1.0 : $0.1 < $1.1 }
        }
        let lim = min(K, nbrs.count)
        for m in 0..<lim {
            let j = nbrs[m].1
            if j > UInt32(i) {
                topKPairs.insert(packPair(UInt32(i), j))
            }
        }
    }
    return OracleMetrics(meanDegree: Double(degSum) / Double(max(1, n)),
                         maxDegree: maxDeg, allPairs: allPairs, critPairs: critPairs,
                         topKPairs: topKPairs, crossCritPairs: crossCritPairs)
}

// ============================================================================
// Metal Runner (Exact Grid-Hash + Topology-Free STNC, templated by K)
// ============================================================================
final class ParticlePipelines {
    let gridClear, gridCount, gridScanBlocks, gridScanTop, gridAddBlocks, gridScatter, gridQuery: MTLComputePipelineState
    let stncCflClear, stncHashClear, stncHashInsert, stncStep: MTLComputePipelineState

    init(device: MTLDevice, source: String, K: Int) throws {
        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_0
        if #available(macOS 15.0, *) { opts.mathMode = .fast } else { opts.fastMathEnabled = true }
        opts.preprocessorMacros = ["P_K": NSNumber(value: K)]
        let lib = try device.makeLibrary(source: source, options: opts)
        func pso(_ name: String) throws -> MTLComputePipelineState {
            try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
        }
        gridClear      = try pso("p_grid_clear")
        gridCount      = try pso("p_grid_count")
        gridScanBlocks = try pso("p_grid_scan_blocks")
        gridScanTop    = try pso("p_grid_scan_top")
        gridAddBlocks  = try pso("p_grid_add_blocks")
        gridScatter    = try pso("p_grid_scatter")
        gridQuery      = try pso("p_grid_query_topk")
        stncCflClear   = try pso("p_stnc_cfl_clear")
        stncHashClear  = try pso("p_stnc_hash_clear")
        stncHashInsert = try pso("p_stnc_hash_insert")
        stncStep       = try pso("p_stnc_step")
    }
}

enum ParticleAlgo {
    case gridHash
    case stnc(stride: Int, useReverse: Bool, octantHash: Bool)
}

struct RunEval {
    let gpuMs: Double
    let topKRecall: Double
    let critRecall: Double
    let allRecall: Double
    let crossCritRecall: Double?
    let invalid: Int
}

final class ParticleGpuRunner {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let pipes: ParticlePipelines
    let K: Int
    let count: Int
    let buckets: Int
    let maxPairs: Int

    let bufPos, bufLastHashPos: MTLBuffer
    let bufCounts, bufOffsets, bufBlockSums, bufCursors, bufSortedIds: MTLBuffer
    let bufCacheA, bufCacheB, bufRevA, bufRevB: MTLBuffer
    let bufHashCounts, bufHashTable, bufCflFlag, bufPairCount: MTLBuffer
    let bufOutA, bufOutB: MTLBuffer

    init(device: MTLDevice, queue: MTLCommandQueue, pipes: ParticlePipelines, count: Int, K: Int) {
        self.device = device; self.queue = queue; self.pipes = pipes; self.count = count; self.K = K
        var b = 1024
        while b < count * 2 { b <<= 1 }
        self.buckets = b
        self.maxPairs = count * K

        func mk(_ bytes: Int) -> MTLBuffer {
            let buf = device.makeBuffer(length: max(16, bytes), options: .storageModeShared)!
            memset(buf.contents(), 0, buf.length)
            return buf
        }
        bufPos         = mk(count * 16)
        bufLastHashPos = mk(count * 16)
        bufCounts      = mk(buckets * 4)
        bufOffsets     = mk(buckets * 4)
        bufBlockSums   = mk((buckets / 256) * 4)
        bufCursors     = mk(buckets * 4)
        bufSortedIds   = mk(count * 4)
        bufCacheA      = mk(count * K * 4)
        bufCacheB      = mk(count * K * 4)
        bufRevA        = mk(count * 4 * 4)
        bufRevB        = mk(count * 4 * 4)
        bufHashCounts  = mk(buckets * 4)
        bufHashTable   = mk(buckets * (K > 16 ? 32 : 16) * 4)
        bufCflFlag     = mk(16)
        bufPairCount   = mk(16)
        bufOutA        = mk(maxPairs * 4)
        bufOutB        = mk(maxPairs * 4)
    }

    func reset() {
        for b in [bufCacheA, bufCacheB, bufRevA, bufRevB] {
            memset(b.contents(), 0xFF, b.length)
        }
        memset(bufCflFlag.contents(), 0, 16)
    }

    func runScenario(_ sc: ParticleScenario, algo: ParticleAlgo, oracles: [Int: OracleMetrics], rounds: Int = 5) -> RunEval {
        var params = ParticleParams()
        params.count = UInt32(count)
        params.hashBuckets = UInt32(buckets)
        params.hashMask = UInt32(buckets - 1)
        params.numBlocks = UInt32(buckets / 256)
        params.invCell = 1.0 / sc.radius
        params.invHashCell = 0.5 / sc.radius
        params.radiusSq = sc.radius * sc.radius
        params.maxPairs = UInt32(maxPairs)

        let pTg = (count + 255) / 256
        let bTg = (buckets + 255) / 256

        // Warmup + timed rounds (quality verified on round 0)
        var runAvgMs = [Double]()
        var topKRecSum = 0.0, critRecSum = 0.0, allRecSum = 0.0, crossRecSum = 0.0
        var evalN = 0, crossEvalN = 0, invalidCnt = 0

        for rIdx in 0..<(rounds + 1) {
            reset()
            var parity = 0
            var msSum = 0.0
            var recentPairs = [Set<UInt64>]()

            for s in 0..<sc.steps {
                sc.frames[s].withUnsafeBytes { bufPos.contents().copyMemory(from: $0.baseAddress!, byteCount: count * 16) }
                params.stepIdx = UInt32(s)

                let cmd = queue.makeCommandBuffer()!
                let enc = cmd.makeComputeCommandEncoder()!

                func disp(_ pso: MTLComputePipelineState, _ bufs: [MTLBuffer], groups: Int, threads: Int = 256) {
                    enc.setComputePipelineState(pso)
                    enc.setBytes(&params, length: MemoryLayout<ParticleParams>.stride, index: 0)
                    for (idx, b) in bufs.enumerated() { enc.setBuffer(b, offset: 0, index: idx + 1) }
                    enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
                }

                switch algo {
                case .gridHash:
                    disp(pipes.gridClear,      [bufCounts, bufPairCount], groups: bTg)
                    disp(pipes.gridCount,      [bufPos, bufCounts], groups: pTg)
                    disp(pipes.gridScanBlocks, [bufCounts, bufOffsets, bufBlockSums], groups: bTg)
                    disp(pipes.gridScanTop,    [bufBlockSums], groups: 1, threads: 1)
                    disp(pipes.gridAddBlocks,  [bufOffsets, bufBlockSums, bufCursors], groups: bTg)
                    disp(pipes.gridScatter,    [bufPos, bufCursors, bufSortedIds], groups: pTg)
                    disp(pipes.gridQuery,      [bufPos, bufOffsets, bufCounts, bufSortedIds, bufCacheA, bufPairCount, bufOutA, bufOutB], groups: pTg)
                case .stnc(let stride, let useRev, let octant):
                    params.stride = UInt32(stride)
                    params.useReverse = useRev ? 1 : 0
                    params.hashMode = octant ? 1 : 0
                    let cIn  = (parity == 0) ? bufCacheA : bufCacheB
                    let cOut = (parity == 0) ? bufCacheB : bufCacheA
                    let rIn  = (parity == 0) ? bufRevA   : bufRevB
                    let rOut = (parity == 0) ? bufRevB   : bufRevA
                    parity ^= 1
                    disp(pipes.stncCflClear,   [bufPos, bufLastHashPos, bufCflFlag, bufPairCount], groups: pTg)
                    disp(pipes.stncHashClear,  [bufCflFlag, bufHashCounts], groups: bTg)
                    disp(pipes.stncHashInsert, [bufPos, bufLastHashPos, bufCflFlag, bufHashCounts, bufHashTable], groups: pTg)
                    disp(pipes.stncStep,       [bufPos, cIn, cOut, rIn, rOut, bufCflFlag, bufHashCounts, bufHashTable, bufPairCount, bufOutA, bufOutB], groups: pTg)
                }

                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                msSum += (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0

                if rIdx == 0 {
                    let pCnt = min(maxPairs, Int(bufPairCount.contents().load(as: UInt32.self)))
                    let pA = bufOutA.contents().bindMemory(to: UInt32.self, capacity: pCnt)
                    let pB = bufOutB.contents().bindMemory(to: UInt32.self, capacity: pCnt)
                    var curSet = Set<UInt64>(minimumCapacity: pCnt)
                    let framePos = sc.frames[s]
                    let r2Eps = sc.radius * sc.radius * 1.0001
                    for k in 0..<pCnt {
                        let a = pA[k], b = pB[k]
                        if a >= UInt32(count) || b >= UInt32(count) || a >= b {
                            invalidCnt += 1
                            continue
                        }
                        if oracles[s] != nil {
                            let d = SIMD3<Float>(framePos[Int(b)].x - framePos[Int(a)].x,
                                                 framePos[Int(b)].y - framePos[Int(a)].y,
                                                 framePos[Int(b)].z - framePos[Int(a)].z)
                            if simd_length_squared(d) > r2Eps { invalidCnt += 1 }
                        }
                        curSet.insert(packPair(a, b))
                    }
                    recentPairs.append(curSet)
                    if recentPairs.count > 3 { recentPairs.removeFirst() }

                    if let orc = oracles[s] {
                        // Single-step exact Top-K / All-pairs recall + 3-substep temporal critical recall
                        var union3 = curSet
                        for past in recentPairs { union3.formUnion(past) }

                        let hitTopK = orc.topKPairs.reduce(0) { $0 + (curSet.contains($1) ? 1 : 0) }
                        let hitCrit = orc.critPairs.reduce(0) { $0 + (union3.contains($1) ? 1 : 0) }
                        let hitAll  = orc.allPairs.reduce(0)  { $0 + (curSet.contains($1) ? 1 : 0) }

                        topKRecSum += orc.topKPairs.isEmpty ? 100.0 : 100.0 * Double(hitTopK) / Double(orc.topKPairs.count)
                        critRecSum += orc.critPairs.isEmpty ? 100.0 : 100.0 * Double(hitCrit) / Double(orc.critPairs.count)
                        allRecSum  += orc.allPairs.isEmpty  ? 100.0 : 100.0 * Double(hitAll)  / Double(orc.allPairs.count)
                        if !orc.crossCritPairs.isEmpty {
                            let hitCross = orc.crossCritPairs.reduce(0) { $0 + (union3.contains($1) ? 1 : 0) }
                            crossRecSum += 100.0 * Double(hitCross) / Double(orc.crossCritPairs.count)
                            crossEvalN += 1
                        }
                        evalN += 1
                    }
                }
            }
            if rIdx > 0 { runAvgMs.append(msSum / Double(sc.steps)) }
        }

        runAvgMs.sort()
        let medMs = runAvgMs[runAvgMs.count / 2]
        return RunEval(gpuMs: medMs,
                       topKRecall: topKRecSum / Double(max(1, evalN)),
                       critRecall: critRecSum / Double(max(1, evalN)),
                       allRecall: allRecSum / Double(max(1, evalN)),
                       crossCritRecall: crossEvalN > 0 ? (crossRecSum / Double(crossEvalN)) : nil,
                       invalid: invalidCnt)
    }
}

// ============================================================================
// Main CLI Entry Point
// ============================================================================
let args = CommandLine.arguments
var kernelPath = "bench/particles/particles_kernels.metal"
var outDir: String? = nil
var rounds = 5
if let idx = args.firstIndex(of: "--kernels"), idx + 1 < args.count { kernelPath = args[idx + 1] }
if let idx = args.firstIndex(of: "--out"), idx + 1 < args.count { outDir = args[idx + 1] }
if let idx = args.firstIndex(of: "--rounds"), idx + 1 < args.count { rounds = max(1, Int(args[idx + 1]) ?? 5) }

guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
    fputs("ERROR: No Metal GPU device available.\n", stderr)
    exit(2)
}
let metalSrc = try String(contentsOfFile: kernelPath, encoding: .utf8)

var md = ""
func emit(_ line: String) {
    print(line)
    md += line + "\n"
}

emit("# 3D Dynamic Particle / Point-Cloud STNC Benchmark (`\(device.name)`, Metal)")
emit("Standalone non-cloth generalization & 3D $K$-saturation study (Issue #115) | Exact CPU spatial-hash oracle | Median-of-\(rounds) GPU timing\n")

// ----------------------------------------------------------------------------
// Experiment 1: 4 Dynamic 3D Particle Scenarios (K = 8)
// ----------------------------------------------------------------------------
emit("## 1. Non-Cloth Dynamic 3D Particle Scenarios (`K = 8`)\n")
let pipesK8 = try ParticlePipelines(device: device, source: metalSrc, K: 8)
let scenarios = [
    makeShearingClouds(),
    makeCollidingClusters(),
    makeSwirlingVortex(),
    makeGranularPile()
]
let algos: [(String, ParticleAlgo)] = [
    ("grid-hash (exact)",            .gridHash),
    ("stnc (octant s=4)",            .stnc(stride: 4, useReverse: true, octantHash: true)),
    ("stnc (1-cell s=2)",            .stnc(stride: 2, useReverse: true, octantHash: false)),
    ("stnc (init-only / no-reseed)", .stnc(stride: 0, useReverse: true, octantHash: true)),
    ("stnc (octant s=4, no-rev)",    .stnc(stride: 4, useReverse: false, octantHash: true)),
]

var exp1Csv = "scene,N,mean_deg,algo,gpu_ms,speedup_vs_grid,topk_recall,crit_recall,all_recall,invalid\n"
var totMs = [String: Double]()
var totTopK = [String: Double]()
var totCrit = [String: Double]()
var totAll = [String: Double]()
var totInv = [String: Int]()

for sc in scenarios {
    var oracles = [Int: OracleMetrics]()
    for es in sc.evalSteps { oracles[es] = evaluateOracle(pos: sc.frames[es], radius: sc.radius, K: 8, splitIdx: sc.splitIdx) }
    let avgDeg = sc.evalSteps.map { oracles[$0]!.meanDegree }.reduce(0, +) / Double(sc.evalSteps.count)
    let maxDeg = sc.evalSteps.map { oracles[$0]!.maxDegree }.max() ?? 0
    let hasCross = sc.splitIdx > 0
    emit(String(format: "### %@ (`%d` particles, `r=%.3f`, mean deg `%.1f`, max deg `%d`)", sc.name, sc.count, sc.radius, avgDeg, maxDeg))
    if hasCross {
        emit("| Method | GPU ms/step | Speedup | Top-8 Recall | Crit (`<0.5r`) | Inter-Cluster Crit | All-Pairs Recall | Invalid |")
        emit("|---|---:|---:|---:|---:|---:|---:|---:|")
    } else {
        emit("| Method | GPU ms/step | Speedup | Top-8 Recall | Crit (`<0.5r`) | All-Pairs Recall | Invalid |")
        emit("|---|---:|---:|---:|---:|---:|---:|")
    }

    let runner = ParticleGpuRunner(device: device, queue: queue, pipes: pipesK8, count: sc.count, K: 8)
    var gridMs = 0.0
    for (label, algo) in algos {
        let ev = runner.runScenario(sc, algo: algo, oracles: oracles, rounds: rounds)
        if case .gridHash = algo { gridMs = ev.gpuMs }
        let sp = gridMs / max(1e-6, ev.gpuMs)
        if hasCross {
            let cc = ev.crossCritRecall.map { String(format: "%.2f%%", $0) } ?? "—"
            emit(String(format: "| %@ | %.3f | %.2fx | %.2f%% | %.2f%% | %@ | %.2f%% | %d |",
                        label, ev.gpuMs, sp, ev.topKRecall, ev.critRecall, cc, ev.allRecall, ev.invalid))
        } else {
            emit(String(format: "| %@ | %.3f | %.2fx | %.2f%% | %.2f%% | %.2f%% | %d |",
                        label, ev.gpuMs, sp, ev.topKRecall, ev.critRecall, ev.allRecall, ev.invalid))
        }
        exp1Csv += String(format: "%@,%d,%.2f,%@,%.4f,%.3f,%.3f,%.3f,%.3f,%d\n",
                          sc.name, sc.count, avgDeg, label, ev.gpuMs, sp, ev.topKRecall, ev.critRecall, ev.allRecall, ev.invalid)
        totMs[label, default: 0] += ev.gpuMs
        totTopK[label, default: 0] += ev.topKRecall
        totCrit[label, default: 0] += ev.critRecall
        totAll[label, default: 0] += ev.allRecall
        totInv[label, default: 0] += ev.invalid
    }
    emit("")
}

emit("### Summary Across 4 Dynamic 3D Particle Scenarios (`K = 8`)")
emit("| Method | Sum GPU ms | Speedup vs Grid | Avg Top-8 Recall | Avg Crit (`<0.5r`) | Avg All-Pairs | Total Invalid |")
emit("|---|---:|---:|---:|---:|---:|---:|")
let sumGrid = totMs["grid-hash (exact)"] ?? 1.0
for (label, _) in algos {
    let sm = totMs[label] ?? 0.0
    emit(String(format: "| %@ | **%.3f ms** | %.2fx | %.2f%% | %.2f%% | %.2f%% | %d |",
                label, sm, sumGrid / max(1e-6, sm),
                (totTopK[label] ?? 0) / Double(scenarios.count),
                (totCrit[label] ?? 0) / Double(scenarios.count),
                (totAll[label] ?? 0) / Double(scenarios.count),
                totInv[label] ?? 0))
}
emit("")

// ----------------------------------------------------------------------------
// Experiment 2: Local Packing Density x K Saturation Sweep (32K particles)
// ----------------------------------------------------------------------------
emit("## 2. 3D Local Packing Density × $K$ Saturation Sweep (`32,768` particles)\n")
emit("Fixed-$K$ STNC (`octant s=4`) vs. Exact Grid-Hash as mean active degree $\\bar{d}(r)$ crosses $K$:\n")
emit("| Target $\\bar{d}(r)$ | Actual $\\bar{d}(r)$ | $K$ | Grid-Hash ms | STNC (`s=4`) ms | Speedup | Top-$K$ Recall | Crit (`<0.5r`) | All-Pairs (Exact $K$-cap) | All-Pairs (STNC) | Invalid |")
emit("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

let densities: [Float] = [2, 4, 8, 12, 20, 32]
let ks = [4, 8, 16, 32]
var pipesByK = [Int: ParticlePipelines]()
for k in ks { pipesByK[k] = try ParticlePipelines(device: device, source: metalSrc, K: k) }

var exp2Csv = "target_deg,actual_deg,K,grid_ms,stnc_ms,speedup,topk_recall,crit_recall,all_recall_exact_kcap,all_recall_stnc,invalid\n"

for targetD in densities {
    let sc = makeDensityBox(count: 32768, targetDegree: targetD)
    for k in ks {
        var oracles = [Int: OracleMetrics]()
        for es in sc.evalSteps { oracles[es] = evaluateOracle(pos: sc.frames[es], radius: sc.radius, K: k) }
        let actualD = sc.evalSteps.map { oracles[$0]!.meanDegree }.reduce(0, +) / Double(sc.evalSteps.count)
        let runner = ParticleGpuRunner(device: device, queue: queue, pipes: pipesByK[k]!, count: sc.count, K: k)
        let evGrid = runner.runScenario(sc, algo: .gridHash, oracles: oracles, rounds: rounds)
        let evStnc = runner.runScenario(sc, algo: .stnc(stride: 4, useReverse: true, octantHash: true), oracles: oracles, rounds: rounds)
        let sp = evGrid.gpuMs / max(1e-6, evStnc.gpuMs)
        emit(String(format: "| %.0f | %.1f | %d | %.3f | %.3f | %.2fx | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %d |",
                    targetD, actualD, k, evGrid.gpuMs, evStnc.gpuMs, sp,
                    evStnc.topKRecall, evStnc.critRecall, evGrid.allRecall, evStnc.allRecall, evGrid.invalid + evStnc.invalid))
        exp2Csv += String(format: "%.0f,%.2f,%d,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%d\n",
                          targetD, actualD, k, evGrid.gpuMs, evStnc.gpuMs, sp,
                          evStnc.topKRecall, evStnc.critRecall, evGrid.allRecall, evStnc.allRecall, evGrid.invalid + evStnc.invalid)
    }
}

if let dir = outDir {
    try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
    try md.write(toFile: "\(dir)/tables.md", atomically: true, encoding: .utf8)
    try exp1Csv.write(toFile: "\(dir)/scenarios.csv", atomically: true, encoding: .utf8)
    try exp2Csv.write(toFile: "\(dir)/saturation.csv", atomically: true, encoding: .utf8)
}
