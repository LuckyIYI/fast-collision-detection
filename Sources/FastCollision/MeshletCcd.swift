import Foundation
import Metal
import simd

/// Continuous collision detection (CCD) mid-phase mode on Metal GPU.
public enum CcdMode: Int32 {
    /// Default: 32-lane SIMDgroup 4D Space-Time Convex-Hull Mid-Phase with Persistent
    /// Witness Plane Cache + 2-level 1D Time Subdivision + Co-Moving Hybrid Narrow-Phase.
    case stHull = 0
    /// Fast full-step `[0, 1]` 32-lane co-moving GJK meshlet mid-phase (no time subdivision).
    case rootGJK = 1
}

public struct CcdResult {
    public let vtV: [UInt32]
    public let vtF: [UInt32]
    public let ee0: [UInt32]
    public let ee1: [UInt32]
    public let activeMeshletPairs: Int
    public let gpuMs: Double
}

private struct MeshletCcdParams {
    var vertexCount: UInt32 = 0
    var faceCount: UInt32 = 0
    var edgeCount: UInt32 = 0
    var meshletCount: UInt32 = 0
    var maxActivePairs: UInt32 = 0
    var maxVtPairs: UInt32 = 0
    var maxEePairs: UInt32 = 0
    var mode: UInt32 = 0
    var queryRadius: Float = 0.002
    var dtTol: Float = 1.0e-6
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
}

private final class MeshletCcdPipelines {
    private static let cache: NSCache<NSString, MeshletCcdPipelines> = {
        let c = NSCache<NSString, MeshletCcdPipelines>()
        c.countLimit = 8
        return c
    }()
    private static let lock = NSLock()

    static func load(device: MTLDevice) throws -> MeshletCcdPipelines {
        let key = "\(ObjectIdentifier(device))" as NSString
        if let existing = cache.object(forKey: key) { return existing }
        lock.lock()
        defer { lock.unlock() }
        if let existing = cache.object(forKey: key) { return existing }
        let created = try MeshletCcdPipelines(device: device)
        cache.setObject(created, forKey: key)
        return created
    }

    let buildMeshlets, midphaseCull, prepareIndirect, narrowphase: MTLComputePipelineState

    private init(device: MTLDevice) throws {
        guard let url = Bundle.module.url(forResource: "MeshletCcd", withExtension: "metal"),
              let commonUrl = Bundle.module.url(forResource: "fcd_ccd_common", withExtension: "h") else {
            throw NSError(domain: "FastCollision", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "Missing bundled MeshletCcd.metal or fcd_ccd_common.h"])
        }
        let commonSrc = try String(contentsOf: commonUrl, encoding: .utf8)
        let rawSrc = try String(contentsOf: url, encoding: .utf8)
        var inlined: [String] = []
        var foundInclude = false
        for (idx, line) in rawSrc.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("#include") && trimmed.contains("\"fcd_ccd_common.h\"") {
                inlined.append("#line 1 \"fcd_ccd_common.h\"")
                inlined.append(commonSrc)
                inlined.append("#line \(idx + 2) \"MeshletCcd.metal\"")
                foundInclude = true
            } else {
                inlined.append(String(line))
            }
        }
        guard foundInclude else {
            throw NSError(domain: "FastCollision", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "Missing #include \"fcd_ccd_common.h\" in MeshletCcd.metal"])
        }
        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_0
        // Keep IEEE-safe precision for conservative Farkas witness & CCD bounds (no unsafe fast-math).
        if #available(macOS 15.0, *) {
            opts.mathMode = .safe
        } else {
            opts.fastMathEnabled = false
        }
        let lib = try device.makeLibrary(source: inlined.joined(separator: "\n"), options: opts)
        func pso(_ name: String) throws -> MTLComputePipelineState {
            try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
        }
        buildMeshlets   = try pso("ccd_build_meshlets")
        midphaseCull    = try pso("ccd_midphase_cull")
        prepareIndirect = try pso("ccd_prepare_indirect")
        narrowphase     = try pso("ccd_narrowphase")
    }
}

/// GPU Spatio-Temporal Convex-Hull Continuous Collision Detection (`MeshletCcd`).
final class MeshletCcd {
    let meshletCount: Int
    private(set) var maxActivePairs: Int
    private let device: MTLDevice
    private let pipelines: MeshletCcdPipelines
    private var params = MeshletCcdParams()

    // Static topology & meshlet ownership buffers
    private let bufMeshletVerts: MTLBuffer
    private let bufMeshletVertCount: MTLBuffer
    private let bufMeshletOwnedVMask: MTLBuffer
    private let bufMeshletFaceCount: MTLBuffer
    private let bufMeshletFacesLocal: MTLBuffer
    private let bufMeshletFacesOrig: MTLBuffer
    private let bufMeshletEdgeCount: MTLBuffer
    private let bufMeshletEdgesLocal: MTLBuffer
    private let bufMeshletEdgesOrig: MTLBuffer
    private let bufAdjOffsets: MTLBuffer
    private let bufAdjIds: MTLBuffer
    private let bufRingOffsets: MTLBuffer
    private let bufRingNeighbors: MTLBuffer

    // Dynamic GPU state buffers
    private let bufMeshletBoxes32: MTLBuffer
    private let bufSuperBoxes: MTLBuffer
    private let bufMeshletMeanDisp: MTLBuffer
    private let bufWitnessCache: MTLBuffer
    private var bufActivePairs: MTLBuffer
    private let bufIndirectArgs: MTLBuffer

    // Standalone buffers for synchronous `detectCCD`
    private let bufPos0: MTLBuffer
    private let bufPos1: MTLBuffer
    private let bufCounters: MTLBuffer
    private var bufVtV: MTLBuffer
    private var bufVtF: MTLBuffer
    private var bufEe0: MTLBuffer
    private var bufEe1: MTLBuffer
    private var standaloneVtCap: Int
    private var standaloneEeCap: Int

    init(device: MTLDevice, mesh: CollisionMesh) throws {
        self.device = device
        self.pipelines = try MeshletCcdPipelines.load(device: device)

        let vCnt = mesh.vertexCount
        let fCnt = mesh.faceCount
        let eCnt = mesh.edgeCount

        // 1. Build exact sorted 1-ring CSR for arbitrary-valence meshes
        var ringSets = [[UInt32]](repeating: [], count: vCnt)
        for e in 0..<eCnt {
            let u0 = mesh.edges[e * 2], u1 = mesh.edges[e * 2 + 1]
            ringSets[Int(u0)].append(u1)
            ringSets[Int(u1)].append(u0)
        }
        var ringOffsets = [UInt32](repeating: 0, count: vCnt + 1)
        var ringNeighbors = [UInt32]()
        ringNeighbors.reserveCapacity(eCnt * 2)
        for v in 0..<vCnt {
            ringSets[v].sort()
            var dedup = [UInt32]()
            for x in ringSets[v] where dedup.last != x { dedup.append(x) }
            ringSets[v] = dedup
            ringOffsets[v] = UInt32(ringNeighbors.count)
            ringNeighbors.append(contentsOf: dedup)
        }
        ringOffsets[vCnt] = UInt32(ringNeighbors.count)

        // 2. Morton-sort face centroids in rest pose so unstructured/ID-shuffled meshes form tight <=32V/<=32F meshlets
        var vertFaces = [[Int]](repeating: [], count: vCnt)
        var fCentroids = [SIMD3<Float>](repeating: .zero, count: fCnt)
        var sLo = SIMD3<Float>(repeating: 1e30), sHi = SIMD3<Float>(repeating: -1e30)
        for f in 0..<fCnt {
            let a = Int(mesh.faces[f * 3]), b = Int(mesh.faces[f * 3 + 1]), c = Int(mesh.faces[f * 3 + 2])
            vertFaces[a].append(f); vertFaces[b].append(f); vertFaces[c].append(f)
            let pa = SIMD3<Float>(mesh.restPositions[a*3], mesh.restPositions[a*3+1], mesh.restPositions[a*3+2])
            let pb = SIMD3<Float>(mesh.restPositions[b*3], mesh.restPositions[b*3+1], mesh.restPositions[b*3+2])
            let pc = SIMD3<Float>(mesh.restPositions[c*3], mesh.restPositions[c*3+1], mesh.restPositions[c*3+2])
            let cen = (pa + pb + pc) / 3.0
            fCentroids[f] = cen
            sLo = simd_min(sLo, cen); sHi = simd_max(sHi, cen)
        }
        let ext = simd_max(sHi - sLo, SIMD3<Float>(repeating: 1e-6))
        func part1by2(_ x: UInt32) -> UInt32 {
            var n = x & 0x000003ff
            n = (n ^ (n << 16)) & 0xff0000ff
            n = (n ^ (n <<  8)) & 0x0300f00f
            n = (n ^ (n <<  4)) & 0x030c30c3
            n = (n ^ (n <<  2)) & 0x09249249
            return n
        }
        func morton3D(_ p: SIMD3<Float>) -> UInt32 {
            let nrm = simd_clamp((p - sLo) / ext, SIMD3<Float>(repeating: 0), SIMD3<Float>(repeating: 0.999999)) * 1024.0
            return (part1by2(UInt32(nrm.x)) << 2) | (part1by2(UInt32(nrm.y)) << 1) | part1by2(UInt32(nrm.z))
        }
        var faceOrder = Array(0..<fCnt)
        faceOrder.sort { morton3D(fCentroids[$0]) < morton3D(fCentroids[$1]) }

        // 3. Greedy BFS Meshlet Builder with exact unique Vertex, Face, and Edge ownership
        struct BuiltMeshlet {
            var verts: [UInt32] = []
            var ownedVMask: UInt32 = 0
            var facesLocal: [UInt32] = []
            var facesOrig: [UInt32] = []
            var edgesLocal: [UInt16] = []
            var edgesOrig: [UInt32] = []
        }

        var built = [BuiltMeshlet]()
        var faceUsed = [Bool](repeating: false, count: fCnt)
        var vertOwned = [Bool](repeating: false, count: vCnt)
        var edgeOwned = [Bool](repeating: false, count: eCnt)
        var vertLocalIdx = [Int](repeating: -1, count: vCnt)
        var vertStamp = [Int](repeating: -1, count: vCnt)
        var curStamp = 0
        var bfsQueue = [Int]()

        for seedF in faceOrder where !faceUsed[seedF] {
            curStamp += 1
            var m = BuiltMeshlet()
            bfsQueue.removeAll(keepingCapacity: true)
            bfsQueue.append(seedF)
            var qHead = 0

            while qHead < bfsQueue.count && m.facesOrig.count < 32 {
                let f = bfsQueue[qHead]; qHead += 1
                if faceUsed[f] { continue }
                let v0 = mesh.faces[f * 3], v1 = mesh.faces[f * 3 + 1], v2 = mesh.faces[f * 3 + 2]
                let nv = (vertStamp[Int(v0)] != curStamp ? 1 : 0)
                       + (vertStamp[Int(v1)] != curStamp ? 1 : 0)
                       + (vertStamp[Int(v2)] != curStamp ? 1 : 0)
                if m.verts.count + nv > 32 { continue }

                let e0 = mesh.faceEdges[f * 3], e1 = mesh.faceEdges[f * 3 + 1], e2 = mesh.faceEdges[f * 3 + 2]
                var newE = 0
                if Int(e0) < eCnt && !edgeOwned[Int(e0)] { newE += 1 }
                if Int(e1) < eCnt && e1 != e0 && !edgeOwned[Int(e1)] { newE += 1 }
                if Int(e2) < eCnt && e2 != e0 && e2 != e1 && !edgeOwned[Int(e2)] { newE += 1 }
                if m.edgesOrig.count + newE > 64 { continue }

                faceUsed[f] = true
                for v in [v0, v1, v2] {
                    let iv = Int(v)
                    if vertStamp[iv] != curStamp {
                        let lIdx = m.verts.count
                        vertStamp[iv] = curStamp
                        vertLocalIdx[iv] = lIdx
                        m.verts.append(v)
                        if !vertOwned[iv] {
                            vertOwned[iv] = true
                            m.ownedVMask |= (1 << UInt32(lIdx))
                        }
                    }
                }
                let la = UInt32(vertLocalIdx[Int(v0)])
                let lb = UInt32(vertLocalIdx[Int(v1)])
                let lc = UInt32(vertLocalIdx[Int(v2)])
                m.facesLocal.append(la | (lb << 8) | (lc << 16))
                m.facesOrig.append(UInt32(f))

                for e in [e0, e1, e2] where Int(e) < eCnt && !edgeOwned[Int(e)] {
                    edgeOwned[Int(e)] = true
                    let eu0 = mesh.edges[Int(e) * 2], eu1 = mesh.edges[Int(e) * 2 + 1]
                    let ela = UInt16(vertLocalIdx[Int(eu0)]), elb = UInt16(vertLocalIdx[Int(eu1)])
                    m.edgesLocal.append(ela | (elb << 8))
                    m.edgesOrig.append(e)
                }

                // Enqueue edge-sharing neighbor faces
                for v in [v0, v1, v2] {
                    for nf in vertFaces[Int(v)] where !faceUsed[nf] {
                        let a = mesh.faces[nf * 3], b = mesh.faces[nf * 3 + 1], c = mesh.faces[nf * 3 + 2]
                        let sh = (a == v0 || a == v1 || a == v2 ? 1 : 0)
                               + (b == v0 || b == v1 || b == v2 ? 1 : 0)
                               + (c == v0 || c == v1 || c == v2 ? 1 : 0)
                        if sh >= 2 { bfsQueue.append(nf) }
                    }
                }
            }
            built.append(m)
        }

        // Pack any explicit loose edges or isolated vertices into tail meshlets
        var looseE = [Int]()
        for e in 0..<eCnt where !edgeOwned[e] { looseE.append(e) }
        var leIdx = 0
        while leIdx < looseE.count {
            curStamp += 1
            var m = BuiltMeshlet()
            while leIdx < looseE.count && m.edgesOrig.count < 64 {
                let e = looseE[leIdx]
                let u0 = mesh.edges[e * 2], u1 = mesh.edges[e * 2 + 1]
                let nv = (vertStamp[Int(u0)] != curStamp ? 1 : 0) + (vertStamp[Int(u1)] != curStamp ? 1 : 0)
                if m.verts.count + nv > 32 { break }
                leIdx += 1
                for v in [u0, u1] {
                    let iv = Int(v)
                    if vertStamp[iv] != curStamp {
                        let lIdx = m.verts.count
                        vertStamp[iv] = curStamp; vertLocalIdx[iv] = lIdx
                        m.verts.append(v)
                        if !vertOwned[iv] { vertOwned[iv] = true; m.ownedVMask |= (1 << UInt32(lIdx)) }
                    }
                }
                edgeOwned[e] = true
                m.edgesLocal.append(UInt16(vertLocalIdx[Int(u0)]) | (UInt16(vertLocalIdx[Int(u1)]) << 8))
                m.edgesOrig.append(UInt32(e))
            }
            built.append(m)
        }
        var looseV = [UInt32]()
        for v in 0..<vCnt where !vertOwned[v] { looseV.append(UInt32(v)) }
        var lvIdx = 0
        while lvIdx < looseV.count {
            var m = BuiltMeshlet()
            let end = min(looseV.count, lvIdx + 32)
            for k in lvIdx..<end {
                let lIdx = m.verts.count
                m.verts.append(looseV[k])
                m.ownedVMask |= (1 << UInt32(lIdx))
            }
            lvIdx = end
            built.append(m)
        }

        let M = max(1, built.count)
        self.meshletCount = M
        self.maxActivePairs = max(65536, M * 96)

        // 4. Build CSR adjacency of meshlets sharing a vertex or 1-ring edge (for seam tagging)
        var vertMeshlets = [[UInt32]](repeating: [], count: vCnt)
        for (mi, m) in built.enumerated() {
            for v in m.verts { vertMeshlets[Int(v)].append(UInt32(mi)) }
        }
        var adjSets = [Set<UInt32>](repeating: Set<UInt32>(), count: M)
        for v in 0..<vCnt {
            let vms = vertMeshlets[v]
            for m1 in vms {
                for m2 in vms where m2 > m1 { adjSets[Int(m1)].insert(m2) }
                for nv in ringSets[v] {
                    for m2 in vertMeshlets[Int(nv)] where m2 != m1 {
                        adjSets[Int(min(m1, m2))].insert(max(m1, m2))
                    }
                }
            }
        }
        var adjOffsets = [UInt32](repeating: 0, count: M + 1)
        var adjIds = [UInt32]()
        for m in 0..<M {
            adjOffsets[m] = UInt32(adjIds.count)
            let sorted = adjSets[m].sorted()
            adjIds.append(contentsOf: sorted)
        }
        adjOffsets[M] = UInt32(adjIds.count)
        if adjIds.isEmpty { adjIds.append(0) }
        if ringNeighbors.isEmpty { ringNeighbors.append(0) }

        // 5. Flatten static tables and allocate Metal buffers
        var flatVerts = [UInt32](repeating: 0, count: M * 32)
        var flatVCnt = [UInt32](repeating: 0, count: M)
        var flatOwnedMask = [UInt32](repeating: 0, count: M)
        var flatFCnt = [UInt32](repeating: 0, count: M)
        var flatFLocal = [UInt32](repeating: 0, count: M * 32)
        var flatFOrig = [UInt32](repeating: UInt32.max, count: M * 32)
        var flatECnt = [UInt32](repeating: 0, count: M)
        var flatELocal = [UInt16](repeating: 0, count: M * 64)
        var flatEOrig = [UInt32](repeating: UInt32.max, count: M * 64)

        for (mi, m) in built.enumerated() {
            flatVCnt[mi] = UInt32(m.verts.count)
            flatOwnedMask[mi] = m.ownedVMask
            let padV = m.verts.first ?? 0
            for k in 0..<32 { flatVerts[mi * 32 + k] = k < m.verts.count ? m.verts[k] : padV }
            flatFCnt[mi] = UInt32(m.facesOrig.count)
            for k in 0..<m.facesOrig.count {
                flatFLocal[mi * 32 + k] = m.facesLocal[k]
                flatFOrig[mi * 32 + k] = m.facesOrig[k]
            }
            flatECnt[mi] = UInt32(m.edgesOrig.count)
            for k in 0..<m.edgesOrig.count {
                flatELocal[mi * 64 + k] = m.edgesLocal[k]
                flatEOrig[mi * 64 + k] = m.edgesOrig[k]
            }
        }

        func mkBuf<T>(_ arr: [T]) -> MTLBuffer {
            arr.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: max(16, $0.count), options: .storageModeShared)! }
        }
        func mkZero(_ bytes: Int, priv: Bool = false) -> MTLBuffer {
            let b = device.makeBuffer(length: max(16, bytes), options: priv ? .storageModePrivate : .storageModeShared)!
            if !priv { memset(b.contents(), 0, max(16, bytes)) }
            return b
        }

        bufMeshletVerts      = mkBuf(flatVerts)
        bufMeshletVertCount  = mkBuf(flatVCnt)
        bufMeshletOwnedVMask = mkBuf(flatOwnedMask)
        bufMeshletFaceCount  = mkBuf(flatFCnt)
        bufMeshletFacesLocal = mkBuf(flatFLocal)
        bufMeshletFacesOrig  = mkBuf(flatFOrig)
        bufMeshletEdgeCount  = mkBuf(flatECnt)
        bufMeshletEdgesLocal = mkBuf(flatELocal)
        bufMeshletEdgesOrig  = mkBuf(flatEOrig)
        bufAdjOffsets        = mkBuf(adjOffsets)
        bufAdjIds            = mkBuf(adjIds)
        bufRingOffsets       = mkBuf(ringOffsets)
        bufRingNeighbors     = mkBuf(ringNeighbors)

        let numBlk = max(1, (M + 31) / 32)
        let numSuperBlk = max(1, (numBlk + 31) / 32)
        bufMeshletBoxes32  = mkZero(numBlk * 384, priv: true)
        bufSuperBoxes      = mkZero(numSuperBlk * 384, priv: true)
        bufMeshletMeanDisp = mkZero(M * 16, priv: true)
        bufWitnessCache    = mkZero(M * 8 * 16, priv: false)
        bufActivePairs     = mkZero(maxActivePairs * 24, priv: true)
        bufIndirectArgs    = mkZero(16, priv: true)

        bufPos0     = mkZero(max(1, vCnt) * 12)
        bufPos1     = mkZero(max(1, vCnt) * 12)
        bufCounters = mkZero(16)

        standaloneVtCap = max(65536, vCnt * 12)
        standaloneEeCap = max(131072, eCnt * 12)
        bufVtV = mkZero(standaloneVtCap * 4)
        bufVtF = mkZero(standaloneVtCap * 4)
        bufEe0 = mkZero(standaloneEeCap * 4)
        bufEe1 = mkZero(standaloneEeCap * 4)

        params.vertexCount = UInt32(vCnt)
        params.faceCount = UInt32(fCnt)
        params.edgeCount = UInt32(eCnt)
        params.meshletCount = UInt32(M)
        params.maxActivePairs = UInt32(maxActivePairs)

        resetWitnessCache()
    }

    func resetWitnessCache() {
        // Fill partner IDs (.w) with 0xFFFFFFFF so cold frames never hit stale ID 0
        let count = meshletCount * 8
        let ptr = bufWitnessCache.contents().bindMemory(to: UInt32.self, capacity: count * 4)
        for i in 0..<count {
            ptr[i * 4 + 0] = 0
            ptr[i * 4 + 1] = 0x3F800000 // 1.0f
            ptr[i * 4 + 2] = 0
            ptr[i * 4 + 3] = 0xFFFFFFFF
        }
    }

    @discardableResult
    func reserveActivePairs(_ minPairs: Int) -> Bool {
        if minPairs <= maxActivePairs { return true }
        guard minPairs <= Int(UInt32.max) else { return false }
        let maxTheoretical = meshletCount * (meshletCount + 1) / 2
        let doubled = maxActivePairs <= Int.max / 2 ? maxActivePairs * 2 : minPairs
        let target = max(minPairs, min(max(minPairs, maxTheoretical), doubled))
        guard target <= Int.max / 24,
              let newBuf = device.makeBuffer(length: max(24, target * 24), options: .storageModePrivate) else {
            return false
        }
        bufActivePairs = newBuf
        maxActivePairs = target
        params.maxActivePairs = UInt32(clamping: target)
        return true
    }

    private func ensureOutputCapacities(vtCap: Int, eeCap: Int) -> Bool {
        if vtCap > standaloneVtCap {
            let doubled = standaloneVtCap <= Int.max / 2 ? standaloneVtCap * 2 : vtCap
            let target = max(vtCap, doubled)
            guard target <= Int.max / 4,
                  let newV = device.makeBuffer(length: max(16, target * 4), options: .storageModeShared),
                  let newF = device.makeBuffer(length: max(16, target * 4), options: .storageModeShared) else {
                return false
            }
            bufVtV = newV
            bufVtF = newF
            standaloneVtCap = target
        }
        if eeCap > standaloneEeCap {
            let doubled = standaloneEeCap <= Int.max / 2 ? standaloneEeCap * 2 : eeCap
            let target = max(eeCap, doubled)
            guard target <= Int.max / 4,
                  let new0 = device.makeBuffer(length: max(16, target * 4), options: .storageModeShared),
                  let new1 = device.makeBuffer(length: max(16, target * 4), options: .storageModeShared) else {
                return false
            }
            bufEe0 = new0
            bufEe1 = new1
            standaloneEeCap = target
        }
        return true
    }

    func encodeDetectCCD(
        encoder enc: MTLComputeCommandEncoder,
        positions0: MTLBuffer,
        positions1: MTLBuffer,
        queryRadius: Float,
        mode: CcdMode,
        vtPairV: MTLBuffer,
        vtPairF: MTLBuffer,
        eePair0: MTLBuffer,
        eePair1: MTLBuffer,
        counters: MTLBuffer,
        maxVtPairs: UInt32,
        maxEePairs: UInt32
    ) {
        params.queryRadius = max(0.0, queryRadius)
        params.mode = UInt32(mode.rawValue)
        params.maxActivePairs = UInt32(clamping: maxActivePairs)
        params.maxVtPairs = maxVtPairs
        params.maxEePairs = maxEePairs
        params.dtTol = 1.0e-4

        // Kernel 1: Build Swept FP16 Boxes + Co-Moving Mean Displacement
        let numBlk = max(1, (meshletCount + 31) / 32)
        enc.setComputePipelineState(pipelines.buildMeshlets)
        enc.setBytes(&params, length: MemoryLayout<MeshletCcdParams>.stride, index: 0)
        enc.setBuffer(bufMeshletVerts, offset: 0, index: 1)
        enc.setBuffer(bufMeshletVertCount, offset: 0, index: 2)
        enc.setBuffer(positions0, offset: 0, index: 3)
        enc.setBuffer(positions1, offset: 0, index: 4)
        enc.setBuffer(bufMeshletBoxes32, offset: 0, index: 5)
        enc.setBuffer(bufSuperBoxes, offset: 0, index: 6)
        enc.setBuffer(bufMeshletMeanDisp, offset: 0, index: 7)
        enc.setBuffer(counters, offset: 0, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: numBlk, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        // Kernel 2: 32-Lane SIMDgroup 4D-ST-Hull + Persistent Witness Plane Mid-Phase
        let midTg = max(1, (meshletCount + 3) / 4)
        enc.setComputePipelineState(pipelines.midphaseCull)
        enc.setBytes(&params, length: MemoryLayout<MeshletCcdParams>.stride, index: 0)
        enc.setBuffer(bufMeshletVerts, offset: 0, index: 1)
        enc.setBuffer(bufMeshletVertCount, offset: 0, index: 2)
        enc.setBuffer(positions0, offset: 0, index: 3)
        enc.setBuffer(positions1, offset: 0, index: 4)
        enc.setBuffer(bufMeshletBoxes32, offset: 0, index: 5)
        enc.setBuffer(bufSuperBoxes, offset: 0, index: 6)
        enc.setBuffer(bufMeshletMeanDisp, offset: 0, index: 7)
        enc.setBuffer(bufAdjOffsets, offset: 0, index: 8)
        enc.setBuffer(bufAdjIds, offset: 0, index: 9)
        enc.setBuffer(bufWitnessCache, offset: 0, index: 10)
        enc.setBuffer(bufActivePairs, offset: 0, index: 11)
        enc.setBuffer(counters, offset: 0, index: 12)
        enc.dispatchThreadgroups(MTLSize(width: midTg, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        // Kernel 2.5: Zero-sync GPU indirect argument setup
        enc.setComputePipelineState(pipelines.prepareIndirect)
        enc.setBytes(&params, length: MemoryLayout<MeshletCcdParams>.stride, index: 0)
        enc.setBuffer(counters, offset: 0, index: 1)
        enc.setBuffer(bufIndirectArgs, offset: 0, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        // Kernel 3: Indirect-dispatched Narrow-Phase VT + EE CCD
        enc.setComputePipelineState(pipelines.narrowphase)
        enc.setBytes(&params, length: MemoryLayout<MeshletCcdParams>.stride, index: 0)
        enc.setBuffer(bufActivePairs, offset: 0, index: 1)
        enc.setBuffer(counters, offset: 0, index: 2)
        enc.setBuffer(bufMeshletVerts, offset: 0, index: 3)
        enc.setBuffer(bufMeshletVertCount, offset: 0, index: 4)
        enc.setBuffer(bufMeshletOwnedVMask, offset: 0, index: 5)
        enc.setBuffer(bufMeshletFaceCount, offset: 0, index: 6)
        enc.setBuffer(bufMeshletFacesLocal, offset: 0, index: 7)
        enc.setBuffer(bufMeshletFacesOrig, offset: 0, index: 8)
        enc.setBuffer(bufMeshletEdgeCount, offset: 0, index: 9)
        enc.setBuffer(bufMeshletEdgesLocal, offset: 0, index: 10)
        enc.setBuffer(bufMeshletEdgesOrig, offset: 0, index: 11)
        enc.setBuffer(positions0, offset: 0, index: 12)
        enc.setBuffer(positions1, offset: 0, index: 13)
        enc.setBuffer(bufMeshletMeanDisp, offset: 0, index: 14)
        enc.setBuffer(bufRingOffsets, offset: 0, index: 15)
        enc.setBuffer(bufRingNeighbors, offset: 0, index: 16)
        enc.setBuffer(vtPairV, offset: 0, index: 17)
        enc.setBuffer(vtPairF, offset: 0, index: 18)
        enc.setBuffer(eePair0, offset: 0, index: 19)
        enc.setBuffer(eePair1, offset: 0, index: 20)
        enc.dispatchThreadgroups(indirectBuffer: bufIndirectArgs,
                                 indirectBufferOffset: 0,
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    private func runSinglePass(
        queue: MTLCommandQueue,
        queryRadius: Float,
        mode: CcdMode,
        maxVt: UInt32,
        maxEe: UInt32
    ) -> (rawVt: Int, rawEe: Int, rawAct: Int, gpuMs: Double) {
        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)!
        encodeDetectCCD(
            encoder: enc,
            positions0: bufPos0,
            positions1: bufPos1,
            queryRadius: queryRadius,
            mode: mode,
            vtPairV: bufVtV,
            vtPairF: bufVtF,
            eePair0: bufEe0,
            eePair1: bufEe1,
            counters: bufCounters,
            maxVtPairs: maxVt,
            maxEePairs: maxEe
        )
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
        let cPtr = bufCounters.contents().assumingMemoryBound(to: UInt32.self)
        return (Int(cPtr[0]), Int(cPtr[1]), Int(cPtr[2]), gpuMs)
    }

    /// Auto-growing standalone execution (for Swift `detectCCD`): grows both `bufActivePairs`
    /// and output pair buffers dynamically until 100% of pairs are captured without truncation.
    func detectStandaloneAutoGrow(
        queue: MTLCommandQueue,
        positions0: UnsafePointer<Float>,
        positions1: UnsafePointer<Float>,
        vertexCount: Int,
        queryRadius: Float,
        mode: CcdMode
    ) -> (vtCount: Int, eeCount: Int, activePairs: Int, gpuMs: Double, vtV: MTLBuffer, vtF: MTLBuffer, ee0: MTLBuffer, ee1: MTLBuffer)? {
        if vertexCount > 0 {
            bufPos0.contents().copyMemory(from: positions0, byteCount: vertexCount * 12)
            bufPos1.contents().copyMemory(from: positions1, byteCount: vertexCount * 12)
        }
        while true {
            let curActiveCap = maxActivePairs
            let curVtCap = standaloneVtCap
            let curEeCap = standaloneEeCap
            let pass = runSinglePass(
                queue: queue,
                queryRadius: queryRadius,
                mode: mode,
                maxVt: UInt32(clamping: curVtCap),
                maxEe: UInt32(clamping: curEeCap)
            )
            var needRetry = false
            if pass.rawAct > curActiveCap {
                guard reserveActivePairs(pass.rawAct) else { return nil }
                needRetry = true
            }
            if pass.rawVt > curVtCap || pass.rawEe > curEeCap {
                guard ensureOutputCapacities(vtCap: pass.rawVt, eeCap: pass.rawEe) else { return nil }
                needRetry = true
            }
            if !needRetry {
                return (pass.rawVt, pass.rawEe, pass.rawAct, pass.gpuMs, bufVtV, bufVtF, bufEe0, bufEe1)
            }
        }
    }

    /// Caller-capacity execution (for `detectCCDRaw` and C ABI `fcd_detect_ccd`):
    /// automatically grows internal `bufActivePairs` so mid-phase never drops candidates,
    /// writes up to `(writeVtCap, writeEeCap)` into internal output buffers, and returns
    /// the exact untruncated `(rawVt, rawEe)` counts so caller buffer overflow is detectable and retryable.
    func detectStandaloneSized(
        queue: MTLCommandQueue,
        positions0: UnsafePointer<Float>,
        positions1: UnsafePointer<Float>,
        vertexCount: Int,
        queryRadius: Float,
        mode: CcdMode,
        writeVtCap: Int,
        writeEeCap: Int
    ) -> (totalVt: Int, totalEe: Int, activePairs: Int, gpuMs: Double, vtV: MTLBuffer, vtF: MTLBuffer, ee0: MTLBuffer, ee1: MTLBuffer)? {
        guard ensureOutputCapacities(vtCap: writeVtCap, eeCap: writeEeCap) else { return nil }
        if vertexCount > 0 {
            bufPos0.contents().copyMemory(from: positions0, byteCount: vertexCount * 12)
            bufPos1.contents().copyMemory(from: positions1, byteCount: vertexCount * 12)
        }
        let maxVtU32 = UInt32(clamping: max(0, writeVtCap))
        let maxEeU32 = UInt32(clamping: max(0, writeEeCap))
        while true {
            let curActiveCap = maxActivePairs
            let pass = runSinglePass(
                queue: queue,
                queryRadius: queryRadius,
                mode: mode,
                maxVt: maxVtU32,
                maxEe: maxEeU32
            )
            if pass.rawAct > curActiveCap {
                guard reserveActivePairs(pass.rawAct) else { return nil }
                continue
            }
            return (pass.rawVt, pass.rawEe, pass.rawAct, pass.gpuMs, bufVtV, bufVtF, bufEe0, bufEe1)
        }
    }
}
