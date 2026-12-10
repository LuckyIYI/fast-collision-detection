import Foundation
import Metal
import simd

/// Fixed parameters for meshlet-knn (kept in sync with MeshletKnn.metal).
private enum MeshletConfig {
    static let maxFacesPerMeshlet = 32              // matches 32-lane SIMDgroup and 32-bit face masks
    static let maxVertsPerMeshlet = 32              // one 32-lane cooperative vertex load per meshlet
    static let maxClusterVerts = 32                 // one query point per SIMD lane
    static let clusterDiagRadiusMult: Float = 14.0  // caps query-cluster AABB diagonal for tight culling
    static let virtThreshRadiusMult: Float = 2.0    // add interior samples on edges longer than 2r
    static let virtSpaceRadiusMult: Float = 2.0     // interior virtual sample spacing <= 2r (max 32 per edge)
    static let vtSimdGroupsPerTg = 2                // 64 threads per discovery VT threadgroup
    static let reuseVtTgSize = 64                   // threadgroup width for reuse VT
    static let eeTgSize = 256                       // threadgroup width for discovery and reuse EE
}

/// Cached Metal compute pipelines for meshlet-knn, shared across engines on the same device.
private final class MeshletPipelines {
    private static let cache: NSCache<NSString, MeshletPipelines> = {
        let c = NSCache<NSString, MeshletPipelines>()
        c.countLimit = 8
        return c
    }()
    private static let lock = NSLock()

    static func load(device: MTLDevice) throws -> MeshletPipelines {
        let key = "\(ObjectIdentifier(device))" as NSString
        if let existing = cache.object(forKey: key) { return existing }
        lock.lock()
        defer { lock.unlock() }
        if let existing = cache.object(forKey: key) { return existing }
        let created = try MeshletPipelines(device: device)
        cache.setObject(created, forKey: key)
        return created
    }

    let gatherPosCfl, buildBoxes, queryVt, reuseVt: MTLComputePipelineState
    let queryEeFast, reuseEeFast, queryEeHigh, reuseEeHigh: MTLComputePipelineState

    private init(device: MTLDevice) throws {
        guard let url = Bundle.module.url(forResource: "MeshletKnn", withExtension: "metal") else {
            throw NSError(domain: "FastCollision", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Missing bundled MeshletKnn.metal"])
        }
        let src = try String(contentsOf: url, encoding: .utf8)
        func makeLib(highRecall: Bool) throws -> MTLLibrary {
            let opts = MTLCompileOptions()
            opts.languageVersion = .version3_0
            if #available(macOS 15.0, *) { opts.mathMode = .fast } else { opts.fastMathEnabled = true }
            opts.preprocessorMacros = ["MS_HIGH_RECALL": NSNumber(value: highRecall ? 1 : 0)]
            return try device.makeLibrary(source: src, options: opts)
        }
        let fastLib = try makeLib(highRecall: false)
        let highLib = try makeLib(highRecall: true)
        func pso(_ lib: MTLLibrary, _ name: String) throws -> MTLComputePipelineState {
            try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
        }
        gatherPosCfl = try pso(fastLib, "ms_gather_pos_cfl")
        buildBoxes   = try pso(fastLib, "ms_build_boxes")
        queryVt      = try pso(fastLib, "ms_query_vt")
        reuseVt      = try pso(fastLib, "ms_reuse_vt")
        queryEeFast  = try pso(fastLib, "ms_query_ee")
        reuseEeFast  = try pso(fastLib, "ms_reuse_ee")
        queryEeHigh  = try pso(highLib, "ms_query_ee")
        reuseEeHigh  = try pso(highLib, "ms_reuse_ee")
    }
}

private struct MeshletParams {
    var vertexCount: UInt32 = 0
    var totalQueryCount: UInt32 = 0
    var faceCount: UInt32 = 0
    var edgeCount: UInt32 = 0
    var meshletCount: UInt32 = 0
    var queryClusterCount: UInt32 = 0
    var maxVtPairs: UInt32 = 0
    var maxEePairs: UInt32 = 0
    var queryRadiusSq: Float = 0
    var flagSlot: UInt32 = 0
    var stepIdx: UInt32 = 0
}

private struct MeshletVertLocalMask {
    var m0: UInt32 = UInt32.max, m1: UInt32 = UInt32.max
    var inc0: UInt32 = 0, ring0: UInt32 = 0
    var inc1: UInt32 = 0, ring1: UInt32 = 0
}

/// meshlet-knn GPU backend: <=32F/<=32V meshlets, 2-level FP16 SuperBox32/MeshletBox32
/// broadphase, TriBox4 culling, CFL-gated temporal reuse, and VT-derived EE discovery
/// with interior virtual query samples on long edges.
final class MeshletKnn {
    let builtRadius: Float
    let builtHighRecall: Bool
    private(set) var lastRadius: Float

    private let pipelines: MeshletPipelines
    private let edgeCount: Int
    private let totalQueryCount: Int
    private var params = MeshletParams()
    private var parity = 0
    private var stepIdx: UInt32 = 0

    // Static topology & meshlet buffers
    private let bufReordToOrigV, bufMeshletReordVerts, bufMeshletFaceCount: MTLBuffer
    private let bufMeshletFacesLocal, bufMeshletFaceReordVerts, bufMeshletFaceReordEdges: MTLBuffer
    private let bufClusterSpan, bufReordVertAdj8, bufFaceAdj4: MTLBuffer
    private let bufReordEdgeInfo, bufReordEdgeAdj4, bufReordEdgeAdjExtra4, bufReordEdgeHop4, bufReordEdgeCrease4: MTLBuffer
    private let bufVertLocalMask, bufVirtSampleInfo: MTLBuffer

    // Per-frame & temporal ping-pong buffers
    private let bufPos4, bufPrevPos4, bufTriBoxes, bufMeshletBoxes32, bufSuperBoxes, bufDoDiscFlag: MTLBuffer
    private let bufVtTop4SlotA, bufVtTop4SlotB, bufEeTop4A, bufEeTop4B, bufEeRevA, bufEeRevB: MTLBuffer

    private static func makeBuf<T>(_ device: MTLDevice, _ arr: [T]) -> MTLBuffer {
        let len = max(16, arr.count * MemoryLayout<T>.stride)
        let buf = device.makeBuffer(length: len, options: .storageModeShared)!
        if !arr.isEmpty {
            arr.withUnsafeBytes { buf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        }
        return buf
    }

    private static func makeZeroBuf(_ device: MTLDevice, _ bytes: Int) -> MTLBuffer {
        let len = max(16, bytes)
        let buf = device.makeBuffer(length: len, options: .storageModeShared)!
        memset(buf.contents(), 0, len)
        return buf
    }

    private static func bvh8Levels(for count: Int) -> Int {
        var cur = max(1, (count + 7) / 8), lvl = 0
        while true {
            lvl += 1
            if cur == 1 || lvl >= 8 { return lvl }
            cur = (cur + 7) / 8
        }
    }

    private static func pushUnique4(_ out: inout SIMD4<UInt32>, _ count: inout Int, _ val: UInt32) {
        if count >= 4 { return }
        for j in 0..<count where out[j] == val { return }
        out[count] = val
        count += 1
    }

    private static func appendClusters(
        into spans: inout [SIMD2<UInt32>],
        baseOffset: Int,
        count n: Int,
        maxDiag: Float,
        posAt: (Int) -> SIMD3<Float>,
        compAt: ((Int) -> UInt32)? = nil
    ) {
        var off = 0
        while off < n {
            let comp0 = compAt?(off) ?? 0
            var cnt = 0
            var cLo = SIMD3<Float>(repeating: Float.greatestFiniteMagnitude)
            var cHi = SIMD3<Float>(repeating: -Float.greatestFiniteMagnitude)
            while off + cnt < n && cnt < MeshletConfig.maxClusterVerts {
                if let compAt, compAt(off + cnt) != comp0 { break }
                let p = posAt(off + cnt)
                let nLo = simd_min(cLo, p), nHi = simd_max(cHi, p)
                if maxDiag > 0 && cnt >= 4 && simd_length(nHi - nLo) > maxDiag { break }
                cLo = nLo; cHi = nHi
                cnt += 1
            }
            spans.append(SIMD2<UInt32>(UInt32(baseOffset + off), UInt32(cnt)))
            off += cnt
        }
    }

    init(device: MTLDevice, mesh: CollisionMesh, queryRadius: Float, highRecall: Bool = false) throws {
        self.builtRadius = queryRadius
        self.builtHighRecall = highRecall
        self.lastRadius = queryRadius
        self.pipelines = try MeshletPipelines.load(device: device)

        let v = mesh.vertexCount, f = mesh.faceCount, e = mesh.edgeCount
        self.edgeCount = e
        let maxF = MeshletConfig.maxFacesPerMeshlet
        let maxV = MeshletConfig.maxVertsPerMeshlet
        let maxClusterDiag = MeshletConfig.clusterDiagRadiusMult * queryRadius

        // 1) Rest positions, face centroids/components, and face/edge incidence
        let restP = (0..<v).map {
            SIMD3<Float>(mesh.restPositions[$0 * 3], mesh.restPositions[$0 * 3 + 1], mesh.restPositions[$0 * 3 + 2])
        }
        var faceCent = [SIMD3<Float>](repeating: .zero, count: f)
        var faceComp = [UInt32](repeating: 0, count: f)
        var vertFaces = [[Int]](repeating: [], count: v)
        var edgeOrigFaces = [[Int]](repeating: [], count: e)
        for fi in 0..<f {
            let a = Int(mesh.faces[fi * 3]), b = Int(mesh.faces[fi * 3 + 1]), c = Int(mesh.faces[fi * 3 + 2])
            faceCent[fi] = (restP[a] + restP[b] + restP[c]) * (1.0 / 3.0)
            faceComp[fi] = mesh.compIds[a]
            vertFaces[a].append(fi)
            if b != a { vertFaces[b].append(fi) }
            if c != a && c != b { vertFaces[c].append(fi) }
            for k in 0..<3 {
                let eid = mesh.faceEdges[fi * 3 + k]
                if eid != UInt32.max && Int(eid) < e {
                    let ei = Int(eid)
                    if edgeOrigFaces[ei].last != fi { edgeOrigFaces[ei].append(fi) }
                }
            }
        }
        var faceEdgeNbrs = [[Int]](repeating: [], count: f)
        for fs in edgeOrigFaces where fs.count >= 2 {
            for i in 0..<fs.count {
                for j in (i + 1)..<fs.count where fs[i] != fs[j] {
                    faceEdgeNbrs[fs[i]].append(fs[j])
                    faceEdgeNbrs[fs[j]].append(fs[i])
                }
            }
        }

        // 2) Greedy component-aware meshlet growth (<= 32 faces, <= 32 vertices)
        let faceSeedOrder = CollisionMesh.buildBvh8Order(
            centroids: faceCent, compIds: faceComp, numLevels: Self.bvh8Levels(for: f)
        )
        struct RawMeshlet {
            var verts: [UInt32]; var faces: [Int]; var localFaces: [UInt32]
            var centroid: SIMD3<Float>; var comp: UInt32
        }
        var rawMeshlets = [RawMeshlet](); rawMeshlets.reserveCapacity((f + maxF - 1) / maxF + 16)
        var faceDone = [Bool](repeating: false, count: f)
        var vertStamp = [Int32](repeating: -1, count: v)
        var vertLocal = [UInt8](repeating: 0, count: v)
        var candStamp = [Int32](repeating: -1, count: f)
        var faceUnassignedDeg = faceEdgeNbrs.map(\.count)
        var cands = [Int](); cands.reserveCapacity(128)
        var nextSeeds = [Int](); nextSeeds.reserveCapacity(64)

        let invAvgEdge2: Float = 1.0 / max(mesh.avgEdgeLen * mesh.avgEdgeLen, 1e-8)
        var seedCursor = 0, meshletId: Int32 = 0

        func addFace(_ fi: Int, _ stamp: Int32, _ mVerts: inout [UInt32],
                     _ mFaces: inout [Int], _ mLocal: inout [UInt32], _ centSum: inout SIMD3<Float>) {
            faceDone[fi] = true
            for nf in faceEdgeNbrs[fi] { faceUnassignedDeg[nf] -= 1 }
            func localVert(_ vi: Int) -> UInt32 {
                if vertStamp[vi] != stamp {
                    vertStamp[vi] = stamp
                    vertLocal[vi] = UInt8(mVerts.count)
                    mVerts.append(UInt32(vi))
                }
                return UInt32(vertLocal[vi])
            }
            let l0 = localVert(Int(mesh.faces[fi * 3]))
            let l1 = localVert(Int(mesh.faces[fi * 3 + 1]))
            let l2 = localVert(Int(mesh.faces[fi * 3 + 2]))
            mFaces.append(fi)
            mLocal.append(l0 | (l1 << 8) | (l2 << 16))
            centSum += faceCent[fi]
            for nf in faceEdgeNbrs[fi] where !faceDone[nf] && candStamp[nf] != stamp {
                candStamp[nf] = stamp
                cands.append(nf)
            }
        }

        func pickBestCandidate(comp: UInt32, stamp: Int32, mVertCount: Int, curCent: SIMD3<Float>,
                               addW: Float, distW: Float, degW: Float) -> Int {
            var bestIdx = -1, bestScore = Float.greatestFiniteMagnitude
            for ci in 0..<cands.count {
                let cf = cands[ci]
                if faceDone[cf] || faceComp[cf] != comp { continue }
                let va = Int(mesh.faces[cf * 3]), vb = Int(mesh.faces[cf * 3 + 1]), vc = Int(mesh.faces[cf * 3 + 2])
                var added = 0
                if vertStamp[va] != stamp { added += 1 }
                if vertStamp[vb] != stamp && vb != va { added += 1 }
                if vertStamp[vc] != stamp && vc != va && vc != vb { added += 1 }
                if mVertCount + added > maxV { continue }
                let d2 = simd_length_squared(faceCent[cf] - curCent) * invAvgEdge2
                let score = Float(added) * addW + d2 * distW + Float(faceUnassignedDeg[cf]) * degW
                if score < bestScore { bestScore = score; bestIdx = ci }
            }
            return bestIdx
        }

        while true {
            var seed = -1, bestDeg = Int.max, bestSeedIdx = -1
            for i in 0..<nextSeeds.count {
                let s = nextSeeds[i]
                if !faceDone[s] && faceUnassignedDeg[s] < bestDeg {
                    bestDeg = faceUnassignedDeg[s]; seed = s; bestSeedIdx = i
                }
            }
            if bestSeedIdx >= 0 {
                nextSeeds[bestSeedIdx] = nextSeeds[nextSeeds.count - 1]
                nextSeeds.removeLast()
            } else {
                while seedCursor < f {
                    let cand = Int(faceSeedOrder[seedCursor]); seedCursor += 1
                    if !faceDone[cand] { seed = cand; break }
                }
            }
            if seed < 0 { break }

            let stamp = meshletId; meshletId += 1
            let comp = faceComp[seed]
            var mVerts = [UInt32](), mFaces = [Int](), mLocal = [UInt32]()
            mVerts.reserveCapacity(maxV); mFaces.reserveCapacity(maxF); mLocal.reserveCapacity(maxF)
            var centSum = SIMD3<Float>.zero
            cands.removeAll(keepingCapacity: true)

            addFace(seed, stamp, &mVerts, &mFaces, &mLocal, &centSum)
            while mFaces.count < maxF {
                let curCent = centSum * (1.0 / Float(mFaces.count))
                var bestIdx = pickBestCandidate(comp: comp, stamp: stamp, mVertCount: mVerts.count,
                                                curCent: curCent, addW: 3.0, distW: 0.25, degW: 0.15)
                if bestIdx < 0 {
                    for mv in mVerts {
                        for cf in vertFaces[Int(mv)] where !faceDone[cf] && candStamp[cf] != stamp && faceComp[cf] == comp {
                            candStamp[cf] = stamp; cands.append(cf)
                        }
                    }
                    bestIdx = pickBestCandidate(comp: comp, stamp: stamp, mVertCount: mVerts.count,
                                                curCent: curCent, addW: 1.5, distW: 0.35, degW: 0.0)
                }
                if bestIdx < 0 { break }
                let chosen = cands[bestIdx]
                cands[bestIdx] = cands[cands.count - 1]; cands.removeLast()
                addFace(chosen, stamp, &mVerts, &mFaces, &mLocal, &centSum)
            }
            nextSeeds.removeAll(keepingCapacity: true)
            for cf in cands where !faceDone[cf] { nextSeeds.append(cf) }
            rawMeshlets.append(RawMeshlet(verts: mVerts, faces: mFaces, localFaces: mLocal,
                                          centroid: centSum * (1.0 / Float(mFaces.count)), comp: comp))
        }

        let mCount = rawMeshlets.count
        let mOrder = CollisionMesh.buildBvh8Order(
            centroids: rawMeshlets.map(\.centroid), compIds: rawMeshlets.map(\.comp),
            numLevels: Self.bvh8Levels(for: mCount)
        )

        // 3) Reorder vertices per component into spatially coherent, extent-capped clusters
        let numComps = Int(mesh.compIds.max() ?? 0) + 1
        var compVerts = [[UInt32]](repeating: [], count: numComps)
        for vi in 0..<v { compVerts[Int(mesh.compIds[vi])].append(UInt32(vi)) }

        var reordToOrigV = [UInt32](); reordToOrigV.reserveCapacity(v)
        var origToReordV = [UInt32](repeating: UInt32.max, count: v)
        var clusterSpans = [SIMD2<UInt32>]()

        for list in compVerts where !list.isEmpty {
            let n = list.count
            let localOrder = CollisionMesh.buildBvh8Order(
                centroids: list.map { restP[Int($0)] },
                compIds: [UInt32](repeating: 0, count: n),
                numLevels: Self.bvh8Levels(for: n)
            )
            let baseStart = reordToOrigV.count
            for idx in localOrder {
                let ov = list[Int(idx)]
                origToReordV[Int(ov)] = UInt32(reordToOrigV.count)
                reordToOrigV.append(ov)
            }
            Self.appendClusters(into: &clusterSpans, baseOffset: baseStart, count: n, maxDiag: maxClusterDiag,
                                posAt: { restP[Int(reordToOrigV[baseStart + $0])] })
        }

        var reordVertAdj8 = [UInt32](repeating: UInt32.max, count: v * 8)
        for rv in 0..<v {
            let ov = Int(reordToOrigV[rv])
            for k in 0..<8 {
                let nb = mesh.vertAdj8[ov * 8 + k]
                if nb != UInt32.max { reordVertAdj8[rv * 8 + k] = origToReordV[Int(nb)] }
            }
        }

        // 4) Reorder edges spatially by endpoint order and identify long edges (> 2r)
        var edgeSortKeys = [(UInt64, UInt32)](); edgeSortKeys.reserveCapacity(e)
        for oe in 0..<e {
            let r0 = origToReordV[Int(mesh.edges[oe * 2])], r1 = origToReordV[Int(mesh.edges[oe * 2 + 1])]
            edgeSortKeys.append(((UInt64(min(r0, r1)) << 32) | UInt64(max(r0, r1)), UInt32(oe)))
        }
        edgeSortKeys.sort { $0.0 != $1.0 ? $0.0 < $1.0 : $0.1 < $1.1 }

        var origToReordE = [UInt32](repeating: UInt32.max, count: e)
        var reordEdgeInfo = [SIMD4<UInt32>](repeating: .zero, count: e)
        let vThreshLen = MeshletConfig.virtThreshRadiusMult * queryRadius
        let vSpaceLen = MeshletConfig.virtSpaceRadiusMult * queryRadius

        struct LongEdgeRec {
            let re: Int; let rv0: UInt32; let rv1: UInt32; let count: Int
            let midpoint: SIMD3<Float>; let comp: UInt32; let p0: SIMD3<Float>; let p1: SIMD3<Float>
        }
        var longRecs = [LongEdgeRec]()
        for re in 0..<e {
            let origE = edgeSortKeys[re].1
            origToReordE[Int(origE)] = UInt32(re)
            let ov0 = Int(mesh.edges[Int(origE) * 2]), ov1 = Int(mesh.edges[Int(origE) * 2 + 1])
            let rv0 = origToReordV[ov0], rv1 = origToReordV[ov1]
            reordEdgeInfo[re] = SIMD4<UInt32>(rv0, rv1, origE, 0)
            let p0 = restP[ov0], p1 = restP[ov1], len = simd_length(p1 - p0)
            if len > vThreshLen {
                // Capped before the conversion: Int() traps on a ratio past its range.
                let k = min(32, max(1, Int(ceil(min(len / vSpaceLen, 64))) - 1))
                longRecs.append(LongEdgeRec(re: re, rv0: rv0, rv1: rv1, count: k,
                                            midpoint: (p0 + p1) * 0.5, comp: mesh.compIds[ov0], p0: p0, p1: p1))
            }
        }

        // 5) Reordered edge-wing adjacency (triangle wings first, padded with vertex-adjacent edges;
        //    high-recall mode also fills a cold SoA second 4-entry array with radiating vertex-adjacent edges)
        var reordEdgeAdj4 = [SIMD4<UInt32>](repeating: SIMD4<UInt32>(repeating: UInt32.max), count: max(1, e))
        var reordEdgeAdjExtra4 = highRecall ? [SIMD4<UInt32>](repeating: SIMD4<UInt32>(repeating: UInt32.max), count: max(1, e)) : []
        for re in 0..<e {
            let origE = Int(reordEdgeInfo[re].z)
            var a0 = SIMD4<UInt32>(repeating: UInt32.max)
            var a1 = SIMD4<UInt32>(repeating: UInt32.max)
            var cnt = 0
            let cap = highRecall ? 8 : 4
            func pushUnique(_ val: UInt32) {
                if cnt >= cap || val == UInt32(re) { return }
                for j in 0..<min(cnt, 4) where a0[j] == val { return }
                if cnt > 4 { for j in 0..<(cnt - 4) where a1[j] == val { return } }
                if cnt < 4 { a0[cnt] = val } else { a1[cnt - 4] = val }
                cnt += 1
            }
            for origF in edgeOrigFaces[origE] {
                for k in 0..<3 {
                    let fe = mesh.faceEdges[origF * 3 + k]
                    if fe != UInt32.max && Int(fe) < e && Int(fe) != origE {
                        pushUnique(origToReordE[Int(fe)])
                    }
                }
            }
            if cnt < cap {
                for k in 0..<8 {
                    let ne = mesh.edgeAdj8[origE * 8 + k]
                    if ne == UInt32.max || Int(ne) >= e { break }
                    pushUnique(origToReordE[Int(ne)])
                    if cnt >= cap { break }
                }
            }
            reordEdgeAdj4[re] = a0
            if highRecall { reordEdgeAdjExtra4[re] = a1 }
        }

        // 6) Virtual interior query samples on long edges (spaced <= 2r up to 32 per edge, ordered per component)
        var virtSampleInfo = [SIMD4<UInt32>]()
        if !longRecs.isEmpty {
            let lOrder = CollisionMesh.buildBvh8Order(
                centroids: longRecs.map(\.midpoint), compIds: longRecs.map(\.comp),
                numLevels: Self.bvh8Levels(for: longRecs.count)
            )
            let est = longRecs.reduce(0) { $0 + $1.count }
            virtSampleInfo.reserveCapacity(est)
            var virtRestPos = [SIMD3<Float>](); virtRestPos.reserveCapacity(est)
            var virtComp = [UInt32](); virtComp.reserveCapacity(est)
            var virtParentRe = [Int](); virtParentRe.reserveCapacity(est)

            for ordIdx in lOrder {
                let rec = longRecs[Int(ordIdx)]
                let virtOff = virtSampleInfo.count
                precondition(virtOff < (1 << 24) && rec.count <= 32)
                reordEdgeInfo[rec.re].w = (UInt32(virtOff) << 8) | UInt32(rec.count)
                for j in 1...rec.count {
                    let t = Float(j) / Float(rec.count + 1)
                    virtSampleInfo.append(SIMD4<UInt32>(rec.rv0, rec.rv1, t.bitPattern, UInt32.max))
                    virtRestPos.append(rec.p0 + (rec.p1 - rec.p0) * t)
                    virtComp.append(rec.comp)
                    virtParentRe.append(rec.re)
                }
            }
            for vi in 0..<virtSampleInfo.count {
                let adj = reordEdgeAdj4[virtParentRe[vi]]
                for k in 0..<4 {
                    let we = adj[k]
                    if we == UInt32.max || Int(we) >= e { continue }
                    let wSpan = reordEdgeInfo[Int(we)].w, wCnt = wSpan & 0xFF
                    if wCnt > 0 {
                        virtSampleInfo[vi].w = UInt32(v) + (wSpan >> 8) + (wCnt >> 1)
                        break
                    }
                }
            }
            Self.appendClusters(into: &clusterSpans, baseOffset: v, count: virtSampleInfo.count,
                                maxDiag: maxClusterDiag, posAt: { virtRestPos[$0] }, compAt: { virtComp[$0] })
        }

        let vVirt = virtSampleInfo.count
        let totalQ = v + vVirt
        self.totalQueryCount = totalQ

        // 7) Pack meshlets in spatial order at stride 32 + build edge-adjacent face slots
        let slotCount = max(1, mCount) * 32
        var meshletReordVerts = [UInt32](repeating: 0, count: slotCount)
        var meshletFaceCount = [UInt32](repeating: 0, count: max(1, mCount))
        var meshletFacesLocal = [UInt32](repeating: 0, count: slotCount)
        var meshletFaceReordVerts = [SIMD4<UInt32>](repeating: SIMD4<UInt32>(0, 0, 0, UInt32.max), count: slotCount)
        var meshletFaceReordEdges = [SIMD4<UInt32>](repeating: SIMD4<UInt32>(UInt32.max, UInt32.max, UInt32.max, 0), count: slotCount)
        var origToSlot = [UInt32](repeating: UInt32.max, count: f)

        for m in 0..<mCount {
            let rm = rawMeshlets[Int(mOrder[m])]
            meshletFaceCount[m] = UInt32(rm.faces.count)
            let base = m * 32, padRv = rm.verts.first.map { origToReordV[Int($0)] } ?? 0
            for i in 0..<32 { meshletReordVerts[base + i] = i < rm.verts.count ? origToReordV[Int(rm.verts[i])] : padRv }
            for fi in 0..<rm.faces.count {
                let slot = base + fi, origF = rm.faces[fi], packed = rm.localFaces[fi]
                origToSlot[origF] = UInt32(slot)
                meshletFacesLocal[slot] = packed
                meshletFaceReordVerts[slot] = SIMD4<UInt32>(
                    origToReordV[Int(rm.verts[Int(packed & 31)])],
                    origToReordV[Int(rm.verts[Int((packed >> 8) & 31)])],
                    origToReordV[Int(rm.verts[Int((packed >> 16) & 31)])],
                    UInt32(origF)
                )
                var fe = SIMD4<UInt32>(UInt32.max, UInt32.max, UInt32.max, 0), maxOrig: UInt32 = 0
                for k in 0..<3 {
                    let oe = mesh.faceEdges[origF * 3 + k]
                    if oe != UInt32.max && Int(oe) < e {
                        fe[k] = origToReordE[Int(oe)]
                        if oe > maxOrig { maxOrig = oe }
                    }
                }
                fe.w = maxOrig
                meshletFaceReordEdges[slot] = fe
            }
        }

        var faceAdj4 = [SIMD4<UInt32>](repeating: SIMD4<UInt32>(repeating: UInt32.max), count: slotCount)
        for m in 0..<mCount {
            for fi in 0..<Int(meshletFaceCount[m]) {
                let slot = m * 32 + fi, origF = Int(meshletFaceReordVerts[slot].w)
                var out = SIMD4<UInt32>(repeating: UInt32.max), cnt = 0
                for k in 0..<3 {
                    let oe = mesh.faceEdges[origF * 3 + k]
                    if oe == UInt32.max || Int(oe) >= e { continue }
                    for nf in edgeOrigFaces[Int(oe)] where nf != origF {
                        let nSlot = origToSlot[nf]
                        if nSlot != UInt32.max { Self.pushUnique4(&out, &cnt, nSlot) }
                    }
                }
                if cnt < 4 {
                    let directCnt = cnt
                    for d in 0..<directCnt where cnt < 4 {
                        let dOrigF = Int(meshletFaceReordVerts[Int(out[d])].w)
                        for nf2 in faceEdgeNbrs[dOrigF] where nf2 != origF {
                            let nSlot = origToSlot[nf2]
                            if nSlot != UInt32.max {
                                Self.pushUnique4(&out, &cnt, nSlot)
                                if cnt >= 4 { break }
                            }
                        }
                    }
                }
                faceAdj4[slot] = out
            }
        }

        // 8) Topological 2-ring non-1-ring edges (& 1-ring opposite-crease edges in high-recall mode)
        var origVertEdges = [[UInt32]](repeating: [], count: v)
        for oe in 0..<e {
            origVertEdges[Int(mesh.edges[oe * 2])].append(UInt32(oe))
            origVertEdges[Int(mesh.edges[oe * 2 + 1])].append(UInt32(oe))
        }
        var reordEdgeHop4 = [SIMD4<UInt32>](repeating: SIMD4<UInt32>(repeating: UInt32.max), count: max(1, e))
        var reordEdgeCrease4 = highRecall ? [SIMD4<UInt32>](repeating: SIMD4<UInt32>(repeating: UInt32.max), count: max(1, e)) : []
        var vMark1 = [Int32](repeating: -1, count: v), vMark2 = [Int32](repeating: -1, count: v)
        var ring1 = [Int](), ring2 = [Int]()
        ring1.reserveCapacity(20); ring2.reserveCapacity(48)
        var creaseCands = [(Float, UInt32)]()
        creaseCands.reserveCapacity(12)

        for re in 0..<e {
            let origE = Int(reordEdgeInfo[re].z), stamp = Int32(re)
            let a = Int(mesh.edges[origE * 2]), b = Int(mesh.edges[origE * 2 + 1])
            ring1.removeAll(keepingCapacity: true); ring2.removeAll(keepingCapacity: true)
            vMark1[a] = stamp; ring1.append(a)
            if b != a { vMark1[b] = stamp; ring1.append(b) }
            for u in [a, b] {
                for k in 0..<8 {
                    let nb = mesh.vertAdj8[u * 8 + k]
                    if nb == UInt32.max { break }
                    let ni = Int(nb)
                    if vMark1[ni] != stamp { vMark1[ni] = stamp; ring1.append(ni) }
                }
            }
            if highRecall {
                let eMid = (restP[a] + restP[b]) * 0.5
                creaseCands.removeAll(keepingCapacity: true)
                for r1v in ring1 where r1v != a && r1v != b {
                    for candOrigE in origVertEdges[r1v] where Int(candOrigE) > origE {
                        let ea = Int(mesh.edges[Int(candOrigE) * 2]), eb = Int(mesh.edges[Int(candOrigE) * 2 + 1])
                        if ea == a || ea == b || eb == a || eb == b { continue }
                        if vMark1[ea] == stamp && vMark1[eb] == stamp {
                            let reC = origToReordE[Int(candOrigE)]
                            if !creaseCands.contains(where: { $0.1 == reC }) {
                                let cMid = (restP[ea] + restP[eb]) * 0.5
                                creaseCands.append((simd_distance_squared(cMid, eMid), reC))
                            }
                        }
                    }
                }
                creaseCands.sort { $0.0 != $1.0 ? $0.0 < $1.0 : $0.1 < $1.1 }
                var crease = SIMD4<UInt32>(repeating: UInt32.max), cCnt = 0
                for (_, reC) in creaseCands {
                    Self.pushUnique4(&crease, &cCnt, reC)
                    if cCnt == 4 { break }
                }
                reordEdgeCrease4[re] = crease
            }
            for r1v in ring1 {
                for k in 0..<8 {
                    let r2 = mesh.vertAdj8[r1v * 8 + k]
                    if r2 == UInt32.max { break }
                    let r2i = Int(r2)
                    if vMark1[r2i] != stamp && vMark2[r2i] != stamp { vMark2[r2i] = stamp; ring2.append(r2i) }
                }
            }
            var hop = SIMD4<UInt32>(repeating: UInt32.max), hCnt = 0
            func scanRing2(bothInRing2: Bool) {
                for r2i in ring2 {
                    for candOrigE in origVertEdges[r2i] where Int(candOrigE) > origE {
                        let ea = Int(mesh.edges[Int(candOrigE) * 2]), eb = Int(mesh.edges[Int(candOrigE) * 2 + 1])
                        if bothInRing2 ? (vMark2[ea] != stamp || vMark2[eb] != stamp)
                                       : (vMark1[ea] == stamp || vMark1[eb] == stamp) { continue }
                        Self.pushUnique4(&hop, &hCnt, origToReordE[Int(candOrigE)])
                        if hCnt == 4 { return }
                    }
                }
            }
            scanRing2(bothInRing2: true)
            if hCnt < 4 { scanRing2(bothInRing2: false) }
            reordEdgeHop4[re] = hop
        }

        // 9) Top-2 local meshlets per query point with exact incident & 1-ring face bitmasks
        var vertLocalMask = [MeshletVertLocalMask](repeating: MeshletVertLocalMask(), count: max(1, totalQ))
        var rvIncidentFaces = [[(UInt32, UInt32)]](repeating: [], count: v)
        for m in 0..<mCount {
            for fi in 0..<Int(meshletFaceCount[m]) {
                let fv = meshletFaceReordVerts[m * 32 + fi], bit = UInt32(1) << UInt32(fi)
                let ra = Int(fv.x), rb = Int(fv.y), rc = Int(fv.z)
                rvIncidentFaces[ra].append((UInt32(m), bit))
                if rb != ra { rvIncidentFaces[rb].append((UInt32(m), bit)) }
                if rc != ra && rc != rb { rvIncidentFaces[rc].append((UInt32(m), bit)) }
            }
        }
        func packTop2Mask(_ mMap: [UInt32: (inc: UInt32, ring: UInt32)]) -> MeshletVertLocalMask {
            var res = MeshletVertLocalMask(), c0 = 0, c1 = 0
            for (m, pair) in mMap.sorted(by: { $0.key < $1.key }) {  // deterministic tie-break
                let inc = pair.inc, ring = pair.ring & ~inc, cnt = (inc | ring).nonzeroBitCount
                if cnt > c0 {
                    res.m1 = res.m0; c1 = c0; res.inc1 = res.inc0; res.ring1 = res.ring0
                    res.m0 = m; c0 = cnt; res.inc0 = inc; res.ring0 = ring
                } else if cnt > c1 {
                    res.m1 = m; c1 = cnt; res.inc1 = inc; res.ring1 = ring
                }
            }
            if mMap.count <= 2 && res.m0 != UInt32.max {
                res.m0 |= 0x8000_0000
            }
            return res
        }
        for rv in 0..<v {
            var mMap = [UInt32: (inc: UInt32, ring: UInt32)]()
            for (m, bit) in rvIncidentFaces[rv] { mMap[m, default: (0, 0)].inc |= bit }
            for k in 0..<8 {
                let nb = reordVertAdj8[rv * 8 + k]
                if nb == UInt32.max || Int(nb) >= v { break }
                for (m, bit) in rvIncidentFaces[Int(nb)] { mMap[m, default: (0, 0)].ring |= bit }
            }
            vertLocalMask[rv] = packTop2Mask(mMap)
        }
        if vVirt > 0 {
            var r1Mark = [Int32](repeating: -1, count: v), r1List = [Int](); r1List.reserveCapacity(16)
            for vi in 0..<vVirt {
                let vs = virtSampleInfo[vi], u0 = Int(vs.x), u1 = Int(vs.y), stamp = Int32(vi)
                r1List.removeAll(keepingCapacity: true)
                for u in [u0, u1] {
                    for k in 0..<8 {
                        let nb = reordVertAdj8[u * 8 + k]
                        if nb == UInt32.max || Int(nb) >= v { break }
                        let nbi = Int(nb)
                        if nbi != u0 && nbi != u1 && r1Mark[nbi] != stamp { r1Mark[nbi] = stamp; r1List.append(nbi) }
                    }
                }
                var mMap = [UInt32: (inc: UInt32, ring: UInt32)]()
                for u in [u0, u1] {
                    for (m, bit) in rvIncidentFaces[u] { mMap[m, default: (0, 0)].inc |= bit }
                }
                for nbi in r1List {
                    for (m, bit) in rvIncidentFaces[nbi] {
                        let fv = meshletFaceReordVerts[Int(m) * 32 + bit.trailingZeroBitCount]
                        let ra = Int(fv.x), rb = Int(fv.y), rc = Int(fv.z)
                        if ra == u0 || ra == u1 || rb == u0 || rb == u1 || rc == u0 || rc == u1 { continue }
                        let c = (ra < v && r1Mark[ra] == stamp ? 1 : 0)
                              + (rb < v && r1Mark[rb] == stamp ? 1 : 0)
                              + (rc < v && r1Mark[rc] == stamp ? 1 : 0)
                        if c >= 2 { mMap[m, default: (0, 0)].ring |= bit }
                    }
                }
                vertLocalMask[v + vi] = packTop2Mask(mMap)
            }
        }

        // 10) Allocate GPU buffers
        let numBox32 = max(1, (mCount + 31) / 32)
        let numSuper32 = max(1, (numBox32 + 31) / 32)
        bufReordToOrigV          = Self.makeBuf(device, reordToOrigV)
        bufMeshletReordVerts     = Self.makeBuf(device, meshletReordVerts)
        bufMeshletFaceCount      = Self.makeBuf(device, meshletFaceCount)
        bufMeshletFacesLocal     = Self.makeBuf(device, meshletFacesLocal)
        bufMeshletFaceReordVerts = Self.makeBuf(device, meshletFaceReordVerts)
        bufMeshletFaceReordEdges = Self.makeBuf(device, meshletFaceReordEdges)
        bufClusterSpan           = Self.makeBuf(device, clusterSpans)
        bufReordVertAdj8         = Self.makeBuf(device, reordVertAdj8)
        bufReordEdgeInfo         = Self.makeBuf(device, reordEdgeInfo)
        bufReordEdgeAdj4         = Self.makeBuf(device, reordEdgeAdj4)
        bufReordEdgeAdjExtra4    = highRecall ? Self.makeBuf(device, reordEdgeAdjExtra4) : bufReordEdgeAdj4
        bufReordEdgeHop4         = Self.makeBuf(device, reordEdgeHop4)
        bufReordEdgeCrease4      = highRecall ? Self.makeBuf(device, reordEdgeCrease4) : bufReordEdgeHop4
        bufVertLocalMask         = Self.makeBuf(device, vertLocalMask)
        bufVirtSampleInfo        = Self.makeBuf(device, virtSampleInfo)
        bufFaceAdj4              = Self.makeBuf(device, faceAdj4)

        bufPos4           = Self.makeZeroBuf(device, max(1, totalQ) * 16)
        bufPrevPos4       = Self.makeZeroBuf(device, max(1, v) * 16)
        bufTriBoxes       = Self.makeZeroBuf(device, max(1, mCount) * 8 * 48)
        bufMeshletBoxes32 = Self.makeZeroBuf(device, numBox32 * 384)
        bufSuperBoxes     = Self.makeZeroBuf(device, numSuper32 * 384)
        bufDoDiscFlag     = Self.makeZeroBuf(device, 32)
        bufVtTop4SlotA    = Self.makeZeroBuf(device, max(1, totalQ) * 16)
        bufVtTop4SlotB    = Self.makeZeroBuf(device, max(1, totalQ) * 16)
        bufEeTop4A        = Self.makeZeroBuf(device, max(1, e) * 16)
        bufEeTop4B        = Self.makeZeroBuf(device, max(1, e) * 16)
        bufEeRevA         = Self.makeZeroBuf(device, max(1, e) * 16)
        bufEeRevB         = Self.makeZeroBuf(device, max(1, e) * 16)

        params.vertexCount = UInt32(v)
        params.totalQueryCount = UInt32(totalQ)
        params.faceCount = UInt32(f)
        params.edgeCount = UInt32(e)
        params.meshletCount = UInt32(mCount)
        params.queryClusterCount = UInt32(clusterSpans.count)

        reset()
    }

    func reset() {
        for buf in [bufVtTop4SlotA, bufVtTop4SlotB, bufEeTop4A, bufEeTop4B, bufEeRevA, bufEeRevB] {
            memset(buf.contents(), 0xFF, buf.length)
        }
        memset(bufDoDiscFlag.contents(), 0, bufDoDiscFlag.length)
        parity = 0
        stepIdx = 0
    }

    func encodeDetect(
        encoder enc: MTLComputeCommandEncoder,
        positions bufPos: MTLBuffer,
        queryRadius qR: Float,
        vtPairV: MTLBuffer,
        vtPairF: MTLBuffer,
        eePair0: MTLBuffer,
        eePair1: MTLBuffer,
        counters: MTLBuffer,
        maxVtPairs: UInt32,
        maxEePairs: UInt32
    ) {
        let curStep = stepIdx
        stepIdx &+= 1

        let vtIn     = (parity == 0) ? bufVtTop4SlotA : bufVtTop4SlotB
        let vtOut    = (parity == 0) ? bufVtTop4SlotB : bufVtTop4SlotA
        let eeIn     = (parity == 0) ? bufEeTop4A     : bufEeTop4B
        let eeOut    = (parity == 0) ? bufEeTop4B     : bufEeTop4A
        let eeRevIn  = (parity == 0) ? bufEeRevA      : bufEeRevB
        let eeRevOut = (parity == 0) ? bufEeRevB      : bufEeRevA
        parity ^= 1

        lastRadius = qR
        params.queryRadiusSq = qR * qR
        params.maxVtPairs = maxVtPairs
        params.maxEePairs = maxEePairs
        params.flagSlot = curStep & 1
        params.stepIdx = curStep

        func dispatch(_ pso: MTLComputePipelineState, _ bufs: [MTLBuffer], groups: Int, threads: Int) {
            enc.setComputePipelineState(pso)
            enc.setBytes(&params, length: MemoryLayout<MeshletParams>.stride, index: 0)
            for (i, b) in bufs.enumerated() { enc.setBuffer(b, offset: 0, index: i + 1) }
            enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        }

        let vTg = max(1, (totalQueryCount + 255) / 256)
        let leafTg = max(1, (Int(params.meshletCount) + 31) / 32)
        let vtTg = max(1, (Int(params.queryClusterCount) + MeshletConfig.vtSimdGroupsPerTg - 1) / MeshletConfig.vtSimdGroupsPerTg)
        let reuseVtTg = max(1, (totalQueryCount + MeshletConfig.reuseVtTgSize - 1) / MeshletConfig.reuseVtTgSize)
        let eeTg = max(1, (edgeCount + MeshletConfig.eeTgSize - 1) / MeshletConfig.eeTgSize)

        // Epoch 1: Gather reordered + virtual positions and evaluate CFL displacement trigger
        dispatch(pipelines.gatherPosCfl,
                 [bufPos, bufReordToOrigV, bufPos4, bufPrevPos4, bufDoDiscFlag, counters, bufVirtSampleInfo],
                 groups: vTg, threads: 256)
        enc.memoryBarrier(scope: .buffers)

        // Epoch 2 (concurrent): Build leaf/SuperBox32 bounds (discovery) OR reuse VT (clean step)
        dispatch(pipelines.buildBoxes,
                 [bufMeshletReordVerts, bufPos4, bufSuperBoxes, bufMeshletFaceCount,
                  bufMeshletFacesLocal, bufTriBoxes, bufMeshletBoxes32, bufDoDiscFlag],
                 groups: leafTg, threads: 256)
        dispatch(pipelines.reuseVt,
                 [bufPos4, bufReordToOrigV, bufReordVertAdj8, vtIn, vtOut,
                  bufMeshletFaceReordVerts, bufFaceAdj4, counters, vtPairV, vtPairF, bufDoDiscFlag, bufVirtSampleInfo],
                 groups: reuseVtTg, threads: MeshletConfig.reuseVtTgSize)
        enc.memoryBarrier(scope: .buffers)

        // Epoch 3 (concurrent): Discovery VT OR reuse EE (reading vtOut from Epoch 2)
        dispatch(pipelines.queryVt,
                 [bufPos4, bufClusterSpan, bufReordToOrigV, bufReordVertAdj8, vtIn,
                  counters, vtPairV, vtPairF, bufTriBoxes, bufMeshletFaceReordVerts, bufVertLocalMask,
                  bufMeshletBoxes32, bufSuperBoxes, vtOut, bufPrevPos4, bufFaceAdj4, bufDoDiscFlag, bufVirtSampleInfo],
                 groups: vtTg, threads: MeshletConfig.vtSimdGroupsPerTg * 32)
        if builtHighRecall {
            dispatch(pipelines.reuseEeHigh,
                     [bufPos4, bufReordEdgeInfo, vtOut, bufMeshletFaceReordEdges, bufReordVertAdj8,
                      counters, eePair0, eePair1, eeIn, eeOut, eeRevIn, eeRevOut,
                      bufReordEdgeAdj4, bufReordEdgeAdjExtra4, bufDoDiscFlag],
                     groups: eeTg, threads: MeshletConfig.eeTgSize)
        } else {
            dispatch(pipelines.reuseEeFast,
                     [bufPos4, bufReordEdgeInfo, vtOut, bufMeshletFaceReordEdges, bufReordVertAdj8,
                      counters, eePair0, eePair1, eeIn, eeOut, eeRevIn, bufReordEdgeAdj4, bufDoDiscFlag],
                     groups: eeTg, threads: MeshletConfig.eeTgSize)
        }
        enc.memoryBarrier(scope: .buffers)

        // Epoch 4: Discovery EE (early-out on clean reuse steps)
        if builtHighRecall {
            dispatch(pipelines.queryEeHigh,
                     [bufPos4, bufReordEdgeInfo, vtOut, bufMeshletFaceReordEdges, bufReordVertAdj8,
                      counters, eePair0, eePair1, eeIn, eeOut, eeRevIn, eeRevOut,
                      bufReordEdgeAdj4, bufReordEdgeAdjExtra4, bufDoDiscFlag, bufReordEdgeHop4, bufReordEdgeCrease4],
                     groups: eeTg, threads: MeshletConfig.eeTgSize)
        } else {
            dispatch(pipelines.queryEeFast,
                     [bufPos4, bufReordEdgeInfo, vtOut, bufMeshletFaceReordEdges, bufReordVertAdj8,
                      counters, eePair0, eePair1, eeIn, eeOut, eeRevIn, eeRevOut,
                      bufReordEdgeAdj4, bufDoDiscFlag, bufReordEdgeHop4],
                     groups: eeTg, threads: MeshletConfig.eeTgSize)
        }
    }
}
