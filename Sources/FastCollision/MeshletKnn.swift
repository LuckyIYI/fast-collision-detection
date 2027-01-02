import Foundation
import Metal
import FastCollisionCore

/// Fixed parameters for meshlet-knn (kept in sync with MeshletKnn.metal).
private enum MeshletConfig {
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

    static func load(
        device: MTLDevice, topK: Int = 4, bodyFilter: CollisionBodyFilter = .all, hasVirtual: Bool, compact: Bool, spatial: Bool,
        regularHigh: Bool, ringMore: Bool
    ) throws -> MeshletPipelines {
        let key = "\(ObjectIdentifier(device))-\(topK)-\(bodyFilter.rawValue)-\(hasVirtual)-\(compact)-\(spatial)-\(regularHigh)-\(ringMore)" as NSString
        if let existing = cache.object(forKey: key) { return existing }
        lock.lock()
        defer { lock.unlock() }
        if let existing = cache.object(forKey: key) { return existing }
        let created = try MeshletPipelines(
            device: device, topK: topK, bodyFilter: bodyFilter, hasVirtual: hasVirtual, compact: compact, spatial: spatial,
            regularHigh: regularHigh, ringMore: ringMore)
        cache.setObject(created, forKey: key)
        return created
    }

    let gatherPosCfl, buildBoxes, queryVt, reuseVt: MTLComputePipelineState
    let fitEdges, directEdges, finalizeVtBudget: MTLComputePipelineState?
    let queryEe, reuseEe: MTLComputePipelineState

    private init(device: MTLDevice, topK: Int, bodyFilter: CollisionBodyFilter, hasVirtual: Bool, compact: Bool, spatial: Bool,
                 regularHigh: Bool, ringMore: Bool) throws {
        guard let commonUrl = Bundle.module.url(forResource: "fcd_gpu_common", withExtension: "h"),
              let url = Bundle.module.url(forResource: "MeshletKnn", withExtension: "metal") else {
            throw NSError(domain: "FastCollision", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Missing bundled MeshletKnn.metal or fcd_gpu_common.h"])
        }
        let commonSrc = try String(contentsOf: commonUrl, encoding: .utf8)
        let src = try CollisionPipelines.inlineCommonHeader(
            try String(contentsOf: url, encoding: .utf8), shaderName: "MeshletKnn.metal", commonSrc: commonSrc
        )
        func makeLib(highRecall: Bool) throws -> MTLLibrary {
            let opts = MTLCompileOptions()
            opts.languageVersion = .version3_0
            if #available(macOS 15.0, *) { opts.mathMode = .fast } else { opts.fastMathEnabled = true }
            // Variant macros go into the source text: Metal's compile cache sees preprocessorMacros
            // in Swift's per-process dictionary order, so a multi-entry dictionary keeps missing it.
            let defines = """
                #define MS_SPATIAL \(highRecall && spatial ? 1 : 0)
                #define MS_HIGH_RECALL \(highRecall ? 1 : 0)
                #define MS_TOP_K \(topK)
                #define MS_BODY_FILTER \(bodyFilter.rawValue)
                #define MS_COMPACT \(compact ? 1 : 0)
                #define MS_HAS_VIRTUAL \(hasVirtual ? 1 : 0)
                #define MS_RING_MORE \(ringMore ? 1 : 0)

                """
            return try device.makeLibrary(source: defines + src, options: opts)
        }
        let fastLib = try makeLib(highRecall: false)
        // The mode is part of the cache key. Only create the EE pipelines
        // with the argument layout this workspace can actually dispatch.
        let highLib = regularHigh || spatial ? try makeLib(highRecall: true) : nil
        func pso(_ lib: MTLLibrary, _ name: String) throws -> MTLComputePipelineState {
            try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
        }
        let eeLib = highLib ?? fastLib
        let vtLib = regularHigh ? eeLib : fastLib
        gatherPosCfl = try pso(vtLib, "ms_gather_pos_cfl")
        finalizeVtBudget = regularHigh ? try pso(vtLib, "ms_finalize_vt_budget") : nil
        buildBoxes   = try pso(fastLib, "ms_build_boxes")
        queryVt      = try pso(vtLib, "ms_query_vt")
        reuseVt      = try pso(vtLib, "ms_reuse_vt")
        queryEe      = try pso(eeLib, "ms_query_ee")
        reuseEe      = try pso(eeLib, "ms_reuse_ee")
        fitEdges = spatial ? try pso(eeLib, "ms_fit_edges") : nil
        directEdges = spatial ? try pso(eeLib, "ms_direct_edges") : nil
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
    var leafTg: UInt32 = 0
    var reuseVtTg: UInt32 = 0
    var vtTg: UInt32 = 0
    var eeTg: UInt32 = 0
    var preserveCounters: UInt32 = 0
    var anchorRv: UInt32 = 0
    var checkRelativeMotion: UInt32 = 0
}

/// meshlet-knn GPU backend: <=32F/<=32V meshlets, 2-level FP16 SuperBox32/MeshletBox32
/// broadphase, TriBox4 culling, CFL-gated temporal reuse, and VT-derived EE discovery
/// with interior virtual query samples on long edges.
final class MeshletKnn {
    let builtRadius: Float
    let builtHighRecall: Bool
    let builtSpatial: Bool
    let regularHigh: Bool
    private(set) var lastRadius: Float

    private let pipelines: MeshletPipelines
    private let edgeCount: Int
    private let totalQueryCount: Int
    private var params = MeshletParams()
    private var parity = 0
    private var stepIdx: UInt32 = 0
    private var mayBeInFlight = false

    // Static topology & meshlet buffers
    private let bufReordToOrigV, bufMeshletReordVerts, bufMeshletFaceCount: MTLBuffer
    private let bufMeshletFacesLocal, bufMeshletFaceReordVerts, bufMeshletFaceReordEdges: MTLBuffer
    private let bufClusterSpan, bufReordVertAdj8, bufFaceAdj4: MTLBuffer
    private let bufReordEdgeInfo, bufReordEdgeAdj4, bufReordEdgeAdjExtra4, bufReordEdgeHop4, bufReordEdgeCrease4: MTLBuffer
    private let bufVertLocalMask, bufVirtSampleInfo: MTLBuffer
    private let bufReordBodyIds: MTLBuffer?
    // Regular high only. External contacts have no local crease candidates.
    private let bufReordVertCrease8, bufOrigToReordE: MTLBuffer?

    // Bounds are GPU-only scratch, refitted before use.
    private let edgeBounds: (edges: MTLBuffer, leaves: MTLBuffer, blocks: MTLBuffer)?
    private let bufTriBoxes, bufMeshletBoxes32, bufSuperBoxes: MTLBuffer

    // Temporal state, including both sides of every ping-pong cache.
    private var bufPos4, bufPrevPos4, bufDoDiscFlag, bufIndirectArgs: MTLBuffer
    private var bufVtTop4SlotA, bufVtTop4SlotB, bufEeTop4A, bufEeTop4B, bufEeRevA, bufEeRevB: MTLBuffer
    private var bufMotionPartials: MTLBuffer?

    private static func makeBuf(_ device: MTLDevice, _ ptr: UnsafePointer<UInt32>?, count: Int) -> MTLBuffer {
        let bytes = count * MemoryLayout<UInt32>.stride
        let len = max(16, bytes)
        let buf = device.makeBuffer(length: len, options: .storageModeShared)!
        if let ptr, bytes > 0 {
            buf.contents().copyMemory(from: ptr, byteCount: bytes)
        }
        return buf
    }

    private static func makeZeroBuf(_ device: MTLDevice, _ bytes: Int) -> MTLBuffer {
        let len = max(16, bytes)
        let buf = device.makeBuffer(length: len, options: .storageModeShared)!
        memset(buf.contents(), 0, len)
        return buf
    }

    init(
        device: MTLDevice, mesh: CollisionMesh, queryRadius: Float, highRecall: Bool = false, spatial: Bool = false, topK: Int = 4,
        bodyIds: [UInt32]? = nil, bodyFilter: CollisionBodyFilter = .all
    ) throws {
        self.builtRadius = queryRadius
        self.builtHighRecall = highRecall
        self.lastRadius = queryRadius

        let v = mesh.vertexCount, f = mesh.faceCount, e = mesh.edgeCount
        self.edgeCount = e

        let direct = spatial && highRecall && (topK == 4 || topK == 8)
        self.builtSpatial = direct
        self.regularHigh = highRecall && !direct
        let recallMode: Int32 = direct ? FCD_MESHLET_HIGH_RECALL_SPATIAL : (highRecall ? 1 : 0)
        let rawBuilt: OpaquePointer? = mesh.restPositions.withUnsafeBufferPointer { posBuf in
            mesh.faces.withUnsafeBufferPointer { faceBuf in
                mesh.edges.withUnsafeBufferPointer { edgeBuf in
                    mesh.faceEdges.withUnsafeBufferPointer { feBuf in
                        mesh.vertAdj8.withUnsafeBufferPointer { vaBuf in
                            mesh.edgeAdj8.withUnsafeBufferPointer { eaBuf in
                                mesh.compIds.withUnsafeBufferPointer { compBuf in
                                    fcd_core_meshlet_build(
                                        posBuf.baseAddress, UInt32(v),
                                        faceBuf.baseAddress, UInt32(f),
                                        edgeBuf.baseAddress, UInt32(e),
                                        feBuf.baseAddress,
                                        vaBuf.baseAddress,
                                        eaBuf.baseAddress,
                                        compBuf.baseAddress,
                                        mesh.avgEdgeLen,
                                        queryRadius,
                                        recallMode, 0
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
        guard let built = rawBuilt else {
            throw NSError(domain: "FastCollision", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "Failed to build meshlet tables"])
        }
        defer { fcd_core_meshlet_destroy(built) }

        let view = fcd_core_meshlet_view(built)
        let hasVirtual = view.virt_sample_count > 0
        // 16-bit vertex/face indices keep 65535 free for FCD_INVALID_ID.
        let compact = v <= Int(UInt16.max) && f <= Int(UInt16.max)
        self.pipelines = try MeshletPipelines.load(
            device: device, topK: topK, bodyFilter: bodyFilter, hasVirtual: hasVirtual, compact: compact, spatial: direct,
            regularHigh: regularHigh, ringMore: mesh.hasVertAdjOverflow)
        let mCount = Int(view.meshlet_count)
        let slotCount = Int(view.slot_count)
        let clusterCount = Int(view.query_cluster_count)
        let totalQ = Int(view.total_query_count)
        self.totalQueryCount = totalQ

        // Allocate GPU buffers
        let numBox32 = max(1, (mCount + 31) / 32)
        let numSuper32 = max(1, (numBox32 + 31) / 32)
        let edgeAlloc = max(1, e) * 4
        func indexBuffer(_ source: UnsafePointer<UInt32>?, count: Int) -> MTLBuffer {
            guard compact, let source else { return Self.makeBuf(device, source, count: count) }
            let buffer = device.makeBuffer(length: max(16, count * 2), options: .storageModeShared)!
            let indices = buffer.contents().assumingMemoryBound(to: UInt16.self)
            for i in 0..<count { indices[i] = UInt16(clamping: source[i]) }
            return buffer
        }
        bufReordToOrigV          = Self.makeBuf(device, view.reord_to_orig_v, count: v)
        bufMeshletReordVerts     = Self.makeBuf(device, view.meshlet_reord_verts, count: slotCount)
        bufMeshletFaceCount      = Self.makeBuf(device, view.meshlet_face_count, count: max(1, mCount))
        bufMeshletFacesLocal     = Self.makeBuf(device, view.meshlet_faces_local, count: slotCount)
        bufMeshletFaceReordVerts = indexBuffer(view.meshlet_face_reord_verts, count: slotCount * 4)
        bufMeshletFaceReordEdges = Self.makeBuf(device, view.meshlet_face_reord_edges, count: slotCount * 4)
        bufClusterSpan           = Self.makeBuf(device, view.cluster_spans, count: clusterCount * 2)
        if mesh.hasVertAdjOverflow, let r2o = view.reord_to_orig_v {
            let perm = Array(UnsafeBufferPointer(start: r2o, count: v))
            var inverse = [UInt32](repeating: 0, count: v)
            for (rv, ov) in perm.enumerated() { inverse[Int(ov)] = UInt32(rv) }
            let rows = mesh.remappedVertAdjFull(perm: perm, inverse: inverse)
            bufReordVertAdj8     = Self.makeBuf(device, rows, count: rows.count)
        } else {
            bufReordVertAdj8     = indexBuffer(view.reord_vert_adj8, count: max(1, v) * 8)
        }
        if regularHigh && bodyFilter != .externalOnly {
            guard let rows = view.reord_vert_crease8 else {
                throw NSError(domain: "FastCollision", code: 2,
                              userInfo: [NSLocalizedDescriptionKey: "Missing meshlet crease face slots"])
            }
            // Consecutive lanes probe the same column. Even compact meshes can
            // have padded face slots above 65535, so keep the full 32-bit ID.
            let columns = Self.makeBuf(device, nil, count: max(1, v) * 8)
            let dst = columns.contents().assumingMemoryBound(to: UInt32.self)
            for rv in 0..<v {
                for j in 0..<8 { dst[j * v + rv] = rows[rv * 8 + j] }
            }
            bufReordVertCrease8 = columns
        } else {
            bufReordVertCrease8 = nil
        }
        if regularHigh {
            // Reverse-hint competition is in original ID order. The rest of
            // the search, including the row receiving the hint, is reordered.
            let inverse = Self.makeBuf(device, nil, count: max(1, e))
            let dst = inverse.contents().assumingMemoryBound(to: UInt32.self)
            for re in 0..<e { dst[Int(view.reord_edge_info![4 * re + 2])] = UInt32(re) }
            bufOrigToReordE = inverse
            bufMotionPartials = Self.makeZeroBuf(device, max(1, (v + 255) / 256) * 32)
        } else {
            bufOrigToReordE = nil
            bufMotionPartials = nil
        }
        if compact && !hasVirtual {
            // (u0 | u1 << 16, origE): drops the virtual-sample field, which is zero here.
            bufReordEdgeInfo = device.makeBuffer(length: max(16, e * 8), options: .storageModeShared)!
            let dst = bufReordEdgeInfo.contents().assumingMemoryBound(to: UInt32.self)
            for i in 0..<e {
                let src = view.reord_edge_info! + 4 * i
                dst[2 * i] = min(src[0], 65535) | (min(src[1], 65535) << 16)
                dst[2 * i + 1] = src[2]
            }
        } else {
            bufReordEdgeInfo = Self.makeBuf(device, view.reord_edge_info, count: edgeAlloc)
        }
        bufReordEdgeAdj4         = Self.makeBuf(device, view.reord_edge_adj4, count: edgeAlloc)
        bufReordEdgeAdjExtra4    = highRecall ? Self.makeBuf(device, view.reord_edge_adj_extra4, count: edgeAlloc) : bufReordEdgeAdj4
        bufReordEdgeHop4         = Self.makeBuf(device, view.reord_edge_hop4, count: edgeAlloc)
        bufReordEdgeCrease4      = highRecall ? Self.makeBuf(device, view.reord_edge_crease4, count: edgeAlloc) : bufReordEdgeHop4
        bufVertLocalMask         = Self.makeBuf(device, view.vert_local_mask, count: max(1, totalQ) * 6)
        bufVirtSampleInfo        = Self.makeBuf(device, view.virt_sample_info, count: Int(view.virt_sample_count) * 4)
        bufFaceAdj4              = Self.makeBuf(device, view.face_adj4, count: slotCount * 4)
        if bodyFilter != .all, let bodyIds {
            var reordBodies = [UInt32](repeating: 0, count: max(1, v))
            if let r2o = view.reord_to_orig_v {
                for rv in 0..<v {
                    reordBodies[rv] = bodyIds[Int(r2o[rv])]
                }
            }
            bufReordBodyIds = reordBodies.withUnsafeBufferPointer { Self.makeBuf(device, $0.baseAddress, count: max(1, v)) }
        } else {
            bufReordBodyIds = nil
        }

        if direct {
            // One 64-byte quad per four edges, four leaf quads per 256-edge
            // block, then one MeshletEdgeBlock32 per 32 blocks. Refit writes all
            // readable entries, including the padding of the last edge quad.
            let blocks = max(1, (e + 255) / 256)
            guard let edges = device.makeBuffer(length: blocks * 64 * 64, options: .storageModePrivate),
                  let leaves = device.makeBuffer(length: blocks * 4 * 64, options: .storageModePrivate),
                  let roots = device.makeBuffer(length: ((blocks + 31) / 32) * 512, options: .storageModePrivate)
            else {
                throw NSError(domain: "FastCollision", code: 3,
                              userInfo: [NSLocalizedDescriptionKey: "Failed to allocate Meshlet edge bounds"])
            }
            edgeBounds = (edges, leaves, roots)
        } else {
            edgeBounds = nil
        }

        bufPos4           = Self.makeZeroBuf(device, max(1, totalQ) * 16)
        bufPrevPos4       = Self.makeZeroBuf(device, max(1, v) * 16)
        bufTriBoxes       = Self.makeZeroBuf(device, max(1, mCount) * 8 * 48)
        bufMeshletBoxes32 = Self.makeZeroBuf(device, numBox32 * 384)
        bufSuperBoxes     = Self.makeZeroBuf(device, numSuper32 * 384)
        bufDoDiscFlag     = Self.makeZeroBuf(device, 32)
        bufIndirectArgs   = Self.makeZeroBuf(device, 2 * 5 * 16)
        let candBytes = (topK == 8 ? 8 : 4) * 4
        bufVtTop4SlotA    = Self.makeZeroBuf(device, max(1, totalQ) * candBytes)
        bufVtTop4SlotB    = Self.makeZeroBuf(device, max(1, totalQ) * candBytes)
        bufEeTop4A        = Self.makeZeroBuf(device, max(1, e) * candBytes)
        bufEeTop4B        = Self.makeZeroBuf(device, max(1, e) * candBytes)
        bufEeRevA         = Self.makeZeroBuf(device, max(1, e) * 16)
        bufEeRevB         = Self.makeZeroBuf(device, max(1, e) * 16)

        params.vertexCount = UInt32(v)
        params.totalQueryCount = UInt32(totalQ)
        params.faceCount = UInt32(f)
        params.edgeCount = UInt32(e)
        params.meshletCount = UInt32(mCount)
        params.queryClusterCount = UInt32(clusterCount)
        params.leafTg = UInt32(max(1, (mCount + 31) / 32))
        params.reuseVtTg = UInt32(max(1, (totalQ + MeshletConfig.reuseVtTgSize - 1) / MeshletConfig.reuseVtTgSize))
        params.vtTg = UInt32(max(1, (clusterCount + MeshletConfig.vtSimdGroupsPerTg - 1) / MeshletConfig.vtSimdGroupsPerTg))
        params.eeTg = UInt32(max(1, (e + MeshletConfig.eeTgSize - 1) / MeshletConfig.eeTgSize))
        params.anchorRv = view.anchor_rv
        params.checkRelativeMotion = direct ? 1 : 0

        reset()
    }

    // Only standalone detection waits for completion. A caller's encoder
    // does not tell us when (or even whether) its command buffer is committed.
    func didFinishStandaloneDetect() {
        mayBeInFlight = false
    }

    func reset() {
        if mayBeInFlight {
            // A later CPU clear must not change an earlier encoded step.
            // Metal retains the old bindings until those commands complete.
            func fresh(_ buffer: MTLBuffer) -> MTLBuffer {
                Self.makeZeroBuf(buffer.device, buffer.length)
            }
            bufPos4 = fresh(bufPos4)
            bufPrevPos4 = fresh(bufPrevPos4)
            bufDoDiscFlag = fresh(bufDoDiscFlag)
            bufIndirectArgs = fresh(bufIndirectArgs)
            bufVtTop4SlotA = fresh(bufVtTop4SlotA)
            bufVtTop4SlotB = fresh(bufVtTop4SlotB)
            bufEeTop4A = fresh(bufEeTop4A)
            bufEeTop4B = fresh(bufEeTop4B)
            bufEeRevA = fresh(bufEeRevA)
            bufEeRevB = fresh(bufEeRevB)
            bufMotionPartials = bufMotionPartials.map(fresh)
            mayBeInFlight = false
        }
        for buf in [bufVtTop4SlotA, bufVtTop4SlotB, bufEeTop4A, bufEeTop4B, bufEeRevA, bufEeRevB] {
            memset(buf.contents(), 0xFF, buf.length)
        }
        memset(bufDoDiscFlag.contents(), 0, bufDoDiscFlag.length)
        let ind = bufIndirectArgs.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
        // Default reuse layout (overwritten to discovery on step 0 by ms_gather_pos_cfl)
        for s in 0..<2 {
            let b = s * 5
            ind[b + 0] = SIMD4<UInt32>(0, 1, 1, 0)
            ind[b + 1] = SIMD4<UInt32>(params.reuseVtTg, 1, 1, 0)
            ind[b + 2] = SIMD4<UInt32>(0, 1, 1, 0)
            ind[b + 3] = SIMD4<UInt32>(params.eeTg, 1, 1, 0)
            ind[b + 4] = SIMD4<UInt32>(0, 1, 1, 0)
        }
        parity = 0
        stepIdx = 0
    }

    func radiusChanged(to radius: Float, squared: Float) -> Bool {
        stepIdx != 0 && (lastRadius != radius || params.queryRadiusSq.bitPattern != squared.bitPattern)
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
        maxEePairs: UInt32,
        preserveCounters: Bool = false
    ) {
        mayBeInFlight = true
        let radiusSq = qR * qR
        if let partials = bufMotionPartials {
            // Request full discovery on the GPU. CPU reset could overwrite
            // history still in use by a previous step in this command buffer.
            var force: UInt32 = radiusChanged(to: qR, squared: radiusSq) ? 1 : 0
            enc.setBuffer(partials, offset: 0, index: 9)
            enc.setBytes(&force, length: MemoryLayout<UInt32>.size, index: 10)
        }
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
        params.queryRadiusSq = radiusSq
        params.maxVtPairs = maxVtPairs
        params.maxEePairs = maxEePairs
        params.flagSlot = curStep & 1
        params.stepIdx = curStep
        params.preserveCounters = preserveCounters ? 1 : 0

        // Every pipeline reads the same constant block at index 0. Its
        // binding survives pipeline changes for the duration of this encode.
        enc.setBytes(&params, length: MemoryLayout<MeshletParams>.stride, index: 0)
        func dispatch(_ pso: MTLComputePipelineState, _ bufs: [MTLBuffer], groups: Int, threads: Int) {
            enc.setComputePipelineState(pso)
            for (i, b) in bufs.enumerated() { enc.setBuffer(b, offset: 0, index: i + 1) }
            enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        }

        let indBase = Int(params.flagSlot) * 5 * 16
        func dispatchInd(_ pso: MTLComputePipelineState, _ bufs: [MTLBuffer], slot: Int, threads: Int, firstIndex: Int = 1) {
            enc.setComputePipelineState(pso)
            for (i, b) in bufs.enumerated() { enc.setBuffer(b, offset: 0, index: i + firstIndex) }
            enc.dispatchThreadgroups(indirectBuffer: bufIndirectArgs,
                                     indirectBufferOffset: indBase + slot * 16,
                                     threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        }

        let vTg = max(1, (totalQueryCount + 255) / 256)

        // Epoch 1: Gather reordered + virtual positions and evaluate CFL displacement trigger
        dispatch(pipelines.gatherPosCfl,
                 [bufPos, bufReordToOrigV, bufPos4, bufPrevPos4, bufDoDiscFlag, counters, bufVirtSampleInfo, bufIndirectArgs],
                 groups: vTg, threads: 256)
        enc.memoryBarrier(scope: .buffers)

        if let finalize = pipelines.finalizeVtBudget, let partials = bufMotionPartials {
            var radius = qR
            enc.setBytes(&radius, length: MemoryLayout<Float>.size, index: 4)
            dispatch(finalize, [partials, bufDoDiscFlag, bufIndirectArgs], groups: 1, threads: 32)
            enc.memoryBarrier(scope: .buffers)
        }

        let bodyTail: [MTLBuffer] = bufReordBodyIds.map { [$0] } ?? []
        let reuseVtTail = bufReordVertCrease8.map { [$0] + bodyTail } ?? bodyTail
        let eeTail = bufOrigToReordE.map { [$0] + bodyTail } ?? bodyTail

        // Epoch 2 (concurrent): Build leaf/SuperBox32 bounds (discovery) OR reuse VT (clean step)
        // The edge refit and the discovery query use the same indirect grid.
        // Neither dispatch runs on a reuse step.
        if let bounds = edgeBounds, let fit = pipelines.fitEdges {
            dispatchInd(fit, [bufPos4, bufReordEdgeInfo, bounds.edges, bounds.leaves, bounds.blocks],
                        slot: 4, threads: MeshletConfig.eeTgSize)
        }
        dispatchInd(pipelines.buildBoxes,
                    [bufMeshletReordVerts, bufPos4, bufSuperBoxes, bufMeshletFaceCount,
                     bufMeshletFacesLocal, bufTriBoxes, bufMeshletBoxes32, bufDoDiscFlag],
                    slot: 0, threads: 256)
        dispatchInd(pipelines.reuseVt,
                    [bufPos4, bufReordToOrigV, bufReordVertAdj8, vtIn, vtOut,
                     bufMeshletFaceReordVerts, bufFaceAdj4, counters, vtPairV, vtPairF, bufDoDiscFlag, bufVirtSampleInfo] + reuseVtTail,
                    slot: 1, threads: MeshletConfig.reuseVtTgSize)
        enc.memoryBarrier(scope: .buffers)

        // Epoch 3: discovery VT. On a VT-only refresh, reuse EE also needs
        // this step's newly discovered faces, even with a concurrent encoder.
        dispatchInd(pipelines.queryVt,
                    [bufPos4, bufClusterSpan, bufReordToOrigV, bufReordVertAdj8, vtIn,
                     counters, vtPairV, vtPairF, bufTriBoxes, bufMeshletFaceReordVerts, bufVertLocalMask,
                     bufMeshletBoxes32, bufSuperBoxes, vtOut, bufPrevPos4, bufFaceAdj4, bufDoDiscFlag, bufVirtSampleInfo] + bodyTail,
                    slot: 2, threads: MeshletConfig.vtSimdGroupsPerTg * 32)
        if regularHigh { enc.memoryBarrier(scope: .buffers) }
        // Slots 3 and 4 are mutually exclusive. Direct edge discovery can
        // run alongside VT because it only reads the refitted edge bounds.
        if let bounds = edgeBounds, let query = pipelines.directEdges {
            dispatchInd(query, [bufPos4, bufReordEdgeInfo, bounds.blocks, eeIn, bufReordVertAdj8,
                                eeOut, bounds.leaves, bounds.edges, counters, eePair0, eePair1, eeRevIn] + bodyTail,
                        slot: 4, threads: MeshletConfig.eeTgSize)
        }
        if builtHighRecall {
            dispatchInd(pipelines.reuseEe,
                        [bufPos4, bufReordEdgeInfo, vtOut, bufMeshletFaceReordEdges, bufReordVertAdj8,
                         counters, eePair0, eePair1, eeIn, eeOut, eeRevIn, eeRevOut,
                         bufReordEdgeAdj4, bufReordEdgeAdjExtra4, bufDoDiscFlag] + eeTail,
                        slot: 3, threads: MeshletConfig.eeTgSize)
        } else {
            dispatchInd(pipelines.reuseEe,
                        [bufPos4, bufReordEdgeInfo, vtOut, bufMeshletFaceReordEdges, bufReordVertAdj8,
                         counters, eePair0, eePair1, eeIn, eeOut, eeRevIn, bufReordEdgeAdj4, bufDoDiscFlag] + bodyTail,
                        slot: 3, threads: MeshletConfig.eeTgSize)
        }
        if edgeBounds != nil { return }
        if !regularHigh { enc.memoryBarrier(scope: .buffers) }

        // Only full discovery runs this grid. For regular high, the two
        // exclusive EE grids share the barrier immediately after queryVt.
        if builtHighRecall {
            // The preceding high-recall reuse EE grid binds the same 1...15.
            dispatchInd(pipelines.queryEe, [bufReordEdgeHop4, bufReordEdgeCrease4] + eeTail,
                        slot: 4, threads: MeshletConfig.eeTgSize, firstIndex: 16)
        } else {
            dispatchInd(pipelines.queryEe,
                        [bufPos4, bufReordEdgeInfo, vtOut, bufMeshletFaceReordEdges, bufReordVertAdj8,
                         counters, eePair0, eePair1, eeIn, eeOut, eeRevIn, eeRevOut,
                         bufReordEdgeAdj4, bufDoDiscFlag, bufReordEdgeHop4] + bodyTail,
                        slot: 4, threads: MeshletConfig.eeTgSize)
        }
    }
}
