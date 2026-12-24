import Foundation
import Metal
import FastCollision

public struct FcdConfigC {
    public var backend: Int32
    public var query_radius: Float
    public var max_vt_pairs: UInt32
    public var max_ee_pairs: UInt32
    public var hash_stride: UInt32
    public var bvh_stride: UInt32
    public var meshlet_high_recall: UInt32
}

public struct FcdDetectStatsC {
    public var vt_count: UInt32
    public var ee_count: UInt32
    public var gpu_ms: Double
}

enum FcdBoxKind {
    case general(FastCollisionEngine)
    case directed(DirectedVtCollisionEngine)
}

final class FcdBox {
    var kind: FcdBoxKind
    init(_ engine: FastCollisionEngine) { self.kind = .general(engine) }
    init(_ directed: DirectedVtCollisionEngine) { self.kind = .directed(directed) }

    var device: MTLDevice {
        switch kind {
        case .general(let e): return e.device
        case .directed(let d): return d.device
        }
    }

    var queue: MTLCommandQueue {
        switch kind {
        case .general(let e): return e.queue
        case .directed(let d): return d.queue
        }
    }
}

private final class FcdMetalBufferBox {
    let buffer: MTLBuffer
    init(_ buffer: MTLBuffer) { self.buffer = buffer }
}

private final class FcdMetalCommandBox {
    let cmd: MTLCommandBuffer
    var encoder: MTLComputeCommandEncoder?
    var hasEncodedWork = false

    init(_ cmd: MTLCommandBuffer) {
        self.cmd = cmd
    }

    func prepareEncoder() -> MTLComputeCommandEncoder? {
        if let enc = encoder {
            enc.memoryBarrier(scope: .buffers)
            return enc
        }
        guard let enc = cmd.makeComputeCommandEncoder() else { return nil }
        encoder = enc
        return enc
    }

    func finishEncoding() {
        encoder?.endEncoding()
        encoder = nil
    }
}

@_cdecl("fcd_default_config")
public func fcd_default_config(_ backend: Int32, _ queryRadius: Float, _ outCfg: UnsafeMutableRawPointer?) {
    guard let outCfg = outCfg else { return }
    outCfg.storeBytes(of: FcdConfigC(
        backend: backend,
        query_radius: queryRadius > 0 ? queryRadius : 0.0075,
        max_vt_pairs: 0,
        max_ee_pairs: 0,
        hash_stride: 2,
        bvh_stride: 1,
        meshlet_high_recall: 0
    ), as: FcdConfigC.self)
}

@_cdecl("fcd_create")
public func fcd_create(
    _ restPositions: UnsafePointer<Float>?,
    _ vertexCount: UInt32,
    _ faces: UnsafePointer<UInt32>?,
    _ faceCount: UInt32,
    _ configRaw: UnsafeRawPointer?
) -> UnsafeMutableRawPointer? {
    autoreleasepool {
        guard let restPositions = restPositions, let faces = faces,
              vertexCount > 0, faceCount > 0,
              let device = MTLCreateSystemDefaultDevice() else {
            return nil
        }
        let posArr = Array(UnsafeBufferPointer(start: restPositions, count: Int(vertexCount) * 3))
        let faceArr = Array(UnsafeBufferPointer(start: faces, count: Int(faceCount) * 3))
        // CollisionMesh traps on a face index past the vertex arrays; a C caller gets NULL instead.
        guard CollisionMesh.facesAreInRange(faceArr, vertexCount: Int(vertexCount)) else { return nil }
        // A NaN or infinite rest position has no place in the rest-pose orderings built next.
        guard CollisionMesh.positionsAreFinite(posArr) else { return nil }
        let mesh = CollisionMesh(restPositions: posArr, faces: faceArr)

        var cfg = CollisionConfig()
        if let raw = configRaw {
            let c = raw.load(as: FcdConfigC.self)
            cfg.backend = CollisionBackend(rawValue: c.backend) ?? .stKnn
            cfg.queryRadius = c.query_radius > 0 ? c.query_radius : 0.0075
            cfg.maxVtPairs = Int(c.max_vt_pairs)
            cfg.maxEePairs = Int(c.max_ee_pairs)
            cfg.hashStride = Int(c.hash_stride)
            cfg.bvhStride = max(1, Int(c.bvh_stride))
            cfg.meshletHighRecall = c.meshlet_high_recall != 0
        }

        guard let engine = try? FastCollisionEngine(device: device, mesh: mesh, config: cfg) else {
            return nil
        }
        return Unmanaged.passRetained(FcdBox(engine)).toOpaque()
    }
}

@_cdecl("fcd_create_directed_vt")
public func fcd_create_directed_vt(
    _ restTargetXyz: UnsafePointer<Float>?,
    _ targetVertexCount: UInt32,
    _ faces: UnsafePointer<UInt32>?,
    _ faceCount: UInt32,
    _ restQueryXyz: UnsafePointer<Float>?,
    _ queryCount: UInt32,
    _ worldCount: UInt32,
    _ configRaw: UnsafeRawPointer?
) -> UnsafeMutableRawPointer? {
    autoreleasepool {
        guard let restTargetXyz = restTargetXyz,
              let faces = faces,
              let restQueryXyz = restQueryXyz,
              targetVertexCount > 0, faceCount > 0, queryCount > 0, worldCount > 0,
              UInt64(worldCount) * UInt64(queryCount) <= UInt64(UInt32.max),
              UInt64(worldCount) * UInt64(faceCount) <= UInt64(UInt32.max),
              let device = MTLCreateSystemDefaultDevice() else {
            return nil
        }

        var cfg = CollisionConfig(backend: .bvh8, queryRadius: 0.0075)
        if let raw = configRaw {
            let c = raw.load(as: FcdConfigC.self)
            guard let backend = CollisionBackend(rawValue: c.backend),
                  backend == .bvh8 || backend == .meshletKnn else {
                return nil
            }
            if c.query_radius.isNaN || (c.query_radius > 0 && !c.query_radius.isFinite) {
                return nil
            }
            cfg.backend = backend
            cfg.queryRadius = c.query_radius > 0 ? c.query_radius : 0.0075
            cfg.maxVtPairs = Int(c.max_vt_pairs)
            cfg.maxEePairs = 0
            cfg.hashStride = Int(c.hash_stride)
            cfg.bvhStride = max(1, Int(c.bvh_stride))
            cfg.meshletHighRecall = c.meshlet_high_recall != 0
        }

        let targetArr = Array(UnsafeBufferPointer(start: restTargetXyz, count: Int(targetVertexCount) * 3))
        let faceArr = Array(UnsafeBufferPointer(start: faces, count: Int(faceCount) * 3))
        let queryArr = Array(UnsafeBufferPointer(start: restQueryXyz, count: Int(queryCount) * 3))

        guard CollisionMesh.facesAreInRange(faceArr, vertexCount: Int(targetVertexCount)),
              CollisionMesh.positionsAreFinite(targetArr),
              CollisionMesh.positionsAreFinite(queryArr) else {
            return nil
        }

        guard let directed = try? DirectedVtCollisionEngine(
            device: device,
            restTargetPositions: targetArr,
            faces: faceArr,
            restQueryPositions: queryArr,
            worldCount: Int(worldCount),
            config: cfg
        ) else {
            return nil
        }
        return Unmanaged.passRetained(FcdBox(directed)).toOpaque()
    }
}

@_cdecl("fcd_destroy")
public func fcd_destroy(_ ptr: UnsafeMutableRawPointer?) {
    guard let ptr = ptr else { return }
    autoreleasepool {
        Unmanaged<FcdBox>.fromOpaque(ptr).release()
    }
}

@_cdecl("fcd_set_backend")
public func fcd_set_backend(_ ptr: UnsafeMutableRawPointer?, _ backend: Int32) {
    guard let ptr = ptr else { return }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    switch box.kind {
    case .general(let engine):
        engine.config.backend = CollisionBackend(rawValue: backend) ?? .stKnn
    case .directed(let directed):
        if let b = CollisionBackend(rawValue: backend) {
            directed.setBackend(b)
        }
    }
}

@_cdecl("fcd_set_fast_budget")
public func fcd_set_fast_budget(_ ptr: UnsafeMutableRawPointer?, _ enabled: Int32) {
    guard let ptr = ptr else { return }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    if case .general(let engine) = box.kind {
        engine.config.fastBudget = (enabled != 0)
    }
}

@_cdecl("fcd_set_signed_transport_reuse")
public func fcd_set_signed_transport_reuse(_ ptr: UnsafeMutableRawPointer?, _ enabled: Int32) -> Int32 {
    guard let ptr else { return -1 }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    guard case .general(let engine) = box.kind, engine.config.backend == .signedTransport else { return -1 }
    let previous = engine.config.signedTransportReuse
    engine.config.signedTransportReuse = enabled != 0
    do {
        try engine.prepareSignedTransport()
        return 0
    } catch {
        engine.config.signedTransportReuse = previous
        return -1
    }
}

@_cdecl("fcd_set_st_signed_discovery")
public func fcd_set_st_signed_discovery(_ ptr: UnsafeMutableRawPointer?, _ mode: Int32) -> Int32 {
    guard let ptr, let discovery = StDiscovery(rawValue: mode) else { return -1 }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    guard case .general(let engine) = box.kind, engine.config.backend == .stKnn else { return -1 }
    let previous = engine.config.stDiscovery
    engine.config.stDiscovery = discovery
    do {
        if discovery != .hash { try engine.prepareSignedTransport() }
        return 0
    } catch {
        engine.config.stDiscovery = previous
        return -1
    }
}

@_cdecl("fcd_set_top_k")
public func fcd_set_top_k(_ ptr: UnsafeMutableRawPointer?, _ topK: Int32) -> Int32 {
    guard let ptr, topK == 4 || topK == 8 else { return -1 }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    guard case .general(let engine) = box.kind else { return -1 }
    let k = Int(topK)
    if k == 8 && (engine.config.backend == .bvh8 || engine.config.backend == .gridHash) {
        return -1
    }
    if engine.config.resolvedStTopK == k && engine.config.resolvedSignedTopK == k {
        return 0
    }
    var cfg = engine.config
    cfg.stTopK = k
    cfg.signedTransportTopK = k
    guard let rebuilt = try? FastCollisionEngine(device: engine.device, queue: engine.queue,
                                                 mesh: engine.mesh, config: cfg) else {
        return -1
    }
    box.kind = .general(rebuilt)
    return 0
}

@_cdecl("fcd_set_bvh_high_recall")
public func fcd_set_bvh_high_recall(_ ptr: UnsafeMutableRawPointer?, _ enabled: Int32) {
    guard let ptr = ptr else { return }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    if case .general(let engine) = box.kind {
        engine.config.bvhHighRecall = (enabled != 0)
    }
}

@_cdecl("fcd_reset")
public func fcd_reset(_ ptr: UnsafeMutableRawPointer?) {
    guard let ptr = ptr else { return }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    switch box.kind {
    case .general(let engine):
        engine.reset()
    case .directed(let directed):
        directed.reset()
    }
}

@_cdecl("fcd_get_pair_capacity")
public func fcd_get_pair_capacity(
    _ ptr: UnsafeRawPointer?,
    _ outMaxVt: UnsafeMutablePointer<UInt32>?,
    _ outMaxEe: UnsafeMutablePointer<UInt32>?
) {
    guard let ptr = ptr else {
        outMaxVt?.pointee = 0
        outMaxEe?.pointee = 0
        return
    }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    switch box.kind {
    case .general(let engine):
        outMaxVt?.pointee = UInt32(engine.maxVtPairs)
        outMaxEe?.pointee = UInt32(engine.maxEePairs)
    case .directed(let directed):
        outMaxVt?.pointee = UInt32(directed.maxVtPairs)
        outMaxEe?.pointee = 0
    }
}

@_cdecl("fcd_get_found_counts")
public func fcd_get_found_counts(
    _ ptr: UnsafeRawPointer?,
    _ outFoundVt: UnsafeMutablePointer<UInt32>?,
    _ outFoundEe: UnsafeMutablePointer<UInt32>?
) {
    guard let ptr = ptr else {
        outFoundVt?.pointee = 0
        outFoundEe?.pointee = 0
        return
    }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    switch box.kind {
    case .general(let engine):
        outFoundVt?.pointee = UInt32(engine.lastFoundVtCount)
        outFoundEe?.pointee = UInt32(engine.lastFoundEeCount)
    case .directed(let directed):
        outFoundVt?.pointee = UInt32(directed.lastFoundVtCount)
        outFoundEe?.pointee = 0
    }
}

@_cdecl("fcd_get_result_capacity")
public func fcd_get_result_capacity(
    _ ptr: UnsafeRawPointer?,
    _ outMaxVt: UnsafeMutablePointer<UInt32>?,
    _ outMaxEe: UnsafeMutablePointer<UInt32>?
) {
    guard let ptr = ptr else {
        outMaxVt?.pointee = 0
        outMaxEe?.pointee = 0
        return
    }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    switch box.kind {
    case .general(let engine):
        outMaxVt?.pointee = UInt32(engine.resultVtCapacity)
        outMaxEe?.pointee = UInt32(engine.resultEeCapacity)
    case .directed(let directed):
        outMaxVt?.pointee = UInt32(directed.maxVtPairs)
        outMaxEe?.pointee = 0
    }
}

@_cdecl("fcd_edge_count")
public func fcd_edge_count(_ ptr: UnsafeRawPointer?) -> UInt32 {
    guard let ptr = ptr else { return 0 }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    switch box.kind {
    case .general(let engine):
        return UInt32(engine.mesh.edgeCount)
    case .directed:
        return 0
    }
}

@_cdecl("fcd_get_edges")
public func fcd_get_edges(_ ptr: UnsafeRawPointer?, _ outEdges: UnsafeMutablePointer<UInt32>?) {
    guard let ptr = ptr, let outEdges = outEdges else { return }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    guard case .general(let engine) = box.kind else { return }
    let edges = engine.mesh.edges
    edges.withUnsafeBufferPointer { buf in
        if let base = buf.baseAddress {
            outEdges.update(from: base, count: edges.count)
        }
    }
}

// A C caller can change backends through a void setter. Complete throwing
// setup before entering either nonthrowing Swift detection path.
private func prepareDetection(_ engine: FastCollisionEngine) -> Bool {
    guard engine.config.backend == .signedTransport else { return true }
    do {
        try engine.prepareSignedTransport()
        return true
    } catch {
        return false
    }
}

@_cdecl("fcd_detect")
public func fcd_detect(
    _ ptr: UnsafeMutableRawPointer?,
    _ positions: UnsafePointer<Float>?,
    _ queryRadius: Float,
    _ outVtV: UnsafeMutablePointer<UInt32>?,
    _ outVtF: UnsafeMutablePointer<UInt32>?,
    _ outEe0: UnsafeMutablePointer<UInt32>?,
    _ outEe1: UnsafeMutablePointer<UInt32>?,
    _ outStatsRaw: UnsafeMutableRawPointer?
) -> Int32 {
    guard let ptr else { return -1 }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    guard case .general(let engine) = box.kind else { return -1 }
    return fcd_detect_sized(ptr, positions, queryRadius, outVtV, outVtF, outEe0, outEe1,
                            UInt32(engine.maxVtPairs), UInt32(engine.maxEePairs), outStatsRaw)
}

@_cdecl("fcd_detect_sized")
public func fcd_detect_sized(
    _ ptr: UnsafeMutableRawPointer?,
    _ positions: UnsafePointer<Float>?,
    _ queryRadius: Float,
    _ outVtV: UnsafeMutablePointer<UInt32>?,
    _ outVtF: UnsafeMutablePointer<UInt32>?,
    _ outEe0: UnsafeMutablePointer<UInt32>?,
    _ outEe1: UnsafeMutablePointer<UInt32>?,
    _ vtCapacity: UInt32,
    _ eeCapacity: UInt32,
    _ outStatsRaw: UnsafeMutableRawPointer?
) -> Int32 {
    guard let ptr = ptr, let positions = positions else { return -1 }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    guard case .general(let engine) = box.kind else { return -1 }
    if queryRadius.isNaN || (queryRadius > 0 && !queryRadius.isFinite) { return -1 }
    guard prepareDetection(engine) else { return -1 }
    let qR = queryRadius > 0 ? queryRadius : engine.config.queryRadius
    let r = engine.detectRaw(
        positionsPtr: positions,
        queryRadius: qR,
        outVtV: outVtV,
        outVtF: outVtF,
        outEe0: outEe0,
        outEe1: outEe1,
        vtOutputCapacity: Int(vtCapacity),
        eeOutputCapacity: Int(eeCapacity)
    )
    if let raw = outStatsRaw {
        raw.storeBytes(of: FcdDetectStatsC(
            vt_count: UInt32(r.vtCount),
            ee_count: UInt32(r.eeCount),
            gpu_ms: r.gpuMs
        ), as: FcdDetectStatsC.self)
    }
    return 0
}

@_cdecl("fcd_detect_directed_vt")
public func fcd_detect_directed_vt(
    _ ptr: UnsafeMutableRawPointer?,
    _ targetXyz: UnsafePointer<Float>?,
    _ queryXyz: UnsafePointer<Float>?,
    _ queryRadius: Float,
    _ outVtQ: UnsafeMutablePointer<UInt32>?,
    _ outVtF: UnsafeMutablePointer<UInt32>?,
    _ outStatsRaw: UnsafeMutableRawPointer?
) -> Int32 {
    guard let ptr = ptr, let targetXyz = targetXyz, let queryXyz = queryXyz else { return -1 }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    guard case .directed(let directed) = box.kind else { return -1 }
    guard let r = directed.detectRaw(
        targetXyzPtr: targetXyz,
        queryXyzPtr: queryXyz,
        activeQueriesPtr: nil,
        queryRadius: queryRadius,
        outVtQ: outVtQ,
        outVtF: outVtF
    ) else {
        return -1
    }
    if let raw = outStatsRaw {
        raw.storeBytes(of: FcdDetectStatsC(
            vt_count: UInt32(r.vtCount),
            ee_count: 0,
            gpu_ms: r.gpuMs
        ), as: FcdDetectStatsC.self)
    }
    return 0
}

@_cdecl("fcd_set_directed_groups")
public func fcd_set_directed_groups(
    _ ptr: UnsafeMutableRawPointer?,
    _ queryGroupIds: UnsafePointer<UInt32>?,
    _ faceGroupIds: UnsafePointer<UInt32>?
) -> Int32 {
    guard let ptr = ptr else { return -1 }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    guard case .directed(let directed) = box.kind else { return -1 }
    return directed.setGroupsRaw(queryGroupIds: queryGroupIds, faceGroupIds: faceGroupIds)
}

// ============================================================================
// Apple Metal Zero-Copy & Extended Directed-VT C Entry Points
// ============================================================================

@_cdecl("fcd_metal_device_name")
public func fcd_metal_device_name(_ outName: UnsafeMutablePointer<CChar>?, _ maxLen: Int) -> Int32 {
    guard let outName = outName, maxLen > 0, let dev = MTLCreateSystemDefaultDevice() else {
        return -1
    }
    let utf8 = Array(dev.name.utf8CString)
    let copyCount = min(maxLen - 1, max(0, utf8.count - 1))
    if copyCount > 0 {
        utf8.withUnsafeBufferPointer { buf in
            outName.update(from: buf.baseAddress!, count: copyCount)
        }
    }
    outName[copyCount] = 0
    return 0
}

@_cdecl("fcd_metal_allocated_bytes")
public func fcd_metal_allocated_bytes(_ ptr: UnsafeRawPointer?) -> UInt64 {
    if let ptr = ptr {
        let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
        return UInt64(box.device.currentAllocatedSize)
    }
    guard let dev = MTLCreateSystemDefaultDevice() else { return 0 }
    return UInt64(dev.currentAllocatedSize)
}

@_cdecl("fcd_metal_buffer_create")
public func fcd_metal_buffer_create(
    _ ptr: UnsafeRawPointer?,
    _ initData: UnsafeRawPointer?,
    _ byteLength: Int
) -> UnsafeMutableRawPointer? {
    let device: MTLDevice?
    if let ptr = ptr {
        device = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue().device
    } else {
        device = MTLCreateSystemDefaultDevice()
    }
    guard let dev = device else { return nil }
    let len = max(16, byteLength)
    guard let buf = dev.makeBuffer(length: len, options: .storageModeShared) else { return nil }
    if let initData = initData, byteLength > 0 {
        buf.contents().copyMemory(from: initData, byteCount: byteLength)
    } else {
        memset(buf.contents(), 0, len)
    }
    return Unmanaged.passRetained(FcdMetalBufferBox(buf)).toOpaque()
}

@_cdecl("fcd_metal_buffer_contents")
public func fcd_metal_buffer_contents(_ bufPtr: UnsafeRawPointer?) -> UnsafeMutableRawPointer? {
    guard let bufPtr = bufPtr else { return nil }
    return Unmanaged<FcdMetalBufferBox>.fromOpaque(bufPtr).takeUnretainedValue().buffer.contents()
}

@_cdecl("fcd_metal_buffer_destroy")
public func fcd_metal_buffer_destroy(_ bufPtr: UnsafeMutableRawPointer?) {
    guard let bufPtr = bufPtr else { return }
    autoreleasepool {
        Unmanaged<FcdMetalBufferBox>.fromOpaque(bufPtr).release()
    }
}

@_cdecl("fcd_metal_command_buffer_create")
public func fcd_metal_command_buffer_create(_ ptr: UnsafeRawPointer?) -> UnsafeMutableRawPointer? {
    guard let ptr = ptr else { return nil }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    guard let cmd = box.queue.makeCommandBuffer() else { return nil }
    return Unmanaged.passRetained(FcdMetalCommandBox(cmd)).toOpaque()
}

@_cdecl("fcd_metal_encode_detect")
public func fcd_metal_encode_detect(
    _ ptr: UnsafeMutableRawPointer?,
    _ cmdPtr: UnsafeMutableRawPointer?,
    _ posBufPtr: UnsafeRawPointer?,
    _ queryRadius: Float,
    _ vtVBufPtr: UnsafeRawPointer?,
    _ vtFBufPtr: UnsafeRawPointer?,
    _ ee0BufPtr: UnsafeRawPointer?,
    _ ee1BufPtr: UnsafeRawPointer?,
    _ countsBufPtr: UnsafeRawPointer?,
    _ overrideMaxVt: UInt32,
    _ overrideMaxEe: UInt32
) -> Int32 {
    guard let ptr = ptr, let cmdPtr = cmdPtr,
          let posBufPtr = posBufPtr,
          let vtVBufPtr = vtVBufPtr, let vtFBufPtr = vtFBufPtr,
          let ee0BufPtr = ee0BufPtr, let ee1BufPtr = ee1BufPtr,
          let countsBufPtr = countsBufPtr else {
        return -1
    }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    guard case .general(let engine) = box.kind else { return -1 }
    if queryRadius.isNaN || (queryRadius > 0 && !queryRadius.isFinite) { return -1 }
    guard prepareDetection(engine) else { return -1 }

    let cmdBox = Unmanaged<FcdMetalCommandBox>.fromOpaque(cmdPtr).takeUnretainedValue()
    guard let enc = cmdBox.prepareEncoder() else { return -1 }

    let posBuf = Unmanaged<FcdMetalBufferBox>.fromOpaque(posBufPtr).takeUnretainedValue().buffer
    let vtVBuf = Unmanaged<FcdMetalBufferBox>.fromOpaque(vtVBufPtr).takeUnretainedValue().buffer
    let vtFBuf = Unmanaged<FcdMetalBufferBox>.fromOpaque(vtFBufPtr).takeUnretainedValue().buffer
    let ee0Buf = Unmanaged<FcdMetalBufferBox>.fromOpaque(ee0BufPtr).takeUnretainedValue().buffer
    let ee1Buf = Unmanaged<FcdMetalBufferBox>.fromOpaque(ee1BufPtr).takeUnretainedValue().buffer
    let cntBuf = Unmanaged<FcdMetalBufferBox>.fromOpaque(countsBufPtr).takeUnretainedValue().buffer

    let encoded = engine.encodeDetect(
        encoder: enc,
        positions: posBuf,
        queryRadius: queryRadius > 0 ? queryRadius : nil,
        vtPairV: vtVBuf,
        vtPairF: vtFBuf,
        eePair0: ee0Buf,
        eePair1: ee1Buf,
        counters: cntBuf,
        maxVtPairs: overrideMaxVt > 0 ? Int(overrideMaxVt) : nil,
        maxEePairs: overrideMaxEe > 0 ? Int(overrideMaxEe) : nil
    )
    if encoded { cmdBox.hasEncodedWork = true }
    return encoded ? 1 : 0
}

@_cdecl("fcd_metal_encode_directed_vt")
public func fcd_metal_encode_directed_vt(
    _ ptr: UnsafeMutableRawPointer?,
    _ cmdPtr: UnsafeMutableRawPointer?,
    _ targetBufPtr: UnsafeRawPointer?,
    _ queryBufPtr: UnsafeRawPointer?,
    _ activeMaskBufPtr: UnsafeRawPointer?,
    _ queryRadius: Float,
    _ vtQBufPtr: UnsafeRawPointer?,
    _ vtFBufPtr: UnsafeRawPointer?,
    _ countsBufPtr: UnsafeRawPointer?,
    _ overrideMaxVt: UInt32
) -> Int32 {
    guard let ptr = ptr, let cmdPtr = cmdPtr,
          let targetBufPtr = targetBufPtr, let queryBufPtr = queryBufPtr,
          let vtQBufPtr = vtQBufPtr, let vtFBufPtr = vtFBufPtr,
          let countsBufPtr = countsBufPtr else {
        return -1
    }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    guard case .directed(let directed) = box.kind else { return -1 }

    let cmdBox = Unmanaged<FcdMetalCommandBox>.fromOpaque(cmdPtr).takeUnretainedValue()
    guard let enc = cmdBox.prepareEncoder() else { return -1 }

    let targetBuf = Unmanaged<FcdMetalBufferBox>.fromOpaque(targetBufPtr).takeUnretainedValue().buffer
    let queryBuf = Unmanaged<FcdMetalBufferBox>.fromOpaque(queryBufPtr).takeUnretainedValue().buffer
    let maskBuf = activeMaskBufPtr.map { Unmanaged<FcdMetalBufferBox>.fromOpaque($0).takeUnretainedValue().buffer }
    let vtQBuf = Unmanaged<FcdMetalBufferBox>.fromOpaque(vtQBufPtr).takeUnretainedValue().buffer
    let vtFBuf = Unmanaged<FcdMetalBufferBox>.fromOpaque(vtFBufPtr).takeUnretainedValue().buffer
    let cntBuf = Unmanaged<FcdMetalBufferBox>.fromOpaque(countsBufPtr).takeUnretainedValue().buffer

    let ok = directed.encodeDirectedVt(
        encoder: enc,
        targetPositions: targetBuf,
        queryPositions: queryBuf,
        activeQueries: maskBuf,
        queryRadius: queryRadius,
        vtPairQ: vtQBuf,
        vtPairF: vtFBuf,
        counters: cntBuf,
        maxVtPairs: overrideMaxVt > 0 ? Int(overrideMaxVt) : nil
    )
    guard ok else { return -1 }
    cmdBox.hasEncodedWork = true
    return 1
}

@_cdecl("fcd_metal_encode_directed_vt_nearest")
public func fcd_metal_encode_directed_vt_nearest(
    _ ptr: UnsafeMutableRawPointer?,
    _ cmdPtr: UnsafeMutableRawPointer?,
    _ targetBufPtr: UnsafeRawPointer?,
    _ queryBufPtr: UnsafeRawPointer?,
    _ activeMaskBufPtr: UnsafeRawPointer?,
    _ queryRadius: Float,
    _ nearestFaceBufPtr: UnsafeRawPointer?,
    _ nearestDist2BufPtr: UnsafeRawPointer?
) -> Int32 {
    guard let ptr = ptr, let cmdPtr = cmdPtr,
          let targetBufPtr = targetBufPtr, let queryBufPtr = queryBufPtr,
          let nearestFaceBufPtr = nearestFaceBufPtr else {
        return -1
    }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    guard case .directed(let directed) = box.kind else { return -1 }

    let cmdBox = Unmanaged<FcdMetalCommandBox>.fromOpaque(cmdPtr).takeUnretainedValue()
    guard let enc = cmdBox.prepareEncoder() else { return -1 }

    let targetBuf = Unmanaged<FcdMetalBufferBox>.fromOpaque(targetBufPtr).takeUnretainedValue().buffer
    let queryBuf = Unmanaged<FcdMetalBufferBox>.fromOpaque(queryBufPtr).takeUnretainedValue().buffer
    let maskBuf = activeMaskBufPtr.map { Unmanaged<FcdMetalBufferBox>.fromOpaque($0).takeUnretainedValue().buffer }
    let faceBuf = Unmanaged<FcdMetalBufferBox>.fromOpaque(nearestFaceBufPtr).takeUnretainedValue().buffer
    let dist2Buf = nearestDist2BufPtr.map { Unmanaged<FcdMetalBufferBox>.fromOpaque($0).takeUnretainedValue().buffer }

    let ok = directed.encodeDirectedVtNearest(
        encoder: enc,
        targetPositions: targetBuf,
        queryPositions: queryBuf,
        activeQueries: maskBuf,
        queryRadius: queryRadius,
        nearestFace: faceBuf,
        nearestDist2: dist2Buf
    )
    guard ok else { return -1 }
    cmdBox.hasEncodedWork = true
    return 1
}

@_cdecl("fcd_metal_command_buffer_run")
public func fcd_metal_command_buffer_run(
    _ cmdPtr: UnsafeMutableRawPointer?,
    _ outGpuMs: UnsafeMutablePointer<Double>?
) -> Int32 {
    guard let cmdPtr = cmdPtr else { return -1 }
    return autoreleasepool {
        let cmdBox = Unmanaged<FcdMetalCommandBox>.fromOpaque(cmdPtr).takeRetainedValue()
        cmdBox.finishEncoding()
        if !cmdBox.hasEncodedWork {
            outGpuMs?.pointee = 0.0
            return 0
        }
        cmdBox.cmd.commit()
        cmdBox.cmd.waitUntilCompleted()
        guard cmdBox.cmd.status == .completed else { return -1 }
        outGpuMs?.pointee = (cmdBox.cmd.gpuEndTime - cmdBox.cmd.gpuStartTime) * 1000.0
        return 0
    }
}
