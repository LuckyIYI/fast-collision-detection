import FastCollisionCore
import Foundation
import Metal

enum SignedTransportError: Error {
    case invalidMesh, missingShader, allocationFailed, unsupportedDispatch
}

final class SignedTopology {
    private let handle: OpaquePointer
    var view: FcdSignedView { fcd_core_signed_view(handle) }

    init(_ mesh: CollisionMesh) throws {
        let nv = mesh.vertexCount, nt = mesh.faceCount, ne = mesh.edgeCount
        guard nv > 0, max(nv, nt, ne) < 1 << 24, mesh.restPositions.count == 3 * nv,
              mesh.faces.count == 3 * nt, mesh.edges.count == 2 * ne, mesh.compIds.count == nv,
              let plan = fcd_core_signed_build(mesh.restPositions, UInt32(nv), mesh.faces, UInt32(nt),
                                               mesh.edges, UInt32(ne), mesh.compIds) else {
            throw SignedTransportError.invalidMesh
        }
        handle = plan
    }

    deinit { fcd_core_signed_destroy(handle) }
}

private struct SignedParams {
    var nv, nt, ne, leafT, leafE, bandsT, bandsE, outerT: UInt32
    var outerE, preserve, capacityT, capacityE: UInt32
    var radius: Float
    var reuse: UInt32
}

private final class SignedPrograms {
    private static let lock = NSLock()
    private static let cache = NSCache<NSString, SignedPrograms>()
    let deposit, combine, query: MTLComputePipelineState

    static func load(_ device: MTLDevice, direct: Bool, filter: CollisionBodyFilter) throws -> SignedPrograms {
        let key = "\(ObjectIdentifier(device))-\(direct)-\(filter.rawValue)" as NSString
        lock.lock()
        defer { lock.unlock() }
        if let cached = cache.object(forKey: key) { return cached }
        let result = try SignedPrograms(device, direct: direct, filter: filter)
        cache.setObject(result, forKey: key)
        return result
    }

    private init(_ device: MTLDevice, direct: Bool, filter: CollisionBodyFilter) throws {
        func resource(_ name: String, _ ext: String) throws -> String {
            guard let url = Bundle.module.url(forResource: name, withExtension: ext) else {
                throw SignedTransportError.missingShader
            }
            return try String(contentsOf: url, encoding: .utf8)
        }
        let source = try CollisionPipelines.inlineCommonHeader(
            resource("SignedTransport", "metal"), shaderName: "SignedTransport.metal",
            commonSrc: resource("fcd_gpu_common", "h"))
        let options = MTLCompileOptions()
        options.preprocessorMacros = ["DIRECT_RING": NSNumber(value: direct),
                                      "SIGNED_BODY": NSNumber(value: filter.rawValue)]
        let library = try device.makeLibrary(source: source, options: options)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else { throw SignedTransportError.missingShader }
            return try device.makeComputePipelineState(function: fn)
        }
        deposit = try pipeline("signedDeposit")
        combine = try pipeline("signedCombine")
        query = try pipeline("signedQuery")
        guard min(deposit.maxTotalThreadsPerThreadgroup, combine.maxTotalThreadsPerThreadgroup) >= 32 else {
            throw SignedTransportError.unsupportedDispatch
        }
    }
}

// The immutable ordering comes from the same C++17 plan used for host
// detection. Only material labels persist between poses when reuse is on.
final class SignedTransportWorkspace {
    private let programs: SignedPrograms
    private let params: SignedParams
    private let items, geometry, fine, bands, outer, order, directory, blocks: MTLBuffer
    private let bodies: MTLBuffer?
    private let emptyHistory: MTLBuffer
    private var previous: MTLBuffer?
    private var hasPrevious = false
    var reuseEnabled: Bool { previous != nil }

    func setReuse(_ enabled: Bool) throws {
        guard enabled != reuseEnabled else { return }
        if enabled {
            let bytes = 16 * (Int(params.nv) + Int(params.ne))
            let device = order.device
            guard bytes <= device.maxBufferLength,
                  let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw SignedTransportError.allocationFailed
            }
            // Also safe if a caller abandons a previously encoded command buffer.
            memset(buffer.contents(), 0xff, bytes)
            previous = buffer
        } else {
            previous = nil
        }
        reset()
    }

    // Do not overwrite a buffer which may still be in flight. The next
    // dispatch publishes a new register for every owner without reading it.
    func reset() { hasPrevious = false }

    init(device: MTLDevice, mesh: CollisionMesh, bodyIds: [UInt32]?, bodyFilter: CollisionBodyFilter) throws {
        let topology = try SignedTopology(mesh)
        defer { withExtendedLifetime(topology) {} }
        let view = topology.view
        let direct = view.rows == nil
        let nv = mesh.vertexCount, nt = mesh.faceCount, ne = mesh.edgeCount
        func words(_ n: Int) -> Int { (n + 31) / 32 }
        let lt = words(nt), le = words(ne)
        let bt = words(lt), be = words(le)
        let ot = words(bt), oe = words(be)
        params = SignedParams(nv: UInt32(nv), nt: UInt32(nt), ne: UInt32(ne),
                              leafT: UInt32(lt), leafE: UInt32(le), bandsT: UInt32(bt), bandsE: UInt32(be),
                              outerT: UInt32(ot), outerE: UInt32(oe), preserve: 0, capacityT: 0, capacityE: 0, radius: 0, reuse: 0)
        programs = try SignedPrograms.load(device, direct: direct, filter: bodyFilter)
        func reserve(_ bytes: Int) throws -> MTLBuffer {
            // Bind a valid placeholder even for an explicitly empty edge list.
            guard bytes <= device.maxBufferLength,
                  let buffer = device.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw SignedTransportError.allocationFailed
            }
            return buffer
        }
        func copy<T>(_ src: UnsafePointer<T>?, _ count: Int) throws -> MTLBuffer {
            let bytes = count * MemoryLayout<T>.stride
            let buffer = try reserve(bytes)
            if bytes != 0 { buffer.contents().copyMemory(from: src!, byteCount: bytes) }
            return buffer
        }
        emptyHistory = try reserve(16)
        order = try copy(view.vertices, nv)
        items = try reserve(16 * (nt + ne))
        if nt != 0 { items.contents().copyMemory(from: view.triangles!, byteCount: 16 * nt) }
        if ne != 0 { items.contents().advanced(by: 16 * nt).copyMemory(from: view.edges!, byteCount: 16 * ne) }
        if direct {
            directory = try copy(view.rings, nv)
            blocks = try copy(view.neighbours, 2 * ne)
        } else {
            directory = try copy(view.rows, nv + ne)
            blocks = try copy(view.blocks, Int(view.block_count))
        }
        if bodyFilter != .all {
            guard let ids = bodyIds, ids.count == nv else { throw SignedTransportError.invalidMesh }
            bodies = try ids.withUnsafeBufferPointer { try copy($0.baseAddress, nv) }
        } else {
            bodies = nil
        }
        geometry = try reserve(48 * nt + 32 * ne)
        // One field holds three float4 headers and seven 32-word columns.
        fine = try reserve(944 * (lt + le))
        bands = try reserve(944 * (bt + be))
        outer = try reserve(944 * (ot + oe))
    }

    func encodeDetect(
        encoder enc: MTLComputeCommandEncoder, positions: MTLBuffer, queryRadius: Float,
        vtPairV: MTLBuffer, vtPairF: MTLBuffer, eePair0: MTLBuffer, eePair1: MTLBuffer,
        counters: MTLBuffer, maxVtPairs: Int, maxEePairs: Int, preserveCounters: Bool
    ) {
        var p = params
        p.preserve = preserveCounters ? 1 : 0
        p.capacityT = UInt32(clamping: min(maxVtPairs, vtPairV.length / 4, vtPairF.length / 4))
        p.capacityE = UInt32(clamping: min(maxEePairs, eePair0.length / 4, eePair1.length / 4))
        p.radius = queryRadius
        p.reuse = previous == nil ? 0 : (hasPrevious ? 2 : 1)
        enc.setBytes(&p, length: MemoryLayout<SignedParams>.stride, index: 0)
        let buffers = [positions, items, geometry, fine, counters, bands, order, directory, blocks,
                       vtPairV, vtPairF, eePair0, eePair1, outer]
        for (i, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: i + 1) }
        if let bodies { enc.setBuffer(bodies, offset: 0, index: 15) }
        func dispatch(_ program: MTLComputePipelineState, _ groups: Int) {
            enc.setComputePipelineState(program)
            enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
        }
        dispatch(programs.deposit, max(1, Int(p.leafT + p.leafE)))
        var level: UInt32 = 0
        enc.setBytes(&level, length: 4, index: 16)
        if p.bandsT + p.bandsE > 0 { dispatch(programs.combine, Int(p.bandsT + p.bandsE)) }
        level = 1
        enc.setBytes(&level, length: 4, index: 16)
        if p.outerT + p.outerE > 0 { dispatch(programs.combine, Int(p.outerT + p.outerE)) }
        let width = min(programs.query.maxTotalThreadsPerThreadgroup, programs.query.threadExecutionWidth * 4)
        enc.setBuffer(previous ?? emptyHistory, offset: 0, index: 17)
        enc.setComputePipelineState(programs.query)
        enc.dispatchThreads(MTLSize(width: Int(p.nv + p.ne), height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        hasPrevious = previous != nil
    }
}
