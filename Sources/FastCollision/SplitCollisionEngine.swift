import Foundation
import Metal

/// Per-class configuration for `SplitCollisionEngine` (self or external contact search).
public struct SplitSearchConfig {
    /// Backend for this search (`.stKnn`, `.meshletKnn`, or `.signedTransport`).
    public var backend: CollisionBackend
    /// Nearest candidates kept per query (4 or 8).
    public var topK: Int
    /// Optional query radius override (`<= 0` uses the default radius).
    public var queryRadius: Float
    /// ST-kNN spatial discovery source and stride.
    public var stDiscovery: StDiscovery
    public var hashStride: Int
    /// Meshlet-kNN high-recall preset.
    public var meshletHighRecall: Bool
    /// ST-kNN reduced Tier-3 fast propagation budget.
    public var fastBudget: Bool
    /// Standalone Signed Transport previous-ID reuse.
    public var signedTransportReuse: Bool

    public init(
        backend: CollisionBackend = .meshletKnn,
        topK: Int = 4,
        queryRadius: Float = 0.0075,
        hashStride: Int = 2,
        meshletHighRecall: Bool = false,
        fastBudget: Bool = false,
        stDiscovery: StDiscovery = .hash,
        signedTransportReuse: Bool = false
    ) {
        self.backend = backend
        self.topK = topK == 8 ? 8 : 4
        self.queryRadius = queryRadius
        self.stDiscovery = stDiscovery
        self.hashStride = hashStride
        self.meshletHighRecall = meshletHighRecall
        self.fastBudget = fastBudget
        self.signedTransportReuse = signedTransportReuse
    }
}

/// Independent self-contact and external-contact collision detector on Metal.
///
/// Mirrors the CUDA split interface: each search reserves its own Top-4 or Top-8 cache per query
/// so dense same-body contacts cannot crowd out cross-body (inter-layer / rigid-deformable) contacts.
public final class SplitCollisionEngine {
    public let mesh: CollisionMesh
    public let selfEngine: FastCollisionEngine?
    public let externalEngine: FastCollisionEngine?

    public init(
        device: MTLDevice,
        queue: MTLCommandQueue? = nil,
        mesh: CollisionMesh,
        bodyIds: [UInt32],
        selfSearch: SplitSearchConfig? = SplitSearchConfig(backend: .meshletKnn, topK: 4),
        externalSearch: SplitSearchConfig? = SplitSearchConfig(backend: .meshletKnn, topK: 4),
        maxVtPairs: Int = 0,
        maxEePairs: Int = 0
    ) throws {
        guard selfSearch != nil || externalSearch != nil else {
            throw NSError(domain: "FastCollision", code: 6,
                          userInfo: [NSLocalizedDescriptionKey: "SplitCollisionEngine requires at least one enabled search"])
        }
        let sharedQueue = queue ?? device.makeCommandQueue()!
        self.mesh = mesh

        func makeEngine(_ spec: SplitSearchConfig?, filter: CollisionBodyFilter) throws -> FastCollisionEngine? {
            guard let spec else { return nil }
            guard spec.backend == .stKnn || spec.backend == .meshletKnn || spec.backend == .signedTransport else {
                throw NSError(domain: "FastCollision", code: 7,
                              userInfo: [NSLocalizedDescriptionKey: "SplitCollisionEngine supports .stKnn, .meshletKnn, and .signedTransport backends"])
            }
            let cfg = CollisionConfig(
                backend: spec.backend,
                queryRadius: spec.queryRadius,
                maxVtPairs: maxVtPairs,
                maxEePairs: maxEePairs,
                hashStride: spec.hashStride,
                meshletHighRecall: spec.meshletHighRecall,
                fastBudget: spec.fastBudget,
                stTopK: spec.topK,
                bodyFilter: filter,
                signedTransportReuse: spec.signedTransportReuse,
                stDiscovery: spec.stDiscovery,
                signedTransportTopK: spec.topK
            )
            return try FastCollisionEngine(device: device, queue: sharedQueue, mesh: mesh, config: cfg, bodyIds: bodyIds)
        }

        self.selfEngine = try makeEngine(selfSearch, filter: .selfOnly)
        self.externalEngine = try makeEngine(externalSearch, filter: .externalOnly)
    }

    public func reset() {
        selfEngine?.reset()
        externalEngine?.reset()
    }

    /// Update the active backend (`stKnn` or `meshletKnn`) on all enabled sub-engines.
    public func setBackend(_ backend: CollisionBackend) {
        precondition(backend == .stKnn || backend == .meshletKnn,
                     "SplitCollisionEngine supports .stKnn and .meshletKnn backends")
        selfEngine?.config.backend = backend
        externalEngine?.config.backend = backend
    }

    /// Encode both enabled searches into a single combined pair list + counter buffer with zero copy.
    /// Because self and external classes are disjoint, the combined output contains no duplicate pairs.
    @discardableResult
    public func encodeCombinedDetect(
        encoder enc: MTLComputeCommandEncoder,
        positions bufPos: MTLBuffer,
        queryRadius: Float? = nil,
        vtPairV: MTLBuffer,
        vtPairF: MTLBuffer,
        eePair0: MTLBuffer,
        eePair1: MTLBuffer,
        counters: MTLBuffer,
        maxVtPairs: Int? = nil,
        maxEePairs: Int? = nil
    ) -> Bool {
        var ranFirst = false
        if let eng = selfEngine {
            eng.encodeDetect(
                encoder: enc,
                positions: bufPos,
                queryRadius: queryRadius,
                vtPairV: vtPairV,
                vtPairF: vtPairF,
                eePair0: eePair0,
                eePair1: eePair1,
                counters: counters,
                maxVtPairs: maxVtPairs,
                maxEePairs: maxEePairs,
                preserveCounters: false
            )
            ranFirst = true
        }
        if let eng = externalEngine {
            if ranFirst {
                enc.memoryBarrier(scope: .buffers)
            }
            eng.encodeDetect(
                encoder: enc,
                positions: bufPos,
                queryRadius: queryRadius,
                vtPairV: vtPairV,
                vtPairF: vtPairF,
                eePair0: eePair0,
                eePair1: eePair1,
                counters: counters,
                maxVtPairs: maxVtPairs,
                maxEePairs: maxEePairs,
                preserveCounters: ranFirst
            )
            ranFirst = true
        }
        return ranFirst
    }

    /// Standalone synchronous detection returning separate self and external results.
    public func detect(positions: [Float], queryRadius: Float? = nil) -> (selfContacts: CollisionResult?, externalContacts: CollisionResult?) {
        let selfRes = selfEngine?.detect(positions: positions, queryRadius: queryRadius)
        let extRes = externalEngine?.detect(positions: positions, queryRadius: queryRadius)
        return (selfRes, extRes)
    }
}
