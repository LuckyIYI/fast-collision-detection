import Foundation
import Metal

/// Immutable pipeline states may be shared by engines on the same Metal device.
final class CollisionPipelines {
    private static let cache: NSCache<NSString, CollisionPipelines> = {
        let cache = NSCache<NSString, CollisionPipelines>()
        cache.countLimit = 32
        return cache
    }()

    private static let creationLock = NSLock()

    static func load(
        device: MTLDevice, topK: Int, stTopK: Int = 4, swept: Bool, bodyFilter: CollisionBodyFilter = .all,
        ringMore: Bool = false
    ) throws -> CollisionPipelines {
        let key = "\(ObjectIdentifier(device))-\(topK)-\(stTopK)-\(swept)-\(bodyFilter.rawValue)-\(ringMore)" as NSString
        if let existing = cache.object(forKey: key) { return existing }
        // Several detectors can start together before the first compilation finishes.
        creationLock.lock()
        defer { creationLock.unlock() }
        if let existing = cache.object(forKey: key) { return existing }
        let result = try CollisionPipelines(device: device, topK: topK, stTopK: stTopK, swept: swept, bodyFilter: bodyFilter, ringMore: ringMore)
        cache.setObject(result, forKey: key)
        return result
    }

    /// BVH8 specialisation: Top-K per query, and whether the refit writes extrapolated positions.
    let topK: Int
    let stTopK: Int
    let swept: Bool
    let bodyFilter: CollisionBodyFilter
    /// Some vertex has more than 8 neighbors: queries follow the overflow lists in `vertAdjFull`.
    let ringMore: Bool

    static func inlineCommonHeader(_ source: String, shaderName: String, commonSrc: String) throws -> String {
        let lines = source.split(separator: "\n", omittingEmptySubsequences: false)
        var out: [String] = []
        out.reserveCapacity(lines.count + 2)
        var replaced = false
        for (idx, line) in lines.enumerated() {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.hasPrefix("#include") && trimmed.contains("\"fcd_gpu_common.h\"") {
                out.append("#line 1 \"fcd_gpu_common.h\"")
                out.append(commonSrc)
                out.append("#line \(idx + 2) \"\(shaderName)\"")
                replaced = true
            } else {
                out.append(String(line))
            }
        }
        guard replaced else {
            throw NSError(
                domain: "FastCollision",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Missing #include \"fcd_gpu_common.h\" in \(shaderName)"]
            )
        }
        return out.joined(separator: "\n")
    }
    private let device: MTLDevice
    private let stLib: MTLLibrary
    private let fastPsoLock = NSLock()
    let psoStCflCheck: MTLComputePipelineState
    let psoStCflCheckRemap: MTLComputePipelineState
    let psoStPackInsert: MTLComputePipelineState
    let psoStPackInsertRemap: MTLComputePipelineState
    // Indexed by (alwaysHash ? 4 : 0) | (remap ? 2 : 0) | (compactTopo ? 1 : 0).
    // Standard EE PSOs compile with kWideScan = true; fast-mode PSOs are compiled lazily with kFastMode = true, kWideScan = false.
    private let psoStVtTable: [MTLComputePipelineState]
    private let psoStEeTable: [MTLComputePipelineState]
    private var psoStVtFastTable: [MTLComputePipelineState?]
    private var psoStEeFastTable: [MTLComputePipelineState?]
    private let psoStEeLongTable: [MTLComputePipelineState]

    private static func buildStPso(
        device: MTLDevice, stLib: MTLLibrary, name: String,
        alwaysHash: Bool, remap: Bool, compactTopo: Bool, fastMode: Bool, wideScan: Bool = false,
        bodyFilter: CollisionBodyFilter = .all, ringMore: Bool
    ) throws -> MTLComputePipelineState {
        let fcv = MTLFunctionConstantValues()
        var h = alwaysHash
        var r = remap
        var c = compactTopo
        var fm = fastMode
        var w = wideScan
        var rm = ringMore
        var bf = (bodyFilter != .all)
        var ext = (bodyFilter == .externalOnly)
        fcv.setConstantValue(&h, type: .bool, index: 0)
        fcv.setConstantValue(&r, type: .bool, index: 1)
        fcv.setConstantValue(&c, type: .bool, index: 2)
        fcv.setConstantValue(&fm, type: .bool, index: 3)
        fcv.setConstantValue(&rm, type: .bool, index: 4)
        fcv.setConstantValue(&w, type: .bool, index: 5)
        fcv.setConstantValue(&bf, type: .bool, index: 6)
        fcv.setConstantValue(&ext, type: .bool, index: 7)
        let fn = try stLib.makeFunction(name: name, constantValues: fcv)
        return try device.makeComputePipelineState(function: fn)
    }

    func psoStVt(doHash: Bool, remap: Bool, compact: Bool, fastMode: Bool) -> MTLComputePipelineState {
        let idx = (doHash ? 4 : 0) | (remap ? 2 : 0) | (compact ? 1 : 0)
        if !fastMode { return psoStVtTable[idx] }
        fastPsoLock.lock()
        defer { fastPsoLock.unlock() }
        if let cached = psoStVtFastTable[idx] { return cached }
        let pso = try! Self.buildStPso(
            device: device, stLib: stLib, name: "st_prop_vt",
            alwaysHash: doHash, remap: remap, compactTopo: compact, fastMode: true,
            bodyFilter: bodyFilter, ringMore: ringMore
        )
        psoStVtFastTable[idx] = pso
        return pso
    }

    func psoStEe(doHash: Bool, remap: Bool, compact: Bool, fastMode: Bool) -> MTLComputePipelineState {
        let idx = (doHash ? 4 : 0) | (remap ? 2 : 0) | (compact ? 1 : 0)
        if !fastMode { return psoStEeTable[idx] }
        fastPsoLock.lock()
        defer { fastPsoLock.unlock() }
        if let cached = psoStEeFastTable[idx] { return cached }
        let pso = try! Self.buildStPso(
            device: device, stLib: stLib, name: "st_prop_ee",
            alwaysHash: doHash, remap: remap, compactTopo: compact, fastMode: true, wideScan: false,
            bodyFilter: bodyFilter, ringMore: ringMore
        )
        psoStEeFastTable[idx] = pso
        return pso
    }

    func psoStEeLong(doHash: Bool, remap: Bool, compact: Bool) -> MTLComputePipelineState {
        psoStEeLongTable[(doHash ? 4 : 0) | (remap ? 2 : 0) | (compact ? 1 : 0)]
    }
    let psoBvh8RefitBothBottom: MTLComputePipelineState
    let psoBvh8RefitBothUpper: MTLComputePipelineState
    let psoBvh8QueryBoth: MTLComputePipelineState
    let psoBvh8QueryBothBox: MTLComputePipelineState
    let psoBvh8CheckPredCfl: MTLComputePipelineState
    let psoBvh8PrepareCflIndirect: MTLComputePipelineState
    let psoGridClear: MTLComputePipelineState
    let psoGridCountPrims: MTLComputePipelineState
    let psoGridScanBlocks: MTLComputePipelineState
    let psoGridScanBlockSums: MTLComputePipelineState
    let psoGridAddInitCursor: MTLComputePipelineState
    let psoGridScatterPrims: MTLComputePipelineState
    let psoGridQueryBoth: MTLComputePipelineState

    private init(device: MTLDevice, topK: Int, stTopK: Int, swept: Bool, bodyFilter: CollisionBodyFilter, ringMore: Bool) throws {
        self.device = device
        self.topK = topK
        self.stTopK = stTopK
        self.swept = swept
        self.bodyFilter = bodyFilter
        self.ringMore = ringMore
        // Load bundled Metal shaders + shared cross-backend GPU common header
        guard let commonUrl = Bundle.module.url(forResource: "fcd_gpu_common", withExtension: "h"),
              let stUrl = Bundle.module.url(forResource: "StKnn", withExtension: "metal"),
              let bvhUrl = Bundle.module.url(forResource: "Bvh8", withExtension: "metal"),
              let gridUrl = Bundle.module.url(forResource: "GridHash", withExtension: "metal") else {
            throw NSError(domain: "FastCollision", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing bundled Metal shaders"])
        }
        let commonSrc = try String(contentsOf: commonUrl, encoding: .utf8)
        let stSrc = try Self.inlineCommonHeader(
            try String(contentsOf: stUrl, encoding: .utf8), shaderName: "StKnn.metal", commonSrc: commonSrc
        )
        let bvhSrc = try Self.inlineCommonHeader(
            try String(contentsOf: bvhUrl, encoding: .utf8), shaderName: "Bvh8.metal", commonSrc: commonSrc
        )
        let gridSrc = try Self.inlineCommonHeader(
            try String(contentsOf: gridUrl, encoding: .utf8), shaderName: "GridHash.metal", commonSrc: commonSrc
        )

        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_0
        if #available(macOS 15.0, *) { opts.mathMode = .fast } else { opts.fastMathEnabled = true }

        let stOpts = MTLCompileOptions()
        stOpts.languageVersion = .version3_0
        if #available(macOS 15.0, *) { stOpts.mathMode = .fast } else { stOpts.fastMathEnabled = true }
        if stTopK == 8 {
            stOpts.preprocessorMacros = ["FCD_ST_TOP_K": NSNumber(value: 8)]
        }

        let stLib = try device.makeLibrary(source: stSrc, options: stOpts)
        self.stLib = stLib
        let bvhOpts = opts.copy() as! MTLCompileOptions
        bvhOpts.preprocessorMacros = [
            "BVH8_TOP_K": NSNumber(value: topK),
            "BVH8_SWEPT": NSNumber(value: swept ? 1 : 0),
            "BVH8_RING_MORE": NSNumber(value: ringMore ? 1 : 0)
        ]
        let bvhLib = try device.makeLibrary(source: bvhSrc, options: bvhOpts)
        let gridOpts = opts.copy() as! MTLCompileOptions
        gridOpts.preprocessorMacros = ["GRID_RING_MORE": NSNumber(value: ringMore ? 1 : 0)]
        let gridLib = try device.makeLibrary(source: gridSrc, options: gridOpts)

        func makeStPso(_ name: String, alwaysHash: Bool, remap: Bool, compactTopo: Bool,
                       fastMode: Bool = false, wideScan: Bool = false) throws -> MTLComputePipelineState {
            try Self.buildStPso(
                device: device, stLib: stLib, name: name,
                alwaysHash: alwaysHash, remap: remap, compactTopo: compactTopo,
                fastMode: fastMode, wideScan: wideScan, bodyFilter: bodyFilter, ringMore: ringMore
            )
        }

        psoStCflCheck        = try makeStPso("st_cfl_check", alwaysHash: false, remap: false, compactTopo: false)
        psoStCflCheckRemap   = try makeStPso("st_cfl_check", alwaysHash: false, remap: true,  compactTopo: false)
        psoStPackInsert      = try makeStPso("st_pack_insert_hash", alwaysHash: false, remap: false, compactTopo: false)
        psoStPackInsertRemap = try makeStPso("st_pack_insert_hash", alwaysHash: false, remap: true,  compactTopo: false)

        var vtPsos: [MTLComputePipelineState] = []
        var eePsos: [MTLComputePipelineState] = []
        var eeLongPsos: [MTLComputePipelineState] = []
        vtPsos.reserveCapacity(8)
        eePsos.reserveCapacity(8)
        eeLongPsos.reserveCapacity(8)
        for idx in 0..<8 {
            let alwaysHash  = (idx & 4) != 0
            let remap       = (idx & 2) != 0
            let compactTopo = (idx & 1) != 0
            vtPsos.append(try makeStPso("st_prop_vt", alwaysHash: alwaysHash, remap: remap, compactTopo: compactTopo))
            eePsos.append(try makeStPso("st_prop_ee", alwaysHash: alwaysHash, remap: remap, compactTopo: compactTopo, wideScan: true))
            eeLongPsos.append(try makeStPso("st_prop_ee_long", alwaysHash: alwaysHash, remap: remap, compactTopo: compactTopo))
        }
        psoStVtTable = vtPsos
        psoStEeTable = eePsos
        psoStVtFastTable = Array(repeating: nil, count: 8)
        psoStEeFastTable = Array(repeating: nil, count: 8)
        psoStEeLongTable = eeLongPsos

        func makeBvh8QueryPso(boxTest: Bool) throws -> MTLComputePipelineState {
            let fcv = MTLFunctionConstantValues()
            var bt = boxTest
            fcv.setConstantValue(&bt, type: .bool, index: 0)
            let fn = try bvhLib.makeFunction(name: "bvh8_query_both", constantValues: fcv)
            return try device.makeComputePipelineState(function: fn)
        }

        psoBvh8RefitBothBottom   = try device.makeComputePipelineState(function: bvhLib.makeFunction(name: "bvh8_refit_both_bottom")!)
        psoBvh8RefitBothUpper    = try device.makeComputePipelineState(function: bvhLib.makeFunction(name: "bvh8_refit_both_upper")!)
        psoBvh8QueryBoth         = try makeBvh8QueryPso(boxTest: false)
        psoBvh8QueryBothBox      = try makeBvh8QueryPso(boxTest: true)
        psoBvh8CheckPredCfl      = try device.makeComputePipelineState(function: bvhLib.makeFunction(name: "bvh8_check_pred_cfl")!)
        psoBvh8PrepareCflIndirect = try device.makeComputePipelineState(function: bvhLib.makeFunction(name: "bvh8_prepare_cfl_indirect")!)

        psoGridClear         = try device.makeComputePipelineState(function: gridLib.makeFunction(name: "grid_clear")!)
        psoGridCountPrims    = try device.makeComputePipelineState(function: gridLib.makeFunction(name: "grid_count_prims")!)
        psoGridScanBlocks    = try device.makeComputePipelineState(function: gridLib.makeFunction(name: "grid_scan_blocks")!)
        psoGridScanBlockSums = try device.makeComputePipelineState(function: gridLib.makeFunction(name: "grid_scan_block_sums")!)
        psoGridAddInitCursor = try device.makeComputePipelineState(function: gridLib.makeFunction(name: "grid_add_and_init_cursor")!)
        psoGridScatterPrims  = try device.makeComputePipelineState(function: gridLib.makeFunction(name: "grid_scatter_prims")!)
        psoGridQueryBoth     = try device.makeComputePipelineState(function: gridLib.makeFunction(name: "grid_query_both")!)
    }
}
