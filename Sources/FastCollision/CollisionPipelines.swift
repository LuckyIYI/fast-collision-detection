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

    static func load(device: MTLDevice, topK: Int, swept: Bool, seedTopology: Int? = nil) throws -> CollisionPipelines {
        let key = "\(ObjectIdentifier(device))-\(topK)-\(swept)-\(seedTopology ?? -1)" as NSString
        if let existing = cache.object(forKey: key) { return existing }
        // Several detectors can start together before the first compilation finishes.
        creationLock.lock()
        defer { creationLock.unlock() }
        if let existing = cache.object(forKey: key) { return existing }
        let result = try CollisionPipelines(device: device, topK: topK, swept: swept, seedTopology: seedTopology)
        cache.setObject(result, forKey: key)
        return result
    }

    // The Metal shortlist scratch has one column per dispatched thread.
    static let wideSeedQueryThreads = 64

    /// BVH8 specialisation: Top-K per query, and whether the refit writes extrapolated positions.
    let topK: Int
    let swept: Bool
    let isSeeded: Bool

    private static func inlineCommonHeader(_ source: String, shaderName: String, commonSrc: String) throws -> String {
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
    let st: StPipelines?

    struct StPipelines {
        private let seedTopology: Int?
        let psoStCflCheck: MTLComputePipelineState
        let psoStCflCheckRemap: MTLComputePipelineState
        let psoStClear: MTLComputePipelineState
        let psoStClearRemap: MTLComputePipelineState
        let psoStPackInsert: MTLComputePipelineState
        // Indexed by (alwaysHash ? 4 : 0) | (remap ? 2 : 0) | (compactTopo ? 1 : 0).
        private let psoStVtTable: [MTLComputePipelineState]
        private let psoStEeTable: [MTLComputePipelineState]
        private let psoStEeLongTable: [MTLComputePipelineState]

        private func queryVariant(doHash: Bool, remap: Bool, compact: Bool) -> Int {
            if seedTopology != nil { return 0 }
            return (doHash ? 4 : 0) | (remap ? 2 : 0) | (compact ? 1 : 0)
        }

        func psoStVt(doHash: Bool, remap: Bool, compact: Bool) -> MTLComputePipelineState {
            psoStVtTable[queryVariant(doHash: doHash, remap: remap, compact: compact)]
        }

        func psoStEe(doHash: Bool, remap: Bool, compact: Bool) -> MTLComputePipelineState {
            psoStEeTable[queryVariant(doHash: doHash, remap: remap, compact: compact)]
        }

        func psoStEeLong(doHash: Bool, remap: Bool, compact: Bool) -> MTLComputePipelineState {
            psoStEeLongTable[queryVariant(doHash: doHash, remap: remap, compact: compact)]
        }

        fileprivate init(device: MTLDevice, library: MTLLibrary, topK: Int, seedTopology: Int?) throws {
            self.seedTopology = seedTopology
            let seeded = seedTopology != nil
            func makeStPso(_ name: String, alwaysHash: Bool, remap: Bool, compactTopo: Bool) throws -> MTLComputePipelineState {
                let fcv = MTLFunctionConstantValues()
                var h = alwaysHash
                var r = remap
                var c = compactTopo
                fcv.setConstantValue(&h, type: .bool, index: 0)
                fcv.setConstantValue(&r, type: .bool, index: 1)
                fcv.setConstantValue(&c, type: .bool, index: 2)
                var useSeeds = seeded
                fcv.setConstantValue(&useSeeds, type: .bool, index: 3)
                var width = UInt32(seeded ? topK : 0)
                fcv.setConstantValue(&width, type: .uint, index: 4)
                let fn = try library.makeFunction(name: name, constantValues: fcv)
                return try device.makeComputePipelineState(function: fn)
            }

            psoStCflCheck      = try makeStPso("st_cfl_check", alwaysHash: false, remap: false, compactTopo: false)
            psoStCflCheckRemap = try makeStPso("st_cfl_check", alwaysHash: false, remap: true,  compactTopo: false)
            psoStClear         = try makeStPso("st_clear_hash", alwaysHash: false, remap: false, compactTopo: false)
            psoStClearRemap    = try makeStPso("st_clear_hash", alwaysHash: false, remap: true,  compactTopo: false)
            psoStPackInsert    = try device.makeComputePipelineState(function: library.makeFunction(name: "st_pack_insert_hash")!)

            var vtPsos: [MTLComputePipelineState] = []
            var eePsos: [MTLComputePipelineState] = []
            var eeLongPsos: [MTLComputePipelineState] = []
            vtPsos.reserveCapacity(8)
            eePsos.reserveCapacity(8)
            eeLongPsos.reserveCapacity(8)
            // The seeded kernel reads the dispatch-uniform hash bit, so one mesh layout needs one variant.
            let variants = seedTopology.map { [$0] } ?? Array(0..<8)
            for idx in variants {
                let alwaysHash  = (idx & 4) != 0
                let remap       = (idx & 2) != 0
                let compactTopo = (idx & 1) != 0
                vtPsos.append(try makeStPso("st_prop_vt", alwaysHash: alwaysHash, remap: remap, compactTopo: compactTopo))
                eePsos.append(try makeStPso("st_prop_ee", alwaysHash: alwaysHash, remap: remap, compactTopo: compactTopo))
                eeLongPsos.append(try makeStPso("st_prop_ee_long", alwaysHash: alwaysHash, remap: remap, compactTopo: compactTopo))
            }
            psoStVtTable = vtPsos
            psoStEeTable = eePsos
            psoStEeLongTable = eeLongPsos
        }
    }

    let psoBvh8RefitBothBottom: MTLComputePipelineState
    let psoBvh8RefitBothUpper: MTLComputePipelineState
    let seedCandidates: MTLComputePipelineState?
    let psoBvh8QueryBoth: MTLComputePipelineState
    let psoBvh8QueryBothBox: MTLComputePipelineState
    let psoBvh8PrepareCflIndirect: MTLComputePipelineState
    let grid: GridPipelines?

    struct GridPipelines {
        let clear: MTLComputePipelineState
        let countPrims: MTLComputePipelineState
        let scanBlocks: MTLComputePipelineState
        let scanBlockSums: MTLComputePipelineState
        let addInitCursor: MTLComputePipelineState
        let scatterPrims: MTLComputePipelineState
        let queryBoth: MTLComputePipelineState

        fileprivate init(device: MTLDevice, library: MTLLibrary) throws {
            func pipeline(_ name: String) throws -> MTLComputePipelineState {
                try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
            }
            clear = try pipeline("grid_clear")
            countPrims = try pipeline("grid_count_prims")
            scanBlocks = try pipeline("grid_scan_blocks")
            scanBlockSums = try pipeline("grid_scan_block_sums")
            addInitCursor = try pipeline("grid_add_and_init_cursor")
            scatterPrims = try pipeline("grid_scatter_prims")
            queryBoth = try pipeline("grid_query_both")
        }
    }

    private init(device: MTLDevice, topK: Int, swept: Bool, seedTopology: Int? = nil) throws {
        let seeded = seedTopology != nil
        self.isSeeded = seeded
        self.topK = topK
        self.swept = swept
        // Load bundled Metal shaders + shared cross-backend GPU common header
        guard let commonUrl = Bundle.module.url(forResource: "fcd_gpu_common", withExtension: "h"),
              let stUrl = Bundle.module.url(forResource: "StKnn", withExtension: "metal"),
              let bvhUrl = Bundle.module.url(forResource: "Bvh8", withExtension: "metal"),
              let gridUrl = Bundle.module.url(forResource: "GridHash", withExtension: "metal") else {
            throw NSError(domain: "FastCollision", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing bundled Metal shaders"])
        }
        let commonSrc = try String(contentsOf: commonUrl, encoding: .utf8)
        let bvhSrc = try Self.inlineCommonHeader(
            try String(contentsOf: bvhUrl, encoding: .utf8), shaderName: "Bvh8.metal", commonSrc: commonSrc
        )

        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_0
        if #available(macOS 15.0, *) { opts.mathMode = .fast } else { opts.fastMathEnabled = true }

        let dense = seeded && topK == 4
        if dense {
            st = nil
        } else {
            let stSrc = try Self.inlineCommonHeader(
                try String(contentsOf: stUrl, encoding: .utf8), shaderName: "StKnn.metal", commonSrc: commonSrc
            )
            let stLib = try device.makeLibrary(source: stSrc, options: opts)
            st = try StPipelines(device: device, library: stLib, topK: topK, seedTopology: seedTopology)
        }
        let bvhOpts = opts.copy() as! MTLCompileOptions
        bvhOpts.preprocessorMacros = [
            "BVH8_TOP_K": NSNumber(value: topK),
            "BVH8_DENSE_TOP4": NSNumber(value: seeded && topK == 4 ? 1 : 0),
            "BVH8_SEED_THREADS": NSNumber(value: seeded && topK == 16 ? Self.wideSeedQueryThreads : 0),
            "BVH8_SWEPT": NSNumber(value: swept ? 1 : 0)
        ]
        let bvhLib = try device.makeLibrary(source: bvhSrc, options: bvhOpts)

        func makeBvh8QueryPso(boxTest: Bool) throws -> MTLComputePipelineState {
            let fcv = MTLFunctionConstantValues()
            var bt = boxTest
            fcv.setConstantValue(&bt, type: .bool, index: 0)
            let fn = try bvhLib.makeFunction(name: "bvh8_query_both", constantValues: fcv)
            return try device.makeComputePipelineState(function: fn)
        }

        psoBvh8RefitBothBottom   = try device.makeComputePipelineState(function: bvhLib.makeFunction(name: "bvh8_refit_both_bottom")!)
        psoBvh8RefitBothUpper    = try device.makeComputePipelineState(function: bvhLib.makeFunction(name: "bvh8_refit_both_upper")!)
        seedCandidates = seeded && !dense ? try device.makeComputePipelineState(function: bvhLib.makeFunction(name: "bvh8_seed_candidates")!) : nil
        psoBvh8QueryBoth         = try makeBvh8QueryPso(boxTest: false)
        psoBvh8QueryBothBox      = try makeBvh8QueryPso(boxTest: true)
        psoBvh8PrepareCflIndirect = try device.makeComputePipelineState(function: bvhLib.makeFunction(name: "bvh8_prepare_cfl_indirect")!)

        if seeded {
            grid = nil
        } else {
            let gridSrc = try Self.inlineCommonHeader(
                try String(contentsOf: gridUrl, encoding: .utf8), shaderName: "GridHash.metal", commonSrc: commonSrc
            )
            let gridLib = try device.makeLibrary(source: gridSrc, options: opts)
            grid = try GridPipelines(device: device, library: gridLib)
        }
    }
}
