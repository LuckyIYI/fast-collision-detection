import FastCollision
import Foundation
import Metal
import simd

struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

func check(_ condition: Bool, _ message: String) throws {
    if !condition { throw Failure(message) }
}

// Finish the comparison even if the proposed boundary is falsified.
var counterexamples = [String]()
func expect(_ condition: Bool, _ message: String) {
    if !condition { counterexamples.append(message) }
}

let pack = ExactCpuOracle.packKey

func pairID(_ key: UInt64) -> String { "\(key >> 32):\(UInt32(truncatingIfNeeded: key))" }
func number(_ x: Float) -> String { String(format: "%.4f", x) }

struct Mode {
    let name: String
    let backend: CollisionBackend
    var stride = 1
    var high = false
    var fast = false

    func engine(_ device: MTLDevice, _ mesh: CollisionMesh, _ k: Int) throws -> FastCollisionEngine {
        let cfg = CollisionConfig(backend: backend, queryRadius: radius, hashStride: stride,
                                  bvhStride: 1, bvhTopK: k, meshletHighRecall: high,
                                  fastBudget: fast, stTopK: k)
        return try FastCollisionEngine(device: device, mesh: mesh, config: cfg)
    }
}

let modes = [
    Mode(name: "bvh8", backend: .bvh8),
    Mode(name: "meshlet", backend: .meshletKnn, stride: 6),
    Mode(name: "meshlet-high", backend: .meshletKnn, stride: 6, high: true),
    Mode(name: "hash2", backend: .stKnn, stride: 2),
    Mode(name: "hash6-fast", backend: .stKnn, stride: 6, fast: true)
]

// Read the pinned implementation's shared buffers *after* synchronous detect.
// Fail if storage changes. Guessing from t % stride would miss motion refreshes.
func didRefresh(_ engine: FastCollisionEngine, _ t: Int) throws -> Bool {
    switch engine.config.backend {
    case .meshletKnn:
        guard let storage = Mirror(reflecting: engine).descendant("meshletKnn", "some", "bufDoDiscFlag") as? MTLBuffer
        else { throw Failure("missing Meshlet discovery observer") }
        return storage.contents().assumingMemoryBound(to: UInt32.self)[t & 1] != 0
    case .stKnn:
        guard let storage = Mirror(reflecting: engine).descendant("bufStDoHashFlag") as? MTLBuffer
        else { throw Failure("missing Hash build observer") }
        let state = storage.contents().assumingMemoryBound(to: UInt32.self)
        return state[2] == UInt32(t) && state[3] != 0
    default:
        return true // exact BVH8 stride one
    }
}

struct Pairs {
    let vt, ee: Set<UInt64>
    init(_ result: CollisionResult, _ engine: FastCollisionEngine) throws {
        vt = Set(zip(result.vtV, result.vtF).map(pack))
        ee = Set(zip(result.ee0, result.ee1).map(pack))
        try check(engine.lastFoundVtCount == result.vtV.count && engine.lastFoundEeCount == result.ee0.count,
                  "output overflow, found \(engine.lastFoundVtCount)/\(engine.lastFoundEeCount), returned \(result.vtV.count)/\(result.ee0.count)")
        try check(vt.count == result.vtV.count && ee.count == result.ee0.count, "duplicate output")
    }
}

func coverage(_ groups: [TieGroup], _ current: Set<UInt64>, _ window: Set<UInt64>) -> String {
    func hits(_ keys: Set<UInt64>) -> Int {
        groups.reduce(0) { $0 + min($1.slots, keys.intersection($1.members).count) }
    }
    return "\(hits(current))/\(hits(window))/\(groups.reduce(0) { $0 + $1.slots })"
}

// A one-substep normal impulse for two parallel rigid patches of equal mass.
// The three upper vertices project strictly inside face 0. Any of those VT
// constraints has precisely the same Jacobian in this one-dimensional release.
func releaseGap(_ gap: Float, _ closingVelocity: Float, _ pairs: Set<UInt64>) -> Float {
    let active = (3...5).contains { pairs.contains(pack(UInt32($0), 0)) }
    let margin: Float = 0.02 // radii
    let freeGap = gap + closingVelocity // radii, with dt measured in substeps
    return active ? max(margin, freeGap) : freeGap
}

func runFold(_ fold: Fold, _ device: MTLDevice?, _ k: Int) throws {
    let frames = fold.gaps.map(fold.positions)
    let mesh = CollisionMesh(restPositions: frames[0], faces: fold.faces)
    let refs = frames.map { ExactCpuOracle.evaluate(mesh: mesh, pos: $0, queryRadius: radius, topK: k) }
    let cross = fold.crossing, last = cross.step - 1
    print("scene \(fold.name) K=\(k) r_mm=7.5 mean_h_mm=\(number(1000 * mesh.avgEdgeLen)) prescribed_crossing=\(last)+\(number(cross.fraction))")
    for t in frames.indices {
        let ref = refs[t]
        let dp = t == 0 ? 0 : (0..<mesh.vertexCount).map { v in
            simd_distance(ExactCpuOracle.readV3(frames[t], v), ExactCpuOracle.readV3(frames[t-1], v)) / radius
        }.max()!
        try check(dp < 0.241, "single-step motion exceeded designed limit")
        try check(ref.vtAllCount == ref.vtTopK.count && ref.eeAllCount == ref.eeTopK.count,
                  "unexpected K saturation in the two-triangle case")
        print("oracle t=\(t) gap/r=\(number(fold.gaps[t])) max_dx/r=\(number(dp)) VT=\(ref.vtAllCount) EE=\(ref.eeAllCount) critical=\(ref.vtCrit.count)/\(ref.eeCrit.count)")
    }
    let witness = pack(3, 0)
    try check(refs[last].vtCrit.contains(witness) && fold.gaps[last] > 0, "no pre-crossing critical VT")
    let velocity = fold.gaps[last] - fold.gaps[last-1]
    let free = releaseGap(fold.gaps[last], velocity, [])
    let constrained = releaseGap(fold.gaps[last], velocity, refs[last].vtCrit)
    try check(abs(free - fold.gaps[cross.step]) < 1e-6 && free < 0 && constrained > 0, "release control failed")
    print("CPU release from=\(last) empty_gap/r=\(number(free)) oracle_gap/r=\(number(constrained))")
    guard let device else { return }
    for mode in modes {
        let engine = try mode.engine(device, mesh, k)
        var history = [Pairs]()
        var firstMiss = true
        var lastDiscovery = 0
        for t in frames.indices {
            let pairs = try Pairs(engine.detect(positions: frames[t]), engine)
            let refresh = try didRefresh(engine, t)
            let excursion = abs(fold.gaps[t] - fold.gaps[lastDiscovery]) / 2
            if mode.backend == .meshletKnn {
                let scheduled = t == 0 || t - lastDiscovery == 6
                expect(refresh == (scheduled || excursion > 0.45), "\(fold.name) \(mode.name) K=\(k) unexpected refresh at \(t)")
            }
            if refresh { lastDiscovery = t }
            history.append(pairs)
            let vtWindow = history.suffix(3).reduce(into: Set<UInt64>()) { $0.formUnion($1.vt) }
            let eeWindow = history.suffix(3).reduce(into: Set<UInt64>()) { $0.formUnion($1.ee) }
            let ref = refs[t]
            let scores = [coverage(ref.vtTopKGroups, pairs.vt, vtWindow), coverage(ref.eeTopKGroups, pairs.ee, eeWindow),
                          coverage(ref.vtCritGroups, pairs.vt, vtWindow), coverage(ref.eeCritGroups, pairs.ee, eeWindow)]
            print("\(mode.name) t=\(t) refresh=\(refresh ? 1 : 0) excursion/r=\(number(excursion)) \(scores.joined(separator: " "))")
            try check(pairs.vt.isSubset(of: ref.vtTopK) && pairs.ee.isSubset(of: ref.eeTopK), "out-of-contract pair")
            if pairs.vt != ref.vtTopK || pairs.ee != ref.eeTopK {
                try check(mode.backend != .bvh8, "exact BVH8 differs from CPU")
                if firstMiss {
                    let vt = ref.vtTopK.subtracting(pairs.vt).sorted().map(pairID)
                    let ee = ref.eeTopK.subtracting(pairs.ee).sorted().map(pairID)
                    print("first_miss \(mode.name) t=\(t) VT=\(vt) EE=\(ee)")
                    firstMiss = false
                }
            }
            if mode.backend == .meshletKnn && t == cross.step && fold.name != "cold-024" {
                expect(refresh && pairs.vt.contains(witness), "\(fold.name) \(mode.name) K=\(k) no post-crossing discovery of VT 3:0")
            }
            if t == last {
                let released = releaseGap(fold.gaps[t], velocity, pairs.vt)
                print("release \(mode.name) from=\(t) solved_gap/r=\(number(released)) crossed=\(released < 0)")
                if mode.backend == .meshletKnn {
                    expect((released < 0) == (fold.name != "cold-024"), "\(fold.name) \(mode.name) K=\(k) release boundary changed")
                }
            }
            if mode.backend == .meshletKnn && fold.name == "return-022" && t == 7 {
                expect(!pairs.vt.contains(witness) && vtWindow.contains(witness), "\(mode.name) K=\(k) window did not mask VT 3:0")
            }
        }
        print("capacity \(mode.name) VT=\(engine.maxVtPairs) EE=\(engine.maxEePairs) dropped=0")
    }
}

func runFine(_ device: MTLDevice?, _ k: Int) throws {
    let (mesh, q, f) = finePatch()
    let p = mesh.restPositions
    let refs = ExactCpuOracle.evaluate(mesh: mesh, pos: p, queryRadius: radius, topK: k)
    let faceIDs = mesh.faces
    let point = ExactCpuOracle.readV3(p, q)
    var ring = Set<Int>()
    for e in 0..<mesh.edgeCount {
        let a = Int(mesh.edges[2*e]), b = Int(mesh.edges[2*e+1])
        if a == q { ring.insert(b) }
        if b == q { ring.insert(a) }
    }
    var localCloser = 0, nonlocalCloser = 0, excluded = 0
    let targetZ = p[3 * Int(faceIDs[3*f]) + 2]
    let gap = targetZ - point.z
    for i in 0..<f {
        let ids = faceIDs[(3*i)..<(3*i+3)].map(Int.init)
        if ids.contains(q) { continue }
        let v = ids.map { ExactCpuOracle.readV3(p, $0) }
        let d2 = ExactCpuOracle.triDistSq(v[0], v[1], v[2], point)
        if d2 >= radius * radius { continue }
        let local = !ring.isDisjoint(with: ids)
        if local && d2 >= ExactCpuOracle.creaseR2 { excluded += 1 }
        else if d2 < gap * gap {
            if local { localCloser += 1 } else { nonlocalCloser += 1 }
        }
    }
    let id = pack(UInt32(q), UInt32(f))
    let ranked = refs.vtTopK.contains(id)
    print("fine K=\(k) VT=\(pairID(id)) mean_h_mm=\(number(1000 * mesh.avgEdgeLen)) closer_local=\(localCloser) closer_nonlocal=\(nonlocalCloser) excluded_1ring=\(excluded) ranked=\(ranked)")
    try check(ranked == (k == 8) && localCloser + nonlocalCloser == 4 && excluded > 0 && nonlocalCloser > 0, "fine rank/filter control failed")
    guard let device else { return }
    for mode in modes {
        let engine = try mode.engine(device, mesh, k)
        let pairs = try Pairs(engine.detect(positions: p), engine)
        print("fine \(mode.name) refresh=\(try didRefresh(engine, 0)) emitted=\(pairs.vt.contains(id)) dropped=0")
        if mode.backend == .bvh8 { try check(pairs.vt.contains(id) == ranked, "BVH8 fine rank differs from CPU") }
    }
}

do {
    setlinebuf(stdout)
    let cpuOnly = CommandLine.arguments.dropFirst().elementsEqual(["--cpu"])
    let device = cpuOnly ? nil : MTLCreateSystemDefaultDevice()
    try check(cpuOnly || device != nil, "no Metal device available")
    print("device=\(device?.name ?? "CPU only") scores=current_hits/window_hits/slots for VT EE critical_VT critical_EE")
    for k in [4, 8] {
        for fold in folds { try runFold(fold, device, k) }
        try runFine(device, k)
    }
    try check(counterexamples.isEmpty, counterexamples.joined(separator: "\n"))
    print(cpuOnly ? "PASS CPU geometry, oracle and release controls" : "PASS Metal and CPU fold checks")
} catch {
    fputs("FAIL \(error)\n", stderr)
    exit(1)
}
