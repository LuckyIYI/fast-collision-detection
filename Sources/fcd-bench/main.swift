import Foundation
import Metal
import FastCollision

struct AlgoScore {
    let label: String
    var totalMs: Double = 0
    var vtCritSum: Double = 0
    var eeCritSum: Double = 0
    var vtRecSum: Double = 0
    var eeRecSum: Double = 0
    var bloatSum: Double = 0
    var invalidCount: Int = 0
    var sceneCount: Int = 0
}

// Parse optional `--json <path>` and `--top-k <4|8>`
var jsonOutPath: String? = nil
var benchTopK: Int = 4
let args = CommandLine.arguments
if let idx = args.firstIndex(of: "--json"), idx + 1 < args.count {
    jsonOutPath = args[idx + 1]
}
if let idx = args.firstIndex(of: "--top-k"), idx + 1 < args.count, let v = Int(args[idx + 1]) {
    benchTopK = v
}
// External-detector options shared with fcd-bench-cuda (formats in BenchInterchange.swift): `--export-frames <path>`
// writes the suite as FCD-FRM1 and exits; `--score-pairs <path>` grades an FCD-PR01 stream under `--label <name>`.
let pairsPath = interchangeOption("--score-pairs")
let externalLabel = interchangeOption("--label") ?? "external"
if let path = interchangeOption("--export-frames") {
    let exported = pairsPath == nil && exportFrames(makeScenarios(), to: path) {
        CollisionMesh(restPositions: $0.restPos, faces: $0.faces).edges
    }
    if !exported { fputs("ERROR: Frame export failed.\n", stderr) }
    exit(exported ? 0 : 2)
}
var pairInput: PairStreamReader? = nil
if let path = pairsPath {
    guard let input = PairStreamReader(path: path) else {
        fputs("ERROR: Invalid pair stream header.\n", stderr)
        exit(2)
    }
    pairInput = input
}
let external = pairInput != nil

guard let device = MTLCreateSystemDefaultDevice() else {
    fputs("ERROR: No Metal device available.\n", stderr)
    exit(2)
}

let deviceName = external ? "External detector" : device.name
print("# FastCollision Benchmark Scoreboard (`\(deviceName)`)")
print("Independent frozen CPU spatial-hash oracle | \(external ? "External" : "Median-of-3 GPU") timing | 3-substep temporal recall | VT + EE\n")

let scenarios = makeScenarios()
var algoSpecs: [(label: String, backend: CollisionBackend, hashStride: Int, bvhStride: Int, bvhHighRecall: Bool, meshletHighRecall: Bool, meshletSpatial: Bool, fastBudget: Bool)] = [
    ("bvh8 (exact, s=1)",       .bvh8,       2, 1, false, false, false, false),
    ("bvh8 (amort, s=2)",       .bvh8,       2, 2, false, false, false, false),
    ("st-knn (hash s=2)",       .stKnn,      2, 1, false, false, false, false),
    ("st-knn (fast, s=6)",      .stKnn,      6, 1, false, false, false, true),
    ("st-knn (hash s=1)",       .stKnn,      1, 1, false, false, false, false),
    ("grid-hash (exact)",       .gridHash,   1, 1, false, false, false, false),
    ("meshlet-knn (s=6)",       .meshletKnn, 1, 1, false, false, false, false),
    ("meshlet-knn (s=6, high)", .meshletKnn, 1, 1, false, true,  false, false),
]
if external { algoSpecs = [(externalLabel, .stKnn, 1, 1, false, false, false, false)] }
// Keep every standard row and the default scoreboard unchanged.
if !external && benchTopK == 4 && args.contains("--bvh8-high") {
    algoSpecs.insert(("bvh8 (s=2, high)", .bvh8, 2, 2, true, false, false, false), at: 2)
}
if !external && benchTopK == 4 && args.contains("--meshlet-spatial") {
    algoSpecs.append(("meshlet-knn (s=6, spatial)", .meshletKnn, 1, 1, false, true, true, false))
}
// The standard stride-one BVH8 row retains history. Its reset control
// and the Signed Transport rows use the same frames, radius and Top-K.
enum History { case standard, reset, signedReuse, signedDiscovery, signedExact }
var runs = algoSpecs.map { (spec: $0, history: History.standard) }
if args.contains("--signed-transport") {
    guard !external && [4, 8].contains(benchTopK) else {
        fputs("ERROR: --signed-transport requires native Top-4 or Top-8 scoring.\n", stderr)
        exit(2)
    }
    runs.append((("bvh8 (s=1, reset)", .bvh8, 2, 1, false, false, false, false), .reset))
    runs.append((("signed (reset)", .signedTransport, 2, 1, false, false, false, false), .reset))
    runs.append((("signed (reuse)", .signedTransport, 2, 1, false, false, false, false), .signedReuse))
}
if args.contains("--st-signed") {
    guard !external && [4, 8].contains(benchTopK) else {
        fputs("ERROR: --st-signed requires native Top-4 or Top-8 scoring.\n", stderr)
        exit(2)
    }
    runs.append((("st-knn (signed s=2)", .stKnn, 2, 1, false, false, false, false), .signedDiscovery))
    runs.append((("st-knn (signed fast s=6)", .stKnn, 6, 1, false, false, false, true), .signedDiscovery))
    runs.append((("st-knn (signed exact)", .stKnn, 1, 1, false, false, false, false), .signedExact))
}
var totals = runs.map { AlgoScore(label: $0.spec.label) }
var jsonScenes = [[String: Any]]()

for sc in scenarios {
    let mesh = CollisionMesh(restPositions: sc.restPos, faces: sc.faces)
    let frames = (0..<sc.steps).map { sc.makeFrame($0) }

    var oracles = [Int: ExactOracleResult]()
    for es in sc.evalSteps {
        oracles[es] = ExactCpuOracle.evaluate(mesh: mesh, pos: frames[es], queryRadius: sc.queryRadius, topK: 4)
    }

    print("### \(sc.name) (`\(mesh.vertexCount)V`, `\(mesh.faceCount)F`, `\(mesh.edgeCount)E`, `qR=\(sc.queryRadius)`)")
    print("| Backend | GPU ms/step | VT crit (<0.5r) | EE crit (<0.5r) | VT Top-4 | EE Top-4 | Bloat | Invalid |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")

    var sceneRows = [[String: Any]]()

    for (aIdx, run) in runs.enumerated() {
        let spec = run.spec
        let cfg = CollisionConfig(
            backend: spec.backend,
            queryRadius: sc.queryRadius,
            hashStride: spec.hashStride,
            bvhStride: spec.bvhStride,
            bvhTopK: benchTopK > 4 ? benchTopK : 0,
            bvhHighRecall: spec.bvhHighRecall,
            meshletHighRecall: spec.meshletHighRecall,
            meshletSpatialDiscovery: spec.meshletSpatial,
            fastBudget: spec.fastBudget,
            stTopK: benchTopK,
            signedTransportReuse: run.history == .signedReuse,
            stDiscovery: run.history == .signedDiscovery ? .signedTransport : (run.history == .signedExact ? .signedTransportExact : .hash),
            signedTransportTopK: benchTopK
        )
        let eng = external ? nil : try! FastCollisionEngine(device: device, mesh: mesh, config: cfg)

        // Median-of-3 runs for stable GPU timing (quality measured on run 0)
        var runAvgMs = [Double]()
        var vtCritSum = 0.0, eeCritSum = 0.0, vtRecSum = 0.0, eeRecSum = 0.0, bloatSum = 0.0
        var evalN = 0
        var invalidCnt = 0

        for runIdx in 0..<(external ? 1 : 3) {
            eng?.reset()
            var msSum = 0.0, msCount = 0
            var recentVt = [Set<UInt64>]()
            var recentEe = [Set<UInt64>]()

            for s in 0..<sc.steps {
                let r: (vtV: [UInt32], vtF: [UInt32], ee0: [UInt32], ee1: [UInt32], gpuMs: Double)
                if let eng = eng {
                    if run.history == .reset { eng.reset() }
                    let d = eng.detect(positions: frames[s], queryRadius: sc.queryRadius)
                    r = (d.vtV, d.vtF, d.ee0, d.ee1, d.gpuMs)
                } else {
                    let p = pairInput!.step(sc.name, s)
                    r = (p.vtV, p.vtF, p.ee0, p.ee1, 0)
                }
                if s >= 5 {
                    msSum += r.gpuMs
                    msCount += 1
                }
                if runIdx > 0 { continue }

                var vtSet = Set<UInt64>()
                vtSet.reserveCapacity(r.vtV.count)
                for k in 0..<r.vtV.count {
                    let v = r.vtV[k], f = r.vtF[k]
                    if Int(v) >= mesh.vertexCount || Int(f) >= mesh.faceCount {
                        invalidCnt += 1; continue
                    }
                    let f0 = mesh.faces[Int(f) * 3], f1 = mesh.faces[Int(f) * 3 + 1], f2 = mesh.faces[Int(f) * 3 + 2]
                    if v == f0 || v == f1 || v == f2 { invalidCnt += 1; continue }
                    vtSet.insert(ExactCpuOracle.packKey(v, f))
                }

                var eeSet = Set<UInt64>()
                eeSet.reserveCapacity(r.ee0.count)
                for k in 0..<r.ee0.count {
                    let a = r.ee0[k], b = r.ee1[k]
                    if Int(a) >= mesh.edgeCount || Int(b) >= mesh.edgeCount || a == b {
                        invalidCnt += 1; continue
                    }
                    let lo = min(a, b), hi = max(a, b)
                    let u0 = mesh.edges[Int(lo) * 2], u1 = mesh.edges[Int(lo) * 2 + 1]
                    let v0 = mesh.edges[Int(hi) * 2], v1 = mesh.edges[Int(hi) * 2 + 1]
                    if u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1 { invalidCnt += 1; continue }
                    eeSet.insert(ExactCpuOracle.packKey(lo, hi))
                }

                recentVt.append(vtSet)
                if recentVt.count > 3 { recentVt.removeFirst() }
                recentEe.append(eeSet)
                if recentEe.count > 3 { recentEe.removeFirst() }

                if let orc = oracles[s] {
                    // Fraction of oracle Top-K slots matched within the window. A tie group's slots can be
                    // filled by any of its members, so the oracle's order among exactly tied targets does
                    // not decide the score.
                    func recall(_ groups: [TieGroup], _ window: [Set<UInt64>]) -> Double {
                        var slots = 0, hit = 0
                        for g in groups {
                            slots += g.slots
                            var found = 0
                            for key in g.members where found < g.slots {
                                if window.contains(where: { $0.contains(key) }) { found += 1 }
                            }
                            hit += found
                        }
                        return slots == 0 ? 1.0 : Double(hit) / Double(slots)
                    }
                    vtCritSum += recall(orc.vtCritGroups, recentVt)
                    eeCritSum += recall(orc.eeCritGroups, recentEe)
                    vtRecSum  += recall(orc.vtTopKGroups, recentVt)
                    eeRecSum  += recall(orc.eeTopKGroups, recentEe)
                    let denom = max(1, orc.vtAllCount + orc.eeAllCount)
                    bloatSum += Double(r.vtV.count + r.ee0.count) / Double(denom)
                    evalN += 1
                }
            }
            runAvgMs.append(msSum / Double(max(1, msCount)))
        }

        runAvgMs.sort()
        let medianMs = external ? pairInput!.sceneMs(sc.name) : runAvgMs[1]
        let vtCrit = 100.0 * vtCritSum / Double(max(1, evalN))
        let eeCrit = 100.0 * eeCritSum / Double(max(1, evalN))
        let vtRec  = 100.0 * vtRecSum  / Double(max(1, evalN))
        let eeRec  = 100.0 * eeRecSum  / Double(max(1, evalN))
        let bloat  = bloatSum / Double(max(1, evalN))

        print(String(format: "| %-18s | %6.3f | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %4.2fx | %d |",
                     (spec.label as NSString).utf8String!, medianMs, vtCrit, eeCrit, vtRec, eeRec, bloat, invalidCnt))

        sceneRows.append([
            "backend": spec.label,
            "gpu_ms": medianMs,
            "vt_crit": vtCrit,
            "ee_crit": eeCrit,
            "vt_top4": vtRec,
            "ee_top4": eeRec,
            "bloat": bloat,
            "invalid": invalidCnt,
        ])

        totals[aIdx].totalMs += medianMs
        totals[aIdx].vtCritSum += vtCrit
        totals[aIdx].eeCritSum += eeCrit
        totals[aIdx].vtRecSum += vtRec
        totals[aIdx].eeRecSum += eeRec
        totals[aIdx].bloatSum += bloat
        totals[aIdx].invalidCount += invalidCnt
        totals[aIdx].sceneCount += 1
    }
    jsonScenes.append(["name": sc.name, "results": sceneRows])
    print("")
}

if let input = pairInput, !input.atEnd {
    fputs("ERROR: Trailing data in pair stream.\n", stderr)
    exit(3)
}

print("### Overall PR Summary (Copy-Paste into Your PR)")
print("| Backend | Sum GPU ms (\(scenarios.count) scenes) | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |")
print("|---|---:|---:|---:|---:|---:|---:|---|")

var anyFail = false
var jsonSummary = [[String: Any]]()
for t in totals {
    let n = Double(max(1, t.sceneCount))
    let vtC = t.vtCritSum / n, eeC = t.eeCritSum / n
    let vtR = t.vtRecSum / n, eeR = t.eeRecSum / n
    let bl  = t.bloatSum / n
    let isFail = (t.invalidCount > 0 || bl > 2.5 || vtC < 50.0 || eeC < 20.0)
    let isPass = (!isFail && vtC >= 90.0 && eeC >= 80.0)
    if isFail { anyFail = true }
    let statusStr = isFail ? "FAIL" : (isPass ? "PASS" : "WARN")
    print(String(format: "| %-18s | **%6.3f ms** | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %4.2fx | %s |",
                 (t.label as NSString).utf8String!, t.totalMs, vtC, eeC, vtR, eeR, bl, (statusStr as NSString).utf8String!))
    jsonSummary.append([
        "backend": t.label,
        "sum_gpu_ms": t.totalMs,
        "avg_vt_crit": vtC,
        "avg_ee_crit": eeC,
        "avg_vt_top4": vtR,
        "avg_ee_top4": eeR,
        "avg_bloat": bl,
        "invalid": t.invalidCount,
        "status": statusStr,
    ])
}

if let path = jsonOutPath {
    let payload: [String: Any] = [
        "device": deviceName,
        "scenes": jsonScenes,
        "summary": jsonSummary,
    ]
    if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted]) {
        try? data.write(to: URL(fileURLWithPath: path))
    }
}

if anyFail {
    fputs("\nERROR: One or more backends returned FAIL.\n", stderr)
    exit(1)
}
