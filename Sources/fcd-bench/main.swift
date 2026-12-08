import Foundation
import Metal
import FastCollision

struct Scenario {
    let name: String
    let restPos: [Float]
    let faces: [UInt32]
    let queryRadius: Float
    let steps: Int
    let evalSteps: [Int]
    let makeFrame: (Int) -> [Float]
}

func makeTwoLayerCloth(gridN: Int, size: Float = 0.6, gap: Float = 0.0045) -> ([Float], [UInt32]) {
    var pos = [Float]()
    var faces = [UInt32]()
    let vertsPerLayer = gridN * gridN
    pos.reserveCapacity(vertsPerLayer * 2 * 3)
    faces.reserveCapacity((gridN - 1) * (gridN - 1) * 4 * 3)

    for layer in 0..<2 {
        let yBase = Float(layer) * gap
        for j in 0..<gridN {
            for i in 0..<gridN {
                let u = Float(i) / Float(gridN - 1) - 0.5
                let v = Float(j) / Float(gridN - 1) - 0.5
                pos.append(u * size)
                pos.append(yBase)
                pos.append(v * size)
            }
        }
        let vOff = UInt32(layer * vertsPerLayer)
        for j in 0..<(gridN - 1) {
            for i in 0..<(gridN - 1) {
                let a = vOff + UInt32(j * gridN + i)
                let b = a + 1
                let c = a + UInt32(gridN)
                let d = c + 1
                faces.append(contentsOf: [a, c, b, b, c, d])
            }
        }
    }
    return (pos, faces)
}

func makeSingleLayerCloth(gridN: Int, size: Float = 0.6) -> ([Float], [UInt32]) {
    var pos = [Float]()
    var faces = [UInt32]()
    pos.reserveCapacity(gridN * gridN * 3)
    faces.reserveCapacity((gridN - 1) * (gridN - 1) * 2 * 3)
    for j in 0..<gridN {
        for i in 0..<gridN {
            let u = Float(i) / Float(gridN - 1) - 0.5
            let v = Float(j) / Float(gridN - 1) - 0.5
            pos.append(u * size)
            pos.append(0.0)
            pos.append(v * size)
        }
    }
    for j in 0..<(gridN - 1) {
        for i in 0..<(gridN - 1) {
            let a = UInt32(j * gridN + i)
            let b = a + 1
            let c = a + UInt32(gridN)
            let d = c + 1
            faces.append(contentsOf: [a, c, b, b, c, d])
        }
    }
    return (pos, faces)
}

func makeScenarios() -> [Scenario] {
    let dt: Float = 1.0 / 300.0

    // S1: 8K Two-Layer Shear
    let (r8, f8) = makeTwoLayerCloth(gridN: 64, size: 0.6, gap: 0.0045)
    let s1 = Scenario(
        name: "8K Two-Layer Shear",
        restPos: r8, faces: f8, queryRadius: 0.0075, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = r8
        let t = Float(step) * dt
        let n = 64 * 64
        for layer in 0..<2 {
            let sign: Float = (layer == 0) ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx
                let x = r8[v * 3], z = r8[v * 3 + 2]
                out[v * 3 + 0] = x + sign * 0.15 * t
                out[v * 3 + 1] = r8[v * 3 + 1] + 0.0032 * sin(12.0 * x + 18.0 * t * sign) * cos(10.0 * z)
                out[v * 3 + 2] = z + sign * 0.08 * sin(6.0 * t)
            }
        }
        return out
    }

    // S2: 8K Folding Impact (top layer drops from 1.6 cm down onto bottom layer)
    let s2 = Scenario(
        name: "8K Folding Impact",
        restPos: r8, faces: f8, queryRadius: 0.0075, steps: 30, evalSteps: [18, 22, 26, 29]
    ) { step in
        var out = r8
        let t = Float(step) * dt
        let n = 64 * 64
        let drop = max(0.0, 0.016 - 0.35 * t)
        for idx in 0..<n {
            let v = n + idx
            let x = r8[v * 3], z = r8[v * 3 + 2]
            out[v * 3 + 1] = r8[v * 3 + 1] + drop + 0.0022 * sin(14.0 * x + 22.0 * t) * cos(10.0 * z)
        }
        return out
    }

    // S3: 8K Single-Layer Self-Fold (sharp 2.2mm U-crease testing 1-ring exclusion & crease guard)
    let (rFold, fFold) = makeSingleLayerCloth(gridN: 90, size: 0.6)
    let s3 = Scenario(
        name: "8K Single-Layer Fold",
        restPos: rFold, faces: fFold, queryRadius: 0.0075, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = rFold
        let t = Float(step) * dt
        let vCnt = 90 * 90
        let bendR: Float = 0.0022
        let slide = 0.06 * sin(10.0 * t)
        for v in 0..<vCnt {
            let x = rFold[v * 3]
            let z = rFold[v * 3 + 2]
            if x < -bendR {
                out[v * 3 + 0] = -x - bendR
                out[v * 3 + 1] = 0.0
            } else if x <= bendR {
                let ang = ((x + bendR) / (2.0 * bendR)) * Float.pi
                out[v * 3 + 0] = -sin(ang) * bendR
                out[v * 3 + 1] = (1.0 - cos(ang)) * bendR
            } else {
                out[v * 3 + 0] = (x - bendR) + slide
                out[v * 3 + 1] = 2.0 * bendR + 0.0018 * sin(14.0 * x + 16.0 * t) * cos(10.0 * z)
            }
            out[v * 3 + 2] = z
        }
        return out
    }

    // S4: 8K Rotated High-Speed Crossing (adversarial: 45-deg tilted, smaller scale & qR=0.005, faster shear!)
    let (rRotBase, fRot) = makeTwoLayerCloth(gridN: 64, size: 0.42, gap: 0.0032)
    let cosA: Float = 0.70710678, sinA: Float = 0.70710678
    let cosB: Float = 0.86602540, sinB: Float = 0.5
    func rotPoint(_ x: Float, _ y: Float, _ z: Float) -> (Float, Float, Float) {
        // Rotate 45 deg around Z, then 30 deg around X -> fully non-axis-aligned!
        let x1 = x * cosA - y * sinA
        let y1 = x * sinA + y * cosA
        let y2 = y1 * cosB - z * sinB
        let z2 = y1 * sinB + z * cosB
        return (x1, y2, z2)
    }
    var rRot = rRotBase
    for v in 0..<(rRotBase.count / 3) {
        let p = rotPoint(rRotBase[v * 3], rRotBase[v * 3 + 1], rRotBase[v * 3 + 2])
        rRot[v * 3] = p.0; rRot[v * 3 + 1] = p.1; rRot[v * 3 + 2] = p.2
    }
    let s4 = Scenario(
        name: "8K Rotated Crossing",
        restPos: rRot, faces: fRot, queryRadius: 0.0050, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = rRot
        let t = Float(step) * dt
        let n = 64 * 64
        for layer in 0..<2 {
            let sign: Float = (layer == 0) ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx
                let bx = rRotBase[v * 3], by = rRotBase[v * 3 + 1], bz = rRotBase[v * 3 + 2]
                let lx = bx + sign * 0.24 * t
                let ly = by + 0.0022 * sin(18.0 * bx + 26.0 * t * sign) * cos(14.0 * bz)
                let lz = bz - sign * 0.16 * t
                let p = rotPoint(lx, ly, lz)
                out[v * 3] = p.0; out[v * 3 + 1] = p.1; out[v * 3 + 2] = p.2
            }
        }
        return out
    }

    // S5: 32K Two-Layer Shear (large-mesh GPU bandwidth & scaling test)
    let (r32, f32) = makeTwoLayerCloth(gridN: 128, size: 0.6, gap: 0.0045)
    let s5 = Scenario(
        name: "32K Two-Layer Shear",
        restPos: r32, faces: f32, queryRadius: 0.0075, steps: 25, evalSteps: [15, 20, 24]
    ) { step in
        var out = r32
        let t = Float(step) * dt
        let n = 128 * 128
        for layer in 0..<2 {
            let sign: Float = (layer == 0) ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx
                let x = r32[v * 3], z = r32[v * 3 + 2]
                out[v * 3 + 0] = x + sign * 0.15 * t
                out[v * 3 + 1] = r32[v * 3 + 1] + 0.0032 * sin(12.0 * x + 18.0 * t * sign) * cos(10.0 * z)
                out[v * 3 + 2] = z + sign * 0.08 * sin(6.0 * t)
            }
        }
        return out
    }

    return [s1, s2, s3, s4, s5]
}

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

// Parse optional `--json <path>`
var jsonOutPath: String? = nil
let args = CommandLine.arguments
if let idx = args.firstIndex(of: "--json"), idx + 1 < args.count {
    jsonOutPath = args[idx + 1]
}

guard let device = MTLCreateSystemDefaultDevice() else {
    fputs("ERROR: No Metal device available.\n", stderr)
    exit(2)
}

print("# FastCollision Benchmark Scoreboard (`\(device.name)`)")
print("Independent frozen CPU spatial-hash oracle | Median-of-3 GPU timing | 3-substep temporal recall | VT + EE\n")

let scenarios = makeScenarios()
var algoSpecs: [(label: String, backend: CollisionBackend, hashStride: Int, bvhStride: Int)] = [
    ("bvh8 (exact, s=1)",  .bvh8,  2, 1),
    ("bvh8 (amort, s=2)",  .bvh8,  2, 2),
    ("st-knn (hash s=2)",  .stKnn, 2, 1),
    ("st-knn (hash s=1)",  .stKnn, 1, 1),
]
if args.contains("--material-register") {
    algoSpecs.append(("conv-register full", .stKnn, 1, 1))
    algoSpecs.append(("conv-register lean", .stKnn, 1, 1))
    if args.contains("--register-ablation") { algoSpecs.append(("linear-control lean", .stKnn, 1, 1)) }
}
var totals = algoSpecs.map { AlgoScore(label: $0.label) }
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

    for (aIdx, spec) in algoSpecs.enumerated() {
        let cfg = CollisionConfig(
            backend: spec.backend,
            queryRadius: sc.queryRadius,
            hashStride: spec.hashStride,
            bvhStride: spec.bvhStride
        )
        let useRegister = spec.label.hasPrefix("conv-register") || spec.label == "linear-control lean"
        let register = useRegister ? try MaterialRegister(device: device, mesh: mesh, radius: sc.queryRadius,
            compact: spec.label.hasSuffix("lean"), linearControl: spec.label == "linear-control lean") : nil
        let eng = useRegister ? nil : try FastCollisionEngine(device: device, mesh: mesh, config: cfg)

        // Median-of-3 runs for stable GPU timing (quality measured on run 0)
        var runAvgMs = [Double]()
        var vtCritSum = 0.0, eeCritSum = 0.0, vtRecSum = 0.0, eeRecSum = 0.0, bloatSum = 0.0
        var evalN = 0
        var invalidCnt = 0

        for runIdx in 0..<3 {
            eng?.reset()
            register?.reset()
            var msSum = 0.0, msCount = 0
            var recentVt = [Set<UInt64>]()
            var recentEe = [Set<UInt64>]()

            for s in 0..<sc.steps {
                let r: CollisionResult
                if let register { r = try register.detect(frames[s]) }
                else { r = eng!.detect(positions: frames[s], queryRadius: sc.queryRadius) }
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
                    func recall(_ ref: Set<UInt64>, _ window: [Set<UInt64>]) -> Double {
                        if ref.isEmpty { return 1.0 }
                        var hit = 0
                        for key in ref {
                            if window.contains(where: { $0.contains(key) }) { hit += 1 }
                        }
                        return Double(hit) / Double(ref.count)
                    }
                    vtCritSum += recall(orc.vtCrit, recentVt)
                    eeCritSum += recall(orc.eeCrit, recentEe)
                    vtRecSum  += recall(orc.vtTopK, recentVt)
                    eeRecSum  += recall(orc.eeTopK, recentEe)
                    let denom = max(1, orc.vtAllCount + orc.eeAllCount)
                    bloatSum += Double(r.vtV.count + r.ee0.count) / Double(denom)
                    evalN += 1
                }
            }
            runAvgMs.append(msSum / Double(max(1, msCount)))
        }

        runAvgMs.sort()
        let medianMs = runAvgMs[1]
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

print("### Overall PR Summary (Copy-Paste into Your PR)")
print("| Backend | Sum GPU ms (5 scenes) | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |")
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
        "device": device.name,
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
