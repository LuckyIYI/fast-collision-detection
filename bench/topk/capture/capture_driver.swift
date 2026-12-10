// Driver for bench/topk/capture/capture.sh (issue #97). Runs Suite v3 scenes through st-knn (hash s=2) and
// meshlet-knn (s=6), hashes every emitted pair (order-independent) so a hooked build can be compared
// with a pristine one, and (with -DTOPK_HOOK) writes the recorded candidate streams as TKS1 files.
import Foundation
import Metal
import FastCollision

let outDir = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "streams"
try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
let device = MTLCreateSystemDefaultDevice()!

func mix(_ x: UInt64) -> UInt64 {
    var z = x &+ 0x9E37_79B9_7F4A_7C15
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
}

let kindIndex = ["st-knn VT": 0, "st-knn EE": 1, "meshlet Top-M": 2]
var statsCsv = "scene,kind,step,queries_total,queries_with_cands,cands_raw,cands_dedup,dups_removed,nan_dropped,overflow_queries,max_len,r2\n"

func writeTKS1(path: String, kind: Int, r2: Float, label: String, streams: [[(Float, UInt32)]]) {
    var data = Data()
    func u32(_ v: UInt32) { var x = v.littleEndian; withUnsafeBytes(of: &x) { data.append(contentsOf: $0) } }
    func f32(_ v: Float) { u32(v.bitPattern) }
    data.append(contentsOf: Array("TKS1".utf8))
    u32(1); u32(UInt32(kind)); f32(r2)
    u32(UInt32(streams.count)); u32(UInt32(streams.reduce(0) { $0 + $1.count }))
    let lb = Array(label.utf8)
    u32(UInt32(lb.count)); data.append(contentsOf: lb)
    while data.count % 4 != 0 { data.append(0) }
    var off: UInt32 = 0
    u32(0)
    for s in streams { off += UInt32(s.count); u32(off) }
    for s in streams { for c in s { f32(c.0) } }
    for s in streams { for c in s { u32(c.1) } }
    try! data.write(to: URL(fileURLWithPath: path))
}

let configs: [(String, CollisionBackend, Int)] = [("st-knn (hash s=2)", .stKnn, 2), ("meshlet-knn (s=6)", .meshletKnn, 1)]
for (si, sc) in makeScenarios().enumerated() {
    let mesh = CollisionMesh(restPositions: sc.restPos, faces: sc.faces)
    let frames = (0..<sc.steps).map { sc.makeFrame($0) }
    let mid = sc.steps / 2
    for (label, backend, hashStride) in configs {
        let cfg = CollisionConfig(backend: backend, queryRadius: sc.queryRadius, hashStride: hashStride, bvhStride: 1,
                                  meshletHighRecall: false, fastBudget: false)
        let eng = try! FastCollisionEngine(device: device, mesh: mesh, config: cfg)
        var pairHash: UInt64 = 0
        var pairCount = 0
        var meshletDone = false
        var step0Hash: UInt64 = 0, step0Count = 0
        for s in 0..<sc.steps {
#if TOPK_HOOK
            let want = backend == .stKnn ? (s == mid || s == mid + 1) : (s >= mid && !meshletDone)
            eng.topkArm(want)
#endif
            let r = eng.detect(positions: frames[s], queryRadius: sc.queryRadius)
            for k in 0..<r.vtV.count { pairHash &+= mix((UInt64(r.vtV[k]) << 32 | UInt64(r.vtF[k])) ^ (UInt64(s) << 56)) }
            for k in 0..<r.ee0.count {
                let a = min(r.ee0[k], r.ee1[k]), b = max(r.ee0[k], r.ee1[k])
                pairHash &+= mix((UInt64(a) << 32 | UInt64(b)) ^ (UInt64(s) << 56) ^ 0x5555)
            }
            pairCount += r.vtV.count + r.ee0.count
            if s == 0 { step0Hash = pairHash; step0Count = pairCount }
#if TOPK_HOOK
            guard want else { continue }
            for cap in eng.topkCollect() {
                var streams = [[(Float, UInt32)]]()
                var raw = 0, dups = 0, nans = 0, over = 0, maxLen = 0
                for q in 0..<cap.counts.count {
                    let n = Int(cap.counts[q])
                    if n == 0 { continue }
                    if n > cap.cap { over += 1 }
                    var seen = Set<UInt32>()
                    var st = [(Float, UInt32)]()
                    let base = q * cap.cap * 2
                    for j in 0..<min(n, cap.cap) {
                        raw += 1
                        let id = cap.rec[base + 2 * j], d = Float(bitPattern: cap.rec[base + 2 * j + 1])
                        if d.isNaN { nans += 1; continue }
                        if !seen.insert(id).inserted { dups += 1; continue }
                        st.append((d, id))
                    }
                    if !st.isEmpty { streams.append(st); maxLen = max(maxLen, st.count) }
                }
                if streams.isEmpty { continue }
                let r2: Float
                if cap.kind == "meshlet Top-M" {
                    r2 = cap.thr.first { $0 > 0 } ?? 0
                    meshletDone = true
                } else {
                    r2 = sc.queryRadius * sc.queryRadius
                }
                let tag = cap.kind.replacingOccurrences(of: " ", with: "_").replacingOccurrences(of: "-", with: "")
                let file = String(format: "%02d_%@_s%03d.tks", si, tag as NSString, s)
                writeTKS1(path: (outDir as NSString).appendingPathComponent(file), kind: kindIndex[cap.kind]!, r2: r2,
                          label: "\(sc.name) | \(cap.kind) | step \(s)", streams: streams)
                let nd = streams.reduce(0) { $0 + $1.count }
                statsCsv += "\(sc.name),\(cap.kind),\(s),\(cap.counts.count),\(streams.count),\(raw),\(nd),\(dups),\(nans),\(over),\(maxLen),\(r2)\n"
                print("  wrote \(file): \(streams.count) queries, \(nd) cands (raw \(raw), dups \(dups), overflow \(over))")
            }
#endif
        }
        print(String(format: "%@ | %@ | pairs %d | hash %016llx | step0 pairs %d | step0 hash %016llx", sc.name as NSString, label as NSString, pairCount, pairHash, step0Count, step0Hash))
    }
}
#if TOPK_HOOK
try! statsCsv.write(toFile: (outDir as NSString).appendingPathComponent("capture_stats.csv"), atomically: true, encoding: .utf8)
#endif
