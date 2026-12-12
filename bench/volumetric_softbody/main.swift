import Foundation
import Metal
import FastCollision

struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

func requireIdle() throws {
    func lookup(_ args: [String], showNames: Bool = false) throws -> Bool {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
        process.arguments = args
        process.standardOutput = showNames ? FileHandle.standardError : FileHandle.nullDevice
        try process.run()
        process.waitUntilExit()
        switch process.terminationStatus {
        case 0: return true
        case 1: return false
        default: throw Failure("Cannot check GPU contention: pgrep status \(process.terminationStatus)")
        }
    }
    // -fl may match an editor or agent whose arguments contain entire multiline scripts.
    // Never parse those arguments. A second lookup matches executable names only.
    while try lookup(["-fl", "fcd-bench"]) && lookup(["-l", "^fcd-bench"], showNames: true) {
        FileHandle.standardError.write(Data("Waiting for GPU benchmark; retry in 15 s.\n".utf8))
        Thread.sleep(forTimeInterval: 15)
    }
}

final class Detector {
    let mode: String
    let k: Int
    let global: FastCollisionEngine?
    let split: SplitCollisionEngine?

    init(_ mode: String, _ k: Int, _ mesh: CollisionMesh, _ s: Scene, _ device: MTLDevice) throws {
        self.mode = mode
        self.k = k
        if mode == "split-hash" {
            let spec = SplitSearchConfig(backend: .stKnn, topK: k, queryRadius: s.radius, hashStride: 2)
            split = try SplitCollisionEngine(device: device, mesh: mesh, bodyIds: s.body,
                                             selfSearch: spec, externalSearch: spec)
            global = nil
        } else {
            let backend: CollisionBackend = mode == "bvh8" ? .bvh8 : (mode.hasPrefix("meshlet") ? .meshletKnn : .stKnn)
            let config = CollisionConfig(backend: backend, queryRadius: s.radius,
                                         hashStride: mode == "hash-s6" ? 6 : 2, bvhTopK: k,
                                         meshletHighRecall: mode == "meshlet-high",
                                         fastBudget: mode == "hash-s6", stTopK: k)
            global = try FastCollisionEngine(device: device, mesh: mesh, config: config)
            split = nil
        }
    }

    func reset() { global?.reset(); split?.reset() }

    // Each tuple retains the search class for checking pre-insertion filtering.
    func step(_ p: [Float]) throws -> [(CollisionResult, Bool?)] {
        func checked(_ r: CollisionResult, _ engine: FastCollisionEngine, _ cross: Bool?) throws -> (CollisionResult, Bool?) {
            guard r.vtV.count == engine.lastFoundVtCount, r.ee0.count == engine.lastFoundEeCount,
                  r.gpuMs.isFinite, r.gpuMs > 0 else { throw Failure("truncation or missing GPU timestamps") }
            return (r,cross)
        }
        if let split {
            let r = split.detect(positions: p)
            return try [checked(r.selfContacts!, split.selfEngine!, false),
                        checked(r.externalContacts!, split.externalEngine!, true)]
        }
        let engine = global!
        return try [checked(engine.detect(positions: p), engine, nil)]
    }
}

func emitted(_ lists: [(CollisionResult,Bool?)], _ q: Queries, _ k: Int) throws -> Keys {
    var keys = Keys()
    for (r, cross) in lists {
        let owners = q.ee ? r.ee0 : r.vtV, targets = q.ee ? r.ee1 : r.vtF
        var degree = [Int](repeating: 0, count: q.owners.count)
        for (a,b) in zip(owners,targets) {
            guard a < q.owners.count, b < q.targets.count, !q.ee || a < b else { throw Failure("invalid pair ID or ownership") }
            degree[Int(a)] += 1
            let actual = q.owners[Int(a)].body != q.targets[Int(b)].body
            guard degree[Int(a)] <= k, cross == nil || actual == cross,
                  keys.insert(Oracle.packKey(a,b)).inserted else { throw Failure("budget, class or uniqueness violation") }
        }
    }
    return keys
}

func run() throws {
    guard CommandLine.arguments.count == 4 else { throw Failure("expected cpu|metal, fixture directory, result directory") }
    let metal = CommandLine.arguments[1] == "metal"
    guard metal || CommandLine.arguments[1] == "cpu" else { throw Failure("unknown mode") }
    let input = URL(fileURLWithPath: CommandLine.arguments[2])
    let out = URL(fileURLWithPath: CommandLine.arguments[3])
    if metal { try requireIdle() }
    let device = metal ? MTLCreateSystemDefaultDevice() : nil
    if metal && device == nil { throw Failure("No Metal device") }
    var scores = ["scene,frame,k,mode,query," + columns.joined(separator: ",")]
    var times = ["scene,repeat,k,mode,gpu_ms_per_step"]
    var sizes = ["scene,frames,tets,volume_vertices,boundary_vertices,faces,edges,interior_boundary_links,min_six_volume_mm3"]
    let modes = ["bvh8","hash-s2","hash-s6","meshlet-fast","meshlet-high","split-hash"]
    for url in try FileManager.default.contentsOfDirectory(at: input, includingPropertiesForKeys: nil).sorted(by: { $0.path < $1.path }) where url.pathExtension == "json" {
        let s = try JSONDecoder().decode(Scene.self, from: Data(contentsOf: url))
        let mesh = CollisionMesh(restPositions: s.frames[0], faces: s.faces)
        let queries = [Queries(s, mesh, ee: false), Queries(s, mesh, ee: true)]
        sizes.append("\(s.name),\(s.frames.count),\(s.tetCount),\(s.volumeVertices),\(mesh.vertexCount),\(mesh.faceCount),\(mesh.edgeCount),\(queries[0].interiorLinks.count),\(s.minSixVolumeMM3)")
        var detectors = [Detector]()
        if let device {
            for k in [4,8] {
                for m in modes { detectors.append(try Detector(m,k,mesh,s,device)) }
            }
        }
        for (t,p) in s.frames.enumerated() {
            let all = Oracle.evaluate(mesh: mesh, pos: p, queryRadius: s.radius, topK: max(mesh.faceCount,mesh.edgeCount))
            for k in [4,8] {
                let results = try detectors.filter { $0.k == k }.map { ($0.mode, try $0.step(p)) }
                for q in queries {
                    let gold = Gold(q.ee ? all.eeTopK : all.vtTopK, q,s,p,k)
                    func record(_ mode: String, _ keys: Keys) throws {
                        let data = counts(gold,keys,k)
                        if data.last != 0, let sample = keys.subtracting(gold.valid).min() {
                            let a = Int(sample >> 32), b = Int(UInt32(truncatingIfNeeded: sample))
                            let d = sqrt(q.distance2(q.owners[a], q.targets[b], p))
                            let detail = "\(s.name) t=\(t) \(mode) K=\(k) EE=\(q.ee): \(data.last!) non-oracle pairs; first \(a),\(b), d=\(d) m\n"
                            FileHandle.standardError.write(Data(detail.utf8))
                        }
                        scores.append("\(s.name),\(t),\(k),\(mode),\(q.ee ? "EE" : "VT")," + data.map(String.init).joined(separator:","))
                    }
                    try record("cpu-nearest", gold.nearest)
                    try record("cpu-split", gold.splitNearest)
                    for (mode, lists) in results { try record(mode, emitted(lists,q,k)) }
                }
            }
        }

        // Quality trajectory above warms the pipelines. Reset histories before each timed trajectory.
        for rep in 0..<3 where metal {
            try requireIdle()
            let offset = (rep * 5) % detectors.count
            for i in detectors.indices {
                let d = detectors[(i+offset) % detectors.count]
                d.reset()
                var total = 0.0
                for p in s.frames {
                    total += try d.step(p).reduce(0) { $0 + $1.0.gpuMs }
                }
                times.append("\(s.name),\(rep),\(d.k),\(d.mode),\(total/Double(s.frames.count))")
            }
        }
        FileHandle.standardError.write(Data("Checked \(s.name)\n".utf8))
    }
    func save(_ rows: [String], _ name: String) throws {
        try (rows.joined(separator:"\n")+"\n").write(to: out.appendingPathComponent(name), atomically:true, encoding:.utf8)
    }
    try save(scores,"quality.csv")
    try save(sizes,"geometry.csv")
    if let device {
        try save(times,"timing.csv")
        try save([device.name],"device.txt")
    }
}

do { try run() } catch {
    FileHandle.standardError.write(Data("\(error)\n".utf8))
    exit(1)
}
