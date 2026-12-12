import Foundation
import FastCollision

typealias Oracle = ExactCpuOracle
typealias Keys = Set<UInt64>

struct Scene: Decodable {
    let name: String
    let radius: Float
    let thicknessOverR: Double?
    let tetCount, volumeVertices: Int
    let minSixVolumeMM3: Double
    let faces, body: [UInt32]
    let patch: [Int]
    let tetEdges: [[UInt32]]
    let frames: [[Float]]
}

struct Primitive {
    let vertices: [UInt32]
    let body: UInt32
    let patch: Int

    init(_ ids: [UInt32], _ s: Scene) {
        vertices = ids
        let body = s.body[Int(ids[0])]
        self.body = body
        precondition(ids.allSatisfy { s.body[Int($0)] == body })
        let first = s.patch[Int(ids[0])]
        patch = ids.allSatisfy { s.patch[Int($0)] == first } ? first : 0
    }
}

struct Queries {
    let owners, targets: [Primitive]
    let ee: Bool
    let interiorLinks: Keys

    init(_ scene: Scene, _ mesh: CollisionMesh, ee: Bool) {
        self.ee = ee
        func primitives(_ flat: [UInt32], _ n: Int) -> [Primitive] {
            stride(from: 0, to: flat.count, by: n).map { Primitive(Array(flat[$0..<$0+n]), scene) }
        }
        let edges = primitives(mesh.edges, 2)
        owners = ee ? edges : (0..<mesh.vertexCount).map { Primitive([UInt32($0)], scene) }
        targets = ee ? edges : primitives(mesh.faces, 3)
        let surface = Keys(edges.map { Self.link($0.vertices[0], $0.vertices[1]) })
        interiorLinks = Keys(scene.tetEdges.map { Self.link($0[0], $0[1]) }).subtracting(surface)
    }

    static func link(_ a: UInt32, _ b: UInt32) -> UInt64 { Oracle.packKey(min(a,b), max(a,b)) }

    func distance2(_ a: Primitive, _ b: Primitive, _ p: [Float]) -> Float {
        func point(_ v: UInt32) -> SIMD3<Float> { Oracle.readV3(p, Int(v)) }
        if ee {
            return Oracle.edgeDistSq(point(a.vertices[0]), point(a.vertices[1]),
                                     point(b.vertices[0]), point(b.vertices[1]))
        }
        return Oracle.triDistSq(point(b.vertices[0]), point(b.vertices[1]),
                                point(b.vertices[2]), point(a.vertices[0]))
    }
}

struct Gold {
    let valid: Keys
    var exterior = Keys(), external = Keys(), opposite = Keys(), tetOnly = Keys()
    var exposed = Keys()
    var left = Keys(), right = Keys()
    var bothOwners = Set<UInt32>(), externalOwners = Set<UInt32>()
    var nearest = Keys(), splitNearest = Keys()
    var top = [TieGroup](), critical = [TieGroup]()
    var exteriorTop = [TieGroup](), exteriorCritical = [TieGroup]()

    init(_ keys: Keys, _ q: Queries, _ s: Scene, _ p: [Float], _ k: Int) {
        valid = keys
        var rows = [[(Float, UInt32)]](repeating: [], count: q.owners.count)
        for key in keys {
            let i = UInt32(key >> 32), j = UInt32(truncatingIfNeeded: key)
            let a = q.owners[Int(i)], b = q.targets[Int(j)]
            rows[Int(i)].append((q.distance2(a,b,p), j))
            let cross = a.body != b.body
            if cross {
                external.insert(key)
                externalOwners.insert(i)
            }
            let restClose = q.distance2(a,b,s.frames[0]) < s.radius*s.radius
            if cross || !restClose { exterior.insert(key) }
            if restClose && ((a.patch == 4 && b.patch == 5) || (a.patch == 5 && b.patch == 4)) {
                opposite.insert(key)
            }
            if a.vertices.contains(where: { u in b.vertices.contains { q.interiorLinks.contains(Queries.link(u,$0)) } }) {
                tetOnly.insert(key)
            }
            // Known facing patches in material coordinates. The cavity skin does
            // not touch the pad even when unsigned distance puts it within r.
            if (a.patch == 4 && b.patch == 6) || (a.patch == 6 && b.patch == 4) {
                exposed.insert(key)
            }
            if a.patch == 2 && b.patch == 1 { left.insert(key) }
            if a.patch == 2 && b.patch == 3 { right.insert(key) }
        }
        bothOwners = Set(left.map { UInt32($0 >> 32) }).intersection(right.map { UInt32($0 >> 32) })
        let crit = 0.25*s.radius*s.radius
        for (i, row) in rows.enumerated() where !row.isEmpty {
            let hits = row.sorted { $0.0 != $1.0 ? $0.0 < $1.0 : $0.1 < $1.1 }
            func key(_ hit: (Float, UInt32)) -> UInt64 { Oracle.packKey(UInt32(i), hit.1) }
            Oracle.appendTieGroups(query: UInt32(i), hits: hits, lim: min(k,hits.count), critR2: crit,
                                   topKGroups: &top, critGroups: &critical)
            let useful = hits.filter { exterior.contains(key($0)) }
            Oracle.appendTieGroups(query: UInt32(i), hits: useful, lim: min(k,useful.count), critR2: crit,
                                   topKGroups: &exteriorTop, critGroups: &exteriorCritical)
            nearest.formUnion(hits.prefix(k).map(key))
            for cross in [true, false] {
                splitNearest.formUnion(hits.filter { external.contains(key($0)) == cross }.prefix(k).map(key))
            }
        }
    }
}

func score(_ groups: [TieGroup], _ observed: Keys) -> [Int] {
    var hit = 0, slots = 0
    for g in groups {
        hit += min(g.slots, g.members.reduce(0) { $0 + (observed.contains($1) ? 1 : 0) })
        slots += g.slots
    }
    return [hit, slots]
}

let columns = ["top_hit","top_n","crit_hit","crit_n","exterior_top_hit","exterior_top_n",
               "exterior_crit_hit","exterior_crit_n","exterior_hit","exterior_n","external_hit","external_n",
               "exposed_hit","exposed_n","opposite_hit","opposite_n","tet_link_hit","tet_link_n","bilateral_hit","bilateral_n",
               "wall_filled","external_owners","emitted","invalid"]

func counts(_ gold: Gold, _ observed: Keys, _ k: Int) -> [Int] {
    var result = [Int]()
    for groups in [gold.top, gold.critical, gold.exteriorTop, gold.exteriorCritical] {
        result += score(groups, observed)
    }
    for required in [gold.exterior, gold.external, gold.exposed, gold.opposite, gold.tetOnly] {
        result += [required.intersection(observed).count, required.count]
    }
    let left = Set(observed.intersection(gold.left).map { UInt32($0 >> 32) })
    let right = Set(observed.intersection(gold.right).map { UInt32($0 >> 32) })
    let walls = Dictionary(grouping: observed.intersection(gold.opposite)) { UInt32($0 >> 32) }
    let crossOwners = Set(observed.intersection(gold.external).map { UInt32($0 >> 32) })
    let filled = gold.externalOwners.filter { !crossOwners.contains($0) && walls[$0]?.count == k }
    result += [left.intersection(right).count, gold.bothOwners.count, filled.count,
               gold.externalOwners.count, observed.count, observed.subtracting(gold.valid).count]
    return result
}
