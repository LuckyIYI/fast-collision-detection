import Foundation
import simd

struct BenchError: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

func pairKey(_ i: UInt32, _ j: UInt32) -> UInt64 {
    UInt64(min(i, j)) << 32 | UInt64(max(i, j))
}

func pairSet(_ result: SegmentOverlapResult, count: Int) throws -> Set<UInt64> {
    guard !result.overflowed, result.totalCount * 2 == result.pairs.count else {
        throw BenchError("Incomplete pair output: \(result.totalCount)")
    }
    var keys = Set<UInt64>(minimumCapacity: Int(result.totalCount))
    for k in stride(from: 0, to: result.pairs.count, by: 2) {
        let i = result.pairs[k], j = result.pairs[k + 1]
        guard i < j, j < count, keys.insert(pairKey(i, j)).inserted else {
            throw BenchError("Invalid or duplicate exact pair \(i), \(j)")
        }
    }
    return keys
}

func verifyTiles(_ result: SegmentCandidatesResult, reference: Set<UInt64>, count: Int) throws {
    guard !result.overflowed, result.totalCount == result.tiles.count else {
        throw BenchError("Incomplete candidate output: \(result.totalCount)")
    }
    // Preserve orientation: ownership can move to the larger meshlet on refresh.
    var masks = [UInt64: UInt64](minimumCapacity: result.tiles.count)
    for t in result.tiles {
        guard t.first % 8 == 0, t.second % 8 == 0, t.first < count, t.second < count,
              t.mask != 0, masks.updateValue(t.mask, forKey: UInt64(t.first) << 32 | UInt64(t.second)) == nil else {
            throw BenchError("Invalid or duplicate candidate tile")
        }
    }
    for key in reference {
        let i = UInt32(key >> 32), j = UInt32(truncatingIfNeeded: key)
        let a = UInt64(i & ~7), b = UInt64(j & ~7)
        let forward = masks[a << 32 | b, default: 0] >> (8 * (i % 8) + j % 8)
        let reverse = masks[b << 32 | a, default: 0] >> (8 * (j % 8) + i % 8)
        guard (forward | reverse) & 1 != 0 else { throw BenchError("Tile missed pair \(i), \(j)") }
    }
}

// Minimum squared distance on the boundary of [0,1]^2 and at its interior stationary point.
private typealias Point = SIMD3<Double>
private func distanceSquared(_ a: Point, _ b: Point, _ c: Point, _ d: Point) -> Double {
    func pointEdge(_ p: Point, _ u: Point, _ v: Point) -> Double {
        let axis = v - u, length2 = simd_length_squared(axis)
        let t = length2 == 0 ? 0 : min(1, max(0, simd_dot(p - u, axis) / length2))
        return simd_length_squared(p - (u + t * axis))
    }
    let u = b - a, v = d - c, n = simd_cross(u, v), w = c - a
    let det = simd_length_squared(n)
    if det > 0 {
        let s = simd_dot(simd_cross(w, v), n) / det
        let t = simd_dot(simd_cross(w, u), n) / det
        if (0...1).contains(s), (0...1).contains(t) {
            return simd_length_squared((a + s * u) - (c + t * v))
        }
    }
    return min(pointEdge(a, c, d), pointEdge(b, c, d), pointEdge(c, a, b), pointEdge(d, a, b))
}

// Full-size frame. Sorting by x only culls pairs whose x intervals alone prove separation.
func cpuOracle(_ scene: Scene, _ xyz: [Float]) -> Set<UInt64> {
    struct Edge {
        let i, strand: Int
        let a, b: Point
        let lo, hi: Double
    }
    func point(_ i: Int) -> Point {
        Point(Double(xyz[i*3]), Double(xyz[i*3 + 1]), Double(xyz[i*3 + 2]))
    }
    var edges = [Edge]()
    for i in 0..<scene.count {
        let strand = i / scene.segmentsPerStrand
        let a = point(i + strand), b = point(i + strand + 1)
        edges.append(Edge(i: i, strand: strand, a: a, b: b, lo: min(a.x, b.x), hi: max(a.x, b.x)))
    }
    edges.sort { $0.lo < $1.lo }
    let diameter = 2 * Double(scene.radius)
    var hits = Set<UInt64>()
    for (k, e) in edges.enumerated() {
        for j in (k+1)..<edges.count {
            let f = edges[j]
            if f.lo - e.hi > diameter { break }
            if e.strand == f.strand && (scene == .harnessCross || abs(e.i - f.i) == 1) { continue }
            if distanceSquared(e.a, e.b, f.a, f.b) <= diameter * diameter {
                hits.insert(pairKey(UInt32(e.i), UInt32(f.i)))
            }
        }
    }
    return hits
}
