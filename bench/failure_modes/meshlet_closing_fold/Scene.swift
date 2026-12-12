import FastCollision
import simd

let radius: Float = 0.0075

// Two local cloth patches with a common normal and strictly overlapping interiors.
// Positive gap means that the small patch is above the large one.
struct Fold {
    let name: String
    let gaps: [Float]  // signed plane separation, in radii
    let faces: [UInt32] = [0, 1, 2, 3, 5, 4]

    func positions(_ gap: Float) -> [Float] {
        let z = radius * gap / 2
        return [0, 0, -z, 0.008, 0, -z, 0, 0.008, -z,
                0.001, 0.001, z, 0.006, 0.001, z, 0.001, 0.006, z]
    }

    // Linear interpolation is exact on each closing interval.
    var crossing: (step: Int, fraction: Float) {
        let i = gaps.indices.dropFirst().first { gaps[$0] < 0 }!
        return (i, gaps[i - 1] / (gaps[i - 1] - gaps[i]))
    }
}

let folds = [
    Fold(name: "cold-022", gaps: [1.04, 1.04, 1.04, 1.04, 0.60, 0.16, -0.28]),
    Fold(name: "cold-024", gaps: [1.04, 1.04, 1.04, 1.04, 0.56, 0.08, -0.40]),
    Fold(name: "return-022", gaps: [0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 1.04, 0.60, 0.16, -0.28])
]

// A static density control. A single opposing face above an interior grid vertex
// makes its distance rank directly inspectable.
func finePatch() -> (mesh: CollisionMesh, query: Int, target: Int) {
    let n = 7, hx: Float = 0.0031, hy: Float = 0.0026
    var p = [Float](), faces = [UInt32]()
    for y in 0..<n {
        for x in 0..<n {
            p += [Float(x - 3) * hx, Float(y - 3) * hy, 0]
            if x + 1 < n && y + 1 < n {
                let a = UInt32(y * n + x), b = a + UInt32(n)
                faces += [a, a + 1, b, a + 1, b + 1, b]
            }
        }
    }
    let target = faces.count / 3
    p += [-0.001, -0.001, 0.0040, 0, 0.001, 0.0040, 0.001, -0.001, 0.0040]
    faces += [49, 50, 51]
    return (CollisionMesh(restPositions: p, faces: faces), 24, target)
}
