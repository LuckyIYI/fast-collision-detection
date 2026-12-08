import simd

/// Closest material coordinates for nonincident features of the undeformed
/// lattice. A transported pair of points gives an upper bound on world distance.
struct MaterialOffset {
  var entry: SIMD4<Int32>  // dx, dy, target kind, one-ring guard
  var weights: SIMD4<Float>  // source edge t, target edge t or face barycentrics
}

func materialStencil(spacing: Float, radius: Float) -> ([SIMD2<UInt32>], [MaterialOffset]) {
  typealias Point = SIMD2<Float>
  let zero = Point.zero
  let x = Point(1, 0)
  let y = Point(0, 1)
  let segments = [(zero, x), (zero, y), (x, y)]
  let faces = [[zero, y, x], [x, y, x + y]]
  var ranges = [SIMD2<UInt32>]()
  var offsets = [MaterialOffset]()
  let guardRadius: Float = 0.0024
  let reach = Int(ceil(radius / spacing * 1.2)) + 1
  func project(_ p: Point, _ a: Point, _ b: Point) -> Float {
    simd_clamp(simd_dot(p - a, b - a) / simd_length_squared(b - a), 0, 1)
  }
  for kind in 0..<4 {
    let start = offsets.count
    let (a, b) = kind == 0 ? (zero, zero) : segments[kind - 1]
    for dy in -reach...reach {
      for dx in -reach...reach {
        let delta = Point(Float(dx), Float(dy))
        for k in 0..<(kind == 0 ? 2 : 3) {
          let targets = (kind == 0 ? faces[k] : [segments[k].0, segments[k].1]).map { $0 + delta }
          if targets.contains(a) || targets.contains(b) { continue }
          let near = targets.contains { p in
            [a, b].contains { q in
              let d = p - q
              return abs(d.x) <= 1 && abs(d.y) <= 1 && abs(d.x + d.y) <= 1
            }
          }
          var best = Float.infinity
          var weights = SIMD4<Float>.zero
          for i in 0..<(kind == 0 ? 3 : 1) {
            let j = (i + 1) % targets.count
            let p = targets[i]
            let q = targets[j]
            var samples = [(Float(0), project(a, p, q)), (Float(1), project(b, p, q))]
            if kind != 0 {
              samples += [(project(p, a, b), 0), (project(q, a, b), 1)]
            }
            for (s, t) in samples {
              let d = simd_length_squared(a + (b - a) * s - p - (q - p) * t)
              if d < best {
                best = d
                if kind == 0 {
                  weights = .zero
                  weights[i + 1] = 1 - t
                  weights[j + 1] = t
                } else {
                  weights = SIMD4(s, t, 0, 0)
                }
              }
            }
          }
          if sqrt(best) * spacing > (near ? min(guardRadius, radius) : radius) * 1.2 { continue }
          offsets.append(
            MaterialOffset(
              entry: SIMD4(Int32(dx), Int32(dy), Int32(k), near ? 1 : 0),
              weights: weights))
        }
      }
    }
    ranges.append(SIMD2(UInt32(start), UInt32(offsets.count)))
  }
  if offsets.isEmpty { offsets.append(MaterialOffset(entry: .zero, weights: .zero)) }
  return (ranges, offsets)
}
