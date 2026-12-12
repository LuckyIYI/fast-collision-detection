import Foundation
import Metal

enum Scene: String, CaseIterable {
    case spaghetti, worms, harnessAll, harnessCross

    var strands: Int {
        switch self { case .spaghetti: return 16; case .worms: return 2048; default: return 64 }
    }
    var segmentsPerStrand: Int {
        switch self { case .spaghetti: return 512; case .worms: return 8; default: return 128 }
    }
    var radius: Float { self == .worms ? 0.0041 : 0.0037 }
    var count: Int { strands * segmentsPerStrand }
    var vertices: Int { count + strands }

    func engine(_ device: MTLDevice) throws -> SegmentCollisionEngine {
        var edges = [UInt32]()
        var labels = [UInt32]()
        for strand in 0..<strands {
            for k in 0..<segmentsPerStrand {
                let i = UInt32(strand * (segmentsPerStrand + 1) + k)
                edges += [i, i + 1]
                labels.append(UInt32(strand))
            }
        }
        return try SegmentCollisionEngine(device: device, vertexCount: vertices, endpoints: edges,
            radii: Array(repeating: radius, count: count), bodyIds: self == .harnessCross ? labels : nil)
    }

    // All geometry is prescribed in metres. Only consecutive edges share a vertex.
    func positions(time t: Double) -> [Float] {
        var xyz = [Float]()
        xyz.reserveCapacity(3 * vertices)
        let fall = exp(-1.15 * t)
        for strand in 0..<strands {
            let id = Double(strand)
            let phase = id * 2.399963229728653 // golden angle
            for k in 0...segmentsPerStrand {
                let u = Double(k) / Double(segmentsPerStrand)
                let x, y, z: Double
                switch self {
                case .spaghetti:
                    // Collapsing helical pitch, with eccentric coils and travelling twist.
                    let angle = 10 * Double.pi * u + phase + 0.27 * sin(2 * t + 7 * u + phase)
                    let r = 0.06 + 0.012 * sin(9 * u + phase) + 0.003 * cos(t + phase)
                    x = 0.032 * cos(phase) + r * cos(angle)
                    y = 0.032 * sin(phase) + r * sin(angle)
                    z = 0.009 + (0.025 + 0.09 * fall) * u + 0.006 * sin(angle + t)
                        + (0.0015 + 0.005 * fall) * Double(strand % 4)
                case .worms:
                    // Eight staggered layers of bent rods. Each rocks and turns inside a fixed box.
                    let col = Double(strand % 16), row = Double(strand / 16 % 16)
                    let layer = Double(strand / 256)
                    let yaw = phase + 0.8 * sin(2.1 * t + phase)
                    let axial = (u - 0.5) * 0.069
                    let bend = 0.009 * sin(5 * u - 2.7 * t + phase)
                    x = 0.042 * col + 0.007 * sin(t + phase) + axial * cos(yaw) - bend * sin(yaw)
                    y = 0.042 * row + 0.007 * cos(t + phase) + axial * sin(yaw) + bend * cos(yaw)
                    z = 0.012 + layer * (0.007 + 0.008 * fall) + 0.006 * sin(4 * u + phase + 2 * t)
                case .harnessAll, .harnessCross:
                    // Both filters use the same 8x8 bundle following a bent routing centreline.
                    let col = (Double(strand % 8) - 3.5) * 0.007
                    let row = (Double(strand / 8) - 3.5) * 0.007
                    let twist = 4.3 * u + 0.28 * sin(t + 6 * u)
                    x = 0.045 * sin(7 * u + 0.4 * sin(t)) + col * cos(twist) - row * sin(twist)
                    y = 0.034 * cos(8 * u - 0.5 * sin(1.7 * t)) + col * sin(twist) + row * cos(twist)
                        + 0.002 * sin(11 * u + phase + t)
                    z = 0.78 * u
                }
                xyz += [Float(x), Float(y), Float(z)]
            }
        }
        return xyz
    }
}
