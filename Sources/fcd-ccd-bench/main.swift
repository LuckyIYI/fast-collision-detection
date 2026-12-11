import Foundation
import Metal
import simd
import FastCollision

// ============================================================================
// fcd-ccd-bench — Apple Metal Hardware GPU Continuous Collision Detection Benchmark
//
// Grades GPU CCD pipelines (`st-hull-ccd`, `swept-ca-ccd`, `swept-ti-ccd`)
// against an independent, double-precision exact CPU spatial-hash + Lipschitz
// branch-and-bound CCD oracle across all 12 official Suite v3 cloth trajectories
// at 60 Hz macro-steps (stride = 5 substeps, contact thickness r = 2.0 mm).
// ============================================================================

struct Scenario {
    let name: String
    let restPos: [Float]
    let faces: [UInt32]
    let ccdRadius: Float
    let macroSteps: [Int]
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
                pos.append(u * size); pos.append(yBase); pos.append(v * size)
            }
        }
        let vOff = UInt32(layer * vertsPerLayer)
        for j in 0..<(gridN - 1) {
            for i in 0..<(gridN - 1) {
                let a = vOff + UInt32(j * gridN + i), b = a + 1, c = a + UInt32(gridN), d = c + 1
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
            pos.append(u * size); pos.append(0.0); pos.append(v * size)
        }
    }
    for j in 0..<(gridN - 1) {
        for i in 0..<(gridN - 1) {
            let a = UInt32(j * gridN + i), b = a + 1, c = a + UInt32(gridN), d = c + 1
            faces.append(contentsOf: [a, c, b, b, c, d])
        }
    }
    return (pos, faces)
}

func makeScenarios() -> [Scenario] {
    let dt: Float = 1.0 / 300.0
    let ks = [0, 5, 10, 15, 20, 25]
    let qR: Float = 0.0020

    let (r8, f8) = makeTwoLayerCloth(gridN: 64, size: 0.6, gap: 0.0045)
    let s1 = Scenario(name: "8K Two-Layer Shear", restPos: r8, faces: f8, ccdRadius: qR, macroSteps: ks) { step in
        var out = r8; let t = Float(step) * dt; let n = 64 * 64
        for layer in 0..<2 {
            let sign: Float = (layer == 0) ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx; let x = r8[v * 3], z = r8[v * 3 + 2]
                out[v * 3 + 0] = x + sign * 0.15 * t
                out[v * 3 + 1] = r8[v * 3 + 1] + 0.0032 * sin(12.0 * x + 18.0 * t * sign) * cos(10.0 * z)
                out[v * 3 + 2] = z + sign * 0.08 * sin(6.0 * t)
            }
        }
        return out
    }

    let s2 = Scenario(name: "8K Folding Impact", restPos: r8, faces: f8, ccdRadius: qR, macroSteps: [0, 5, 10, 15, 20, 25, 29]) { step in
        var out = r8; let t = Float(step) * dt; let n = 64 * 64
        let drop = max(0.0, 0.016 - 0.35 * t)
        for idx in 0..<n {
            let v = n + idx; let x = r8[v * 3], z = r8[v * 3 + 2]
            out[v * 3 + 1] = r8[v * 3 + 1] + drop + 0.0022 * sin(14.0 * x + 22.0 * t) * cos(10.0 * z)
        }
        return out
    }

    let (rFold, fFold) = makeSingleLayerCloth(gridN: 90, size: 0.6)
    let s3 = Scenario(name: "8K Single-Layer Fold", restPos: rFold, faces: fFold, ccdRadius: qR, macroSteps: ks) { step in
        var out = rFold; let t = Float(step) * dt; let vCnt = 90 * 90
        let bendR: Float = 0.0022; let slide = 0.06 * sin(10.0 * t)
        for v in 0..<vCnt {
            let x = rFold[v * 3], z = rFold[v * 3 + 2]
            if x < -bendR { out[v * 3] = -x - bendR; out[v * 3 + 1] = 0.0 }
            else if x <= bendR {
                let ang = ((x + bendR) / (2.0 * bendR)) * Float.pi
                out[v * 3] = -sin(ang) * bendR; out[v * 3 + 1] = (1.0 - cos(ang)) * bendR
            } else {
                out[v * 3] = (x - bendR) + slide
                out[v * 3 + 1] = 2.0 * bendR + 0.0018 * sin(14.0 * x + 16.0 * t) * cos(10.0 * z)
            }
            out[v * 3 + 2] = z
        }
        return out
    }

    let (rRotBase, fRot) = makeTwoLayerCloth(gridN: 64, size: 0.42, gap: 0.0032)
    let cosA: Float = 0.70710678, sinA: Float = 0.70710678, cosB: Float = 0.86602540, sinB: Float = 0.5
    func rotPoint(_ x: Float, _ y: Float, _ z: Float) -> (Float, Float, Float) {
        let x1 = x * cosA - y * sinA, y1 = x * sinA + y * cosA
        return (x1, y1 * cosB - z * sinB, y1 * sinB + z * cosB)
    }
    var rRot = rRotBase
    for v in 0..<(rRotBase.count / 3) {
        let p = rotPoint(rRotBase[v * 3], rRotBase[v * 3 + 1], rRotBase[v * 3 + 2])
        rRot[v * 3] = p.0; rRot[v * 3 + 1] = p.1; rRot[v * 3 + 2] = p.2
    }
    let s4 = Scenario(name: "8K Rotated Crossing", restPos: rRot, faces: fRot, ccdRadius: qR, macroSteps: ks) { step in
        var out = rRot; let t = Float(step) * dt; let n = 64 * 64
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

    let (r32, f32) = makeTwoLayerCloth(gridN: 128, size: 0.6, gap: 0.0045)
    let s5 = Scenario(name: "32K Two-Layer Shear", restPos: r32, faces: f32, ccdRadius: qR, macroSteps: [0, 5, 10, 15, 20, 24]) { step in
        var out = r32; let t = Float(step) * dt; let n = 128 * 128
        for layer in 0..<2 {
            let sign: Float = (layer == 0) ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx; let x = r32[v * 3], z = r32[v * 3 + 2]
                out[v * 3 + 0] = x + sign * 0.15 * t
                out[v * 3 + 1] = r32[v * 3 + 1] + 0.0032 * sin(12.0 * x + 18.0 * t * sign) * cos(10.0 * z)
                out[v * 3 + 2] = z + sign * 0.08 * sin(6.0 * t)
            }
        }
        return out
    }

    let (rFold32, fFold32) = makeSingleLayerCloth(gridN: 180, size: 0.6)
    let s6 = Scenario(name: "32K Single-Layer Fold", restPos: rFold32, faces: fFold32, ccdRadius: qR, macroSteps: [0, 5, 10, 15, 20, 24]) { step in
        var out = rFold32; let t = Float(step) * dt; let vCnt = 180 * 180
        let bendR: Float = 0.0022; let slide = 0.06 * sin(10.0 * t)
        for v in 0..<vCnt {
            let x = rFold32[v * 3], z = rFold32[v * 3 + 2]
            if x < -bendR { out[v * 3] = -x - bendR; out[v * 3 + 1] = 0.0 }
            else if x <= bendR {
                let ang = ((x + bendR) / (2.0 * bendR)) * Float.pi
                out[v * 3] = -sin(ang) * bendR; out[v * 3 + 1] = (1.0 - cos(ang)) * bendR
            } else {
                out[v * 3] = (x - bendR) + slide
                out[v * 3 + 1] = 2.0 * bendR + 0.0018 * sin(14.0 * x + 16.0 * t) * cos(10.0 * z)
            }
            out[v * 3 + 2] = z
        }
        return out
    }

    let s7 = Scenario(name: "8K Tight Twist", restPos: rFold, faces: fFold, ccdRadius: qR, macroSteps: ks) { step in
        var out = rFold; let t = Float(step) * dt; let vCnt = 90 * 90
        let twistRate: Float = 14.0 * t
        for v in 0..<vCnt {
            let x = rFold[v * 3], z = rFold[v * 3 + 2]
            let u = (x + 0.3) / 0.15
            let pleat = min(3, max(0, Int(floor(u))))
            let frac = u - Float(pleat)
            let localX = ((pleat & 1) == 0 ? (frac - 0.5) : (0.5 - frac)) * 0.14
            let localY = (Float(pleat) - 1.5) * 0.0038 + 0.0012 * sin(20.0 * z + 15.0 * t)
            let ang = twistRate * (z / 0.3)
            let c = cos(ang), s = sin(ang)
            let pinch = 1.0 - 0.18 * (1.0 - (z / 0.3) * (z / 0.3)) * min(1.0, t * 10.0)
            out[v * 3] = (c * localX - s * localY) * pinch
            out[v * 3 + 1] = (s * localX + c * localY) * pinch
            out[v * 3 + 2] = z
        }
        return out
    }

    let s8 = Scenario(name: "8K Fast Flick", restPos: r8, faces: f8, ccdRadius: qR, macroSteps: ks) { step in
        var out = r8; let t = Float(step) * dt; let n = 64 * 64
        for layer in 0..<2 {
            let sign: Float = (layer == 0) ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx; let x = r8[v * 3], z = r8[v * 3 + 2]
                out[v * 3 + 0] = x + sign * 1.2 * t
                out[v * 3 + 1] = r8[v * 3 + 1] + 0.0030 * sin(16.0 * x + 65.0 * t * sign) * cos(12.0 * z)
                out[v * 3 + 2] = z + sign * 0.45 * sin(28.0 * t)
            }
        }
        return out
    }

    let (rCoarse, fCoarse) = makeTwoLayerCloth(gridN: 24, size: 0.6, gap: 0.0035)
    let s9 = Scenario(name: "Coarse X-Crossing", restPos: rCoarse, faces: fCoarse, ccdRadius: qR, macroSteps: ks) { step in
        var out = rCoarse; let t = Float(step) * dt; let n = 24 * 24
        let c45: Float = 0.70710678, s45: Float = 0.70710678
        for layer in 0..<2 {
            for idx in 0..<n {
                let v = layer * n + idx; let x = rCoarse[v * 3], z = rCoarse[v * 3 + 2]
                if layer == 0 {
                    out[v * 3] = x + 0.18 * t
                    out[v * 3 + 1] = rCoarse[v * 3 + 1] + 0.0016 * sin(10.0 * x + 16.0 * t)
                    out[v * 3 + 2] = z
                } else {
                    let rx = c45 * x - s45 * z, rz = s45 * x + c45 * z
                    out[v * 3] = rx - 0.18 * t
                    out[v * 3 + 1] = rCoarse[v * 3 + 1] + 0.0016 * cos(10.0 * rz - 16.0 * t)
                    out[v * 3 + 2] = rz
                }
            }
        }
        return out
    }

    func nextRand(_ state: inout UInt64) -> UInt32 {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return UInt32(truncatingIfNeeded: state >> 32)
    }
    func nextFloat(_ state: inout UInt64) -> Float { Float(nextRand(&state) >> 8) / Float(1 << 24) }
    func makeUnstructuredSheet(nx: Int, nz: Int, size: Float, yBase: Float, seed: UInt64) -> ([Float], [UInt32]) {
        var rng = seed; var pos = [Float](); var faces = [UInt32]()
        let dx = size / Float(nx - 1), dz = size / Float(nz - 1)
        for j in 0..<nz {
            let stagger: Float = ((j & 1) == 1) ? 0.5 * dx : 0.0
            for i in 0..<nx {
                var x = (Float(i) / Float(nx - 1) - 0.5) * size + stagger
                var z = (Float(j) / Float(nz - 1) - 0.5) * size
                if i > 0 && i < nx - 1 && j > 0 && j < nz - 1 {
                    x += (nextFloat(&rng) - 0.5) * 0.44 * dx
                    z += (nextFloat(&rng) - 0.5) * 0.44 * dz
                }
                pos.append(x); pos.append(yBase); pos.append(z)
            }
        }
        for j in 0..<(nz - 1) {
            for i in 0..<(nx - 1) {
                let a = UInt32(j * nx + i), b = a + 1, c = a + UInt32(nx), d = c + 1
                if (nextRand(&rng) & 1) == 0 { faces.append(contentsOf: [a, c, b, b, c, d]) }
                else { faces.append(contentsOf: [a, c, d, a, d, b]) }
            }
        }
        return (pos, faces)
    }
    func shuffleMesh(pos: [Float], faces: [UInt32], seed: UInt64) -> ([Float], [UInt32], [Int]) {
        var rng = seed; let vCnt = pos.count / 3, fCnt = faces.count / 3
        var vPerm = Array(0..<vCnt)
        for i in stride(from: vCnt - 1, through: 1, by: -1) { vPerm.swapAt(i, Int(nextRand(&rng) % UInt32(i + 1))) }
        var oldToNew = [Int](repeating: 0, count: vCnt); var newPos = [Float](repeating: 0, count: pos.count)
        for newId in 0..<vCnt {
            let oldId = vPerm[newId]; oldToNew[oldId] = newId
            newPos[newId * 3] = pos[oldId * 3]; newPos[newId * 3 + 1] = pos[oldId * 3 + 1]; newPos[newId * 3 + 2] = pos[oldId * 3 + 2]
        }
        var fPerm = Array(0..<fCnt)
        for i in stride(from: fCnt - 1, through: 1, by: -1) { fPerm.swapAt(i, Int(nextRand(&rng) % UInt32(i + 1))) }
        var newFaces = [UInt32](repeating: 0, count: faces.count)
        for newF in 0..<fCnt {
            let oldF = fPerm[newF]
            newFaces[newF * 3] = UInt32(oldToNew[Int(faces[oldF * 3])])
            newFaces[newF * 3 + 1] = UInt32(oldToNew[Int(faces[oldF * 3 + 1])])
            newFaces[newF * 3 + 2] = UInt32(oldToNew[Int(faces[oldF * 3 + 2])])
        }
        return (newPos, newFaces, vPerm)
    }

    let (rU10Raw, fU10Raw) = makeUnstructuredSheet(nx: 100, nz: 100, size: 0.6, yBase: 0.0, seed: 0x51A0_0010)
    let (rU10, fU10, _) = shuffleMesh(pos: rU10Raw, faces: fU10Raw, seed: 0x51A0_1010)
    let s10 = Scenario(name: "10K Unstructured Fold", restPos: rU10, faces: fU10, ccdRadius: qR, macroSteps: ks) { step in
        var out = rU10; let t = Float(step) * dt; let vCnt = rU10.count / 3
        let bendR: Float = 0.0024, slide: Float = 0.07 * sin(11.0 * t)
        for v in 0..<vCnt {
            let x = rU10[v * 3], z = rU10[v * 3 + 2]
            if x < -bendR {
                out[v * 3] = -x - bendR
                out[v * 3 + 1] = 0.0010 * sin(12.0 * x - 14.0 * t) * cos(9.0 * z)
            } else if x <= bendR {
                let ang = ((x + bendR) / (2.0 * bendR)) * Float.pi
                out[v * 3] = -sin(ang) * bendR; out[v * 3 + 1] = (1.0 - cos(ang)) * bendR
            } else {
                out[v * 3] = (x - bendR) + slide
                out[v * 3 + 1] = 2.0 * bendR + 0.0020 * sin(15.0 * x + 18.0 * t) * cos(11.0 * z)
            }
            out[v * 3 + 2] = z + 0.015 * sin(8.0 * t)
        }
        return out
    }

    let sleeveNPhi = 120, sleeveNZ = 100
    let (rSleeveRaw, fSleeveRaw, sleeveTheta, sleeveZ): ([Float], [UInt32], [Float], [Float]) = {
        var rng: UInt64 = 0x51A0_0011; let radius: Float = 0.055, length: Float = 0.42
        let dPhi = 2.0 * Float.pi / Float(sleeveNPhi), dZ = length / Float(sleeveNZ - 1)
        var pos = [Float](), thetas = [Float](), zs = [Float]()
        for j in 0..<sleeveNZ {
            let stagger: Float = ((j & 1) == 1) ? 0.5 * dPhi : 0.0
            for i in 0..<sleeveNPhi {
                var phi = Float(i) * dPhi + stagger, z = (Float(j) / Float(sleeveNZ - 1) - 0.5) * length
                if j > 0 && j < sleeveNZ - 1 {
                    phi += (nextFloat(&rng) - 0.5) * 0.40 * dPhi; z += (nextFloat(&rng) - 0.5) * 0.40 * dZ
                }
                thetas.append(phi); zs.append(z)
                pos.append(radius * cos(phi)); pos.append(radius * sin(phi)); pos.append(z)
            }
        }
        var faces = [UInt32]()
        for j in 0..<(sleeveNZ - 1) {
            for i in 0..<sleeveNPhi {
                let iNext = (i + 1) % sleeveNPhi
                let a = UInt32(j * sleeveNPhi + i), b = UInt32(j * sleeveNPhi + iNext)
                let c = UInt32((j + 1) * sleeveNPhi + i), d = UInt32((j + 1) * sleeveNPhi + iNext)
                if (nextRand(&rng) & 1) == 0 { faces.append(contentsOf: [a, c, b, b, c, d]) }
                else { faces.append(contentsOf: [a, c, d, a, d, b]) }
            }
        }
        return (pos, faces, thetas, zs)
    }()
    let (rSleeve, fSleeve, sleevePerm) = shuffleMesh(pos: rSleeveRaw, faces: fSleeveRaw, seed: 0x51A0_1011)
    let s11 = Scenario(name: "12K Irregular Sleeve", restPos: rSleeve, faces: fSleeve, ccdRadius: qR, macroSteps: ks) { step in
        var out = rSleeve; let t = Float(step) * dt; let vCnt = rSleeve.count / 3
        let collapse = min(1.0, t * 12.0)
        for newV in 0..<vCnt {
            let oldV = sleevePerm[newV]; let phi0 = sleeveTheta[oldV], z0 = sleeveZ[oldV], zNorm = z0 / 0.21
            let phi = phi0 + 5.5 * t * zNorm, env = 1.0 - 0.65 * zNorm * zNorm
            let pinchX = 1.0 - 0.92 * collapse * env, pinchY = 1.0 + 0.35 * collapse * env
            let ripple = 0.0028 * sin(24.0 * z0 + 18.0 * t) * cos(3.0 * phi0)
            let rx = (0.055 * cos(phi0) * pinchX) + ripple * cos(phi0)
            let ry = (0.055 * sin(phi0) * pinchY) + ripple * sin(phi0)
            let c = cos(phi - phi0), s = sin(phi - phi0)
            out[newV * 3] = c * rx - s * ry; out[newV * 3 + 1] = s * rx + c * ry
            out[newV * 3 + 2] = z0 * (1.0 - 0.18 * collapse) + 0.003 * sin(2.0 * phi0 + 10.0 * t)
        }
        return out
    }

    let (rCoarseL0, fCoarseL0) = makeUnstructuredSheet(nx: 28, nz: 28, size: 0.6, yBase: 0.0, seed: 0x51A0_0012)
    let (rFineL1, fFineL1) = makeUnstructuredSheet(nx: 90, nz: 90, size: 0.6, yBase: 0.0038, seed: 0x51A0_0013)
    let coarseVertCount = rCoarseL0.count / 3
    var rMixedRaw = rCoarseL0; rMixedRaw.append(contentsOf: rFineL1)
    var fMixedRaw = fCoarseL0
    for idx in fFineL1 { fMixedRaw.append(idx + UInt32(coarseVertCount)) }
    let (rMixed, fMixed, mixedPerm) = shuffleMesh(pos: rMixedRaw, faces: fMixedRaw, seed: 0x51A0_1012)
    let s12 = Scenario(name: "Coarse-on-Fine Contact", restPos: rMixed, faces: fMixed, ccdRadius: qR, macroSteps: ks) { step in
        var out = rMixed; let t = Float(step) * dt; let vCnt = rMixed.count / 3
        for newV in 0..<vCnt {
            let oldV = mixedPerm[newV]; let sign: Float = (oldV < coarseVertCount) ? 1.0 : -1.0
            let x = rMixed[newV * 3], z = rMixed[newV * 3 + 2]
            out[newV * 3] = x + sign * 0.16 * t
            out[newV * 3 + 1] = rMixed[newV * 3 + 1] + 0.0024 * sin(12.0 * x + 18.0 * t * sign) * cos(10.0 * z)
            out[newV * 3 + 2] = z + sign * 0.09 * sin(7.0 * t)
        }
        return out
    }

    return [s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12]
}

// ============================================================================
// Independent Double-Precision CPU Swept Spatial-Hash + Certified Interval CCD Oracle
// ============================================================================

enum OraclePairClassification {
    case hit
    case miss
    case uncertain
}

struct OracleEvalResult {
    var vt: Set<UInt64> = []
    var ee: Set<UInt64> = []
    var uncertainVt: Set<UInt64> = []
    var uncertainEe: Set<UInt64> = []
}

struct ExactCpuCcdOracle {
    static let creaseR: Double = 0.0024
    static let maxIntervalExpansions: Int = 65536

    static func pack(_ a: UInt32, _ b: UInt32) -> UInt64 {
        (UInt64(a) << 32) | UInt64(b)
    }

    static func pointSegClosest(_ p: SIMD3<Double>, _ a: SIMD3<Double>, _ b: SIMD3<Double>)
        -> (dist: Double, q: SIMD3<Double>, s: Double)
    {
        let e = b - a
        let el2 = simd_dot(e, e)
        let s = (el2 > 0.0) ? min(1.0, max(0.0, simd_dot(p - a, e) / el2)) : 0.0
        let q = a + s * e
        return (simd_length(p - q), q, s)
    }

    static func pointTriClosest(
        _ p: SIMD3<Double>,
        _ a: SIMD3<Double>,
        _ b: SIMD3<Double>,
        _ c: SIMD3<Double>
    ) -> (dist: Double, diff: SIMD3<Double>, w0: Double, w1: Double, w2: Double) {
        if a == b {
            let r = pointSegClosest(p, a, c)
            return (r.dist, p - r.q, 1.0 - r.s, 0.0, r.s)
        }
        if a == c || b == c {
            let r = pointSegClosest(p, a, b)
            return (r.dist, p - r.q, 1.0 - r.s, r.s, 0.0)
        }

        let ab = b - a, ac = c - a, ap = p - a
        let d1 = simd_dot(ab, ap), d2 = simd_dot(ac, ap)
        if d1 <= 0.0 && d2 <= 0.0 {
            return (simd_length(ap), ap, 1.0, 0.0, 0.0)
        }
        let bp = p - b
        let d3 = simd_dot(ab, bp), d4 = simd_dot(ac, bp)
        if d3 >= 0.0 && d4 <= d3 {
            return (simd_length(bp), bp, 0.0, 1.0, 0.0)
        }
        let vc = d1 * d4 - d3 * d2
        let denomAB = d1 - d3
        if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 && denomAB > 0.0 {
            let s = min(1.0, max(0.0, d1 / denomAB))
            let diff = ap - s * ab
            return (simd_length(diff), diff, 1.0 - s, s, 0.0)
        }
        let cp = p - c
        let d5 = simd_dot(ab, cp), d6 = simd_dot(ac, cp)
        if d6 >= 0.0 && d5 <= d6 {
            return (simd_length(cp), cp, 0.0, 0.0, 1.0)
        }
        let vb = d5 * d2 - d1 * d6
        let denomAC = d2 - d6
        if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 && denomAC > 0.0 {
            let s = min(1.0, max(0.0, d2 / denomAC))
            let diff = ap - s * ac
            return (simd_length(diff), diff, 1.0 - s, 0.0, s)
        }
        let va = d3 * d6 - d5 * d4
        let denomBC = (d4 - d3) + (d5 - d6)
        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 && denomBC > 0.0 {
            let s = min(1.0, max(0.0, (d4 - d3) / denomBC))
            let diff = bp - s * (c - b)
            return (simd_length(diff), diff, 0.0, 1.0 - s, s)
        }

        let n = simd_cross(ab, ac)
        let nl2 = simd_dot(n, n)
        let scale2 = simd_dot(ab, ab) * simd_dot(ac, ac)
        let sumBary = va + vb + vc
        if nl2 > 1.0e-28 * scale2 && nl2 > 0.0 && sumBary > 0.0 {
            let w0 = max(0.0, va / sumBary)
            let w1 = max(0.0, vb / sumBary)
            let w2 = max(0.0, vc / sumBary)
            let ws = w0 + w1 + w2
            let nw0 = ws > 0.0 ? w0 / ws : (1.0 / 3.0)
            let nw1 = ws > 0.0 ? w1 / ws : (1.0 / 3.0)
            let nw2 = ws > 0.0 ? w2 / ws : (1.0 / 3.0)
            let dn = simd_dot(ap, n)
            let diff = (dn / nl2) * n
            return (abs(dn) / sqrt(nl2), diff, nw0, nw1, nw2)
        }

        // Collinear / degenerate fallback across all three edges
        let eAB = pointSegClosest(p, a, b)
        let eBC = pointSegClosest(p, b, c)
        let eCA = pointSegClosest(p, c, a)
        if eAB.dist <= eBC.dist && eAB.dist <= eCA.dist {
            return (eAB.dist, p - eAB.q, 1.0 - eAB.s, eAB.s, 0.0)
        } else if eBC.dist <= eCA.dist {
            return (eBC.dist, p - eBC.q, 0.0, 1.0 - eBC.s, eBC.s)
        } else {
            return (eCA.dist, p - eCA.q, eCA.s, 0.0, 1.0 - eCA.s)
        }
    }

    static func pointTriDist(_ p: SIMD3<Double>, _ a: SIMD3<Double>, _ b: SIMD3<Double>, _ c: SIMD3<Double>) -> Double {
        pointTriClosest(p, a, b, c).dist
    }

    static func segSegClosest(
        _ p1: SIMD3<Double>,
        _ q1: SIMD3<Double>,
        _ p2: SIMD3<Double>,
        _ q2: SIMD3<Double>
    ) -> (dist: Double, diff: SIMD3<Double>, s: Double, u: Double) {
        // Evaluate all 4 endpoint-to-segment candidates (exact for parallel, degenerate, or boundary optima)
        let cP1 = pointSegClosest(p1, p2, q2)
        var bestDist = cP1.dist
        var bestDiff = p1 - cP1.q
        var bestS = 0.0
        var bestU = cP1.s

        let cQ1 = pointSegClosest(q1, p2, q2)
        if cQ1.dist < bestDist {
            bestDist = cQ1.dist; bestDiff = q1 - cQ1.q; bestS = 1.0; bestU = cQ1.s
        }
        let cP2 = pointSegClosest(p2, p1, q1)
        if cP2.dist < bestDist {
            bestDist = cP2.dist; bestDiff = cP2.q - p2; bestS = cP2.s; bestU = 0.0
        }
        let cQ2 = pointSegClosest(q2, p1, q1)
        if cQ2.dist < bestDist {
            bestDist = cQ2.dist; bestDiff = cQ2.q - q2; bestS = cQ2.s; bestU = 1.0
        }

        // Exact cross-product interior optimum (avoids subtracting nearly equal dot products)
        let d1 = q1 - p1, d2 = q2 - p2, w = p2 - p1
        let n = simd_cross(d1, d2)
        let n2 = simd_dot(n, n)
        if n2 > 0.0 {
            let sNum = simd_dot(simd_cross(w, d2), n)
            let uNum = simd_dot(simd_cross(w, d1), n)
            if sNum >= 0.0 && sNum <= n2 && uNum >= 0.0 && uNum <= n2 {
                let s = sNum / n2
                let u = uNum / n2
                let diff = (p1 + s * d1) - (p2 + u * d2)
                let dist = simd_length(diff)
                if dist < bestDist {
                    bestDist = dist; bestDiff = diff; bestS = s; bestU = u
                }
            }
        }
        return (bestDist, bestDiff, bestS, bestU)
    }

    static func segSegDist(_ p1: SIMD3<Double>, _ q1: SIMD3<Double>, _ p2: SIMD3<Double>, _ q2: SIMD3<Double>) -> Double {
        segSegClosest(p1, q1, p2, q2).dist
    }

    private static func maxAbs3(_ v: SIMD3<Double>) -> Double {
        max(abs(v.x), max(abs(v.y), abs(v.z)))
    }

    /// Certified interval predicate for Vertex-Triangle linear-trajectory CCD on `t in [0, 1]`.
    /// Combines:
    /// - closed-form fixed-barycentric trajectory witness upper bounds (`d(t_cand)`),
    /// - 2-endpoint Lipschitz lower bounds (`0.5 * (da + db - L * dt)`), and
    /// - Cauchy-Schwarz synchronized 6-point convex-hull projection lower bounds (`O(dt^2)` convergence).
    /// Any pair whose true minimum distance cannot be separated from `r` outside IEEE-754 `Double`
    /// rounding error (`fpTol`) is classified as `.uncertain` rather than masked by threshold inflation.
    static func classifyVt(
        vp0: SIMD3<Double>, vp1: SIMD3<Double>,
        a0: SIMD3<Double>, a1: SIMD3<Double>,
        b0: SIMD3<Double>, b1: SIMD3<Double>,
        c0: SIMD3<Double>, c1: SIMD3<Double>,
        r: Double
    ) -> OraclePairClassification {
        let coordScale = max(1.0, max(
            max(maxAbs3(vp0), maxAbs3(vp1)),
            max(max(maxAbs3(a0), maxAbs3(a1)), max(max(maxAbs3(b0), maxAbs3(b1)), max(maxAbs3(c0), maxAbs3(c1))))
        ))
        let fpTol = 32.0 * Double.ulpOfOne * coordScale
        let hitThresh = r - fpTol // strictly inside r even after worst-case Double rounding
        let missThresh = r + fpTol

        let vv = vp1 - vp0, va = a1 - a0, vb = b1 - b0, vc = c1 - c0
        let L = max(simd_length(vv - va), max(simd_length(vv - vb), simd_length(vv - vc)))

        @inline(__always)
        func evalAt(_ t: Double) -> (dist: Double, diff: SIMD3<Double>, w0: Double, w1: Double, w2: Double) {
            pointTriClosest(vp0 + t * vv, a0 + t * va, b0 + t * vb, c0 + t * vc)
        }

        let e0 = evalAt(0.0)
        if e0.dist <= hitThresh || (r == 0.0 && e0.dist == 0.0) { return .hit }
        if L <= fpTol {
            return e0.dist > missThresh ? .miss : .uncertain
        }
        if e0.dist - L > missThresh { return .miss }

        let e1 = evalAt(1.0)
        if e1.dist <= hitThresh || (r == 0.0 && e1.dist == 0.0) { return .hit }
        if 0.5 * (e0.dist + e1.dist - L) > missThresh { return .miss }

        struct Iv { let ta: Double; let tb: Double; let da: Double; let db: Double }
        var stack = [Iv]()
        stack.reserveCapacity(64)
        stack.append(Iv(ta: 0.0, tb: 1.0, da: e0.dist, db: e1.dist))

        var expansions = 0
        var hasUncertainLeaf = false

        while let iv = stack.popLast() {
            let dt = iv.tb - iv.ta
            if 0.5 * (iv.da + iv.db - L * dt) > missThresh { continue }

            let tm = 0.5 * (iv.ta + iv.tb)
            if tm <= iv.ta || tm >= iv.tb || expansions >= maxIntervalExpansions {
                hasUncertainLeaf = true
                continue
            }
            expansions += 1

            let em = evalAt(tm)
            if em.dist <= hitThresh || (r == 0.0 && em.dist == 0.0) { return .hit }

            // Closed-form witness along fixed midpoint barycentrics q_fixed(t) = w0*A(t) + w1*B(t) + w2*C(t)
            let q0 = em.w0 * a0 + em.w1 * b0 + em.w2 * c0
            let vq = em.w0 * va + em.w1 * vb + em.w2 * vc
            let u0 = vp0 - q0
            let vRel = vv - vq
            let vRel2 = simd_dot(vRel, vRel)
            if vRel2 > 0.0 {
                let tStar = min(iv.tb, max(iv.ta, -simd_dot(u0, vRel) / vRel2))
                let dStar = evalAt(tStar).dist
                if dStar <= hitThresh || (r == 0.0 && dStar == 0.0) { return .hit }
            }

            if em.dist - 0.5 * L * dt > missThresh { continue }

            // Cauchy-Schwarz synchronized 6-point convex-hull projection lower bound on [ta, tb]
            let uLen = simd_length(em.diff)
            if uLen > 0.0 {
                let pa = vp0 + iv.ta * vv, pb = vp0 + iv.tb * vv
                let p0 = pa - (a0 + iv.ta * va), p1 = pa - (b0 + iv.ta * vb), p2 = pa - (c0 + iv.ta * vc)
                let p3 = pb - (a0 + iv.tb * va), p4 = pb - (b0 + iv.tb * vb), p5 = pb - (c0 + iv.tb * vc)
                let minDot = min(
                    min(simd_dot(em.diff, p0), min(simd_dot(em.diff, p1), simd_dot(em.diff, p2))),
                    min(simd_dot(em.diff, p3), min(simd_dot(em.diff, p4), simd_dot(em.diff, p5)))
                )
                if (minDot / uLen) > missThresh { continue }
            }

            let left = Iv(ta: iv.ta, tb: tm, da: iv.da, db: em.dist)
            let right = Iv(ta: tm, tb: iv.tb, da: em.dist, db: iv.db)
            // Pop the closer sub-interval first to find true hits early
            if iv.da <= iv.db {
                stack.append(right)
                stack.append(left)
            } else {
                stack.append(left)
                stack.append(right)
            }
        }

        return hasUncertainLeaf ? .uncertain : .miss
    }

    /// Certified interval predicate for Edge-Edge linear-trajectory CCD on `t in [0, 1]`.
    static func classifyEe(
        a0_0: SIMD3<Double>, a1_0: SIMD3<Double>, a0_1: SIMD3<Double>, a1_1: SIMD3<Double>,
        b0_0: SIMD3<Double>, b1_0: SIMD3<Double>, b0_1: SIMD3<Double>, b1_1: SIMD3<Double>,
        r: Double
    ) -> OraclePairClassification {
        let coordScale = max(1.0, max(
            max(max(maxAbs3(a0_0), maxAbs3(a1_0)), max(maxAbs3(a0_1), maxAbs3(a1_1))),
            max(max(maxAbs3(b0_0), maxAbs3(b1_0)), max(maxAbs3(b0_1), maxAbs3(b1_1)))
        ))
        let fpTol = 32.0 * Double.ulpOfOne * coordScale
        let hitThresh = r - fpTol
        let missThresh = r + fpTol

        let va0 = a0_1 - a0_0, va1 = a1_1 - a1_0, vb0 = b0_1 - b0_0, vb1 = b1_1 - b1_0
        let L = max(max(simd_length(va0 - vb0), simd_length(va0 - vb1)),
                    max(simd_length(va1 - vb0), simd_length(va1 - vb1)))

        @inline(__always)
        func evalAt(_ t: Double) -> (dist: Double, diff: SIMD3<Double>, s: Double, u: Double) {
            segSegClosest(a0_0 + t * va0, a1_0 + t * va1, b0_0 + t * vb0, b1_0 + t * vb1)
        }

        let e0 = evalAt(0.0)
        if e0.dist <= hitThresh || (r == 0.0 && e0.dist == 0.0) { return .hit }
        if L <= fpTol {
            return e0.dist > missThresh ? .miss : .uncertain
        }
        if e0.dist - L > missThresh { return .miss }

        let e1 = evalAt(1.0)
        if e1.dist <= hitThresh || (r == 0.0 && e1.dist == 0.0) { return .hit }
        if 0.5 * (e0.dist + e1.dist - L) > missThresh { return .miss }

        struct Iv { let ta: Double; let tb: Double; let da: Double; let db: Double }
        var stack = [Iv]()
        stack.reserveCapacity(64)
        stack.append(Iv(ta: 0.0, tb: 1.0, da: e0.dist, db: e1.dist))

        var expansions = 0
        var hasUncertainLeaf = false

        while let iv = stack.popLast() {
            let dt = iv.tb - iv.ta
            if 0.5 * (iv.da + iv.db - L * dt) > missThresh { continue }

            let tm = 0.5 * (iv.ta + iv.tb)
            if tm <= iv.ta || tm >= iv.tb || expansions >= maxIntervalExpansions {
                hasUncertainLeaf = true
                continue
            }
            expansions += 1

            let em = evalAt(tm)
            if em.dist <= hitThresh || (r == 0.0 && em.dist == 0.0) { return .hit }

            // Closed-form witness holding segment parameters (s_m, u_m) fixed across [ta, tb]
            let pFixed0 = (1.0 - em.s) * a0_0 + em.s * a1_0
            let qFixed0 = (1.0 - em.u) * b0_0 + em.u * b1_0
            let vpFixed = (1.0 - em.s) * va0 + em.s * va1
            let vqFixed = (1.0 - em.u) * vb0 + em.u * vb1
            let u0 = pFixed0 - qFixed0
            let vRel = vpFixed - vqFixed
            let vRel2 = simd_dot(vRel, vRel)
            if vRel2 > 0.0 {
                let tStar = min(iv.tb, max(iv.ta, -simd_dot(u0, vRel) / vRel2))
                let dStar = evalAt(tStar).dist
                if dStar <= hitThresh || (r == 0.0 && dStar == 0.0) { return .hit }
            }

            if em.dist - 0.5 * L * dt > missThresh { continue }

            // Cauchy-Schwarz synchronized 8-point convex-hull projection lower bound on [ta, tb]
            let uLen = simd_length(em.diff)
            if uLen > 0.0 {
                let pa0 = a0_0 + iv.ta * va0, pa1 = a1_0 + iv.ta * va1
                let pb0 = b0_0 + iv.ta * vb0, pb1 = b1_0 + iv.ta * vb1
                let qa0 = a0_0 + iv.tb * va0, qa1 = a1_0 + iv.tb * va1
                let qb0 = b0_0 + iv.tb * vb0, qb1 = b1_0 + iv.tb * vb1
                let minA = min(
                    min(simd_dot(em.diff, pa0 - pb0), simd_dot(em.diff, pa0 - pb1)),
                    min(simd_dot(em.diff, pa1 - pb0), simd_dot(em.diff, pa1 - pb1))
                )
                let minB = min(
                    min(simd_dot(em.diff, qa0 - qb0), simd_dot(em.diff, qa0 - qb1)),
                    min(simd_dot(em.diff, qa1 - qb0), simd_dot(em.diff, qa1 - qb1))
                )
                if (min(minA, minB) / uLen) > missThresh { continue }
            }

            let left = Iv(ta: iv.ta, tb: tm, da: iv.da, db: em.dist)
            let right = Iv(ta: tm, tb: iv.tb, da: em.dist, db: iv.db)
            if iv.da <= iv.db {
                stack.append(right)
                stack.append(left)
            } else {
                stack.append(left)
                stack.append(right)
            }
        }

        return hasUncertainLeaf ? .uncertain : .miss
    }

    static func evaluateWithUncertainty(mesh: CollisionMesh, pos0: [Float], pos1: [Float], radius: Float)
        -> OracleEvalResult
    {
        let vCnt = mesh.vertexCount, fCnt = mesh.faceCount, eCnt = mesh.edgeCount
        let r = Double(radius)
        let cell = Double(max(radius * 2.0, max(mesh.avgEdgeLen * 2.0, 1.0e-3)))
        let invCell = 1.0 / cell
        // Pad grid query slightly by 1e-12 so boundary-touching Double boxes never miss a neighbor cell
        let gridPad = r + 1.0e-12

        func v3(_ arr: [Float], _ i: UInt32) -> SIMD3<Double> {
            let o = Int(i) * 3
            return SIMD3<Double>(Double(arr[o]), Double(arr[o + 1]), Double(arr[o + 2]))
        }
        func cellKey(_ x: Int, _ y: Int, _ z: Int) -> Int64 {
            (Int64(x & 0x1FFFFF) << 42) | (Int64(y & 0x1FFFFF) << 21) | Int64(z & 0x1FFFFF)
        }

        var ring = [Set<UInt32>](repeating: [], count: vCnt)
        for e in 0..<eCnt {
            let u0 = mesh.edges[e * 2], u1 = mesh.edges[e * 2 + 1]
            ring[Int(u0)].insert(u1); ring[Int(u1)].insert(u0)
        }

        var out = OracleEvalResult()

        // 1. Swept Face Grid -> Certified VT CCD
        var faceGrid = [Int64: [UInt32]](minimumCapacity: fCnt * 2)
        for f in 0..<fCnt {
            let a0 = v3(pos0, mesh.faces[f*3]), b0 = v3(pos0, mesh.faces[f*3+1]), c0 = v3(pos0, mesh.faces[f*3+2])
            let a1 = v3(pos1, mesh.faces[f*3]), b1 = v3(pos1, mesh.faces[f*3+1]), c1 = v3(pos1, mesh.faces[f*3+2])
            let lo = simd_min(simd_min(a0, simd_min(b0, c0)), simd_min(a1, simd_min(b1, c1)))
            let hi = simd_max(simd_max(a0, simd_max(b0, c0)), simd_max(a1, simd_max(b1, c1)))
            for gz in Int(floor(lo.z * invCell))...Int(floor(hi.z * invCell)) {
                for gy in Int(floor(lo.y * invCell))...Int(floor(hi.y * invCell)) {
                    for gx in Int(floor(lo.x * invCell))...Int(floor(hi.x * invCell)) {
                        faceGrid[cellKey(gx, gy, gz), default: []].append(UInt32(f))
                    }
                }
            }
        }

        var seenF = [Int](repeating: -1, count: fCnt)
        for v in 0..<vCnt {
            let vp0 = v3(pos0, UInt32(v)), vp1 = v3(pos1, UInt32(v))
            let vlo = simd_min(vp0, vp1) - SIMD3<Double>(repeating: gridPad)
            let vhi = simd_max(vp0, vp1) + SIMD3<Double>(repeating: gridPad)
            for gz in Int(floor(vlo.z * invCell))...Int(floor(vhi.z * invCell)) {
                for gy in Int(floor(vlo.y * invCell))...Int(floor(vhi.y * invCell)) {
                    for gx in Int(floor(vlo.x * invCell))...Int(floor(vhi.x * invCell)) {
                        guard let list = faceGrid[cellKey(gx, gy, gz)] else { continue }
                        for f in list {
                            let fi = Int(f)
                            if seenF[fi] == v { continue }
                            seenF[fi] = v
                            let f0 = mesh.faces[fi*3], f1 = mesh.faces[fi*3+1], f2 = mesh.faces[fi*3+2]
                            let uv = UInt32(v)
                            if uv == f0 || uv == f1 || uv == f2 { continue }
                            let a0 = v3(pos0, f0), b0 = v3(pos0, f1), c0 = v3(pos0, f2)
                            let a1 = v3(pos1, f0), b1 = v3(pos1, f1), c1 = v3(pos1, f2)
                            let flo = simd_min(simd_min(a0, simd_min(b0, c0)), simd_min(a1, simd_min(b1, c1)))
                            let fhi = simd_max(simd_max(a0, simd_max(b0, c0)), simd_max(a1, simd_max(b1, c1)))
                            if vhi.x < flo.x || fhi.x < vlo.x || vhi.y < flo.y || fhi.y < vlo.y || vhi.z < flo.z || fhi.z < vlo.z { continue }
                            let isAdj = ring[v].contains(f0) || ring[v].contains(f1) || ring[v].contains(f2)
                            let effR = isAdj ? min(r, creaseR) : r
                            switch classifyVt(vp0: vp0, vp1: vp1, a0: a0, a1: a1, b0: b0, b1: b1, c0: c0, c1: c1, r: effR) {
                            case .hit:
                                out.vt.insert(pack(uv, f))
                            case .uncertain:
                                out.uncertainVt.insert(pack(uv, f))
                            case .miss:
                                break
                            }
                        }
                    }
                }
            }
        }

        // 2. Swept Edge Grid -> Certified EE CCD
        var edgeGrid = [Int64: [UInt32]](minimumCapacity: eCnt * 2)
        for e in 0..<eCnt {
            let u0 = mesh.edges[e*2], u1 = mesh.edges[e*2+1]
            let p0 = v3(pos0, u0), q0 = v3(pos0, u1), p1 = v3(pos1, u0), q1 = v3(pos1, u1)
            let lo = simd_min(simd_min(p0, q0), simd_min(p1, q1))
            let hi = simd_max(simd_max(p0, q0), simd_max(p1, q1))
            for gz in Int(floor(lo.z * invCell))...Int(floor(hi.z * invCell)) {
                for gy in Int(floor(lo.y * invCell))...Int(floor(hi.y * invCell)) {
                    for gx in Int(floor(lo.x * invCell))...Int(floor(hi.x * invCell)) {
                        edgeGrid[cellKey(gx, gy, gz), default: []].append(UInt32(e))
                    }
                }
            }
        }

        var seenE = [Int](repeating: -1, count: eCnt)
        for e in 0..<eCnt {
            let u0 = mesh.edges[e*2], u1 = mesh.edges[e*2+1]
            let a0_0 = v3(pos0, u0), a1_0 = v3(pos0, u1), a0_1 = v3(pos1, u0), a1_1 = v3(pos1, u1)
            let elo = simd_min(simd_min(a0_0, a1_0), simd_min(a0_1, a1_1)) - SIMD3<Double>(repeating: gridPad)
            let ehi = simd_max(simd_max(a0_0, a1_0), simd_max(a0_1, a1_1)) + SIMD3<Double>(repeating: gridPad)
            for gz in Int(floor(elo.z * invCell))...Int(floor(ehi.z * invCell)) {
                for gy in Int(floor(elo.y * invCell))...Int(floor(ehi.y * invCell)) {
                    for gx in Int(floor(elo.x * invCell))...Int(floor(ehi.x * invCell)) {
                        guard let list = edgeGrid[cellKey(gx, gy, gz)] else { continue }
                        for o in list where Int(o) > e {
                            let oi = Int(o)
                            if seenE[oi] == e { continue }
                            seenE[oi] = e
                            let v0 = mesh.edges[oi*2], v1 = mesh.edges[oi*2+1]
                            if u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1 { continue }
                            let b0_0 = v3(pos0, v0), b1_0 = v3(pos0, v1), b0_1 = v3(pos1, v0), b1_1 = v3(pos1, v1)
                            let olo = simd_min(simd_min(b0_0, b1_0), simd_min(b0_1, b1_1))
                            let ohi = simd_max(simd_max(b0_0, b1_0), simd_max(b0_1, b1_1))
                            if ehi.x < olo.x || ohi.x < elo.x || ehi.y < olo.y || ohi.y < elo.y || ehi.z < olo.z || ohi.z < elo.z { continue }
                            let isAdj = ring[Int(u0)].contains(v0) || ring[Int(u0)].contains(v1)
                                     || ring[Int(u1)].contains(v0) || ring[Int(u1)].contains(v1)
                            let effR = isAdj ? min(r, creaseR) : r
                            switch classifyEe(a0_0: a0_0, a1_0: a1_0, a0_1: a0_1, a1_1: a1_1,
                                              b0_0: b0_0, b1_0: b1_0, b0_1: b0_1, b1_1: b1_1, r: effR) {
                            case .hit:
                                out.ee.insert(pack(UInt32(e), o))
                            case .uncertain:
                                out.uncertainEe.insert(pack(UInt32(e), o))
                            case .miss:
                                break
                            }
                        }
                    }
                }
            }
        }
        return out
    }

    static func evaluate(mesh: CollisionMesh, pos0: [Float], pos1: [Float], radius: Float)
        -> (vt: Set<UInt64>, ee: Set<UInt64>)
    {
        let res = evaluateWithUncertainty(mesh: mesh, pos0: pos0, pos1: pos1, radius: radius)
        return (res.vt, res.ee)
    }
}

// ============================================================================
// Self-Test Sanity Assertions + 12-Scene Suite v3 GPU CCD Scoreboard
// ============================================================================

guard let device = MTLCreateSystemDefaultDevice() else {
    fputs("ERROR: No Metal device available.\n", stderr)
    exit(2)
}

// Quick self-test 1: Pure tunneling sheet (0 endpoint contacts, >200 mid-step tunneling contacts)
do {
    let (rest, faces) = makeTwoLayerCloth(gridN: 12, size: 0.2, gap: 0.05)
    var pos1 = rest
    for v in (12 * 12)..<(rest.count / 3) { pos1[v * 3 + 1] = -0.05; pos1[v * 3] += 0.007 }
    let mesh = CollisionMesh(restPositions: rest, faces: faces)
    let eng = try FastCollisionEngine(device: device, mesh: mesh)
    let ccd = eng.detectCCD(positions0: rest, positions1: pos1, queryRadius: 0.002, mode: .stHull)
    let orc = ExactCpuCcdOracle.evaluateWithUncertainty(mesh: mesh, pos0: rest, pos1: pos1, radius: 0.002)
    let gotVt = Set(zip(ccd.vtV, ccd.vtF).map { ExactCpuCcdOracle.pack($0.0, $0.1) })
    let gotEe = Set(zip(ccd.ee0, ccd.ee1).map { ExactCpuCcdOracle.pack($0.0, $0.1) })
    precondition(orc.vt.count > 200 && orc.vt.isSubset(of: gotVt), "Tunneling VT self-test failed!")
    precondition(orc.ee.count > 200 && orc.ee.isSubset(of: gotEe), "Tunneling EE self-test failed!")
}

// Analytic self-test 2: Non-degenerate grazing VT (1 Float32 ULP inside vs 1 Float32 ULP outside radius) & EE grazing
do {
    let f: [UInt32] = [0, 1, 2]
    let r: Float = 0.002
    let startX = -Float(1) / 101

    // 1 ULP inside radius -> oracle MUST classify 1 certain VT hit (0 uncertain), GPU MUST detect 1 VT
    let v0Hit: [Float] = [0, 0, 0,  0, -0.1, 0,  0, -0.1, 0.1,  startX, r.nextDown, 0]
    var v1Hit = v0Hit
    v1Hit[9] = startX + 1.0
    let meshHit = CollisionMesh(restPositions: v0Hit, faces: f)
    let orcHit = ExactCpuCcdOracle.evaluateWithUncertainty(mesh: meshHit, pos0: v0Hit, pos1: v1Hit, radius: r)
    precondition(orcHit.vt.count == 1 && orcHit.uncertainVt.isEmpty, "Analytic grazing VT hit oracle self-test failed!")
    let engHit = try FastCollisionEngine(device: device, mesh: meshHit)
    let gpuHit = engHit.detectCCD(positions0: v0Hit, positions1: v1Hit, queryRadius: r, mode: .stHull)
    precondition(gpuHit.vtV.count == 1, "Analytic grazing VT hit GPU self-test failed!")

    // 1 ULP outside radius -> oracle MUST classify 0 VT hits and 0 uncertain
    let v0Miss: [Float] = [0, 0, 0,  0, -0.1, 0,  0, -0.1, 0.1,  startX, r.nextUp, 0]
    var v1Miss = v0Miss
    v1Miss[9] = startX + 1.0
    let meshMiss = CollisionMesh(restPositions: v0Miss, faces: f)
    let orcMiss = ExactCpuCcdOracle.evaluateWithUncertainty(mesh: meshMiss, pos0: v0Miss, pos1: v1Miss, radius: r)
    precondition(orcMiss.vt.isEmpty && orcMiss.uncertainVt.isEmpty, "Analytic grazing VT miss oracle self-test failed!")

    // Exact machine-precision boundary tie (y == r exactly at t* = 0.5) -> oracle MUST classify as uncertain
    let v0Tie: [Float] = [0, 0, 0,  0, -0.1, 0,  0, -0.1, 0.1,  -0.5, r, 0]
    var v1Tie = v0Tie
    v1Tie[9] = 0.5
    let meshTie = CollisionMesh(restPositions: v0Tie, faces: f)
    let orcTie = ExactCpuCcdOracle.evaluateWithUncertainty(mesh: meshTie, pos0: v0Tie, pos1: v1Tie, radius: r)
    precondition(orcTie.vt.isEmpty && orcTie.uncertainVt.count == 1, "Analytic exact-tie uncertain classification self-test failed!")

    // Non-degenerate grazing EE (skew edges passing at y = r.nextDown vs r.nextUp at t = 1/101)
    let eeFaces: [UInt32] = [0, 1, 2,  3, 4, 5]
    let ee0Hit: [Float] = [
        0, 0, -0.05,   0, 0, 0.05,   0, -0.1, 0,
        startX, r.nextDown, 0,   startX, r.nextDown + 0.05, 0,   startX, r.nextDown + 0.05, 0.05
    ]
    var ee1Hit = ee0Hit
    ee1Hit[9] += 1.0; ee1Hit[12] += 1.0; ee1Hit[15] += 1.0
    let eeMeshHit = CollisionMesh(restPositions: ee0Hit, faces: eeFaces)
    let orcEeHit = ExactCpuCcdOracle.evaluateWithUncertainty(mesh: eeMeshHit, pos0: ee0Hit, pos1: ee1Hit, radius: r)
    precondition(!orcEeHit.ee.isEmpty && orcEeHit.uncertainEe.isEmpty, "Analytic grazing EE hit oracle self-test failed!")
}

// Analytic self-test 3: Degenerate / collapsed triangles (A=B, B=C, A=C, A=B=C, and 3 distinct collinear vertices)
do {
    let perms: [[UInt32]] = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]]
    let r: Float = 0.002
    for tri in perms {
        // Collapsed A=B segment [0, 0.1] along X, point at 1 mm offset
        let flat: [Float] = [0, 0, 0,  0, 0, 0,  0.1, 0, 0,  0.05, 0.001, 0]
        let flatMesh = CollisionMesh(restPositions: flat, faces: tri)
        let orcFlat = ExactCpuCcdOracle.evaluateWithUncertainty(mesh: flatMesh, pos0: flat, pos1: flat, radius: r)
        precondition(orcFlat.vt.count == 1 && orcFlat.uncertainVt.isEmpty, "Collapsed segment oracle failed for order \(tri)!")
        let engFlat = try FastCollisionEngine(device: device, mesh: flatMesh)
        let gpuFlat = engFlat.detectCCD(positions0: flat, positions1: flat, queryRadius: r, mode: .stHull)
        precondition(gpuFlat.vtV.count == 1, "Collapsed segment GPU failed for order \(tri)!")

        // Collapsed A=B=C point at origin, moving vertex grazing within 1 mm at t=0.5
        let pt0: [Float] = [0, 0, 0,  0, 0, 0,  0, 0, 0,  -0.05, 0.001, 0]
        var pt1 = pt0; pt1[9] = 0.05
        let ptMesh = CollisionMesh(restPositions: pt0, faces: tri)
        let orcPt = ExactCpuCcdOracle.evaluateWithUncertainty(mesh: ptMesh, pos0: pt0, pos1: pt1, radius: r)
        precondition(orcPt.vt.count == 1 && orcPt.uncertainVt.isEmpty, "Point-collapsed triangle oracle failed!")
        let engPt = try FastCollisionEngine(device: device, mesh: ptMesh)
        precondition(engPt.detectCCD(positions0: pt0, positions1: pt1, queryRadius: r, mode: .stHull).vtV.count == 1,
                     "Point-collapsed triangle GPU failed!")

        // Distinct collinear vertices (0,0,0)-(0.03,0.04,0)-(0.09,0.12,0), probe 1 mm vs 5 mm away in XY plane
        let colHit: [Float] = [0, 0, 0,  0.03, 0.04, 0,  0.09, 0.12, 0,  0.045 - 0.0008, 0.06 + 0.0006, 0]
        let colMiss: [Float] = [0, 0, 0,  0.03, 0.04, 0,  0.09, 0.12, 0,  0.045 - 0.004, 0.06 + 0.003, 0]
        let colMeshH = CollisionMesh(restPositions: colHit, faces: tri)
        let colMeshM = CollisionMesh(restPositions: colMiss, faces: tri)
        precondition(ExactCpuCcdOracle.evaluate(mesh: colMeshH, pos0: colHit, pos1: colHit, radius: r).vt.count == 1,
                     "Collinear hit oracle failed!")
        precondition(ExactCpuCcdOracle.evaluate(mesh: colMeshM, pos0: colMiss, pos1: colMiss, radius: r).vt.isEmpty,
                     "Collinear miss oracle failed!")
        let engColH = try FastCollisionEngine(device: device, mesh: colMeshH)
        let engColM = try FastCollisionEngine(device: device, mesh: colMeshM)
        precondition(engColH.detectCCD(positions0: colHit, positions1: colHit, queryRadius: r).vtV.count == 1,
                     "Collinear hit GPU failed!")
        precondition(engColM.detectCCD(positions0: colMiss, positions1: colMiss, queryRadius: r).vtV.isEmpty,
                     "Collinear miss GPU failed!")
    }
}

print("# FastCollision GPU CCD Scoreboard (`\(device.name)` — Metal 3 SIMDgroup)")
print("Certified double-precision interval CPU CCD oracle | Median-of-3 Hardware GPU ms/step | 60 Hz Macro-Steps (`r = 2.0 mm`) | VT + EE\n")

let scenarios = makeScenarios()
let specs: [(label: String, mode: CcdMode)] = [
    ("meshlet-st-ccd",   .stHull),
    ("meshlet-root-gjk", .rootGJK),
]

struct SummaryRow {
    let label: String
    var sumGpuMs: Double = 0
    var totalOracleVt: Int = 0
    var totalMatchedVt: Int = 0
    var totalOracleEe: Int = 0
    var totalMatchedEe: Int = 0
    var totalEmitted: Int = 0
    var totalActivePairs: Int = 0
    var totalInvalid: Int = 0
}
var totals = specs.map { SummaryRow(label: $0.label) }

var totalOracleUncertainVt = 0
var totalOracleUncertainEe = 0

for sc in scenarios {
    let mesh = CollisionMesh(restPositions: sc.restPos, faces: sc.faces)
    let frames = sc.macroSteps.map { sc.makeFrame($0) }
    let nIv = frames.count - 1

    var oracles = [OracleEvalResult]()
    for iv in 0..<nIv {
        oracles.append(ExactCpuCcdOracle.evaluateWithUncertainty(mesh: mesh, pos0: frames[iv], pos1: frames[iv + 1], radius: sc.ccdRadius))
    }
    let sceneGtVt = oracles.reduce(0) { $0 + $1.vt.count }
    let sceneGtEe = oracles.reduce(0) { $0 + $1.ee.count }
    let sceneUncVt = oracles.reduce(0) { $0 + $1.uncertainVt.count }
    let sceneUncEe = oracles.reduce(0) { $0 + $1.uncertainEe.count }
    totalOracleUncertainVt += sceneUncVt
    totalOracleUncertainEe += sceneUncEe

    print("### \(sc.name) (`\(mesh.vertexCount)V`, `\(mesh.faceCount)F`, `\(mesh.edgeCount)E`, `\(nIv)` macro-steps, GT: `\(sceneGtVt)` VT / `\(sceneGtEe)` EE, Uncertain: `\(sceneUncVt)` VT / `\(sceneUncEe)` EE)")
    print("| GPU CCD Backend | GPU ms/step | Active Meshlet Pairs | VT Recall | EE Recall | Precision | Invalid |")
    print("|---|---:|---:|---:|---:|---:|---:|")

    let eng = try FastCollisionEngine(device: device, mesh: mesh)
    // Warmup pipeline compilation once
    _ = eng.detectCCD(positions0: frames[0], positions1: frames[1], queryRadius: sc.ccdRadius, mode: .stHull)

    for (sIdx, spec) in specs.enumerated() {
        var runMs = [Double]()
        var matchedVt = 0, matchedEe = 0, emitted = 0, activeSum = 0, invalid = 0

        for rep in 0..<3 {
            eng.reset()
            var msSum = 0.0
            for iv in 0..<nIv {
                let r = eng.detectCCD(positions0: frames[iv], positions1: frames[iv + 1], queryRadius: sc.ccdRadius, mode: spec.mode)
                msSum += r.gpuMs
                if rep > 0 { continue }

                activeSum += r.activeMeshletPairs
                emitted += r.vtV.count + r.ee0.count

                var vtSet = Set<UInt64>(minimumCapacity: r.vtV.count)
                for k in 0..<r.vtV.count {
                    let v = r.vtV[k], f = r.vtF[k]
                    if Int(v) >= mesh.vertexCount || Int(f) >= mesh.faceCount { invalid += 1; continue }
                    let f0 = mesh.faces[Int(f)*3], f1 = mesh.faces[Int(f)*3+1], f2 = mesh.faces[Int(f)*3+2]
                    if v == f0 || v == f1 || v == f2 { invalid += 1; continue }
                    let key = ExactCpuCcdOracle.pack(v, f)
                    if !vtSet.insert(key).inserted { invalid += 1 } // duplicate check!
                }
                var eeSet = Set<UInt64>(minimumCapacity: r.ee0.count)
                for k in 0..<r.ee0.count {
                    let a = r.ee0[k], b = r.ee1[k]
                    if Int(a) >= mesh.edgeCount || Int(b) >= mesh.edgeCount || a >= b { invalid += 1; continue }
                    let u0 = mesh.edges[Int(a)*2], u1 = mesh.edges[Int(a)*2+1]
                    let v0 = mesh.edges[Int(b)*2], v1 = mesh.edges[Int(b)*2+1]
                    if u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1 { invalid += 1; continue }
                    let key = ExactCpuCcdOracle.pack(a, b)
                    if !eeSet.insert(key).inserted { invalid += 1 } // duplicate check!
                }

                for key in oracles[iv].vt where vtSet.contains(key) { matchedVt += 1 }
                for key in oracles[iv].ee where eeSet.contains(key) { matchedEe += 1 }
            }
            runMs.append(msSum / Double(nIv))
        }
        runMs.sort()
        let medMs = runMs[1]
        let vtRec = sceneGtVt == 0 ? 100.0 : (100.0 * Double(matchedVt) / Double(sceneGtVt))
        let eeRec = sceneGtEe == 0 ? 100.0 : (100.0 * Double(matchedEe) / Double(sceneGtEe))
        let gtTot = sceneGtVt + sceneGtEe
        let prec  = emitted == 0 ? 100.0 : (100.0 * Double(matchedVt + matchedEe) / Double(emitted))

        print(String(format: "| %-15s | %7.3f | %10d | %6.2f%% | %6.2f%% | %6.2f%% | %d |",
                     (spec.label as NSString).utf8String!, medMs, activeSum / nIv, vtRec, eeRec, gtTot == 0 && emitted == 0 ? 100.0 : prec, invalid))

        totals[sIdx].sumGpuMs += medMs
        totals[sIdx].totalOracleVt += sceneGtVt
        totals[sIdx].totalMatchedVt += matchedVt
        totals[sIdx].totalOracleEe += sceneGtEe
        totals[sIdx].totalMatchedEe += matchedEe
        totals[sIdx].totalEmitted += emitted
        totals[sIdx].totalActivePairs += activeSum / nIv
        totals[sIdx].totalInvalid += invalid
    }
    print("")
}

print("### Overall GPU CCD Summary (Suite v3 — 12 Scenes, Hardware Metal GPU ms)")
print("Oracle uncertain boundary classifications across all 12 scenes: `\(totalOracleUncertainVt)` VT / `\(totalOracleUncertainEe)` EE")
print("| GPU CCD Backend | Sum GPU ms (12 scenes) | Avg Active Meshlet Pairs/Step | Exact VT Recall | Exact EE Recall | Overall Precision | Invalid | Status |")
print("|---|---:|---:|---:|---:|---:|---:|---|")
var anyFail = false
for t in totals {
    let vtR = 100.0 * Double(t.totalMatchedVt) / Double(max(1, t.totalOracleVt))
    let eeR = 100.0 * Double(t.totalMatchedEe) / Double(max(1, t.totalOracleEe))
    let prec = 100.0 * Double(t.totalMatchedVt + t.totalMatchedEe) / Double(max(1, t.totalEmitted))
    let pass = (t.totalInvalid == 0 && t.totalMatchedVt == t.totalOracleVt && t.totalMatchedEe == t.totalOracleEe)
    if t.label == "meshlet-st-ccd" && !pass { anyFail = true }
    let statusStr = pass ? "PASS (0 FN)" : "WARN (\(t.totalOracleVt - t.totalMatchedVt) VT / \(t.totalOracleEe - t.totalMatchedEe) EE missed)"
    let row = String(format: "| %-15s | **%7.3f ms** | %12d | %7.3f%% | %7.3f%% | %6.2f%% | %d | ",
                     (t.label as NSString).utf8String!, t.sumGpuMs, t.totalActivePairs / scenarios.count,
                     vtR, eeR, prec, t.totalInvalid)
    print(row + statusStr + " |")
}
if anyFail {
    fputs("\nERROR: CCD verification failed (non-zero FN or invalid pairs)!\n", stderr)
    exit(1)
}
