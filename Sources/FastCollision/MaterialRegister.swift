import Foundation
import Metal
import simd

/// Endpoint VT/EE register for a rectangular CONV control lattice triangulated
/// along the negative material diagonal. IDs follow the caller's edge table.
public final class MaterialRegister {
  public enum Failure: Error { case invalidMesh, missingKernel, allocation }
  private struct Parameters {
    var width, height, sheets, compact, tick: UInt32
    var radius, restStep: Float
  }
  private var params: Parameters
  private let queue: MTLCommandQueue
  private let chartsKernel, vtKernel, eeKernel: MTLComputePipelineState
  private let positions, charts, edgeMap, counts: MTLBuffer
  private let ranges, offsets: MTLBuffer
  private let outputs: [MTLBuffer]
  private let vertices: Int

  public init(
    device: MTLDevice, mesh: CollisionMesh, radius: Float, compact: Bool,
    linearControl: Bool = false
  ) throws {
    var width = 0
    for e in 0..<mesh.edgeCount {
      width = max(width, abs(Int(mesh.edges[2 * e]) - Int(mesh.edges[2 * e + 1])))
    }
    let sheets = Int(mesh.compIds.max() ?? 0) + 1
    guard width >= 4, radius.isFinite, radius > 0 else {
      throw Failure.invalidMesh
    }
    let height = mesh.vertexCount / (width * sheets)
    guard height >= 4, width * height * sheets == mesh.vertexCount,
      mesh.faceCount == 2 * (width - 1) * (height - 1) * sheets
    else { throw Failure.invalidMesh }
    for cell in 0..<mesh.faceCount / 2 {
      let n = (width - 1) * (height - 1)
      let c = cell % n
      let a = UInt32(cell / n * width * height + c / (width - 1) * width + c % (width - 1))
      let b = a + 1
      let d = a + UInt32(width)
      guard mesh.faces[(6 * cell)..<(6 * cell + 6)].elementsEqual([a, d, b, b, d, d + 1]) else {
        throw Failure.invalidMesh
      }
    }
    vertices = mesh.vertexCount
    params = Parameters(
      width: UInt32(width), height: UInt32(height), sheets: UInt32(sheets),
      compact: compact ? 1 : 0, tick: 0, radius: radius, restStep: 0)
    guard let queue = device.makeCommandQueue() else { throw Failure.allocation }
    self.queue = queue
    let source = try ["ConvLine", "StKnn", "MaterialRegister"].map {
      try String(
        contentsOf: Bundle.module.url(forResource: $0, withExtension: "metal")!, encoding: .utf8)
    }
    let options = MTLCompileOptions()
    options.fastMathEnabled = true
    let library = try device.makeLibrary(
      source: source.joined(separator: "\n"), options: options)
    var interpolateLinearly = linearControl
    let setupConstants = MTLFunctionConstantValues()
    setupConstants.setConstantValue(&interpolateLinearly, type: .bool, index: 1)
    let chart = try library.makeFunction(name: "registerCharts", constantValues: setupConstants)
    chartsKernel = try device.makeComputePipelineState(function: chart)
    func pipeline(edge: Bool) throws -> MTLComputePipelineState {
      let constants = MTLFunctionConstantValues()
      var value = edge
      constants.setConstantValue(&value, type: .bool, index: 0)
      return try device.makeComputePipelineState(
        function: library.makeFunction(name: "registerPairs", constantValues: constants))
    }
    vtKernel = try pipeline(edge: false)
    eeKernel = try pipeline(edge: true)
    func buffer(_ bytes: Int) throws -> MTLBuffer {
      guard let result = device.makeBuffer(length: bytes, options: .storageModeShared) else {
        throw Failure.allocation
      }
      return result
    }
    var map = [SIMD4<UInt32>](repeating: SIMD4(repeating: .max), count: mesh.vertexCount)
    var previousSheet = 0
    for e in 0..<mesh.edgeCount {
      let a = Int(min(mesh.edges[e * 2], mesh.edges[e * 2 + 1]))
      let b = Int(max(mesh.edges[e * 2], mesh.edges[e * 2 + 1]))
      let sheet = a / (width * height)
      guard sheet >= previousSheet && b / (width * height) == sheet else {
        throw Failure.invalidMesh
      }
      previousSheet = sheet
      switch b - a {
      case 1: map[a][0] = UInt32(e)
      case width: map[a][1] = UInt32(e)
      case width - 1: map[a - 1][2] = UInt32(e)
      default: throw Failure.invalidMesh
      }
    }
    guard
      let mapping = device.makeBuffer(
        bytes: map, length: map.count * 16, options: .storageModeShared)
    else {
      throw Failure.allocation
    }
    let rest = mesh.restPositions
    let spacing = simd_length(SIMD3(rest[3] - rest[0], rest[4] - rest[1], rest[5] - rest[2]))
    guard spacing.isFinite, spacing > 0, radius / spacing < 16 else {
      throw Failure.invalidMesh
    }
    params.restStep = spacing
    let stencil = materialStencil(spacing: spacing, radius: radius)
    guard let ranges = device.makeBuffer(bytes: stencil.0, length: stencil.0.count * 8),
      let offsets = device.makeBuffer(
        bytes: stencil.1, length: stencil.1.count * MemoryLayout<MaterialOffset>.stride)
    else { throw Failure.allocation }
    self.ranges = ranges
    self.offsets = offsets
    edgeMap = mapping
    positions = try buffer(mesh.vertexCount * 12)
    charts = try buffer(sheets * 4 * 64)
    counts = try buffer(8)
    outputs = try [mesh.vertexCount, mesh.vertexCount, mesh.edgeCount, mesh.edgeCount].map {
      try buffer($0 * 4 * 4)
    }
  }

  public func reset() {
    params.tick = 0
  }

  public func detect(_ input: [Float]) throws -> CollisionResult {
    guard input.count == vertices * 3 else { throw Failure.invalidMesh }
    input.withUnsafeBytes {
      positions.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
    }
    guard let cmd = queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else {
      throw Failure.allocation
    }
    func bind(_ buffer: MTLBuffer, _ index: Int) { enc.setBuffer(buffer, offset: 0, index: index) }
    func parameters(_ i: Int) {
      enc.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: i)
    }
    enc.setComputePipelineState(chartsKernel)
    bind(positions, 0)
    bind(charts, 1)
    parameters(2)
    bind(counts, 3)
    enc.dispatchThreadgroups(
      MTLSize(width: Int(params.sheets), height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    enc.memoryBarrier(scope: .buffers)
    for edge in 0...1 {
      enc.setComputePipelineState(edge == 1 ? eeKernel : vtKernel)
      bind(positions, 0)
      bind(charts, 1)
      bind(edgeMap, 2)
      bind(ranges, 7)
      bind(offsets, 8)
      parameters(3)
      bind(counts, 4)
      bind(outputs[edge * 2], 5)
      bind(outputs[edge * 2 + 1], 6)
      enc.dispatchThreads(
        MTLSize(width: vertices, height: edge == 1 ? 3 : 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    guard cmd.status == .completed else { throw cmd.error ?? Failure.allocation }
    params.tick &+= 1
    let n = counts.contents().assumingMemoryBound(to: UInt32.self)
    func read(_ i: Int) -> [UInt32] {
      Array(
        UnsafeBufferPointer(
          start: outputs[i].contents().assumingMemoryBound(to: UInt32.self), count: Int(n[i / 2])))
    }
    return CollisionResult(
      vtV: read(0), vtF: read(1), ee0: read(2), ee1: read(3),
      gpuMs: (cmd.gpuEndTime - cmd.gpuStartTime) * 1000)
  }
}
