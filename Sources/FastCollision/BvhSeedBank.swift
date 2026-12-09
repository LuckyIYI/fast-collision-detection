import Metal
import simd

/// Maps a BVH-ordered shortlist to ST's internal IDs. Only the shortlist changes per refresh.
final class BvhSeedBank {
    static let period = 12
    private static let width = 8
    private let vertices, faces, edges: MTLBuffer
    let vtSlots, eeSlots, vtBank, eeBank, eeRemote, components: MTLBuffer
    let hasMultipleComponents: Bool
    private let vertexCount, edgeCount: Int

    init(device: MTLDevice, mesh: CollisionMesh, vertices vertexOrder: MTLBuffer,
         faces faceOrder: MTLBuffer, edges edgeOrder: MTLBuffer,
         vertPerm: MTLBuffer?, facePerm: MTLBuffer?, edgePerm: MTLBuffer?) {
        vertexCount = mesh.vertexCount
        edgeCount = mesh.edgeCount
        func inverse(_ perm: MTLBuffer?, count: Int) -> [UInt32]? {
            guard let perm else { return nil }
            let ids = perm.contents().assumingMemoryBound(to: UInt32.self)
            var result = [UInt32](repeating: 0, count: count)
            for i in 0..<count { result[Int(ids[i])] = UInt32(i) }
            return result
        }
        func buffer(_ bytes: Int) -> MTLBuffer {
            device.makeBuffer(length: max(bytes, 16), options: .storageModeShared)!
        }
        func mapping<T>(_ count: Int, _ make: (Int) -> T) -> MTLBuffer {
            let result = buffer(count * MemoryLayout<T>.stride)
            let rows = result.contents().assumingMemoryBound(to: T.self)
            for i in 0..<count { rows[i] = make(i) }
            return result
        }
        func position(_ v: UInt32) -> SIMD3<Float> {
            let i = 3 * Int(v)
            return SIMD3(mesh.restPositions[i], mesh.restPositions[i + 1], mesh.restPositions[i + 2])
        }
        let vi = inverse(vertPerm, count: vertexCount)
        let fi = inverse(facePerm, count: mesh.faceCount)
        let ei = inverse(edgePerm, count: edgeCount)
        let v = vertexOrder.contents().assumingMemoryBound(to: UInt32.self)
        let f = faceOrder.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
        let e = edgeOrder.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
        vertices = mapping(vertexCount) { i in
            vi?[Int(v[i])] ?? v[i]
        }
        faces = mapping(mesh.faceCount) { i in
            let t = f[i]
            return fi?[Int(t.w)] ?? t.w
        }
        edges = mapping(edgeCount) { i in
            let t = e[i]
            let center = (position(t.x) + position(t.y)) * 0.5
            return SIMD4(center, Float(bitPattern: ei?[Int(t.z)] ?? t.z))
        }
        vtSlots = buffer(vertexCount * Self.width * 4)
        eeSlots = buffer(edgeCount * Self.width * 4)
        vtBank = buffer(vertexCount * Self.width * 4)
        eeBank = buffer(edgeCount * Self.width * 4)
        // Different pieces can begin sliding against each other near their rest positions.
        // Use the full edge mesh here; the GPU's fixed-size adjacency truncates high valence.
        var parent = Array(0..<vertexCount)
        func root(_ vertex: Int) -> Int {
            var i = vertex
            while parent[i] != i {
                parent[i] = parent[parent[i]]
                i = parent[i]
            }
            return i
        }
        for i in 0..<edgeCount {
            let a = root(Int(mesh.edges[2 * i])), b = root(Int(mesh.edges[2 * i + 1]))
            if a != b { parent[b] = a }
        }
        let firstRoot = mesh.faces.first.map { root(Int($0)) }
        hasMultipleComponents = mesh.faces.contains { root(Int($0)) != firstRoot }
        components = buffer(hasMultipleComponents ? (vertexCount + mesh.faceCount) * 4 : 4)
        if hasMultipleComponents {
            let labels = components.contents().assumingMemoryBound(to: UInt32.self)
            for i in 0..<vertexCount { labels[Int(vi?[i] ?? UInt32(i))] = UInt32(root(i)) }
            for i in 0..<mesh.faceCount {
                labels[vertexCount + Int(fi?[i] ?? UInt32(i))] = UInt32(root(Int(mesh.faces[3 * i])))
            }
        }
        eeRemote = buffer(edgeCount)
        reset()
    }

    func reset() {
        memset(vtSlots.contents(), 0xff, vtSlots.length)
        memset(eeSlots.contents(), 0xff, eeSlots.length)
    }

    func encode(encoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, radius: Float) {
        let count = vertexCount + edgeCount
        guard count > 0 else { return }
        var sizes = SIMD2<UInt32>(UInt32(vertexCount), UInt32(edgeCount))
        var farRadiusSq = 4 * radius * radius
        encoder.setComputePipelineState(pipeline)
        encoder.setBytes(&sizes, length: MemoryLayout.size(ofValue: sizes), index: 0)
        encoder.setBytes(&farRadiusSq, length: MemoryLayout<Float>.size, index: 1)
        let buffers = [vertices, faces, edges, vtSlots, eeSlots, vtBank, eeBank, eeRemote]
        for (i, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: i + 2) }
        encoder.dispatchThreadgroups(MTLSize(width: (count + 127) / 128, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}
