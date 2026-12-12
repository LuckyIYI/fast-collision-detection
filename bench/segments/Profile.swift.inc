
// Appended to the unmodified engine source in the benchmark build only.
extension SegmentCollisionEngine {
    var refreshedGroups: Int {
        guard let t = temporal else { return 0 }
        let clock = t.bufClock.contents().load(as: UInt64.self)
        let stamps = t.bufStamp.contents().bindMemory(to: UInt64.self, capacity: Int(t.groups))
        return (0..<Int(t.groups)).reduce(0) { $0 + (stamps[$1] == clock ? 1 : 0) }
    }

    // Requested MTLBuffer lengths, including shared input/output and private scratch.
    var bufferBytes: Int {
        var buffers = [bufEdges, bufRadii, bufLabels, bufTreeBoxes, bufBlockBoxes, bufWorldBox,
                       bufCodesA, bufCodesB, bufIdsA, bufIdsB, bufHist, bufHistOffsets,
                       bufHistBlockSums, bufDummyPairs, bufStandaloneCount, bufStandaloneTileCount]
        buffers += [bufStandalonePos, bufStandalonePairs, bufStandaloneTiles].compactMap { $0 }
        if let t = temporal {
            buffers += [t.bufLoose, t.bufGroupBox, t.bufStamp, t.bufClock, t.bufDegree,
                        t.bufRows, t.bufActive, t.bufNumActive]
        }
        return buffers.reduce(0) { $0 + $1.length }
    }

    // Replay just the production discover dispatch on its live stamps/loose boxes.
    // It overwrites the same rows/degrees. The caller uses a separate profiling engine.
    func replayDiscoverMs() throws -> Double {
        let t = temporal!
        var p = SegTemporalParamsHost(segmentCount: UInt32(segmentCount), groups: t.groups,
            budget: t.budget, padding: t.padding, hasLabels: baseParams.hasLabels,
            capacity: t.groups * t.budget, pairsMode: 0)
        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipelines.temporalDiscover)
        enc.setBytes(&p, length: MemoryLayout<SegTemporalParamsHost>.stride, index: 0)
        let buffers = [t.bufLoose, t.bufGroupBox, t.bufStamp, t.bufClock, t.bufDegree,
                       t.bufRows, bufEdges, bufLabels]
        for (i, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: i + 1) }
        let repeats = 8
        for _ in 0..<repeats {
            enc.dispatchThreadgroups(MTLSize(width: Int(t.groups), height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
        }
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if let error = cmd.error { throw error }
        return 1000 * (cmd.gpuEndTime - cmd.gpuStartTime) / Double(repeats)
    }
}
