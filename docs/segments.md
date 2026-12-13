# Indexed Segments & Temporal Rod Queries (CUDA & Metal)

For polylines, cables, sutures, hair, or arbitrary indexed edges (no triangles required), standalone overlap detectors are available on both **Linux CUDA** ([`cuda/include/fast_collision_segments.h`](../cuda/include/fast_collision_segments.h)) and **macOS Metal** (`SegmentCollisionEngine` in `FastCollision`).

Both take two vertex indices and one radius per segment, rebuild a Morton-ordered 4-ary BVH on the GPU, exclude shared endpoints, support optional per-segment body labels, and use an exact division-free narrow phase.

## Build & Quickstart

```bash
# Linux CUDA
bash scripts/build_cuda_segments.sh --test
```

```swift
// macOS Metal (Swift)
let segs = try SegmentCollisionEngine(
    device: device, vertexCount: vCount, endpoints: edges, radii: radii, bodyIds: cableIds
)
let result = segs.detect(positions: positions, capacity: maxPairs)
```

Link against `.build/cuda-segments/libFastCollisionSegmentsCUDA.so`. The test compares CUDA results with a brute-force CPU reference and exercises CUDA Graph replay, count-only queries, and output truncation.

## Stateless BVH Semantics

- Create a handle with host endpoint indices, finite nonnegative radii, and optional **per-segment** body labels. With labels, only different bodies interact. Segments sharing a vertex index are always excluded.
- Enqueue detection with packed, finite float XYZ positions on the device. The detector rebuilds a Morton-ordered bounding volume hierarchy and tests segment distances against the sum of the radii. Tangency counts as contact. Zero-length segments act as points. This is a discrete test at the supplied positions, with floating-point limitations near the contact threshold.
- Read the device count after stream completion. When it exceeds capacity, rerun with more space for the complete set. A zero-capacity call returns only the required size. Pair IDs refer to the original segment order.
- Create and destroy outside graph capture. Keep the handle and device buffers alive through graph replay. Use separate handles for concurrent streams and drain pending work before destruction.

## Temporal Segment Queries (CUDA & Metal)

For repeated queries on coherently moving geometry (e.g., long tangled cables/spaghetti or piles of short rods/worms), enable motion-bounded 8-segment meshlet caching once before capture:

- **CUDA:** `fcd_cuda_segments_enable_temporal(det, padding, budget)` (`fcd_cuda_segments_encode_temporal` / `fcd_cuda_segments_candidates`)
- **Metal:** `try segs.enableTemporal(padding: padding, budget: budget)` (`encodeTemporalDetect` / `encodeCandidates`, or synchronous `detectTemporal` / `detectCandidates`)

The original stateless encoders (`fcd_cuda_segments_encode` / `encodeDetect`) remain available on the same handle.

- `fcd_cuda_segments_encode_temporal` / `encodeTemporalDetect` return the same segment-pair format and apply the same exact distance predicate as the stateless query.
- `fcd_cuda_segments_candidates` / `encodeCandidates` return conservative broad-phase `8×8` meshlet tiles (`FcdSegmentTile` / `SegmentTile`) for callers that implement their own narrow phase. For each set bit `k`, test segments `first + k / 8` and `second + k % 8` at their current positions. Tile orientation may change between calls. A set bit alone does not establish contact.

Store spatially related segments consecutively. Each group of eight forms one meshlet. Its bounding boxes are padded in world units and refreshed when any current box escapes. A refreshed group searches all other groups. The first query and large jumps can therefore take quadratic time in the number of groups. The stateless hierarchy may be preferable for incoherent motion or widely scattered groups.

The budget caps the number of overlapping meshlet boxes retained per group, including its own box and before filtering. Larger padding reduces refreshes but increases candidate counts. The two tile buffers together use up to `32 * ceil(segment_count / 8) * budget` bytes. An internal budget overflow sets the count to `UINT32_MAX` for tiles or `UINT64_MAX` for pairs. Discard that output and use the stateless query or recreate with a larger budget. Ordinary output truncation still reports the full count.

## Benchmarks

- `bash scripts/build_cuda_segments.sh --test`: oracle comparisons.
- `bash scripts/build_cuda_segments.sh --bench`: synthetic lattice of independently moving crossing pairs (output counts + CUDA event timings after warmup; candidate timings exclude the narrow phase).
- [`bench/rods/`](../bench/rods/): runs all three queries on closed-loop spaghetti, worm-pile, and cable-bundle trajectories and sweeps padding and budget.
