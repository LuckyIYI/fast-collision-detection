# Signed Transport

Signed Transport returns up to four eligible triangles per vertex (VT) and up to four eligible edges of higher ID per edge (EE) at the current pose. The C++17 and Metal implementations share the material ordering, original feature IDs and one-ring exclusions. Both use the synchronous API in [fast_collision.h](../include/fast_collision.h). Metal also supports zero-copy dispatch through `FastCollisionEngine`.

## CPU build and tests

Run from the repository root with CMake 3.16 or newer and a C++17 compiler.

```sh
cmake -S cpu -B .build/cpu -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build .build/cpu --config Release --parallel
(cd .build/cpu && ctest -C Release --output-on-failure)
.build/cpu/test_signed_transport --suite
python3 -B python/test_signed_transport.py
```

For a multi-configuration generator, run the suite executable under `.build/cpu/Release/`. The Python test needs NumPy. CTest covers degeneracies in both projection formulas, the C interface, a cut strip with permuted IDs and mixed diagonals, and a vertex with hundreds of incident edges. The longer `--suite` run imports [the shared scenes](../bench/scenes.hpp) and [the CPU oracle](../cuda/bench/oracle.hpp) directly. It checks every pose against both Top-4 and critical tie groups, rejects duplicates and excess results, and prints the largest ratio of output pairs to all admissible pairs for each trajectory. Only a host C++ compiler is needed.

## Metal build and tests

On a Mac with Xcode and a Metal device, run these commands from the repository root.

~~~sh
swift build -c release --product FastCollisionC
FCD_SIGNED_SUITE=1 swift test -c release --filter SignedTransport
FCD_SIGNED_TEST_METAL=1 python3 -B python/test_signed_transport.py
bash scripts/score.sh --top-k 4 --signed-transport --json signed-metal.json
~~~

The Swift suite checks both reuse settings against [the Swift oracle](../Sources/fcd-bench/Oracle.swift) on every pose. The combined Python test requires both libraries.

The optional score flag adds three rows to the standard Suite v3 run. Compare `signed (reuse)` with `bvh8 (exact, s=1)` and `signed (reset)` with `bvh8 (s=1, reset)`. Both reset rows clear history before each pose. All four use the same frame arrays, scene radii, stride one and Top-4. GPU time covers the full detection command buffer, including the current bounds, traversal, projection and output. The harness excludes one-time host setup, host resets and readback, omits the first five poses from each timing average and takes the median of three passes per scene.

The CUDA library rejects Signed Transport. Creation returns null, and after a runtime switch detection reports an error until the caller selects a supported backend. The C regression runs with `ctest --test-dir .build/cuda -R '^fcd-test-cuda-backend$' --output-on-failure` after a CUDA CMake build with `BUILD_TESTING=ON`. On Metal, setup failures after a switch return an error from both synchronous and zero-copy C detection. Python raises `RuntimeError` on detection. The same detector can switch back.

## Use

With `python/` on the Python module path, pass the initial positions and zero-based triangle indices once. Each call takes fresh XYZ coordinates in the original vertex order.

```python
from fast_collision import CollisionDetector

detector = CollisionDetector(rest, faces, backend="signed-transport", signed_transport_reuse=True)
try:
    vt, ee, _ = detector.detect(positions)
    vt, ee, _ = detector.detect(next_positions)
    detector.set_signed_transport_reuse(False)
finally:
    detector.close()
```

Choose `backend="signed-transport-metal"` for the device provider. In Swift, choose `.signedTransport` on the existing engine. To change modes on a live detector, set `engine.config.signedTransportReuse`.

~~~swift
let config = CollisionConfig(backend: .signedTransport, signedTransportReuse: true)
let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
let result = engine.detect(positions: positions)
~~~

C and C++ callers can use `add_subdirectory(cpu)` and link the `FastCollisionCPU` target. It provides the same C symbols as the other detector libraries. Link one provider per executable. Use `fcd_default_config(FCD_BACKEND_SIGNED_TRANSPORT, radius, &config)` and `fcd_create` as usual. Query capacities before allocating outputs. With explicit caps, `fcd_get_found_counts` reports the totals before truncation. Call `fcd_set_signed_transport_reuse(det, 1)` to enable reuse and pass 0 to disable it. A nonzero return indicates failure. The CPU provider reports zero in `gpu_ms`.

One detector owns all scratch memory. Serialize calls on that detector. Recreate it when connectivity changes, including a new tear. Disconnected panels and existing cuts use their actual triangle indices. A teleport requires no reset. Switching between the CPU and Metal libraries requires a new detector.

## Reusing labels

Reuse starts disabled. When enabled, one 16-byte register per query retains four material labels, with the static one-ring flag packed in each label. A reset clears the history while preserving the setting. Turning reuse off releases the registers.

Let $H$ be a query's previous labels. On the new pose, project each member of $H$ using its current endpoints and the current radius and crease threshold. If four qualify, their largest squared distance bounds the current fourth-smallest distance from above. Otherwise the bound remains the squared query radius. Search the complement of $H$ with that aperture. The two streams are disjoint and cover every label, so merging their results preserves the Top-4 criterion. A newly arrived contact can replace a retained label even when all four still qualify. The detector rebuilds the spatial bounds every pose.

## How the bounds work

The rest pose gives a fixed order by component and Hilbert key. This order groups nearby labels for reuse without constraining where the material may move. Each call rebuilds coordinate minima and maxima from the **current** vertices. A CPU leaf contains at most 16 features and a Metal leaf contains at most 32. Two further levels group up to 32 entries each. Motion between poses is unrestricted.

For query box $Q$ and target box $B$, let $g_i = \max(0,B_i^- - Q_i^+,Q_i^- - B_i^+)$. For any points $q\in Q,b\in B$, $|q_i-b_i|\ge g_i$. Summing the squared inequalities gives a lower bound $\sum_i g_i^2$ on every squared feature distance. A parent contains all its children, so the same test excludes a whole group. The fourth smallest admitted distance can only decrease. Using its previous value until a group of four projections finishes can admit extra work and cannot discard a closer feature in real arithmetic.

At the two CPU upper levels, each axis stores two cumulative sets, one for interval starts and one for ends. A group has at most 32 labels, so each set fits in a single 32-bit word. For target intervals $[l_j,h_j]$ and a monotone address $f$ with 256 values, write

$$
L(k)=\{j:f(l_j)\le k\},\qquad H(k)=\{j:f(h_j)\ge k\}.
$$

An interval intersecting $[a,b]$ belongs to $L(f(b))\cap H(f(a))$. This follows by applying $f$ to $l_j\le b$ and $h_j\ge a$. Coincident addresses thus admit extra labels safely. Deposit each endpoint once and accumulate the sets in opposite directions. A query intersects six words for the three axes of the radius-expanded box. The same suffix calculation on original edge IDs is fixed at construction. At the leaf, apply the strict edge-ID test and the Euclidean bound before projecting individual features.

Metal represents each group of 32 labels by 32 thresholds. The group transposes the threshold and label bits to obtain the cumulative sets. For each axis, the squared gaps on the other two axes reduce the available squared radius. This follows by subtracting their lower bounds from the squared Euclidean clearance. Membership is conservative and surviving features are still projected.

The same signed gaps test the shorter crease radius. Precomputed incidence masks exclude shared vertices and mark the full one-ring neighbourhood. On meshes that exceed the linear mask storage limit the backend uses the full adjacency lists directly. CPU projections use double precision on float inputs and retain float squared distances. Metal uses float arithmetic with compensated differences for small projected distances. The float bounds have a small outward margin. Pair order and the choice among tied labels can differ.

The arrays use linear storage in mesh size. Each CPU group allocates six endpoint tables and one order table of 256 four-byte words plus six floats. The first groups cover 512 labels each, and their parents cover 16,384. With bounded vertex degree, the fixed-size tests and incidence masks take constant work per visited group or label. An unusually high degree can require scanning a full adjacency list instead. If every bound overlaps, the detector can inspect every vertex–triangle and edge–edge combination.
