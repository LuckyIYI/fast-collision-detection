# A slower closing fold crosses before default Meshlet discovers it

Default `meshlet` (s=6) retains the `0.45r` per-vertex boundary. At `0.22r` per
wing, two closing steps travel only `0.44r` and the one-step release crosses.
Current `meshlet-high` uses a relative travel budget. A VT-only refresh at
`cold-022` t=5 and `return-022` t=8 recovers all 6 VT and 9 EE pairs before
crossing at K=4 and K=8. At `cold-024` t=5 it runs full discovery. All three
releases stay positive, though the return at t=7 still has 0/6 current VT
and 6/6 over the trailing three searches. Only `meshlet-spatial` is required
to recover every eligible pair at every pose among the Meshlet modes.

## Reproduce

From the repository root on an Apple Silicon Mac with Metal and Swift Command Line Tools:

```sh
bash bench/failure_modes/meshlet_closing_fold/run.sh
```

The driver builds the release library, waits for active GPU benchmarks and replays
identical position arrays through six detector configurations. Add `--cpu` for
the geometry, [frozen Swift oracle](../../../Sources/fcd-bench/Oracle.swift), rank
and release controls. Meshlet modes are reuse (0, R), full discovery (1, F) and
VT-only refresh (2, T). Only F resets the age of the full-discovery anchor.
This tests [#160](https://github.com/LuckyIYI/fast-collision-detection/issues/160)
and the opposing-motion hypothesis in [#204](https://github.com/LuckyIYI/fast-collision-detection/issues/204).

## Archived Apple M3 results

The [original five-mode trace](apple-m3.txt) and tables below were recorded
with Swift 6.2.3 at [e9e922a](https://github.com/LuckyIYI/fast-collision-detection/commit/e9e922a8824591a308aa5533663dd3876fe967a0),
before VT-only refresh. Both Meshlet modes then showed the same boundary.

### Cold approach and first divergence

Two disconnected triangles represent the local wings of a fold. Both translate
rigidly along their common normal. The smaller triangle projects strictly inside
the larger one. Upper vertex 3 therefore has separation equal to the signed plane
gap in magnitude from lower face 0. Query radius `r = 7.5 mm`, mean rest edge length
`h = 7.3975 mm`. Each vertex has at most one eligible opposing face and each
canonical edge at most three opposing edges. Cross-patch pairs have no one-ring
adjacency. At 1/600 s per substep the sampled wing speeds are 0.99 and 1.08 m/s.
The onset can be rounded with cubic Hermite interpolation from rest at search 3
to the subsequent closing velocity at search 4.

| Search | Signed gap/r at 0.22r per wing | At 0.24r per wing | CPU eligible VT / EE | CPU critical VT / EE |
|---|---:|---:|---:|---:|
| 0–3, wings at rest | 1.04 | 1.04 | 0 / 0 | 0 / 0 |
| 4, first divergence | 0.60 | 0.56 | 6 / 9 | 0 / 0 |
| 5, last pre-crossing query | 0.16 | 0.08 | 6 / 9 | 6 / 9 |
| 6, free patches on opposite sides | −0.28 | −0.40 | 6 / 9 | 6 / 9 |

At search 4, Meshlet misses every pair, including VT (3,0) and EE (0,3).
For a cold arrival the trailing-three recall equals current recall on each
of the three moving frames. The table gives the **current critical VT / EE hits
at search 5** out of 6 / 9 and the signed gap after a separate one-step release.

| Detector | Refresh searches, 0.22r | Critical hits | Released gap (mm) | Refresh searches, 0.24r | Critical hits | Released gap (mm) |
|---|---|---:|---:|---|---:|---:|
| Exact BVH8 s=1 | 0–6 | 6 / 9 | +0.15 | 0–6 | 6 / 9 | +0.15 |
| Meshlet fast s=6 | 0, 6 | 0 / 0 | −2.10 | 0, 5 | 6 / 9 | +0.15 |
| Meshlet high s=6 | 0, 6 | 0 / 0 | −2.10 | 0, 5 | 6 / 9 | +0.15 |
| Hash s=2 | 0, 2, 4, 6 | 6 / 9 | +0.15 | 0, 2, 4, 6 | 6 / 9 | +0.15 |
| Hash fast s=6 | 0, 6 | 0 / 0 | −2.10 | 0, 6 | 0 / 0 | −3.00 |

**Why the slower case fails.** At search 5 the cumulative travel since discovery
is `2 × 0.22r = 0.44r` per vertex. Empty caches survive into the critical band.
In the faster control, `2 × 0.24r = 0.48r` exceeds the cumulative `0.45r` gate
at search 5. No single update exceeds the gate. This predicts a transition near
`0.225r` per wing for this two-update approach. The probe checks the measured
flags against that prediction. Five continuous updates at these speeds would
already have triggered a refresh. [Metal gather kernel](../../../Sources/FastCollision/Resources/MeshletKnn.metal)

**Release model.** At search 5, release two equal-mass patches with their measured
4→5 relative normal velocity. Any of the three upper vertices paired with lower
face 0 supplies the same one-dimensional unilateral constraint. Its impulse enforces
a 0.15 mm end-of-step clearance. With no such row the patches move freely and their
interiors first coincide at search **5 + 0.3636** (slow) or **5 + 0.1667** (fast).
In the slow Meshlet run all 15 pairs are found at search 6, after the free patches
have exchanged sides. EE is scored independently. This reduced model isolates one
normal response. The full-cloth Newton experiment is in [returning_fold](../returning_fold/).

### A missed return with 100% trailing-three coverage

The return control holds the gap at `0.60r` through search 5, opens it to `1.04r`
at the scheduled refresh on 6, then closes at `0.22r` per wing. The peak can be
rounded with zero slope. Each score uses the oracle slots at the current search
and distinct IDs emitted at t−2, t−1 or t. Future discoveries cannot fill earlier slots.

| Search | Gap/r | Meshlet current VT / EE hits | Meshlet trailing-three VT / EE hits | Eligible slots VT / EE |
|---|---:|---:|---:|---:|
| 5 | 0.60 | 6 / 9 | 6 / 9 | 6 / 9 |
| 6 | 1.04 | 0 / 0 | 0 / 0 | 0 / 0 |
| 7 | 0.60 | **0 / 0** | **6 / 9** | 6 / 9 |
| 8, critical | 0.16 | 0 / 0 | 0 / 0 | 6 / 9 |
| 9, after crossing | −0.28 | 6 / 9 | 6 / 9 | 6 / 9 |

Both Hash modes also missed all returning pairs at 7. Hash s=2 refreshed at 8
and prevented the crossing. Meshlet fast/high and Hash fast s=6 refreshed at 9.
BVH8 matched the complete CPU sets throughout. The trace prints current hits,
window hits and slots separately for VT, EE and both critical subsets, with
tie-group credit capped at the number of slots.

### Capacity and filter control

A static 7×7 grid (3.1 × 2.6 mm pitch, mean edge length including the opposing
triangle 3.1832 mm) isolates competition on full discovery. For grid vertex 24,
opposing face 72 is 4 mm away. Four eligible same-sheet faces lie strictly
closer, two one-ring faces inside the 2.4 mm crease guard and two beyond one
ring. A further **16** in-radius faces fail that guard. At K=4 all five modes
omit the fifth-ranked opposing face. At K=8 exact BVH8 and both Meshlet modes
emit it, while the two Hash modes still miss it on this frame.

After every synchronous detect the probe checks raw found counts against returned
array lengths. Zero pairs were dropped. Sparse runs had capacity for 64 VT and
64 EE pairs each. The read-only observer reads Meshlet's active discovery flag
and Hash's last build step and valid cell size from shared buffers. It fails if
the pinned Swift storage names change. BVH8 is configured to query every frame.
