# When does a closing fold outrun Meshlet reuse?

Two triangular cloth patches approach along their common normal. At a separation of
`1.04r` the exact list is empty. Two updates later **all 6 vertex–triangle (VT)
and 9 edge–edge (EE) pairs are critical**. Changing each wing's travel from
`0.22r` to `0.24r` moves the second update across Meshlet's **cumulative**
`0.45r` discovery threshold. This tests the opposing-motion hypothesis in
[#204](https://github.com/LuckyIYI/fast-collision-detection/issues/204) and
the solver/metric question in [#160](https://github.com/LuckyIYI/fast-collision-detection/issues/160).

## Reproduce

From the repository root on an Apple Silicon Mac with Metal and Swift Command Line Tools:

```sh
bash bench/failure_modes/meshlet_closing_fold/run.sh
```

The command builds the release library, compiles the probe with the unchanged
[Swift CPU oracle](../../../Sources/fcd-bench/Oracle.swift), checks for a running
`fcd-bench`, and emits the trace to stdout. Add `--cpu` to verify the geometry,
oracle counts, slot competition and one-substep release controls without a GPU.
Detector and oracle revision: [e9e922a](https://github.com/LuckyIYI/fast-collision-detection/commit/e9e922a8824591a308aa5533663dd3876fe967a0).

## First closing contact

Each query radius is 7.5 mm. The mean rest edge length is 7.3975 mm. Each
patch translates rigidly, so all its edges keep their rest lengths. The smaller
triangle projects strictly inside the larger one. In particular, upper vertex
3 projects onto the interior of lower face 0. Its distance is the absolute
plane separation. Both patches start with positive separation and can be viewed
as local pieces of opposing wings with the distant connecting cloth omitted.

The table gives the measured CPU oracle counts at both K=4 and K=8. The free
trajectory uses the same input position arrays for every backend. Steps 0–3
place the start of closure late in the stride-six cycle.

| Search | Gap/r at 0.22r per wing | Gap/r at 0.24r per wing | Exact VT / EE | Critical VT / EE | Witness VT (3,0) |
|---|---:|---:|---:|---:|---|
| 0–3 | 1.04 | 1.04 | 0 / 0 | 0 / 0 | Outside radius |
| 4 | 0.60 | 0.56 | 6 / 9 | 0 / 0 | First eligible |
| 5 | 0.16 | 0.08 | 6 / 9 | 6 / 9 | Last query before crossing |
| 6 | −0.28 | −0.40 | 6 / 9 | 6 / 9 | Opposite side |

During the last interval the patches travel at constant normal velocity. Their
interiors first touch at search **5 + 0.3636** or **5 + 0.1667**, respectively,
then their signed order reverses. The detector sees discrete samples. For a
smooth onset, interpolate from rest to the first moving sample with cubic
Hermite slopes zero and the subsequent closing velocity. At 1/600 s per
substep the sampled wing speeds are 0.99 and 1.08 m/s.

**Falsifiable prediction.** On the first eligible search (4), Meshlet starts
with empty caches. At search 5 the per-vertex excursions since discovery are
`0.44r` and `0.48r`. The pinned gather kernel tests both single-step and
cumulative displacement. The prediction for the slow case is a missing
critical witness until discovery at 6, after the prescribed crossing. The
faster case should refresh at 5 and supply the constraint before release.
Five successive reuse steps with continuous motion at these speeds would
exceed the cumulative gate. [Metal gather kernel](../../../Sources/FastCollision/Resources/MeshletKnn.metal)

**One-substep release.** From search 5, release the two equal-mass rigid patches
with the relative normal velocity measured over 4→5. A unilateral impulse imposes
a 0.15 mm end-of-step clearance if an upper vertex inside face 0 supplies a VT
constraint. All three such rows have the same normal Jacobian in this single
degree of freedom. With an empty list the free gaps are −2.10 and −3.00 mm.
With the exact VT list the solved gap is +0.15 mm in both cases. Each backend's
actual current VT list drives its own release. EE is scored independently.
The free trajectory continues on identical positions for all detector queries.
This reduced model tests one normal response and represents no full cloth solver.

## What the three-step score remembers

The `return-022` control holds at `0.60r` through search 5, opens to `1.04r`
on scheduled search 6, then closes to `0.60r`, `0.16r` and `−0.28r`.
The turnaround can be rounded with zero slope at the peak. Search 7 has the
same 15 eligible IDs as search 5. If an ID is missed at 7, an emission at 5
still fills its oracle slot in the trailing window. At 8 the old ID has aged
out, just as the contact becomes critical. Search 9 can discover it on the far
side. A cold approach has no old IDs and cannot receive this earlier credit.

The driver reports **current hits / trailing-three hits / current slots**
separately for VT, EE, critical VT and critical EE. Each oracle distance-tie
group contributes at most its number of slots. A zero denominator is printed
explicitly. Future emissions never contribute to an earlier score.
`first_miss` lists the first differing search and original primitive IDs.
The CPU oracle and stride-one BVH8 must agree on the full sparse pair sets.

## Refresh, output capacity and density

- Each mode starts with a fresh engine at each K. The five modes are exact
  BVH8 (s=1), Meshlet fast and high (s=6), Hash (s=2), and fast Hash (s=6).
  Both detector widths and the CPU oracle width are set explicitly.
- After synchronous detect, the probe reads Meshlet's active discovery flag
  and Hash's last build step and valid cell size from their shared Metal
  buffers. The read-only observer uses Swift reflection on the pinned field
  names and fails if it cannot read them. BVH8 queries every frame.
- Every detect compares the raw found counts with the returned array lengths
  before scoring. The output includes each sparse run's VT/EE capacities.
  The disconnected triangles have no cross-patch one-ring adjacency. Each
  vertex has at most one opposing face and each canonical edge at most three
  opposing edges.
- A separate static 7×7 grid (3.1 × 2.6 mm pitch, mean edge length including
  the opposing triangle 3.1832 mm) isolates K competition on full discovery.
  For grid vertex 24, opposing face 72 is 4 mm away. The CPU enumeration finds
  four strictly closer eligible same-sheet faces: two one-ring faces within the
  2.4 mm crease guard and two beyond one ring. Another **16** in-radius
  same-sheet faces fail that guard. The opposing face ranks **fifth** and
  therefore enters the exact K=8 list. Each Metal mode reports whether it
  emitted this ID.

## Verification status

The CPU trace above and both release controls were verified with Swift 6.2.3
on an Apple M3. Metal refresh flags, backend recall and backend-driven releases
require the GPU run. The executable checks the proposed Meshlet boundary and
reports counterexamples after the comparison.
