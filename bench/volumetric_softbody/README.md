# Dynamic proximity on tetrahedral soft-body boundaries

At a wall thickness of 0.20 query radii, exact nearest-four selection fills **all four VT slots with the opposite wall** on 920 of the 1,243 owner-frames that also have an eligible external contact. At 0.72 radii this happens on 232 of 840, and at 1.35 radii on 0 of 840. In a connected three-lobe fold, 264 central vertex-frames have eligible targets on both flanks. Exact nearest selection retains both flanks on **0 of 264**, even at eight slots. These counts isolate a limit of the requested output before any approximate search or temporal cache enters the experiment.

This experiment extends the rigid–deformable replay in [#144](https://github.com/LuckyIYI/fast-collision-detection/pull/144) with deforming tetrahedra, a sealed cavity, and a same-body opposing-patch fixture for [#115](https://github.com/LuckyIYI/fast-collision-detection/issues/115) and [#202](https://github.com/LuckyIYI/fast-collision-detection/issues/202). All trajectories are prescribed. Contacts are discrete proximity observations. Force transmission, slip, penetration prevention and continuous collision detection would require additional experiments.

## Geometry and motion

All five trajectories use the same 7.37 mm search radius and 25 frames, including the unloaded endpoints. The load follows one compression/release cycle, reaching its maximum at frame 12. Each occupied hexahedral cell is subdivided into six conforming tetrahedra along its body diagonal. We cancel oppositely oriented interior faces, compact the surviving vertices and retain both skins of a cavity. The generator checks closed, consistently oriented boundaries and strictly positive signed volume for **every tetrahedron at every sampled frame**. The public engine receives only the compact triangles and positions. Labels and tetrahedral edges are retained for diagnostics.

| Trajectory | Tets | Volume / boundary vertices | Triangles / edges | What changes |
|---|---:|---:|---:|---|
| Three-lobe fold | 1,116 | 384 / 324 | 644 / 966 | Three prongs share a solid base. A height-dependent bend brings both flanks of the central prong into range as the block shortens 28%. |
| Indentation, three wall thicknesses | 1,608 each | 559 / 550 | 1,088 / 1,632 | A compliant block approaches the outer skin of a sealed box. Both deform with a Gaussian indentation. The outer surface and pad trajectory are identical across thicknesses. |
| Opposing torsion | 720 | 264 / 228 | 448 / 672 | Two solid beams approach under opposite, height-dependent twists and axial compression. The facing edges and nearest triangles change during approach and release. |

The indentation parameter varies the *top* wall thickness (1.474, 5.3064 and 9.9495 mm). Side and bottom geometry stay fixed. Changing wall thickness moves the cavity ceiling and changes how many **inner** primitives also come within range of the pad. For direct comparison across thickness, the exposed-patch denominator below stays fixed. EE always uses the smaller original edge ID as owner; results describe this one body order.

## What consumes a slot?

The following CPU controls sort every eligible partner by squared distance, breaking exact ties by target ID. The split control assigns K slots to each class before selection. The exposed surface metric counts in-radius pairs between the pad's bottom and the shell's outer indentation patch in either query direction. Both primitive endpoints (all three vertices for a triangle) must belong to their labeled patch. The pad-to-cavity-skin pairs are excluded from this particular metric.

| Wall / radius | Global K | External-active VT owner-frames with all K slots on the opposite wall | Exposed VT recovered / 10,762 | Exposed EE recovered / 25,434 |
|---:|---:|---:|---:|---:|
| 0.20 | 4 | 920 / 1,243 | 908 | 102 |
| 0.72 | 4 | 232 / 840 | 1,643 | 3,461 |
| 1.35 | 4 | 0 / 840 | 1,902 | 4,361 |
| 0.20 | 8 | 833 / 1,243 | 1,993 | 1,727 |
| 0.72 | 8 | 6 / 840 | 3,210 | 6,536 |
| 1.35 | 8 | 0 / 840 | 3,723 | 8,481 |

At equal total capacity on the thinnest wall, exact **split 4+4** recovers 2,409 exposed VT and 5,764 exposed EE samples, versus 1,993 and 1,727 for global 8. Class reservation prevents self candidates from taking external slots. All external candidates, including a hidden inner skin closer than the radius, still compete within the external class. A thickness below the radius permits this opposite-wall competition. Whether it fills K slots also depends on indentation gap, tessellation density, query location and K.

For the fold, both flanks are labeled in material coordinates, all on the same body. Exact global K=4 recovers 1,106 / 18,536 independently ranked exterior VT slots and K=8 recovers 2,788 / 34,069. Both body-split controls return the same counts as their global counterparts. On the twisting two-body trajectory, the corresponding exact split K=4 coverage rises from 2,049 to 3,037 / 3,037 exterior VT slots and from 4,489 to 5,717 / 5,717 exterior EE slots. Label reservation therefore has a measurable benefit when the competing patches belong to different bodies. Coverage here counts geometric candidates; inferring which constraints carry load would require a solver.

## Oracle and reporting contract

The runner uses the [frozen Swift CPU oracle](../../Sources/fcd-bench/Oracle.swift) with a sufficiently large K to enumerate **every** eligible VT and lower-ID-owned EE pair. Eligibility uses strict distance below r, excludes shared vertices and uses the existing surface one-ring crease rule (one-ring pairs qualify below 2.4 mm). Per-owner ranking and tie grouping reuse the oracle's squared-distance routines and relative tie tolerance. All policies see the same frame, topology, owner IDs and target sets. Each ratio pools hit and reference counts over frames; an empty target is recorded as null.

| Columns in quality.csv | Reference and interpretation |
|---|---|
| top, crit | Global nearest K and the subset within r/2. Each tie group earns at most its slot count. Recall is single-frame, including cold start. |
| exterior_top, exterior_crit | Rerank the eligible cross-body and same-body non-rest-close pairs **before** applying K. Same-body rest-close means primitive distance in the unloaded pose is below r. This proxy can include same-surface neighbors that approach under compression. |
| exterior, external, exposed | Uncapped hit/target counts for the exterior proxy, all cross-body pairs, and the explicitly labeled outer-skin/pad-bottom pairs. The last metric is defined only for indentation. |
| opposite, wall_filled, external_owners | Rest-close pairs between labeled outer and cavity top skins. The stricter starvation count requires an external candidate, K observed opposite-wall partners, and zero external hits for that owner-frame. |
| tet_link | An eligible pair with at least one constituent vertex pair joined by a tetrahedral edge absent from the triangulated boundary graph. This measures otherwise invisible through-material adjacency. A primitive pair may also contain surface-adjacent vertices. |
| bilateral | Central-lobe owners observing at least one target on each distinct flank, divided by owners for which both are eligible. This metric counts owner-frames, with geometry labels independent of distance ranking. |
| emitted, invalid | Distinct emitted pairs and emitted keys outside the exhaustive oracle. Malformed IDs, duplicate keys, incorrect ownership/class, per-query budget violations and output truncation fail the run. |

The [per-frame counts](results/quality.csv), [mesh inventory](results/geometry.csv) and [pooled JSON](results/summary.json) contain the full CPU controls. Detector revision: `e9e922a`.

## Search and timing protocol

Global configurations are STNC-Hash stride 2, its reduced-budget stride-6 preset, STNC-Meshlet fast and high recall, and BVH8 with refit every frame. Every configuration runs with K=4 and 8. The [Metal split engine](../../Sources/FastCollision/SplitCollisionEngine.swift) runs stride-2 Hash with **K self + K external** slots and both subengines enabled. Compare split 4+4 with global 8 for equal slot capacity. Comparing split K+K with global K measures the combined effect of capacity and reservation.

The first full trajectory supplies quality data and warms pipelines. Timing replays reset histories, rotate configuration order, use the same 25 input poses, and include the first search after reset. The output reports the median of three trajectory means using Metal command-buffer GPU timestamps. The split timing sums the two serial detector calls; host readback, input construction, allocation, verification and CPU oracle time are excluded. The runner requires a successful process-list check with no active sibling `fcd-bench` before accessing Metal and before each timed batch. These are small meshes, so dispatch costs can dominate.

## What carries over from the Wing Lemma?

The Wing Lemma concerns the **connected edge sublevel set on a convex planar triangulation**. On a locally planar boundary patch, a retained nearest seed and wing expansion can still follow changes of nearest edge along that patch. A thin wall has a second sheet close in space, a folded body has multiple disconnected parts of a distance sublevel set, and two bodies have disjoint boundary graphs. A single seed has no corresponding reachability or K-step guarantee across these gaps. Hash or meshlet discovery can introduce another seed. Split reserves space to retain it when its body class differs.

For a volumetric traversal, a useful conditional replacement is connectivity of **cells intersected by the query capsule**. In a conforming tetrahedralization of a convex solid, the capsule/solid intersection is convex. A generic segment joining two points in this intersection crosses a chain of face-adjacent tetrahedra that all meet the capsule. Contacts exactly on edges or vertices require visiting the incident cell fan. This is a statement about cells touched by a connected region. Restricting traversal to boundary edges, discarding structural neighbors, ranking primitives, or keeping only K seeds can break the argument. Cavities and folds can disconnect the intersection itself. A traversal of volumetric one-rings or a seed for each relevant contact component could augment boundary discovery; neither mechanism is implemented by these boundary engines. The tet-link counts measure where through-material edges exist without establishing a new search-accuracy theorem.

## Reproduction

Run from the repository root on a Mac with SwiftPM, Command Line Tools and Python 3. The CPU replay also builds the library and does not require an available Metal device. All scratch products are written beneath `.build/volumetric-softbody/`.

```sh
python3 -m unittest discover -s bench/volumetric_softbody -v
bash bench/volumetric_softbody/run.sh cpu
bash bench/volumetric_softbody/run.sh metal
python3 bench/volumetric_softbody/verify.py metal .build/volumetric-softbody/metal
```

The optional second runner argument selects an output directory. Each completed run writes per-frame quality counts, geometry inventory, and a JSON summary. Metal additionally writes the device name and the three underlying timing samples per configuration. Re-running the verifier without the write flag checks the stored summary against the CSVs. Geometry and CPU controls are deterministic; candidate ordering on the GPU and elapsed time can vary between launches.
