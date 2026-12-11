# Rigid-deformable solid-boundary benchmark

Standalone experiments for [issue #115](https://github.com/LuckyIYI/fast-collision-detection/issues/115).
The CUDA backends, frozen oracle, and Suite v3 scenes are unchanged.

See [the cross-body budget study](BUDGET.md) for a rolling-sphere ranking sweep and a two-sided, closed-loop guided pinch with deformable pads.

The [separate contact cache experiment](../body_caches/README.md) compares global K=8 with independent self and external K=4 searches on CUDA Hash and Meshlet, including two-stream timing and the same guided pinch.

## Scope

Three prescribed trajectories use closed, welded triangle boundaries of 3D bodies:

- `sliding_platen`: a rigid box slides and turns above a deforming solid block.
- `rolling_sphere`: a rigid cubed-sphere moves and rotates above a deforming block.
- `squeezing_jaws`: two rigid jaws approach and withdraw from opposite sides of a compressed, sheared solid.

Each trajectory includes contact, separation beyond the query radius, and renewed contact.
The radius is 7.5 mm; the prescribed clearance varies from 1.5 to 11.5 mm.
Body 0 deforms, while the other components undergo rigid transforms. Reversing the body
insertion order preserves the geometry but changes vertex/edge ownership IDs.

This tests proximity queries on solid boundaries. It does not simulate a material,
solve contact response, query tetrahedral interiors, measure CCD, or demonstrate
closed-loop stability. The surfaces retain triangle adjacency, so this experiment
does not replace the Wing Lemma with a topology-free argument.

The public API accepts one combined mesh and has no inter-body-only query mask.
Every backend therefore also searches for same-body contacts, including on rigid
surfaces. The report isolates cross-body recall without removing that work from
performance measurements.

## What is measured

`scoring.hpp` calls the unchanged `cuda/bench/oracle.hpp` with a sufficiently large K
to enumerate every eligible in-radius partner. It then ranks two targets:

1. **Global Top-4**: the same query ownership, adjacency exclusions, critical-distance
   threshold and tie handling as the frozen oracle.
2. **Cross-body Top-4**: filter by component *before* ranking, so closer same-body
   partners cannot make the cross-body denominator disappear.

Both report critical (`d < r/2`) and Top-4 recall at every frame, including cold start.
There is no three-frame union. EE uses the oracle's canonical `e0 < e1` ownership;
reversing body order can consequently change the budget available to a contact.
Critical recall here covers critical partners within the selected Top-4, not every
nearby partner. Separate `cross_all_crit_*` columns measure coverage of **all**
critical cross-body pairs, exposing saturation beyond the fixed budget.

The global exact BVH8 comparator also has a finite Top-4 budget. It can score 100%
global recall while missing independently ranked cross-body slots. Its cross-body
score is not assumed to be 100%.

Counts are summed over active slots; empty frames contribute zero slots, rather
than a synthetic 100% score. Summaries also retain each metric's worst nonempty frame.
Raw quality CSVs retain frame and repeat indices, numerator/denominator counts,
malformed pairs, pairs excluded by the oracle, and maximum excess distance.
Uncapped found counts are checked after every detection; truncation aborts the run.
All configurations receive buffers with 64 entries per vertex/edge.

Performance uses CUDA events and device-resident positions. Five trajectory replays
are averaged per sample after six warmup trajectories, excluding the first five
steps. Backend order alternates forward/reverse over six repetitions. Timings include
both contacting and separated frames, all same-body searches and output writes.
Construction, input upload, CPU oracle evaluation, and result readback are excluded.
The CPU oracle validates accuracy; exact GPU BVH8 is the runtime comparator.

## Recorded results

The [RTX 3080 Ti Laptop report](results/rtx3080ti-laptop.md) includes all five backend
configurations on both resolutions and body orders, with raw quality/timing data and
exact source revisions. These are one-device measurements, not Metal results or a
new kernel optimization. Read the recall columns alongside the timings.

| Subdivisions per body face | Platen / sphere vertices | Jaws vertices |
|---|---:|---:|
| 12 | 1,732 | 2,598 |
| 24 | 6,916 | 10,374 |

## Reproduce

Build the backend from the revision being measured first, to avoid reusing a stale library.
The Windows measurements use the default four-slot build, MSVC `/O2 /MD /EHsc` for the
host benchmark, and `scripts/build_cuda.ps1 -Arch sm_86` for the backend.

```powershell
./scripts/build_cuda.ps1 -Arch sm_86
New-Item -ItemType Directory -Force .build/rigid-deformable | Out-Null
./scripts/run_rigid_deformable.ps1 -BenchmarkArgs @('--output', '.build/rigid-deformable/n12', '--subdivisions', '12', '--frames', '48', '--revision', (git rev-parse HEAD))
```

On Linux:

```sh
bash scripts/build_cuda.sh
mkdir -p .build/rigid-deformable
bash scripts/run_rigid_deformable.sh --output .build/rigid-deformable/n12 --subdivisions 12 --frames 48 --revision "$(git rev-parse HEAD)"
```

Repeat with `--subdivisions 24`, and with `--reverse-bodies` for both resolutions,
using a different output prefix each time. Existing files are never overwritten.
Defaults are three quality repetitions and six timing repetitions. `--mode quality`
and `--mode timing` run the phases separately; `--scene NAME` selects a single case
(pass the same `--scene NAME` to the summarizer).
The executable is also available as CMake target `fcd-bench-rigid-deformable`.

```sh
python bench/rigid_deformable/summarize.py .build/rigid-deformable/n12 --output .build/rigid-deformable/summary.json
```

## Harness validation

`bench/rigid_deformable/test.cpp` needs no GPU. It checks closed and consistently oriented
boundaries, pure rigid transforms, nondegenerate triangles, deformation and
contact/separation, then compares the spatial-hash oracle with exhaustive cross-body
VT/EE enumeration for all 48 small-scene frames across both body orders. A scoring check
also verifies tied partners and an intentionally missing slot, reconstructs the frozen
global Top-4 target, and checks that body-order reversal preserves exhaustive contact
counts. Mac/Linux CI runs this test; Linux includes ASan/UBSan.

```sh
c++ -std=c++17 -O2 -Icore/include -Icore/src bench/rigid_deformable/test.cpp core/src/collision_mesh.cpp -o test-rigid-deformable
./test-rigid-deformable
```

A successful benchmark exit means that the run completed without malformed pairs or
capacity truncation. It does not mean every backend reached full recall. Read the
reported miss counts and performance together.
