#!/usr/bin/env python3
"""
Closed-loop check of the CUDA detectors inside NeDO (https://github.com/zhojyu/nedo).

NeDO's contact detector is replaced by FastCollision and its "two-layers" cloth scene is rolled out
repeatedly. Every saved frame is scored for cloth self-crossings: an edge that intersects a
non-adjacent triangle. The script prints how many runs ever cross and the worst crossing count.

Setup (Linux, NVIDIA GPU, CUDA 12):
    git clone https://github.com/zhojyu/nedo && git -C nedo checkout df8f8945dabcc45cb35e5b664cddb71f00b40c61
    # nedo/environment.yml pins torch, numpy, scipy, PyYAML, warp-lang and trimesh; install the same
    # versions into a uv venv (uv venv && uv pip install -r <those pins>) or use the conda file.
    # Unpack the example data (nedo-examples, see the NeDO README) next to the nedo checkout.
    # The checkpoint ships in the checkout as nedo/checkpoints/2026-12-05.pt.
    FCD_CUDA_NEDO=1 bash scripts/build_cuda.sh                        # exact BVH8 (16 slots), ST-KNN (4)
    FCD_CUDA_NEDO=1 FCD_ST_KNN_SLOTS=8 bash scripts/build_cuda.sh     # ST-KNN with 8 slots
    FCD_CUDA_NEDO=1 FCD_BVH_TOP_K=4 bash scripts/build_cuda.sh        # exact BVH8 with 4 slots

Usage:
    python3 python/bench_nedo_closed_loop.py --nedo ../nedo --detector grid --runs 3
    python3 python/bench_nedo_closed_loop.py --nedo ../nedo --detector bvh8 --runs 3
    python3 python/bench_nedo_closed_loop.py --nedo ../nedo --detector st-knn --slots 8 --runs 3

The adapter admits both directions of every edge-edge pair and the converter drops pairs within the
solver's 1-ring and outside the 8 mm radius. The number of slots is fixed when the library is built;
--slots only sizes the pair buffers and must match the build (bvh8: 4, 8 or 16; st-knn: 4 or 8).
"""

import argparse
import ctypes
import json
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch

import numpy as np
import scipy.sparse as sparse
import torch
import warp as wp
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
DEFAULT_SLOTS = {"bvh8": 16, "st-knn": 4}


class FatalBenchError(RuntimeError):
    """A broken benchmark setup rather than a failed rollout; it stops the batch."""


def build_dir(detector, slots):
    """Output directory of scripts/build_cuda.sh for this detector and slot count."""
    if detector == "st-knn" and slots == 8:
        return ".build/cuda-nedo-k8"
    if detector == "bvh8" and slots != 16:
        return f".build/cuda-nedo-bvh{slots}"
    return ".build/cuda-nedo"


@wp.kernel
def _count_edge_tri(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), tris: wp.array(dtype=wp.int32, ndim=2),
                    edges: wp.array(dtype=wp.int32, ndim=2), hits: wp.array(dtype=wp.int32)):
    e = wp.tid()
    i0, i1 = edges[e, 0], edges[e, 1]
    p, q = x[i0], x[i1]
    query = wp.mesh_query_aabb(mesh, wp.min(p, q), wp.max(p, q))
    f = int(0)
    n = int(0)
    while wp.mesh_query_aabb_next(query, f):
        a, b, c = tris[f, 0], tris[f, 1], tris[f, 2]
        if a == i0 or a == i1 or b == i0 or b == i1 or c == i0 or c == i1:
            continue
        # Moller-Trumbore with the segment parameter restricted to [0, 1].
        d = q - p
        e1 = x[b] - x[a]
        e2 = x[c] - x[a]
        h = wp.cross(d, e2)
        det = wp.dot(e1, h)
        if wp.abs(det) < 1e-14:
            continue
        inv = 1.0 / det
        s = p - x[a]
        u = inv * wp.dot(s, h)
        if u < 0.0 or u > 1.0:
            continue
        qq = wp.cross(s, e1)
        v = inv * wp.dot(d, qq)
        if v < 0.0 or u + v > 1.0:
            continue
        t = inv * wp.dot(e2, qq)
        if t >= 0.0 and t <= 1.0:
            n += 1
    hits[e] = n


def count_crossings(positions, faces):
    """Return the number of crossing edge/triangle pairs per frame (-1 for a non-finite frame)."""
    wp.config.quiet = True
    f = faces.astype(np.int32)
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0).astype(np.int32)
    tris, edges = wp.array(f, dtype=wp.int32), wp.array(e, dtype=wp.int32)
    out = []
    for frame in positions:
        frame = frame.astype(np.float32)
        if not np.isfinite(frame).all():
            out.append(-1)
            continue
        x = wp.array(frame, dtype=wp.vec3)
        mesh = wp.Mesh(points=x, indices=wp.array(f.reshape(-1), dtype=wp.int32))
        hits = wp.zeros(len(e), dtype=wp.int32)
        wp.launch(_count_edge_tri, dim=len(e), inputs=[mesh.id, x, tris, edges, hits])
        out.append(int(hits.numpy().sum()))
    return np.array(out)


def load_fcd(lib_path):
    import fast_collision as fc

    fc._find_library = lambda: lib_path
    lib = fc._get_lib()
    ptr, u32 = ctypes.c_void_p, ctypes.c_uint32
    lib.fcd_cuda_set_device.argtypes = [ctypes.c_int32]
    lib.fcd_cuda_set_device.restype = ctypes.c_int32
    lib.fcd_cuda_encode_detect.argtypes = [ptr, ptr, ctypes.c_float, ptr, ptr, ptr, ptr, ptr, u32, u32, ptr]
    lib.fcd_cuda_encode_detect.restype = ctypes.c_int32
    lib.fcd_nedo_convert.argtypes = [
        ptr, ptr, ptr, ptr, ptr, ptr, u32, u32, ptr, ptr, ptr, ptr, ptr,
        ptr, ptr, u32, ptr, ptr, u32, ctypes.c_double, u32, ptr, u32, ptr,
        ptr, ptr, ptr, ptr, u32, u32, ptr, ptr, ptr,
    ]
    lib.fcd_nedo_convert.restype = ctypes.c_int32
    return fc, lib


def one_ring(faces, edges, nv):
    """Vertex-face and edge-edge pairs within one ring of each other; NeDO excludes them."""
    a, b = edges.T
    adjacency = sparse.coo_matrix(
        (np.ones(2 * len(edges), bool), (np.r_[a, b], np.r_[b, a])), shape=(nv, nv)).tocsr()

    def incidence(prims):
        rows = np.repeat(np.arange(len(prims)), prims.shape[1])
        return sparse.coo_matrix((np.ones(prims.size, bool), (rows, prims.ravel())),
                                 shape=(len(prims), nv)).tocsr()

    fv, ev = incidence(faces), incidence(edges)
    vt = ((adjacency @ fv.T).astype(bool) > fv.T).tocoo()
    ee = sparse.triu((ev @ adjacency @ ev.T).astype(bool) > (ev @ ev.T).astype(bool), 1).tocoo()
    return adjacency, vt, ee


def make_query_class(fc, lib, backend, slots, spans):
    """Build a drop-in for NeDO's GridQuery that fills its pair lists from FastCollision."""

    class FcdQuery:
        def __init__(self, detector, positions, radius, epsilon, capacities, *, capture=True):
            config = detector.config
            if capture or config.filter_rings != 1 or config.vt_buffer_size or config.ee_buffer_size:
                raise ValueError("The adapter requires eager NeDO, filter_rings=1 and uncapped grid rows")
            self.lib, self.radius = lib, radius
            self.positions = positions.float().contiguous().clone()
            dev = positions.device
            faces = detector.model.faces.cpu().numpy()
            edges = detector.model.edges.cpu().numpy()
            nv, self.ne = len(positions), len(edges)
            if self.ne * self.ne > (1 << 36):
                raise ValueError("The topology exceeds the EE deduplication key space")
            self.max_vt, self.max_ee = nv * slots, self.ne * slots
            if lib.fcd_cuda_set_device(dev.index) != 0:
                raise RuntimeError(f"Cannot select FastCollision device {dev}")
            self.fcd = fc.CollisionDetector(
                detector.model.rest.detach().float().cpu().numpy(), faces, backend=backend,
                query_radius=radius, bvh_stride=1, max_vt_pairs=self.max_vt, max_ee_pairs=self.max_ee)

            # Match edge IDs by their unordered vertex endpoints.
            n_a, n_b = np.sort(edges.astype(np.int64), axis=1).T
            keys = n_a * nv + n_b
            order = np.argsort(keys)
            f_a, f_b = np.sort(self.fcd.edges.astype(np.int64), axis=1).T
            fcd_keys = f_a * nv + f_b
            if not np.array_equal(keys[order], np.sort(fcd_keys)):
                raise ValueError("FastCollision and NeDO edge sets differ")

            def i32(data):
                return torch.as_tensor(np.ascontiguousarray(data), dtype=torch.int32, device=dev)

            def empty(n):
                return torch.empty(n, dtype=torch.int32, device=dev)

            self.fcd_to_nedo = i32(order[np.searchsorted(keys[order], fcd_keys)])
            self.faces, self.edges = i32(faces), i32(edges)
            adj, local_vt, local_ee = one_ring(faces, edges, nv)
            self.adj_off, self.adj_nbr = i32(adj.indptr), i32(adj.indices)
            self.local_vt = i32(local_vt.row), i32(local_vt.col)
            self.local_ee = i32(local_ee.row), i32(local_ee.col)
            self.raw = tuple(empty(n) for n in (self.max_vt, self.max_vt, self.max_ee, self.max_ee))
            self.raw_counts = empty(2)
            self.table = torch.zeros(1 << (2 * self.max_ee - 1).bit_length(), dtype=torch.int64, device=dev)
            self.generation = torch.zeros(1, dtype=torch.int32, device=dev)
            cap_vt, cap_ee = self.max_vt + local_vt.nnz, self.max_ee + local_ee.nnz
            self.caps = cap_vt, cap_ee
            self.out = tuple(empty(n) for n in (cap_vt, cap_vt, cap_ee, cap_ee))
            self.out_counts = torch.zeros(2, dtype=torch.int32, device=dev)
            self.summary = torch.zeros(4, dtype=torch.int64, device=dev)

        def run(self, positions):
            self.positions.copy_(positions)
            stream = torch.cuda.current_stream(self.positions.device)
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record(stream)
            self.calculate(stream.cuda_stream)
            end.record(stream)
            spans.append((begin, end))
            return self.summary

        def calculate(self, stream):
            x = self.positions.data_ptr()
            raw = [t.data_ptr() for t in self.raw]
            status = self.lib.fcd_cuda_encode_detect(
                self.fcd._handle, x, self.radius, *raw, self.raw_counts.data_ptr(), 0, 0, stream)
            if status != 1:
                raise RuntimeError(f"fcd_cuda_encode_detect returned {status}")
            lv, lf = self.local_vt
            la, lb = self.local_ee
            status = self.lib.fcd_nedo_convert(
                x, self.raw_counts.data_ptr(), *raw, self.max_vt, self.max_ee,
                self.faces.data_ptr(), self.edges.data_ptr(), self.fcd_to_nedo.data_ptr(),
                self.adj_off.data_ptr(), self.adj_nbr.data_ptr(),
                lv.data_ptr(), lf.data_ptr(), len(lv), la.data_ptr(), lb.data_ptr(), len(la),
                self.radius * self.radius, self.ne, self.table.data_ptr(), len(self.table) - 1,
                self.generation.data_ptr(), *[t.data_ptr() for t in self.out], *self.caps,
                self.out_counts.data_ptr(), self.summary.data_ptr(), stream)
            if status != 0:
                raise RuntimeError(f"fcd_nedo_convert returned {status}")

        def pairs(self, summary, contact_pairs):
            # The adapter stores pair-buffer overflow flags in NeDO's unused grid row maxima.
            nvt, vt_overflow, nee, ee_overflow = (int(x) for x in summary)
            if vt_overflow or ee_overflow:
                raise FatalBenchError(f"FastCollision pair buffers overflowed (VT {vt_overflow}, EE {ee_overflow})")
            v, f, a, b = self.out
            return contact_pairs(v[:nvt].clone(), f[:nvt].clone(), a[:nee].clone(), b[:nee].clone())

    return FcdQuery


def write_config(nedo, out):
    """Eager variant of NeDO's two-layers scene (the adapter cannot run under CUDA graphs)."""
    cfg = nedo / "examples/configs/two-layers.yaml"
    plan = yaml.safe_load(cfg.read_text())
    plan["base_config"] = str((cfg.parent / plan["base_config"]).resolve())
    plan["sequence"] = str((cfg.parent / plan["sequence"]).resolve())
    plan["solver"]["cuda_graph"] = False
    path = out / "two-layers-eager.yaml"
    path.write_text(yaml.safe_dump(plan))
    return path


def rollout(args, config, out):
    import infer
    from nedo.collision import hash as collision_hash
    from nedo.solver.solver import Solver
    from nedo.state import ContactPairs

    spans, step_ms, detect_ms, fcd_calls = [], [], [], [0]
    original_step_many = Solver.step_many
    original_collect = collision_hash.Detector.collect_pairs

    def timed_step_many(self, state, controls, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = original_step_many(self, state, controls, **kwargs)
        torch.cuda.synchronize()
        fcd_calls[0] += len(spans)
        step_ms.extend([(time.perf_counter() - start) * 1e3 / len(controls)] * len(controls))
        detect_ms.extend([sum(b.elapsed_time(e) for b, e in spans) / len(controls)] * len(controls))
        spans.clear()
        return result

    patches = [patch.object(Solver, "step_many", timed_step_many)]
    if args.detector != "grid":
        fc, lib = load_fcd(args.lib)
        query_class = make_query_class(fc, lib, args.detector, args.slots, spans)

        def collect_pairs(self, query, summary):
            if isinstance(query, query_class):
                return query.pairs(summary, ContactPairs)
            return original_collect(self, query, summary)

        patches += [patch.object(collision_hash, "GridQuery", query_class),
                    patch.object(collision_hash.Detector, "collect_pairs", collect_pairs)]
    for p in patches:
        p.start()
    try:
        infer.run_rollout(config, args.nedo / "checkpoints/2026-12-05.pt", out)
    finally:
        for p in patches:
            p.stop()
    result = json.loads((out / "result.json").read_text())
    if result["status"] != "complete":
        raise RuntimeError(f"Incomplete NeDO rollout: {result}")
    if args.detector != "grid" and fcd_calls[0] == 0:
        raise FatalBenchError("FastCollision never ran; NeDO's own detector did")
    skip = min(200, len(step_ms) // 4)
    return {"steps": result["steps"], "fcd_calls": fcd_calls[0], "step_ms_median": float(np.median(step_ms[skip:])),
            "detect_ms_median": float(np.median(detect_ms[skip:])) if args.detector != "grid" else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nedo", type=Path, required=True, help="NeDO checkout (pinned commit, see above)")
    parser.add_argument("--detector", choices=["grid", "bvh8", "st-knn"], default="bvh8",
                        help="grid is NeDO's own untruncated detector")
    parser.add_argument("--slots", type=int, help="slots per query; must match the build (default 16 / 4)")
    parser.add_argument("--lib", type=Path, help="library built with FCD_CUDA_NEDO=1 (default: matching .build dir)")
    parser.add_argument("--runs", type=int, default=3, choices=range(1, 1001), metavar="N")
    parser.add_argument("--output", type=Path, default=Path("nedo_closed_loop"))
    parser.add_argument("--keep-frames", action="store_true", help="keep each run's rollout.npz")
    args = parser.parse_args()
    args.nedo = args.nedo.resolve()
    args.slots = args.slots or DEFAULT_SLOTS.get(args.detector)
    if args.slots not in {"bvh8": (4, 8, 16), "st-knn": (4, 8), "grid": (None,)}[args.detector]:
        parser.error(f"unsupported slot count for {args.detector}")
    if args.detector != "grid":
        # The slot count is fixed at build time, so the library must come from the matching build.
        expected = ROOT / build_dir(args.detector, args.slots)
        args.lib = (args.lib or expected / "libFastCollisionCUDA.so").resolve(strict=True)
        if args.lib.parent.name != expected.name:
            parser.error(f"--detector {args.detector} --slots {args.slots} needs a library from {expected.name}, "
                         f"got {args.lib}")
    sys.path.insert(0, str(args.nedo))
    tag = args.detector if args.detector == "grid" else f"{args.detector}-{args.slots}"
    args.output.mkdir(parents=True, exist_ok=True)
    config = write_config(args.nedo, args.output)

    # A run fails if it ever crosses, has a non-finite frame (the cloth blew up) or aborts.
    runs = []
    for i in range(args.runs):
        out = args.output / f"{tag}-run{i}"
        if out.exists():
            shutil.rmtree(out)
        try:
            row = rollout(args, config, out)
        except FatalBenchError:
            raise
        except Exception as error:  # A solver blow-up can surface as any exception; record it and go on.
            if "CUDA" in str(error) or "cuda" in type(error).__name__.lower():
                raise  # A CUDA error leaves the context unusable for the remaining runs.
            row = {"run": i, "status": "aborted", "error": f"{type(error).__name__}: {error}"}
        else:
            npz = np.load(out / "rollout.npz")
            per_frame = count_crossings(npz["positions"], npz["faces"])
            crossed = per_frame > 0
            row.update(run=i, status="complete", max_crossings=int(per_frame.max(initial=0)),
                       nonfinite_frames=int((per_frame < 0).sum()),
                       first_crossing_step=int(npz["saved_steps"][np.argmax(crossed)]) if crossed.any() else None)
            if not args.keep_frames:
                (out / "rollout.npz").unlink()
        runs.append(row)
        print(json.dumps(row), flush=True)

        done = [r for r in runs if r["status"] == "complete"]
        summary = {"detector": args.detector, "slots": args.slots, "gpu": torch.cuda.get_device_name(),
                   "runs": len(runs), "runs_crossing": sum(r["max_crossings"] > 0 for r in done),
                   "runs_nonfinite": sum(r["nonfinite_frames"] > 0 for r in done),
                   "runs_aborted": len(runs) - len(done),
                   "worst_run_max_crossings": max((r["max_crossings"] for r in done), default=None),
                   "per_run": runs}
        summary["runs_failed"] = sum(r["status"] != "complete" or r["max_crossings"] > 0 or r["nonfinite_frames"] > 0
                                     for r in runs)
        (args.output / f"{tag}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{tag}: {summary['runs_crossing']}/{len(runs)} runs cross ({summary['runs_nonfinite']} with non-finite "
          f"frames, {summary['runs_aborted']} aborted), worst max {summary['worst_run_max_crossings']} "
          f"on {summary['gpu']}")


if __name__ == "__main__":
    main()
