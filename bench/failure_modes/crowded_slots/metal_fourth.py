"""Metal, opt-in fourth VT experiment for the two-sheet drop in #160.

The rule matches cuda_fourth.cu, but it runs on the host. On Metal the solver already reads
the pairs from host memory (closed_loop.SwappedDetector.search_host), so the edit runs on
NumPy arrays after each search and before fill_rows. No change to the detector, kernels or solver.

    bash bench/failure_modes/crowded_slots/build_k.sh
    python bench/failure_modes/crowded_slots/metal_fourth.py --verify --sweeps --repeats 3
    python bench/failure_modes/crowded_slots/metal_fourth.py --boundary --verify --sweeps --repeats 3

The edit's time is CPU time and is reported as such, never as detector GPU time.
"""

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fourth_metrics import _triangle_distance, boundary_vertices, exterior_coverage, sweep_counts, topology  # noqa: E402

CREASE = 0.0024  # one-ring crease exception, as in the CUDA helper and Hash (LOCAL_CREASE_R2)
IMPROVE = 1e-8  # boundary recovery replaces a sole exterior entry only if more than 10 nm closer
CHUNK = 64  # query vertices per vectorized block


class HostFourth:
    """The CUDA fourth-slot rule on host arrays, in float64. Independent of the detector backend.

    For every vertex with exactly four VT entries and no exterior face among them, put the
    nearest eligible exterior face strictly within the radius into the entry that comes last in
    output order (CUDA's "entry four"). With boundary=True, a full row whose only exterior face
    belongs to a boundary vertex may also swap that entry, in place, for a face more than 10 nm
    closer. Exterior: another connected component, or rest distance at least the radius. Faces
    containing the vertex, and one-ring faces at 2.4 mm or more, are not eligible. Ties go to the
    lower face ID. Rows with fewer than four entries or two or more exterior entries stay unchanged.
    """

    def __init__(self, rest, faces, edges, radius, boundary=False):
        self.rest = np.asarray(rest, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        self.n, self.f = len(self.rest), len(self.faces)
        # The detector receives the radius as a float32; compare against the same value.
        self.r = float(np.float32(radius))
        self.labels, self.adj = topology(np.asarray(edges), self.n)
        self.flags = boundary_vertices(self.faces, self.n).astype(bool) if boundary else None
        self.local = self._rest_close()

    def _rest_close(self):
        """Sorted keys u * F + t of same-component pairs closer than the radius at rest."""
        tri = self.rest[self.faces]
        lo, hi = tri.min(axis=1) - self.r, tri.max(axis=1) + self.r
        keys = []
        for start in range(0, self.n, CHUNK):
            p = self.rest[start:start + CHUNK, None, :]
            u, t = np.nonzero(np.all((p >= lo) & (p <= hi), axis=2))
            u += start
            same = self.labels[u] == self.labels[self.faces[t, 0]]
            u, t = u[same], t[same]
            near = _triangle_distance(self.rest[u], tri[t]) < self.r
            keys.append(u[near] * self.f + t[near])
        return np.sort(np.concatenate(keys)) if keys else np.empty(0, dtype=np.int64)

    def exterior(self, u, t):
        keys = u * self.f + t
        at = np.minimum(np.searchsorted(self.local, keys), max(len(self.local) - 1, 0))
        listed = (self.local[at] == keys) if len(self.local) else np.zeros(len(keys), dtype=bool)
        return (self.labels[u] != self.labels[self.faces[t, 0]]) | ~listed

    def distance(self, q, u, t):
        """Eligible current distances, inf where the pair is not an eligible exterior contact."""
        tri = self.faces[t]
        d = _triangle_distance(q[u], q[tri])
        own = np.any(tri == u[:, None], axis=1)
        ring = np.any(self.adj[u][:, :, None] == tri[:, None, :], axis=(1, 2))
        ok = self.exterior(u, t) & ~own & ~(ring & (d >= CREASE))
        return np.where(ok, d, np.inf)

    def nearest(self, q, us, bounds, exhaustive=False):
        """Nearest eligible exterior face strictly closer than bounds[i] to q[us[i]], ties to the lower ID.

        The default visits only faces whose box, grown by the radius, holds the vertex. Any face
        strictly within the radius passes that test. exhaustive=True scores every face instead.
        """
        best_t = np.full(len(us), -1, dtype=np.int64)
        best_d = np.asarray(bounds, dtype=np.float64).copy()
        tri = q[self.faces]
        lo, hi = tri.min(axis=1) - self.r, tri.max(axis=1) + self.r
        for start in range(0, len(us), CHUNK):
            chunk = us[start:start + CHUNK]
            if exhaustive:
                i, t = np.divmod(np.arange(len(chunk) * self.f), self.f)
            else:
                i, t = np.nonzero(np.all((q[chunk, None, :] >= lo) & (q[chunk, None, :] <= hi), axis=2))
            d = self.distance(q, chunk[i], t)
            keep = d < best_d[start + i]
            i, t, d = i[keep], t[keep], d[keep]
            if not len(i):
                continue
            order = np.lexsort((t, d, i))
            i, t, d = i[order], t[order], d[order]
            first = np.r_[True, i[1:] != i[:-1]]
            best_t[start + i[first]] = t[first]
            best_d[start + i[first]] = d[first]
        return best_t, best_d

    def apply(self, q, owners, ids, exhaustive=False):
        """Edit ids in place. Returns the number of replaced entries."""
        q = np.asarray(q, dtype=np.float64).reshape(-1, 3)
        owners = np.asarray(owners, dtype=np.int64)
        sizes = np.bincount(owners, minlength=self.n)
        if sizes.max(initial=0) > 4:
            raise ValueError("a VT row has more than four entries: build the detector with K=4")
        entries = np.flatnonzero(sizes[owners] == 4)
        if not len(entries):
            return 0
        # Group each full row's four positions, keeping their output order.
        rows = entries[np.argsort(owners[entries], kind="stable")].reshape(-1, 4)
        u = owners[rows[:, 0]]
        current = np.asarray(ids)[rows].astype(np.int64)
        ext = self.exterior(np.repeat(u, 4), current.ravel()).reshape(-1, 4)
        count = ext.sum(axis=1)
        slot = rows[:, 3].copy()
        bound = np.full(len(u), self.r)
        todo = count == 0
        if self.flags is not None:
            recover = (count == 1) & self.flags[u]
            column = ext[recover].argmax(axis=1)
            slot[recover] = rows[recover, column]
            held = current[recover, column]
            d = _triangle_distance(q[u[recover]], q[self.faces[held]])
            bound[recover] = np.minimum(self.r, np.maximum(0.0, d - IMPROVE))
            todo |= recover
        found, _ = self.nearest(q, u[todo], bound[todo], exhaustive)
        hit = found >= 0
        ids[slot[todo][hit]] = found[hit]
        return int(hit.sum())


def row_order(q, owners, ids, faces):
    """How the backend lays out VT rows: contiguous per owner, and full rows in nondecreasing distance."""
    owners = np.asarray(owners, dtype=np.int64)
    runs = int(np.count_nonzero(np.diff(owners))) + 1 if len(owners) else 0
    contiguous = runs == len(np.unique(owners))
    sizes = np.bincount(owners, minlength=len(q))
    entries = np.flatnonzero(sizes[owners] == 4)
    rows = entries[np.argsort(owners[entries], kind="stable")].reshape(-1, 4)
    q = np.asarray(q, dtype=np.float64)
    d = _triangle_distance(q[owners[rows].ravel()], q[faces[np.asarray(ids)[rows].ravel()]]).reshape(-1, 4)
    ordered = np.all(np.diff(d, axis=1) >= -1e-12, axis=1)
    return dict(contiguous=bool(contiguous), full_rows=len(rows), nondecreasing_rows=int(ordered.sum()))


def trial(opt, arm, method, verify, sweeps, coverage_search=6):
    """One closed-loop drop on Metal. method is "stock", "fourth" or "boundary"."""
    import warp as wp

    import crowded_slots as cs  # loads kdet first, which points fast_collision at the build_k.sh copy

    cl, kdet = cs.cl, cs.kdet
    name, _, k = arm.partition(":")
    k = int(k or 4)
    cl.SCENES["drop"] = lambda: cs.Drop(opt)

    def factory(rest, faces, query_radius, **_):
        return kdet.make(name, k, rest, faces, query_radius)

    cl.ARMS[arm], saved = dict(backend=name), cl.CollisionDetector
    cl.CollisionDetector = factory
    try:
        sim = cl.Simulation("drop", arm, opt)
    finally:
        cl.CollisionDetector = saved
    s = sim.swapped
    rest = sim.model.particle_q.numpy().copy()
    faces = sim.model.tri_indices.numpy().reshape(-1, 3).astype(np.int32)
    edges = s.det.edges.astype(np.int64)
    if s.det.max_vt_pairs != 4 * len(rest):
        raise ValueError(f"{arm} does not give four VT slots per vertex")
    helper = None if method == "stock" else HostFourth(rest, faces, edges, s.radius, boundary=method == "boundary")
    base = s.search
    counts, changes, history, frames, drops, host_ms, layouts = [], [], [], [], [], [], []
    sample = None

    def search(q):
        nonlocal sample
        base(q)
        nv, ne = map(int, s.counters.numpy())
        counts.append((nv, ne))
        pos = q.numpy()
        if sweeps:
            history.append(pos.copy())
        owners, ids = s.vt[0].numpy()[:nv], s.vt[1].numpy()[:nv]  # views of the solver's input
        layouts.append(row_order(pos, owners, ids, faces))
        before = None
        if helper:
            before = ids.copy()
            reference = ids.copy()
            if verify:
                helper.apply(pos, owners, reference, exhaustive=True)
            start = time.perf_counter()
            changed = helper.apply(pos, owners, ids)
            host_ms.append(1e3 * (time.perf_counter() - start))
            if verify:
                np.testing.assert_array_equal(ids, reference)
            diff = np.flatnonzero(before != ids)
            sizes = np.bincount(owners, minlength=len(rest))
            moved = owners[diff]
            if np.any(sizes[moved] != 4) or np.unique(moved).size != len(diff) or len(diff) != changed:
                raise ValueError("expected at most one edit per full row")
            if np.unique(owners.astype(np.int64) * len(faces) + ids).size != nv:
                raise ValueError("duplicate VT entry")
            changes.append(len(diff))
        if len(counts) - 1 == coverage_search:
            sample = (pos.copy(), owners.copy(), ids.copy(), before)

    s.search = search
    detect = sim.solver._collision_detection_penetration_free

    def counted(state, **kwargs):
        detect(state, **kwargs)
        drops.append(cl.dropped_contacts(sim.solver.trimesh_collision_info))

    sim.solver._collision_detection_penetration_free = counted
    measure = cl.PenetrationCounter(sim.model)
    try:
        for _ in range(opt.frames):
            sim.frame()
            frames.append(int(measure(sim.state.particle_q)))
    finally:
        s.search = base
        sim.solver._collision_detection_penetration_free = detect
    if len(drops) != len(counts) or sample is None:
        raise ValueError("unexpected search schedule")
    q, owners, targets, before = sample
    coverage = exterior_coverage(q, rest, faces, edges, s.radius, owners, targets, before)
    result = dict(method=method, arm=arm, turn=opt.turn, h=opt.h,
                  exterior=dict(search=coverage_search, **coverage),
                  crossings=frames, peak=max(frames), searches=len(counts), dropped=int(sum(drops)),
                  first_frame=next((i for i, c in enumerate(frames) if c), None),
                  max_vt=max(v for v, _ in counts), max_ee=max(e for _, e in counts),
                  replacements=sum(changes), exhaustive_checks=len(changes) if verify else 0,
                  rows=dict(contiguous=all(x["contiguous"] for x in layouts),
                            full_rows=sum(x["full_rows"] for x in layouts),
                            nondecreasing_rows=sum(x["nondecreasing_rows"] for x in layouts)))
    if host_ms:
        result["host_edit_ms_cpu"] = dict(median=float(np.median(host_ms)), max=float(np.max(host_ms)))
    if sweeps:
        result.update(sweep_counts(history, sim.state.particle_q.numpy(), faces, edges, len(rest) // 2))
    wp.synchronize()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", default="hash-s2:4", help="kdet backend:K with four VT slots (default hash-s2:4)")
    parser.add_argument("--turn", type=float, default=7.0)
    parser.add_argument("--h", type=float, default=0.0026)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--verify", action="store_true", help="check every edit against an all-faces scan")
    parser.add_argument("--boundary", action="store_true",
                        help="compare fourth with recovery of a sole exterior contact on full boundary rows")
    parser.add_argument("--sweeps", action="store_true", help="sweep between searches and through the final state")
    parser.add_argument("--coverage-search", type=int, default=6, choices=range(60), metavar="0-59",
                        help="zero-based search for the CPU exterior coverage check (default 6)")
    args = parser.parse_args()
    import warp as wp

    wp.config.quiet = True
    opt = SimpleNamespace(mesh="equilateral", n=30, h=args.h, gap0=0.012, v0=3.0, turn=args.turn,
                          gap=0.0055, frames=3, rows=128, device="cpu", per_iteration=False,
                          rounds=1, size=None)
    pair = ["fourth", "boundary"] if args.boundary else ["stock", "fourth"]
    for i in range(args.repeats):
        for method in pair[::-1] if i % 2 else pair:
            result = trial(opt, args.arm, method, args.verify, args.sweeps, args.coverage_search)
            print(json.dumps(dict(repeat=i + 1, **result)), flush=True)


if __name__ == "__main__":
    main()
