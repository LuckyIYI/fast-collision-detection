#!/usr/bin/env python3
"""Closed-loop cloth simulation with a swappable self-collision detector (#114).

Newton's VBD cloth solver runs unmodified; only its contact list changes. Each detection is answered by one of
our backends, or by Newton's own BVH, so a missed contact feeds back into the physics. Penetrations are counted
by a separate float64 edge-triangle test that shares no code with any detector. See README.md.

    bash scripts/build.sh                  # or scripts/build_cuda.sh on NVIDIA
    pip install newton==1.8.0 warp-lang==1.20.0 numpy
    python bench/closed_loop/closed_loop.py --scene twist --arm bvh8 st-knn
"""

import argparse
import ctypes
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from fast_collision import CollisionDetector  # noqa: E402

FPS = 60
SUBSTEPS = 10
ITERATIONS = 4
MARGIN = 0.002  # contact distance [m]; the search radius is this plus --gap
Schedule = newton.solvers.SolverBase.CollisionFrequencyType
SELF_CONTACT = newton.solvers.SolverBase.CollisionSlot.SOFT_SELF_CONTACT

ARMS = {
    "newton": None,  # Newton's detector, every pair in range (its 1-ring filter off): the reference
    "newton-default": None,  # the same with its default filter, which skips pairs touching a 1-ring neighbour
    "none": None,  # no self-contact: the control
    "bvh8": dict(backend="bvh8"),
    "st-knn": dict(backend="st-knn", hash_stride=2),
    "meshlet-high": dict(backend="meshlet-knn", meshlet_high_recall=True),
    "meshlet": dict(backend="meshlet-knn"),
}


# ---------------------------------------------------------------- detector swap


@wp.kernel
def fill_rows(
    first: wp.array[wp.int32],
    second: wp.array[wp.int32],
    counters: wp.array[wp.int32],
    is_edge: int,
    remap: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    sizes: wp.array[wp.int32],
    rows: wp.array[wp.int32],
    counts: wp.array[wp.int32],
):
    """Turn the detector's flat pair list into Newton's per-vertex or per-edge rows."""
    i = wp.tid()
    if i >= counters[is_edge]:
        return
    a, b = wp.int32(first[i]), wp.int32(second[i])
    if is_edge == 1:
        # The detector lists an edge pair once, but the solver pushes one side per entry, so it goes in both rows.
        a = remap[a]
        b = remap[b]
        back = wp.atomic_add(counts, b, 1)
        if back < sizes[b]:
            rows[2 * (offsets[b] + back)] = b
            rows[2 * (offsets[b] + back) + 1] = a
    slot = wp.atomic_add(counts, a, 1)
    if slot < sizes[a]:
        rows[2 * (offsets[a] + slot)] = a
        rows[2 * (offsets[a] + slot) + 1] = b


class SwappedDetector:
    """Answers the solver's self-contact queries with a fast-collision-detection backend."""

    def __init__(self, solver, model, arm, rounds):
        self.solver, self.device, self.rounds = solver, model.device, rounds
        self.radius = solver._self_contact_query_radius
        self.det = CollisionDetector(
            model.particle_q.numpy(), model.tri_indices.numpy(), query_radius=self.radius, **ARMS[arm]
        )
        # Newton numbers the edges differently.
        theirs = {tuple(sorted(e)): i for i, e in enumerate(model.edge_indices.numpy()[:, 2:4].tolist())}
        remap = [theirs[tuple(sorted(e))] for e in self.det.edges.tolist()]

        def ints(size):
            return wp.zeros(size, dtype=wp.int32, device=self.device)

        self.remap = wp.array(remap, dtype=wp.int32, device=self.device)
        self.vt = ints(self.det.max_vt_pairs), ints(self.det.max_vt_pairs)
        self.ee = ints(self.det.max_ee_pairs), ints(self.det.max_ee_pairs)
        self.counters = ints(2)
        if self.device.is_cuda:
            encode = self.det._lib.fcd_cuda_encode_detect
            encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, *[ctypes.c_void_p] * 5,
                               ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]  # fmt: skip
            encode.restype = ctypes.c_int32
        solver._collision_detection_penetration_free = self.detect

    def detect(self, state, *, reset_reference=True):
        """Stands in for the solver's own detection step."""
        s = self.solver
        if reset_reference:
            s.pos_prev_collision_detection.assign(state.particle_q)
            s.particle_displacements.zero_()
        for _ in range(self.rounds):
            (self.search_cuda if self.device.is_cuda else self.search_host)(state.particle_q)
        info = s.trimesh_collision_info
        for is_edge, pair, rows, offsets, sizes, counts in (
            (0, self.vt, info.vertex_colliding_triangles, info.vertex_colliding_triangles_offsets,
             info.vertex_colliding_triangles_buffer_sizes, info.vertex_colliding_triangles_count),
            (1, self.ee, info.edge_colliding_edges, info.edge_colliding_edges_offsets,
             info.edge_colliding_edges_buffer_sizes, info.edge_colliding_edges_count),
        ):  # fmt: skip
            counts.zero_()  # entries past a row's count are never read, so the rows need no clearing
            wp.launch(fill_rows, dim=len(pair[0]), inputs=[*pair, self.counters, is_edge, self.remap, offsets, sizes],
                      outputs=[rows, counts], device=self.device)  # fmt: skip

    def search_cuda(self, q):
        """Stays on the GPU, so it can be recorded into a CUDA graph."""
        rc = self.det._lib.fcd_cuda_encode_detect(
            self.det._handle, q.ptr, self.radius, *[x.ptr for x in (*self.vt, *self.ee, self.counters)],
            0, 0, wp.get_stream(self.device).cuda_stream,
        )  # fmt: skip
        if rc != 1:
            raise RuntimeError(f"fcd_cuda_encode_detect returned {rc}")

    def search_host(self, q):
        """Metal: the solver runs on the CPU, so the pairs come back through host memory."""
        vt, ee, _ = self.det.detect(q.numpy(), self.radius)
        for pairs, (first, second) in ((vt, self.vt), (ee, self.ee)):
            first.numpy()[: len(pairs)], second.numpy()[: len(pairs)] = pairs.T
        self.counters.numpy()[:] = len(vt), len(ee)


def dropped_contacts(info):
    """Contacts found by the last detection that did not fit in the solver's rows."""
    return sum(
        int(np.maximum(counts.numpy() - sizes.numpy(), 0).sum())
        for counts, sizes in (
            (info.vertex_colliding_triangles_count, info.vertex_colliding_triangles_buffer_sizes),
            (info.edge_colliding_edges_count, info.edge_colliding_edges_buffer_sizes),
        )
    )


# ------------------------------------------------------------ penetration count


@wp.func
def orient(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d):
    return wp.dot(wp.cross(b - a, c - a), d - a)


@wp.kernel
def count_crossings(
    bvh: wp.uint64,
    q: wp.array[wp.vec3],
    edges: wp.array2d[wp.int32],
    tris: wp.array2d[wp.int32],
    total: wp.array[wp.int32],
):
    e = wp.tid()
    i, j = edges[e, 2], edges[e, 3]
    p, r = q[i], q[j]
    query = wp.bvh_query_aabb(bvh, wp.min(p, r), wp.max(p, r))
    f = wp.int32(0)
    zero = wp.float64(0.0)
    while wp.bvh_query_next(query, f):
        a, b, c = tris[f, 0], tris[f, 1], tris[f, 2]
        if i == a or i == b or i == c or j == a or j == b or j == c:
            continue
        P, R = wp.vec3d(q[i]), wp.vec3d(q[j])
        A, B, C = wp.vec3d(q[a]), wp.vec3d(q[b]), wp.vec3d(q[c])
        sp, sr = orient(A, B, C, P), orient(A, B, C, R)
        if sp * sr >= zero:
            continue
        u, v, w = orient(P, R, A, B), orient(P, R, B, C), orient(P, R, C, A)
        if (u > zero and v > zero and w > zero) or (u < zero and v < zero and w < zero):
            wp.atomic_add(total, 0, 1)


@wp.kernel
def tri_bounds(q: wp.array[wp.vec3], tris: wp.array2d[wp.int32], lo: wp.array[wp.vec3], hi: wp.array[wp.vec3]):
    t = wp.tid()
    a, b, c = q[tris[t, 0]], q[tris[t, 1]], q[tris[t, 2]]
    lo[t] = wp.min(wp.min(a, b), c)
    hi[t] = wp.max(wp.max(a, b), c)


class PenetrationCounter:
    """Counts edges that pass through a triangle they share no vertex with."""

    def __init__(self, model):
        self.m = model
        self.lo, self.hi = (wp.zeros(model.tri_count, dtype=wp.vec3, device=model.device) for _ in range(2))
        self.total = wp.zeros(1, dtype=wp.int32, device=model.device)
        self.bvh = None

    def __call__(self, q):
        m = self.m
        wp.launch(tri_bounds, dim=m.tri_count, inputs=[q, m.tri_indices], outputs=[self.lo, self.hi], device=m.device)
        if self.bvh is None:
            self.bvh = wp.Bvh(self.lo, self.hi)
        else:
            self.bvh.rebuild()
        self.total.zero_()
        wp.launch(count_crossings, dim=m.edge_count, inputs=[self.bvh.id, q, m.edge_indices, m.tri_indices],
                  outputs=[self.total], device=m.device)  # fmt: skip
        return int(self.total.numpy()[0])


# ----------------------------------------------------------------------- scenes


def grid(n, size):
    xs = np.linspace(-size / 2, size / 2, n)
    verts = [wp.vec3(float(x), float(y), 0.0) for y in xs for x in xs]
    faces = []
    for y in range(n - 1):
        for x in range(n - 1):
            a, b, c, d = y * n + x, y * n + x + 1, (y + 1) * n + x, (y + 1) * n + x + 1
            faces += [a, b, d, a, d, c] if (x + y) % 2 else [a, b, c, b, d, c]
    return verts, faces


def add_cloth(builder, n, size, pos, rot):
    verts, faces = grid(n, size)
    builder.add_cloth_mesh(pos=pos, rot=rot, scale=1.0, vertices=verts, indices=faces, vel=wp.vec3(0.0), density=0.2,
                           tri_ke=1e3, tri_ka=1e3, tri_kd=2e-4, edge_ke=1e-3, edge_kd=1e-2, particle_radius=0.003)  # fmt: skip


@wp.kernel
def turn_ends(
    ends: wp.array[wp.int32],
    rest: wp.array[wp.vec3],
    sign: wp.array[float],
    t: wp.array[float],
    dt: float,
    rate: float,
    stop: float,
    q0: wp.array[wp.vec3],
    q1: wp.array[wp.vec3],
):
    i = wp.tid()
    a = sign[i] * rate * wp.min(t[0] + dt, stop)
    p = rest[i]
    c, s = wp.cos(a), wp.sin(a)
    target = wp.vec3(p[0], p[1] * c - p[2] * s, p[1] * s + p[2] * c)
    q0[ends[i]] = target
    q1[ends[i]] = target


@wp.kernel
def advance(t: wp.array[float], dt: float):
    t[0] = t[0] + dt


class Twist:
    """One sheet wrung by its two ends, then held: Newton's cloth_twist example."""

    gravity, turn_end, rate = 0.0, 10.0, math.pi / 3

    def build(self, builder, n, size):
        add_cloth(builder, n, size, wp.vec3(0.0), wp.quat_identity())

    def ready(self, model, n):
        ends = np.r_[np.arange(n) * n, np.arange(n) * n + n - 1]
        flags = model.particle_flags.numpy()
        flags[ends] &= ~int(newton.ParticleFlags.ACTIVE)
        model.particle_flags = wp.array(flags, device=model.device)
        on = dict(device=model.device)
        self.ends = wp.array(ends, dtype=wp.int32, **on)
        self.rest = wp.array(model.particle_q.numpy()[ends], dtype=wp.vec3, **on)
        self.sign = wp.array(np.r_[np.ones(n), -np.ones(n)], dtype=float, **on)
        self.t = wp.zeros(1, dtype=float, **on)

    def drive(self, states, dt):
        wp.launch(
            turn_ends,
            dim=len(self.ends),
            inputs=[self.ends, self.rest, self.sign, self.t, dt, self.rate, self.turn_end],
            outputs=[s.particle_q for s in states],
            device=self.t.device,
        )
        wp.launch(advance, dim=1, inputs=[self.t, dt], device=self.t.device)


class Crumple:
    """One sheet dropped on its edge, so it folds onto itself on the ground."""

    gravity = -9.81

    def build(self, builder, n, size):
        builder.add_ground_plane()
        tilt = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.radians(86.0))
        add_cloth(builder, n, size, wp.vec3(0.0, 0.0, 0.6 * size), tilt)

    def ready(self, model, n):
        pass

    def drive(self, states, dt):
        pass


class Stack(Crumple):
    """Five sheets, 4 cm apart, dropped onto a ball, so layers pile up and slide."""

    layers = 5

    def build(self, builder, n, size):
        builder.add_ground_plane()
        builder.add_shape_sphere(-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_identity()), radius=0.25)
        for i in range(self.layers):
            turn = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.35 * i)
            add_cloth(builder, n, size, wp.vec3(0.0, 0.0, 0.62 + 0.04 * i), turn)


SCENES = {"twist": Twist, "crumple": Crumple, "stack": Stack}


# ------------------------------------------------------------------- simulation


class Simulation:
    def __init__(self, scene, arm, opt):
        self.scene, self.arm = SCENES[scene](), arm
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, self.scene.gravity))
        self.scene.build(builder, opt.n, opt.size)
        builder.color()
        self.model = model = builder.finalize(device=opt.device)
        model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = 1e3, 1e-1, 0.2
        self.scene.ready(model, opt.n)
        self.solver = newton.solvers.SolverVBD(
            model,
            iterations=ITERATIONS,
            particle_enable_self_contact=arm != "none",
            particle_self_contact_margin=MARGIN,
            particle_self_contact_gap=opt.gap,
            particle_vertex_contact_buffer_size=opt.rows,
            particle_edge_contact_buffer_size=2 * opt.rows,
            particle_topological_contact_filter_threshold=1 if arm == "newton" else 2,
            collision_frequency={SELF_CONTACT: 1} if opt.per_iteration else None,
            collision_frequency_type={SELF_CONTACT: Schedule.ITERATIONS} if opt.per_iteration else None,
        )
        self.swapped = SwappedDetector(self.solver, model, arm, opt.rounds) if ARMS[arm] else None
        self.pipeline = newton.CollisionPipeline(model)
        self.contacts = self.pipeline.contacts()
        self.state, self.other, self.control = model.state(), model.state(), model.control()

    def frame(self):
        dt = 1.0 / FPS / SUBSTEPS
        self.pipeline.collide(self.state, self.contacts)
        if self.arm.startswith("newton"):
            self.solver.rebuild_bvh(self.state)
        for _ in range(SUBSTEPS):  # an even number, so a recorded CUDA graph ends on the state it started from
            self.state.clear_forces()
            self.scene.drive((self.state, self.other), dt)
            self.solver.step(self.state, self.other, self.control, self.contacts, dt)
            self.state, self.other = self.other, self.state


def measure_penetration(scene, arm, opt):
    sim = Simulation(scene, arm, opt)
    count = PenetrationCounter(sim.model)
    edges = sim.model.edge_indices.numpy()[:, 2:4]

    def lengths():
        q = sim.state.particle_q.numpy()
        return np.linalg.norm(q[edges[:, 0]] - q[edges[:, 1]], axis=1)

    rest, penetrations, stretch, dropped, shots = lengths(), [], 0.0, 0, []
    for frame in range(opt.frames):
        sim.frame()
        penetrations.append(count(sim.state.particle_q))
        stretch = max(stretch, float((lengths() / rest).max()))
        if arm != "none":
            dropped += dropped_contacts(sim.solver.trimesh_collision_info)
        if opt.every and frame % opt.every == 0:
            shots.append(sim.state.particle_q.numpy().copy())
        if frame % 100 == 0:
            print(f"  {scene} {arm}: frame {frame}, {penetrations[-1]} penetrations", flush=True)
    c = np.array(penetrations)
    if shots:
        np.savez_compressed(opt.out / f"{scene}_{arm}{opt.tag}.npz", q=np.array(shots, dtype=np.float32),
                            tris=sim.model.tri_indices.numpy(), every=opt.every)  # fmt: skip
    return dict(frames=len(c), penetrating_frames=int((c > 0).sum()), worst=int(c.max()), final=int(c[-1]),
                max_stretch=round(stretch, 3), dropped_contacts=dropped, penetrations=penetrations,
                vertices=sim.model.particle_count)  # fmt: skip


CYCLE = 3  # frames per CUDA graph, so that it holds a whole number of every backend's search stride


def measure_time(scene, arm, opt, warmup=4, replays=20):
    """Milliseconds per frame, and per detection, from frame `opt.timing` on. CUDA only."""
    sim = Simulation(scene, arm, opt)
    device, detect, calls = sim.model.device, sim.solver._collision_detection_penetration_free, []

    def clock():
        wp.synchronize_device(device)
        return 1e3 * time.perf_counter()

    def timed_detect(*args, **kwargs):
        start = clock()
        detect(*args, **kwargs)
        calls.append(clock() - start)

    for _ in range(opt.timing):
        sim.frame()
    sim.solver._collision_detection_penetration_free = timed_detect
    for _ in range(warmup):
        sim.frame()
    sim.solver._collision_detection_penetration_free = detect
    per_frame = len(calls) // warmup

    # The detectors keep their stride counter on the host, so a graph of one frame would freeze it mid-cycle.
    with wp.ScopedCapture(device=device) as capture:
        for _ in range(CYCLE):
            sim.frame()
    frames = []
    for _ in range(replays):
        start = clock()
        wp.capture_launch(capture.graph)
        frames.append((clock() - start) / CYCLE)
    return dict(frame_ms=float(np.median(frames)), frame_ms_min=min(frames), frame_ms_max=max(frames),
                detect_ms=float(np.mean(calls[per_frame:])) if calls else 0.0, detections_per_frame=per_frame,
                start_frame=opt.timing, vertices=sim.model.particle_count, gpu=device.name)  # fmt: skip


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", nargs="+", default=list(SCENES), choices=list(SCENES))
    p.add_argument("--arm", nargs="+", default=["newton", "bvh8", "st-knn", "meshlet-high", "meshlet"], choices=list(ARMS))
    p.add_argument("--n", type=int, default=50, help="vertices along each side of a sheet")
    p.add_argument("--size", type=float, default=1.0, help="side of a sheet [m]")
    p.add_argument("--gap", type=float, default=0.0015, help="search radius beyond the 2 mm contact distance [m]")
    p.add_argument("--frames", type=int, default=1000)
    p.add_argument("--rounds", type=int, default=1, help="searches per detection, all at the same positions")
    p.add_argument("--per-iteration", action="store_true", help="detect before every solver iteration, not twice a substep")
    p.add_argument("--rows", type=int, default=128, help="contacts the solver can hold per vertex (edges: twice that)")
    p.add_argument("--timing", type=int, metavar="FRAME", help="measure frame time from this frame on instead (CUDA)")
    p.add_argument("--every", type=int, default=0, help="also save the positions every N frames")
    p.add_argument("--device", help="Warp device, such as cpu or cuda:0")
    p.add_argument("--tag", default="", help="label for this run, such as _r1")
    p.add_argument("--out", type=Path, default=Path("closed_loop_out"), help="folder for results.jsonl")
    opt = p.parse_args()
    wp.config.quiet = True
    opt.out.mkdir(parents=True, exist_ok=True)
    setup = {k: getattr(opt, k) for k in ("n", "size", "gap", "rounds", "per_iteration", "tag")}
    for scene in opt.scene:
        for arm in opt.arm:
            result = (measure_time if opt.timing is not None else measure_penetration)(scene, arm, opt)
            with (opt.out / "results.jsonl").open("a") as f:
                f.write(json.dumps({"scene": scene, "arm": arm, **setup, **result}) + "\n")
            result.pop("penetrations", None)
            print(f"{scene} {arm}: " + ", ".join(f"{k} {v}" for k, v in result.items()), flush=True)


if __name__ == "__main__":
    main()
