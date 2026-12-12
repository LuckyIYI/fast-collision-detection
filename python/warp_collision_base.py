"""Shared mesh validation, topology, and device result buffers for Warp queries."""

import numpy as np
import warp as wp

ring_type = wp.types.vector(8, wp.int32)
CREASE_SQUARED = wp.constant(0.0024 * 0.0024)


def validate_radius(radius):
    """Require a positive radius whose square is representable in float32."""
    radius = float(radius)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        squared = np.float32(radius) * np.float32(radius)
    if radius <= 0 or not np.isfinite(squared) or squared <= 0:
        raise ValueError("Query radius must have a positive, finite float32 square")
    return radius


@wp.struct
class Rings:
    neighbors: wp.array[ring_type]
    offsets: wp.array[int]
    overflow: wp.array[int]
    labels: wp.array[int]
    external: int


@wp.struct
class Ring:
    direct: ring_type
    vertex: int
    offsets: wp.array[int]
    overflow: wp.array[int]
    labels: wp.array[int]
    external: int


@wp.func
def load_ring(rings: Rings, v: int):
    ring = Ring()
    ring.vertex = v
    ring.direct = rings.neighbors[v]
    ring.offsets = rings.offsets
    ring.overflow = rings.overflow
    ring.labels = rings.labels
    ring.external = rings.external
    return ring


@wp.func
def accepts(query: Ring, other: int):
    if query.labels.shape[0] == 0:
        return True
    return (query.labels[query.vertex] != query.labels[other]) == (query.external != 0)


@wp.func
def ring_contains(query: Ring, vertex: int):
    if query.external != 0:
        return False
    ring = query.direct
    if (ring[0] == vertex or ring[1] == vertex or ring[2] == vertex or ring[3] == vertex
            or ring[4] == vertex or ring[5] == vertex or ring[6] == vertex or ring[7] == vertex):
        return True
    if ring[7] >= 0 and query.overflow.shape[0] > 0:
        for i in range(query.offsets[query.vertex], query.offsets[query.vertex + 1]):
            if query.overflow[i] == vertex:
                return True
    return False


@wp.func
def box_distance_squared(lower: wp.vec3, upper: wp.vec3, query_lower: wp.vec3, query_upper: wp.vec3):
    separation = wp.max(wp.max(lower - query_upper, query_lower - upper), wp.vec3(0.0))
    return wp.length_sq(separation)


def side_keys(faces):
    """Canonical edge keys in face-side order. Vertex indices fit in int32."""
    src = np.asarray(faces, dtype=np.int64)
    dst = np.roll(src, -1, axis=1)
    return (np.minimum(src, dst) << 32) | np.maximum(src, dst)


def face_edge_ids(faces, edges):
    keys = (edges[:, 0].astype(np.int64) << 32) | edges[:, 1]
    order = np.argsort(keys)
    return order[np.searchsorted(keys[order], side_keys(faces))].astype(np.int32)


def build_topology(vertex_count, faces, *, full=False):
    """Keep first-occurrence edge IDs, including on nonmanifold meshes."""
    keys, first = np.unique(side_keys(faces), return_index=True)
    keys = keys[np.argsort(first)]
    edges = np.column_stack((keys >> 32, keys & 0xFFFFFFFF)).astype(np.int32)

    # Stable grouping preserves edge order within every vertex's ring.
    ends = edges.ravel()
    order = np.argsort(ends, kind="stable")
    owners, neighbors = ends[order], ends[order ^ 1]
    degree = np.bincount(owners, minlength=vertex_count)
    ranks = np.arange(len(ends)) - (degree.cumsum() - degree)[owners]
    direct = ranks < 8
    adjacency = np.full((vertex_count, 8), -1, dtype=np.int32)
    adjacency[owners[direct], ranks[direct]] = neighbors[direct]
    if not full:
        return edges, adjacency
    offsets = np.zeros(vertex_count + 1, dtype=np.int32)
    np.cumsum(np.maximum(degree - 8, 0), out=offsets[1:])
    return edges, adjacency, offsets, neighbors[~direct]


def spatial_order(points):
    """Order arbitrary points by Morton code for coherent neighboring queries."""
    normalized = (points - points.min(axis=0)) / np.maximum(np.ptp(points, axis=0), 1.0e-20)
    quantized = np.minimum(normalized * 1023, 1023).astype(np.uint32)
    codes = np.zeros(len(points), dtype=np.uint32)
    for bit in range(10):
        for axis in range(3):
            codes |= ((quantized[:, axis] >> bit) & 1) << (3 * bit + axis)
    return np.argsort(codes, kind="stable").astype(np.int32)


class CollisionMesh:
    """Store fixed mesh topology and reusable result buffers on one CUDA device."""

    # Only a subclass with serial CPU kernels may run on the CPU device.
    cpu_capable = False

    def __init__(self, rest_positions, faces, query_radius=0.0075, device="cuda", top_k=4, stride=2, *, _shared=None, _vt_k=None):
        if not isinstance(top_k, (int, np.integer)) or top_k not in (4, 8):
            raise ValueError("top_k must be 4 or 8")
        if _vt_k is None:
            _vt_k = top_k
        if not isinstance(_vt_k, (int, np.integer)) or (_vt_k != top_k and (top_k, _vt_k) != (8, 16)):
            raise ValueError("vt_k must match top_k or be 16 with top_k=8")
        self.vt_k = int(_vt_k)
        if not isinstance(stride, (int, np.integer)) or not 1 <= stride <= 2**31 - 1:
            raise ValueError("stride must be a positive int32")
        self.stride = int(stride)
        positions = np.asarray(rest_positions, dtype=np.float32)
        triangles = np.asarray(faces)
        if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
            raise ValueError("Positions must be a finite (N, 3) array")
        if triangles.ndim != 2 or triangles.shape[1] != 3 or not np.issubdtype(triangles.dtype, np.integer):
            raise ValueError("Faces must be an integer (M, 3) array")
        if len(positions) == 0 or len(triangles) == 0:
            raise ValueError("At least one vertex and triangle are required")
        if triangles.min() < 0 or triangles.max() >= len(positions):
            raise ValueError("Face vertex indices must be in range")
        if len(positions) * self.vt_k >= 2**31 or max(len(positions), len(triangles)) >= 2**31 // (3 * top_k):
            raise ValueError("Mesh exceeds the int32 contact-buffer capacity")
        query_radius = validate_radius(query_radius)
        self.device = wp.get_device(device)
        if not self.device.is_cuda and not self.cpu_capable:
            raise ValueError("The collision detector requires a CUDA device")
        self.query_radius = float(query_radius)
        self.vertex_count, self.face_count = len(positions), len(triangles)
        self.rings = Rings()
        if _shared is None:
            self.edges, adjacency, offsets, overflow = build_topology(self.vertex_count, triangles, full=True)
            self.edge_count = len(self.edges)
            self.positions = wp.array(positions, dtype=wp.vec3, device=self.device)
            self.faces = wp.array(triangles, dtype=wp.vec3i, device=self.device)
            self.edge_vertices = wp.array(self.edges, dtype=wp.vec2i, device=self.device)
            self.adjacency = wp.array(adjacency, dtype=ring_type, device=self.device)
            self.rings.neighbors = self.adjacency
            self.rings.offsets = wp.array(offsets, dtype=int, device=self.device)
            self.rings.overflow = wp.array(overflow, dtype=int, device=self.device)
            self.vertex_order = wp.array(spatial_order(positions), dtype=int, device=self.device)
            self.edge_order = wp.array(spatial_order(positions[self.edges].mean(axis=1)), dtype=int, device=self.device)
        else:
            # Split searches share immutable topology and a single host upload buffer.
            self.edges = _shared.edges
            self.edge_count = _shared.edge_count
            self.positions = _shared.positions
            self.faces = _shared.faces
            self.edge_vertices = _shared.edge_vertices
            self.adjacency = _shared.adjacency
            self.rings.neighbors = _shared.rings.neighbors
            self.rings.offsets = _shared.rings.offsets
            self.rings.overflow = _shared.rings.overflow
            self.vertex_order = _shared.vertex_order
            self.edge_order = _shared.edge_order
        self.rings.labels = wp.empty(0, dtype=int, device=self.device)
        self.rings.external = 0
        self.last_radius = wp.zeros(1, dtype=float, device=self.device)
        self.top_k = int(top_k)
        self.counts = wp.zeros(2, dtype=int, device=self.device)
        self.vt_query = wp.empty(self.vt_k * self.vertex_count, dtype=int, device=self.device)
        self.vt_target = wp.empty_like(self.vt_query)
        self.ee_query = wp.empty(self.top_k * self.edge_count, dtype=int, device=self.device)
        self.ee_target = wp.empty_like(self.ee_query)

    def _validate_positions(self, positions, query_radius):
        if not isinstance(positions, wp.array):
            raise TypeError("encode() requires a Warp device array; use detect() for NumPy inputs")
        if positions.dtype != wp.vec3 or positions.shape != (self.vertex_count,) or not positions.is_contiguous:
            raise ValueError("Positions must be a contiguous wp.vec3 array with the original vertex count")
        if positions.device != self.device:
            raise ValueError("Positions and detector must be on the same device")
        if positions.requires_grad:
            raise ValueError("Discrete contact selection does not support autodiff")
        return self.query_radius if query_radius is None else validate_radius(query_radius)

    def pairs(self):
        """Copy the most recently computed compact VT and EE pairs to NumPy."""
        vertex_count, edge_count = self.counts.numpy()
        vt = np.column_stack((self.vt_query.numpy()[:vertex_count], self.vt_target.numpy()[:vertex_count]))
        ee = np.column_stack((self.ee_query.numpy()[:edge_count], self.ee_target.numpy()[:edge_count]))
        return vt, ee

    def detect(self, positions, query_radius=None):
        """Upload a finite position array and return current-frame VT and EE pairs."""
        positions = np.asarray(positions, dtype=np.float32)
        if positions.shape != (self.vertex_count, 3) or not np.isfinite(positions).all():
            raise ValueError("Positions must be a finite array with the original shape")
        self.positions.assign(positions)
        self.encode(self.positions, query_radius)
        return self.pairs()
