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


@wp.func
def ring_contains(ring: ring_type, vertex: int):
    return (ring[0] == vertex or ring[1] == vertex or ring[2] == vertex or ring[3] == vertex
            or ring[4] == vertex or ring[5] == vertex or ring[6] == vertex or ring[7] == vertex)


@wp.func
def box_distance_squared(lower: wp.vec3, upper: wp.vec3, query_lower: wp.vec3, query_upper: wp.vec3):
    separation = wp.max(wp.max(lower - query_upper, query_lower - upper), wp.vec3(0.0))
    return wp.length_sq(separation)


def build_topology(vertex_count, faces):
    """Build edges in first-face occurrence order and the benchmark adjacency."""
    edge_map, edges = {}, []
    for face in faces:
        for i in range(3):
            a, b = sorted((int(face[i]), int(face[(i + 1) % 3])))
            if (a, b) not in edge_map:
                edge_map[a, b] = len(edges)
                edges.append((a, b))
    rings = [[] for _ in range(vertex_count)]
    for a, b in edges:
        rings[a].append(b)
        rings[b].append(a)
    adjacency = np.full((vertex_count, 8), -1, dtype=np.int32)
    for vertex, ring in enumerate(rings):
        # Match the published method and frozen oracle's explicitly capped ring.
        adjacency[vertex, :min(8, len(ring))] = ring[:8]
    return np.asarray(edges, dtype=np.int32).reshape(-1, 2), adjacency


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

    def __init__(self, rest_positions, faces, query_radius=0.0075, device="cuda"):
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
        if max(len(positions), len(triangles)) >= 2**31 // 12:
            raise ValueError("Mesh exceeds the int32 contact-buffer capacity")
        query_radius = validate_radius(query_radius)
        self.device = wp.get_device(device)
        if not self.device.is_cuda and not self.cpu_capable:
            raise ValueError("The collision detector requires a CUDA device")
        self.query_radius = float(query_radius)
        self.vertex_count, self.face_count = len(positions), len(triangles)
        self.edges, adjacency = build_topology(self.vertex_count, triangles)
        self.edge_count = len(self.edges)
        self.positions = wp.array(positions, dtype=wp.vec3, device=self.device)
        self.faces = wp.array(triangles, dtype=wp.vec3i, device=self.device)
        self.edge_vertices = wp.array(self.edges, dtype=wp.vec2i, device=self.device)
        self.adjacency = wp.array(adjacency, dtype=ring_type, device=self.device)
        self.counts = wp.zeros(2, dtype=int, device=self.device)
        self.vt_query = wp.empty(4 * self.vertex_count, dtype=int, device=self.device)
        self.vt_target = wp.empty_like(self.vt_query)
        self.ee_query = wp.empty(4 * self.edge_count, dtype=int, device=self.device)
        self.ee_target = wp.empty_like(self.ee_query)
        self.vertex_order = wp.array(spatial_order(positions), dtype=int, device=self.device)
        self.edge_order = wp.array(spatial_order(positions[self.edges].mean(axis=1)), dtype=int, device=self.device)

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
