"""Python and NumPy bindings for FastCollision."""

from __future__ import annotations

import ctypes
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Tuple

import numpy as np


class FcdConfig(ctypes.Structure):
    _fields_ = [
        ("backend", ctypes.c_int32),
        ("query_radius", ctypes.c_float),
        ("max_vt_pairs", ctypes.c_uint32),
        ("max_ee_pairs", ctypes.c_uint32),
        ("hash_stride", ctypes.c_uint32),
        ("bvh_stride", ctypes.c_uint32),
        ("meshlet_high_recall", ctypes.c_uint32),
    ]


class FcdDetectStats(ctypes.Structure):
    _fields_ = [
        ("vt_count", ctypes.c_uint32),
        ("ee_count", ctypes.c_uint32),
        ("gpu_ms", ctypes.c_double),
    ]


BACKEND_MAP = {
    "st-knn": 0,
    "st_knn": 0,
    "bvh8": 1,
    "bvh": 1,
    "grid-hash": 2,
    "grid_hash": 2,
    "meshlet-knn": 3,
    "meshlet_knn": 3,
    "signed-transport": 4,
    "signed_transport": 4,
    "signed-transport-metal": 4,
}


def _find_cpu_library() -> Path:
    root = Path(__file__).resolve().parent.parent / ".build" / "cpu"
    name = {"darwin": "libFastCollisionCPU.dylib", "win32": "FastCollisionCPU.dll"}.get(
        sys.platform, "libFastCollisionCPU.so"
    )
    for directory in (root, root / "Release", root / "Debug"):
        if (directory / name).is_file():
            return directory / name
    raise FileNotFoundError("Build Signed Transport with cmake -S cpu -B .build/cpu "
                            "and cmake --build .build/cpu --config Release")


def _find_library() -> Path:
    if "FCD_WARP_BUILD" in os.environ:
        return Path(os.environ["FCD_WARP_BUILD"]).resolve() / "libFastCollisionCUDA.so"
    root = Path(__file__).resolve().parent.parent
    if sys.platform == "darwin":
        candidates = [
            root / ".build" / "release" / "libFastCollisionC.dylib",
            root / ".build" / "arm64-apple-macosx" / "release" / "libFastCollisionC.dylib",
            root / ".build" / "debug" / "libFastCollisionC.dylib",
            root / "libFastCollisionC.dylib",
        ]
        hint = "bash scripts/build.sh"
    elif sys.platform == "win32":
        candidates = [
            root / ".build" / "cuda" / "FastCollisionCUDA.dll",
            root / ".build" / "cuda" / "Release" / "FastCollisionCUDA.dll",
            root / "FastCollisionCUDA.dll",
        ]
        hint = "powershell -File scripts/build_cuda.ps1"
    else:
        candidates = [
            root / ".build" / "cuda" / "libFastCollisionCUDA.so",
            root / "libFastCollisionCUDA.so",
        ]
        hint = "bash scripts/build_cuda.sh"
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"FastCollision shared library not found. Run `{hint}` in {root}."
    )


_LIB: Optional[ctypes.CDLL] = None
_CPU_LIB: Optional[ctypes.CDLL] = None
_DLL_DIRS: list = []


def _get_lib(cpu: bool = False) -> ctypes.CDLL:
    global _LIB, _CPU_LIB
    lib = _CPU_LIB if cpu else _LIB
    if lib is None:
        lib_path = _find_cpu_library() if cpu else _find_library()
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            _DLL_DIRS.append(os.add_dll_directory(str(lib_path.parent)))
            cuda_path = None if cpu else os.environ.get("CUDA_PATH")
            if cuda_path:
                cuda_bin = Path(cuda_path) / "bin"
                if cuda_bin.is_dir():
                    _DLL_DIRS.append(os.add_dll_directory(str(cuda_bin)))
        lib = ctypes.CDLL(str(lib_path))
        lib.fcd_default_config.argtypes = [ctypes.c_int32, ctypes.c_float, ctypes.POINTER(FcdConfig)]
        lib.fcd_default_config.restype = None

        lib.fcd_create.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.POINTER(FcdConfig),
        ]
        lib.fcd_create.restype = ctypes.c_void_p

        lib.fcd_destroy.argtypes = [ctypes.c_void_p]
        lib.fcd_destroy.restype = None

        lib.fcd_set_backend.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.fcd_set_backend.restype = None

        if hasattr(lib, "fcd_set_st_signed_discovery"):
            lib.fcd_set_st_signed_discovery.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            lib.fcd_set_st_signed_discovery.restype = ctypes.c_int32

        if hasattr(lib, "fcd_set_top_k"):
            lib.fcd_set_top_k.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            lib.fcd_set_top_k.restype = ctypes.c_int32
        if hasattr(lib, "fcd_set_signed_transport_reuse"):
            lib.fcd_set_signed_transport_reuse.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            lib.fcd_set_signed_transport_reuse.restype = ctypes.c_int32

        if hasattr(lib, "fcd_set_bvh_high_recall"):
            lib.fcd_set_bvh_high_recall.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            lib.fcd_set_bvh_high_recall.restype = None

        lib.fcd_reset.argtypes = [ctypes.c_void_p]
        lib.fcd_reset.restype = None

        lib.fcd_get_pair_capacity.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
        lib.fcd_get_pair_capacity.restype = None

        if hasattr(lib, "fcd_get_found_counts"):
            lib.fcd_get_found_counts.argtypes = lib.fcd_get_pair_capacity.argtypes
            lib.fcd_get_found_counts.restype = None

        lib.fcd_edge_count.argtypes = [ctypes.c_void_p]
        lib.fcd_edge_count.restype = ctypes.c_uint32

        lib.fcd_get_edges.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        lib.fcd_get_edges.restype = None

        lib.fcd_detect.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(FcdDetectStats),
        ]
        lib.fcd_detect.restype = ctypes.c_int32
        if hasattr(lib, "fcd_detect_sized"):
            lib.fcd_get_result_capacity.argtypes = lib.fcd_get_pair_capacity.argtypes
            lib.fcd_get_result_capacity.restype = None
            lib.fcd_detect_sized.argtypes = [
                *lib.fcd_detect.argtypes[:-1], ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(FcdDetectStats)
            ]
            lib.fcd_detect_sized.restype = ctypes.c_int32
        if cpu:
            _CPU_LIB = lib
        else:
            _LIB = lib
    return lib


def _cpu_backend(name: str) -> bool:
    return name.lower() in ("signed-transport", "signed_transport")


class CollisionDetector:
    """Self-collision detector. Choose signed-transport (CPU) or signed-transport-metal."""

    def __init__(
        self,
        rest_positions: np.ndarray,
        faces: np.ndarray,
        backend: Literal["st-knn", "bvh8", "grid-hash", "meshlet-knn", "signed-transport", "signed-transport-metal"] = "st-knn",
        query_radius: float = 0.0075,
        hash_stride: int = 2,
        bvh_stride: int = 1,
        max_vt_pairs: int = 0,
        max_ee_pairs: int = 0,
        meshlet_high_recall: bool = False,
        bvh_high_recall: bool = False,
        signed_transport_reuse: bool = False,
        st_discovery: Literal["hash", "signed-transport", "signed-transport-exact"] = "hash",
        top_k: int = 4,
    ):
        b_id = BACKEND_MAP[backend.lower()]
        if st_discovery not in ("hash", "signed-transport", "signed-transport-exact"):
            raise ValueError("st_discovery must be 'hash', 'signed-transport', or 'signed-transport-exact'")
        if st_discovery != "hash" and b_id != BACKEND_MAP["st-knn"]:
            raise ValueError("Signed Transport discovery requires backend='st-knn'")
        if top_k not in (4, 8):
            raise ValueError("top_k must be 4 or 8")
        if signed_transport_reuse and b_id != BACKEND_MAP["signed-transport"]:
            raise ValueError("signed_transport_reuse requires a Signed Transport backend")
        self._cpu = _cpu_backend(backend)
        self._lib = _get_lib(cpu=self._cpu)
        self._check_provider(b_id)
        pos = np.ascontiguousarray(rest_positions, dtype=np.float32).reshape(-1, 3)
        tris = np.ascontiguousarray(faces, dtype=np.uint32).reshape(-1, 3)
        self.vertex_count = int(pos.shape[0])
        self.face_count = int(tris.shape[0])

        cfg = FcdConfig()
        self._lib.fcd_default_config(b_id, float(query_radius), ctypes.byref(cfg))
        cfg.hash_stride = int(hash_stride)
        cfg.bvh_stride = int(bvh_stride)
        cfg.max_vt_pairs = int(max_vt_pairs)
        cfg.max_ee_pairs = int(max_ee_pairs)
        cfg.meshlet_high_recall = 1 if meshlet_high_recall else 0

        handle = self._lib.fcd_create(
            pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.vertex_count,
            tris.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            self.face_count,
            ctypes.byref(cfg),
        )
        if not handle:
            if self._cpu:
                raise RuntimeError("Cannot create the Signed Transport detector. Check the mesh and radius.")
            raise RuntimeError(
                "Failed to initialize FastCollision GPU detector "
                "(no GPU device, an empty mesh, a face index >= vertex count, "
                "or a NaN / infinite rest position)."
            )
        self._handle = handle
        if top_k != 4:
            try:
                if not hasattr(self._lib, "fcd_set_top_k") or self._lib.fcd_set_top_k(self._handle, int(top_k)) != 0:
                    raise RuntimeError(f"Loaded FastCollision library does not support top_k={top_k} for this backend")
            except Exception:
                self.close()
                raise
        if st_discovery != "hash":
            try:
                self.set_st_discovery(st_discovery)
            except Exception:
                self.close()
                raise
        if signed_transport_reuse:
            self.set_signed_transport_reuse(True)
        if bvh_high_recall:
            self.set_bvh_high_recall(True)
        self.edge_count = int(self._lib.fcd_edge_count(self._handle))
        # Ask the library how many pairs it may write instead of re-deriving its formula.
        cap_vt, cap_ee = ctypes.c_uint32(0), ctypes.c_uint32(0)
        get_capacity = getattr(self._lib, "fcd_get_result_capacity", self._lib.fcd_get_pair_capacity)
        get_capacity(self._handle, ctypes.byref(cap_vt), ctypes.byref(cap_ee))
        self._detect = getattr(self._lib, "fcd_detect_sized", self._lib.fcd_detect)
        self._output_sizes = (cap_vt.value, cap_ee.value) if hasattr(self._lib, "fcd_detect_sized") else ()
        self.max_vt_pairs = int(cap_vt.value)
        self.max_ee_pairs = int(cap_ee.value)

        self._vt_v = np.empty(self.max_vt_pairs, dtype=np.uint32)
        self._vt_f = np.empty(self.max_vt_pairs, dtype=np.uint32)
        self._ee_0 = np.empty(self.max_ee_pairs, dtype=np.uint32)
        self._ee_1 = np.empty(self.max_ee_pairs, dtype=np.uint32)

    @property
    def edges(self) -> np.ndarray:
        out = np.empty((self.edge_count, 2), dtype=np.uint32)
        self._lib.fcd_get_edges(
            self._handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        )
        return out

    def set_backend(self, backend: Literal["st-knn", "bvh8", "grid-hash", "meshlet-knn", "signed-transport", "signed-transport-metal"]) -> None:
        b_id = BACKEND_MAP[backend.lower()]
        if _cpu_backend(backend) != self._cpu:
            raise ValueError("Switching between libraries requires a new CollisionDetector")
        self._check_provider(b_id)
        self._lib.fcd_set_backend(self._handle, b_id)

    def _check_provider(self, backend_id: int) -> None:
        if backend_id == BACKEND_MAP["signed-transport"] and not hasattr(self._lib, "fcd_set_signed_transport_reuse"):
            raise RuntimeError("The loaded FastCollision library does not provide Signed Transport")

    def set_st_discovery(self, mode: Literal["hash", "signed-transport", "signed-transport-exact"]) -> None:
        """Switch spatial proposals on an st-knn detector ('hash', 'signed-transport', or 'signed-transport-exact')."""
        mode_map = {"hash": 0, "signed-transport": 1, "signed-transport-exact": 2}
        if mode not in mode_map:
            raise ValueError("st_discovery must be 'hash', 'signed-transport', or 'signed-transport-exact'")
        if not hasattr(self._lib, "fcd_set_st_signed_discovery"):
            raise RuntimeError("Changing STNC discovery requires a library with fcd_set_st_signed_discovery")
        if self._lib.fcd_set_st_signed_discovery(self._handle, mode_map[mode]) != 0:
            raise RuntimeError(f"Cannot set STNC discovery '{mode}' on this detector")

    def set_signed_transport_reuse(self, enabled: bool) -> None:
        """Reproject previous labels on every new pose. Disabling discards all history."""
        self._check_provider(BACKEND_MAP["signed-transport"])
        if self._lib.fcd_set_signed_transport_reuse(self._handle, int(enabled)) != 0:
            raise RuntimeError("Cannot change reuse on this detector")

    def set_bvh_high_recall(self, enabled: bool) -> None:
        if not hasattr(self._lib, "fcd_set_bvh_high_recall"):
            raise RuntimeError("Loaded FastCollision library does not support fcd_set_bvh_high_recall")
        self._lib.fcd_set_bvh_high_recall(self._handle, 1 if enabled else 0)

    def reset(self) -> None:
        self._lib.fcd_reset(self._handle)

    def detect(
        self,
        positions: np.ndarray,
        query_radius: float = 0.0,
        copy: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Run self-collision detection for the current frame.

        Returns:
            vt_pairs: uint32 array of shape (N_vt, 2) -> (vertex_id, face_id)
            ee_pairs: uint32 array of shape (N_ee, 2) -> (edge0_id, edge1_id)
            gpu_ms:   GPU command-buffer time in ms, zero for CPU detection
        """
        pos = np.ascontiguousarray(positions, dtype=np.float32).reshape(-1, 3)
        if pos.shape[0] != self.vertex_count:
            raise ValueError(f"Expected {self.vertex_count} vertices, got {pos.shape[0]}")

        stats = FcdDetectStats()
        rc = self._detect(
            self._handle,
            pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(query_radius),
            self._vt_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            self._vt_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            self._ee_0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            self._ee_1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            *self._output_sizes,
            ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"fcd_detect failed with code {rc}")

        self._warn_if_truncated(stats)
        vt = np.stack([self._vt_v[: stats.vt_count], self._vt_f[: stats.vt_count]], axis=1)
        ee = np.stack([self._ee_0[: stats.ee_count], self._ee_1[: stats.ee_count]], axis=1)
        if copy:
            vt = vt.copy()
            ee = ee.copy()
        return vt, ee, float(stats.gpu_ms)

    def found_counts(self) -> Tuple[int, int]:
        """(VT, EE) pairs the last detect found before clamping to max_vt_pairs / max_ee_pairs."""
        if not hasattr(self._lib, "fcd_get_found_counts"):
            raise RuntimeError("this FastCollision library predates fcd_get_found_counts")
        vt, ee = ctypes.c_uint32(0), ctypes.c_uint32(0)
        self._lib.fcd_get_found_counts(self._handle, ctypes.byref(vt), ctypes.byref(ee))
        return int(vt.value), int(ee.value)

    def _warn_if_truncated(self, stats: FcdDetectStats) -> None:
        if not hasattr(self._lib, "fcd_get_found_counts"):
            return
        found_vt, found_ee = self.found_counts()
        if found_vt > stats.vt_count or found_ee > stats.ee_count:
            warnings.warn(
                f"pair capacity exceeded: kept {stats.vt_count}/{found_vt} VT and "
                f"{stats.ee_count}/{found_ee} EE pairs; raise max_vt_pairs / max_ee_pairs",
                RuntimeWarning,
                stacklevel=3,
            )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.fcd_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class _Search(ctypes.Structure):
    _fields_ = [
        ("backend", ctypes.c_int32),
        ("k", ctypes.c_uint32),
        ("stride", ctypes.c_uint32),
        ("query_radius", ctypes.c_float),
        ("meshlet_high_recall", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class SearchConfig:
    """One independent CUDA candidate cache. Stride controls periodic discovery."""

    backend: Literal["hash", "meshlet", "st-knn", "meshlet-knn"] = "hash"
    k: int = 4
    stride: int = 2
    query_radius: float = 0.0075
    meshlet_high_recall: bool = False

    def _native(self):
        backend = {"hash": 0, "st-knn": 0, "meshlet": 3, "meshlet-knn": 3}.get(self.backend)
        if backend is None:
            raise ValueError("Expected hash or meshlet backend")
        if not isinstance(self.k, int) or self.k not in (4, 8):
            raise ValueError("k must be 4 or 8")
        if not isinstance(self.stride, int) or not 1 <= self.stride <= 0xFFFFFFFF:
            raise ValueError("stride must be a positive uint32")
        if self.meshlet_high_recall and backend != 3:
            raise ValueError("High recall requires the meshlet backend")
        spec = _Search(backend, self.k, self.stride, self.query_radius, bool(self.meshlet_high_recall))
        if not np.isfinite(spec.query_radius) or spec.query_radius <= 0:
            raise ValueError("query_radius must be positive and finite in float32")
        return spec


class _Pairs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ("v", "f", "e0", "e1", "counts")]

    def __init__(self, nv, ne):
        self.arrays = [np.empty(n, np.uint32) for n in (nv, nv, ne, ne, 2)]
        super().__init__(*(a.ctypes.data for a in self.arrays))

    def result(self):
        v, f, e0, e1, (nv, ne) = self.arrays
        return np.column_stack((v[:nv], f[:nv])), np.column_stack((e0[:ne], e1[:ne]))


def _split_library():
    path = Path(__file__).resolve().parents[1] / ".build/cuda-split/libFastCollisionSplitCUDA.so"
    if not path.exists():
        raise FileNotFoundError("Run bash scripts/build_cuda_split.sh on Linux with CUDA")
    lib = ctypes.CDLL(str(path))
    ptr, size = ctypes.c_void_p, ctypes.c_uint32
    spec, out = ctypes.POINTER(_Search), ctypes.POINTER(_Pairs)
    lib.fcd_cuda_split_create.argtypes = [ptr, size, ptr, size, ptr, spec, spec]
    lib.fcd_cuda_split_create.restype = ptr
    lib.fcd_cuda_split_edges.argtypes = [ptr, ptr]
    lib.fcd_cuda_split_edges.restype = size
    lib.fcd_cuda_split_detect.argtypes = [ptr, ptr, out, out]
    lib.fcd_cuda_split_reset.argtypes = [ptr]
    lib.fcd_cuda_split_destroy.argtypes = [ptr]
    lib.fcd_cuda_split_destroy.restype = None
    return lib


def _indices(values, name):
    a = np.asarray(values)
    if a.dtype.kind not in "iu" or np.any(a < 0) or np.any(a > 0xFFFFFFFF):
        raise ValueError(f"{name} must contain uint32-compatible integers")
    return np.ascontiguousarray(a, dtype=np.uint32)


class SplitCollisionDetector:
    """Separate same-body and cross-body CUDA searches. Omit either to disable it."""

    def __init__(
        self,
        rest_positions,
        faces,
        body_ids,
        *,
        self_contact: SearchConfig | None = None,
        external_contact: SearchConfig | None = None,
    ):
        if self_contact is None and external_contact is None:
            raise ValueError("Enable at least one search")
        specs = [c._native() if c is not None else None for c in (self_contact, external_contact)]
        pos = np.ascontiguousarray(rest_positions, dtype=np.float32).reshape(-1, 3)
        tris = _indices(faces, "faces").reshape(-1, 3)
        ids = _indices(body_ids, "body_ids")
        self.vertex_count = len(pos)
        if ids.shape != (len(pos),):
            raise ValueError("Expected one body ID per vertex")
        if not len(pos) or not np.isfinite(pos).all() or not len(tris) or tris.max() >= len(pos):
            raise ValueError("Expected a nonempty finite mesh with valid triangle indices")
        if np.any(ids[tris] != ids[tris[:, :1]]):
            raise ValueError("A triangle cannot span multiple bodies")
        self._lib = _split_library()
        self._handle = self._lib.fcd_cuda_split_create(
            pos.ctypes.data, len(pos), tris.ctypes.data, len(tris), ids.ctypes.data, *specs
        )
        if not self._handle:
            raise RuntimeError("CUDA split detector creation failed")
        self.edge_count = self._lib.fcd_cuda_split_edges(self._handle, None)
        self.edges = np.empty((self.edge_count, 2), np.uint32)
        self._lib.fcd_cuda_split_edges(self._handle, self.edges.ctypes.data)
        self._outputs = tuple(
            _Pairs(len(pos) * s.k, self.edge_count * s.k) if s is not None else None for s in specs
        )

    def detect(self, positions):
        """Return (self, external), each a (VT, EE) array pair or None if disabled."""
        pos = np.ascontiguousarray(positions, dtype=np.float32).reshape(-1, 3)
        if len(pos) != self.vertex_count:
            raise ValueError(f"Expected {self.vertex_count} vertices")
        if self._lib.fcd_cuda_split_detect(self._handle, pos.ctypes.data, *self._outputs):
            raise RuntimeError("CUDA split detection failed")
        return tuple(o.result() if o is not None else None for o in self._outputs)

    def reset(self):
        if self._lib.fcd_cuda_split_reset(self._handle):
            raise RuntimeError("CUDA split reset failed")

    def close(self):
        if getattr(self, "_handle", None):
            self._lib.fcd_cuda_split_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()
