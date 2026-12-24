"""Run after building the CPU library in .build/cpu."""

import os
import unittest
import warnings
from unittest.mock import patch

import numpy as np

import fast_collision as fc
from fast_collision import CollisionDetector, _find_cpu_library


class SignedTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            _find_cpu_library()
        except FileNotFoundError as error:
            raise unittest.SkipTest(str(error)) from error

    def setUp(self):
        self.pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                             [0.1, 0.1, 0.001], [0.5, 0, 0.001], [0.5, 1, 0.001]], dtype=np.float32)
        self.faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32)

    def test_benchmark_library_override(self):
        # K sweeps override only the Metal/CUDA path with a zero-argument callable.
        def missing_benchmark_build():
            raise FileNotFoundError("benchmark build")

        with patch.object(fc, "_find_library", missing_benchmark_build), \
                patch.object(fc, "_LIB", None), patch.object(fc, "_CPU_LIB", None):
            with self.assertRaisesRegex(FileNotFoundError, "benchmark build"):
                fc._get_lib()
            self.assertIsNotNone(fc._get_lib(cpu=True))

    def test_original_ids_and_motion(self):
        det = CollisionDetector(self.pos, self.faces, backend="signed-transport")
        self.addCleanup(det.close)
        vt, ee, device_ms = det.detect(self.pos)
        self.assertEqual(device_ms, 0.0)
        self.assertEqual(set(map(tuple, vt)), {(3, 0), (4, 0)})
        self.assertGreater(len(ee), 0)
        self.assertTrue((ee[:, 0] < ee[:, 1]).all())
        self.assertTrue((ee < det.edge_count).all())
        self.assertEqual(det.found_counts(), (len(vt), len(ee)))
        detached = self.pos.copy()
        detached[3:, 2] += 2
        det.detect(detached)
        self.assertEqual(det.found_counts(), (0, 0))
        np.testing.assert_array_equal(det.detect(self.pos)[0], vt)
        det.reset()
        self.assertEqual(det.found_counts(), (0, 0))
        with self.assertRaises(ValueError):
            det.set_backend("bvh8")

    def test_discovery_requires_st_knn(self):
        with self.assertRaises(ValueError):
            CollisionDetector(self.pos, self.faces, backend="signed-transport", st_discovery="signed-transport")
        with self.assertRaises(ValueError):
            CollisionDetector(self.pos, self.faces, st_discovery="typo")

    @unittest.skipUnless(os.getenv("FCD_SIGNED_TEST_METAL") == "1", "requires the Metal library and a device")
    def test_metal_st_discovery(self):
        det = CollisionDetector(self.pos, self.faces, backend="st-knn", st_discovery="signed-transport")
        self.addCleanup(det.close)
        vt, ee, _ = det.detect(self.pos)
        self.assertIn((3, 0), set(map(tuple, vt)))
        self.assertGreater(len(ee), 0)
        det.set_st_discovery("hash")
        det.set_backend("signed-transport-metal")
        with self.assertRaises(RuntimeError):
            det.set_st_discovery("signed-transport")
        det.set_backend("st-knn")
        det.set_st_discovery("signed-transport")
        det.reset()
        self.assertIn((3, 0), set(map(tuple, det.detect(self.pos)[0])))

    def test_reuse_toggle(self):
        self.check_reuse("signed-transport")

    @unittest.skipUnless(os.getenv("FCD_SIGNED_TEST_METAL") == "1", "requires the Metal library and a device")
    def test_metal_reuse_toggle(self):
        self.check_reuse("signed-transport-metal")

    def check_reuse(self, backend):
        det = CollisionDetector(self.pos, self.faces, backend=backend, signed_transport_reuse=True)
        self.addCleanup(det.close)
        fresh = CollisionDetector(self.pos, self.faces, backend=backend)
        self.addCleanup(fresh.close)
        for index, shift in enumerate((0., 0.001, 1., 0., -0.0001, 0., 1., 0.)):
            pose = self.pos.copy()
            pose[3:, 2] += shift
            if index == 3:
                det.reset()
            if index == 4:
                det.set_signed_transport_reuse(False)
            if index == 5:
                det.set_signed_transport_reuse(True)
            radius = .0005 if index == 1 else .01
            a = det.detect(pose, query_radius=radius)
            b = fresh.detect(pose, query_radius=radius)
            for x, y in zip(a[:2], b[:2]):
                self.assertEqual(sorted(map(tuple, x)), sorted(map(tuple, y)))
        self.assertTrue(all(det.found_counts()))

        # Four old targets remain in range. A fifth must displace the fourth.
        face = np.array([[0., 0., 0.], [.01, 0., 0.], [0., .01, 0.]], dtype=np.float32)
        layers = np.tile(face, (6, 1))
        layers[:, 2] = np.repeat(np.arange(6, dtype=np.float32) * .001, 3)
        faces = np.arange(18, dtype=np.uint32).reshape(-1, 3)
        stack = CollisionDetector(layers, faces, backend=backend, signed_transport_reuse=True)
        self.addCleanup(stack.close)
        edges = stack.edges
        for offset, expected in ((.005, [1, 2, 3, 4]), (.0002, [1, 2, 3, 5]), (.005, [1, 2, 3, 4])):
            layers[-3:, 2] = offset
            vt, ee, _ = stack.detect(layers)
            self.assertEqual(sorted(vt[vt[:, 0] == 0, 1].tolist()), expected)
            targets = ee[ee[:, 0] == 0, 1]
            self.assertEqual(len(np.unique(targets)), 4)
            self.assertEqual(bool(np.any(edges[targets, 0] >= 15)), 5 in expected)

    def test_capacity_and_radius(self):
        det = CollisionDetector(self.pos, self.faces, backend="signed-transport", max_vt_pairs=1, max_ee_pairs=1)
        self.addCleanup(det.close)
        with warnings.catch_warnings(record=True) as log:
            warnings.simplefilter("always")
            vt, ee, _ = det.detect(self.pos)
            self.assertEqual((len(vt), len(ee)), (1, 1))
            self.assertTrue(all(n > 1 for n in det.found_counts()))
            self.assertTrue(any("capacity exceeded" in str(w.message) for w in log))
        det.detect(self.pos, query_radius=0.0001)
        self.assertEqual(det.found_counts(), (0, 0))

    def test_contract_validation(self):
        with self.assertRaises(ValueError):
            CollisionDetector(self.pos, self.faces, backend="signed-transport", st_discovery="signed-transport")
        with self.assertRaises(ValueError):
            CollisionDetector(self.pos, self.faces, st_discovery="invalid")
        with self.assertRaises(ValueError):
            CollisionDetector(self.pos, self.faces, backend="signed-transport", top_k=6)

    def test_cpu_top_k_8(self):
        face = np.array([[0., 0., 0.], [.01, 0., 0.], [0., .01, 0.]], dtype=np.float32)
        layers = np.tile(face, (10, 1))
        layers[:, 2] = np.repeat(np.arange(10, dtype=np.float32) * .001, 3)
        faces = np.arange(30, dtype=np.uint32).reshape(-1, 3)
        det = CollisionDetector(layers, faces, backend="signed-transport", query_radius=0.015, top_k=8)
        self.addCleanup(det.close)
        vt, ee, _ = det.detect(layers)
        self.assertEqual(sorted(vt[vt[:, 0] == 0, 1].tolist()), list(range(1, 9)))
        self.assertEqual(len(np.unique(ee[ee[:, 0] == 0, 1])), 8)

    @unittest.skipUnless(os.getenv("FCD_SIGNED_TEST_METAL") == "1", "requires the Metal library and a device")
    def test_metal_st_discovery_and_k8(self):
        face = np.array([[0., 0., 0.], [.01, 0., 0.], [0., .01, 0.]], dtype=np.float32)
        layers = np.tile(face, (10, 1))
        layers[:, 2] = np.repeat(np.arange(10, dtype=np.float32) * .001, 3)
        faces = np.arange(30, dtype=np.uint32).reshape(-1, 3)
        for mode in ("signed-transport", "signed-transport-exact"):
            det = CollisionDetector(layers, faces, backend="st-knn", query_radius=0.015,
                                    hash_stride=6, st_discovery=mode, top_k=8)
            self.addCleanup(det.close)
            vt, ee, _ = det.detect(layers)
            self.assertEqual(sorted(vt[vt[:, 0] == 0, 1].tolist()), list(range(1, 9)), mode)
            self.assertEqual(len(np.unique(ee[ee[:, 0] == 0, 1])), 8, mode)
            det.reset()
            vt2, _, _ = det.detect(layers)
            self.assertEqual(sorted(vt2[vt2[:, 0] == 0, 1].tolist()), list(range(1, 9)), mode)


if __name__ == "__main__":
    unittest.main()
