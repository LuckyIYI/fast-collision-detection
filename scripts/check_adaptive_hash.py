"""Exercise the adaptive ST-kNN schedule through the built Metal or CUDA C library."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from fast_collision import CollisionDetector


def main():
    radius = 0.01
    # Only the last three vertices move, across a GPU threadgroup boundary.
    rest = np.full((132, 3), 10, dtype=np.float32)
    rest[:3] = [[-0.01, -0.01, 0], [0.01, -0.01, 0], [0, 0.01, 0]]
    rest[-3:] = rest[:3]
    faces = np.array([[0, 1, 2], [129, 130, 131]], dtype=np.uint32)

    def frame(gap):
        pos = rest.copy()
        pos[-3:, 2] = gap * radius
        return pos

    def contacts(det, gap, query_radius=0.0):
        vt, ee, _ = det.detect(frame(gap), query_radius=query_radius)
        return {tuple(x) for x in vt}, {tuple(x) for x in ee}

    def detector(name, stride):
        return CollisionDetector(frame(1.25), faces, name, radius, hash_stride=stride)

    every = detector("st-knn", 1)
    expected = contacts(every, 0.45)
    assert all(expected), "fixture must have both vertex–triangle and edge–edge contacts"
    empty = (set(), set())
    regular = detector("st-knn", 4)
    adaptive = detector("st-knn-adaptive", 4)
    for det in (regular, adaptive):
        assert contacts(det, 1.25) == empty
        assert contacts(det, 0.85) == empty
    assert contacts(regular, 0.45) == empty
    assert contacts(adaptive, 0.45) == expected  # accumulated displacement crosses r/2

    assert contacts(adaptive, 1.25) == empty
    assert contacts(adaptive, 1.25) == empty  # scheduled reference at step four
    assert contacts(adaptive, 0.85) == empty   # the previous positive flag must be cleared

    adaptive.reset()
    assert contacts(adaptive, 1.25) == empty
    assert contacts(adaptive, 1.25, query_radius=2 * radius) == contacts(every, 1.25, 2 * radius)
    adaptive.set_backend("bvh8")
    contacts(adaptive, 1.25)
    adaptive.set_backend("st-knn-adaptive")
    assert contacts(adaptive, 0.45) == expected

    for stride in (0, 1):
        classic = detector("st-knn", stride)
        adaptive = detector("st-knn-adaptive", stride)
        for gap in (1.25, 0.45, 1.25):
            assert contacts(classic, gap) == contacts(adaptive, gap)
    print("Adaptive refresh, accumulated motion, reset, radius override, backend switch and strides 0/1 passed")


if __name__ == "__main__":
    main()
