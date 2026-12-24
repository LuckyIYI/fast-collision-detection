"""Run with python vulkan/test_near_parallel.py BENCH SHADER_DIR [DEVICE] [--native-fp16]."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def scene(name, gap, reverse):
    # Disjoint triangles. Edges 0 and 3 have closest points at their midpoints.
    # In binary32, the second squared length 1 + 4*d*d rounds to 1.
    d = 2.0**-14
    xyz = struct.pack("<18f", 0, 0, 0, 1, 0, 0, 0, -1, 0,
                      0, -d, gap, 1, d, gap, 1, 1, gap)
    edges = (0, 1, 1, 2, 2, 0, *((4, 3) if reverse else (3, 4)), 4, 5, 5, 3)
    return (struct.pack("<I", len(name)) + name
            + struct.pack("<4If", 6, 2, 6, 1, d / 2)
            + xyz + struct.pack("<18I", *range(6), *edges) + xyz)


def pairs(stream):
    count, = struct.unpack("<I", stream.read(4))
    if count > 24:
        raise ValueError("pair buffer overflow")
    ids = struct.unpack(f"<{2 * count}I", stream.read(8 * count))
    return list(zip(ids[:count], ids[count:]))


def main(exe, shaders, *options):
    cases = [(b"inside", 2.0**-16, False), (b"reversed", 2.0**-16, True),
             (b"outside", 2.0**-14, False)]
    with tempfile.TemporaryDirectory() as folder:
        frames = Path(folder) / "frames.bin"
        output = Path(folder) / "pairs.bin"
        frames.write_bytes(b"FCD-FRM1" + struct.pack("<I", len(cases))
                           + b"".join(scene(*case) for case in cases))
        subprocess.run([exe, frames, output, shaders, *options], check=True)
        with output.open("rb") as stream:
            if stream.read(8) != b"FCD-PR01":
                raise ValueError("invalid pair stream")
            for name, gap, _ in cases:
                pairs(stream)  # VT
                ee = pairs(stream)
                struct.unpack("<d", stream.read(8))  # per-scene GPU time
                expected = int(gap < 2.0**-15)
                if ee.count((0, 3)) != expected:
                    raise AssertionError(f"{name!r}: expected {expected} x (0, 3), got {ee}")
            if stream.read(1):
                raise ValueError("unexpected trailing pairs")
    print("PASS: near-parallel EE, reversed EE and outside-radius control")


if __name__ == "__main__":
    main(*sys.argv[1:])
