#!/usr/bin/env python3
"""Offline register/spill evidence for the Top-K kernels on Apple GPUs (issue #97).

Apple does not expose register counts or spill sizes from the command line, so this collects the
two proxies the public toolchain does give:

1. AIR (LLVM IR after `metal -O3`): every `alloca` left in a kernel is per-thread memory that the
   front end could not promote to registers (dynamic indexing). Size in bytes per kernel.
2. Native code size: each kernel is translated offline for the target GPU (default
   applegpu_g17g = Apple M5) with `applegpu-nt`, and the `__text` size of its machine code is read
   from the GPU Mach-O. Code size tracks unrolled register work; it is not a register count.

Usage: python3 bench/topk/metal_shader_stats.py [--arch applegpu_g17g] [--out stats.csv]
"""

import argparse
import csv
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "topk_kernels.metal")


def tool(name):
    return subprocess.check_output(["xcrun", "-sdk", "macosx", "--find", name], text=True).strip()


def macho_sections(buf, base=0):
    """Yields (segname, sectname, offset, size) for a 64-bit Mach-O starting at buf[base:]."""
    magic, _, _, _, ncmds, _, _, _ = struct.unpack_from("<IiiIIIII", buf, base)
    if magic != 0xFEEDFACF:
        return
    off = base + 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", buf, off)
        if cmd == 0x19:  # LC_SEGMENT_64
            nsects = struct.unpack_from("<I", buf, off + 64)[0]
            s = off + 72
            for _ in range(nsects):
                sect = buf[s:s + 16].split(b"\0")[0].decode()
                seg = buf[s + 16:s + 32].split(b"\0")[0].decode()
                _, size, offset = struct.unpack_from("<QQI", buf, s + 32)
                yield seg, sect, base + offset, size
                s += 80
        off += cmdsize


def alloca_bytes(ll):
    """Per-function total alloca bytes from textual LLVM IR."""
    out = {}
    cur = None
    for line in ll.splitlines():
        m = re.match(r"define .*@(\w+)\(", line)
        if m:
            cur = m.group(1)
            out[cur] = 0
            continue
        if cur and line.startswith("}"):
            cur = None
            continue
        m = re.search(r"= alloca \[(\d+) x (i32|float)\]", line)
        if cur and m:
            out[cur] += int(m.group(1)) * 4
        elif cur and re.search(r"= alloca (i32|float)\b", line):
            out[cur] += 4
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="applegpu_g17g")
    ap.add_argument("--platform", default="macos 26.0 26.0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    names = re.findall(r"kernel void (topk_\w+)\(", open(SRC).read())
    tmp = tempfile.mkdtemp(prefix="topk_stats_")
    metal = tool("metal")
    ll = os.path.join(tmp, "k.ll")
    subprocess.check_call([metal, "-std=metal3.0", "-O3", "-S", "-emit-llvm", SRC, "-o", ll])
    allocas = alloca_bytes(open(ll).read())
    air, lib = os.path.join(tmp, "k.air"), os.path.join(tmp, "k.metallib")
    subprocess.check_call([metal, "-std=metal3.0", "-O3", "-c", SRC, "-o", air])
    subprocess.check_call([tool("metallib"), air, "-o", lib])
    nt = os.path.join(os.path.dirname(metal), "applegpu-nt")
    rows = []
    for n in names:
        script = os.path.join(tmp, f"{n}.mtlp-json")
        json.dump({"libraries": {"paths": [{"label": "lib", "path": lib}]},
                   "pipelines": {"compute_pipelines": [{"compute_function": f"alias:lib#{n}"}]}}, open(script, "w"))
        binp = os.path.join(tmp, f"{n}.bin")
        plat = a.platform.split()
        subprocess.check_call([nt, "-arch", a.arch, "-platform_version", *plat, "-N", script, lib, "-o", binp],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        buf = open(binp, "rb").read()
        text = 0
        for seg, sect, off, size in macho_sections(buf):
            if sect == "__compute":
                for _, s2, _, sz in macho_sections(buf, off):
                    if s2 == "__text":
                        text += sz
        m = re.match(r"topk_(\w+)_k(\d+)", n)
        rows.append({"kernel": n, "variant": m.group(1), "k": int(m.group(2)),
                     "air_alloca_bytes": allocas.get(n, 0), "native_text_bytes": text})
    w = csv.DictWriter(open(a.out, "w") if a.out else sys.stdout, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main()
