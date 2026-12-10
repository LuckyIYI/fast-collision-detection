#!/usr/bin/env python3
"""Inspect and subsample TKS1 candidate-stream files (issue #97 Top-K benchmark).

TKS1 layout (little-endian): "TKS1", u32 version=1, u32 kind (0 VT, 1 EE, 2 meshlet Top-M,
3 synthetic), f32 r2, u32 Q, u32 N, u32 labelLen, label (padded to 4 bytes), u32 offsets[Q+1],
f32 d2[N], u32 id[N]. One file = one recorded (scene, step, kind); query q's candidates are
[offsets[q], offsets[q+1]) in the order the kernel visited them.

  tks_tool.py info FILE...                       queries, candidates, stream lengths per file
  tks_tool.py subsample --every N --out DIR FILE...   keep every N-th query (streams untouched)
"""

import argparse
import os
import struct
import sys

KINDS = ["st-knn VT", "st-knn EE", "meshlet Top-M", "synthetic"]


def read(path):
    b = open(path, "rb").read()
    if b[:4] != b"TKS1":
        raise ValueError(f"{path}: not a TKS1 file")
    ver, kind, r2, q, n, ll = struct.unpack_from("<IIfIII", b, 4)
    if ver != 1:
        raise ValueError(f"{path}: version {ver}")
    off = 28
    label = b[off:off + ll].decode()
    off += (ll + 3) & ~3
    offs = struct.unpack_from(f"<{q + 1}I", b, off)
    off += 4 * (q + 1)
    d = b[off:off + 4 * n]
    ids = b[off + 4 * n:off + 8 * n]
    return {"kind": kind, "r2": r2, "label": label, "offsets": offs, "d": d, "id": ids}


def write(path, t):
    lab = t["label"].encode()
    q = len(t["offsets"]) - 1
    n = len(t["d"]) // 4
    with open(path, "wb") as f:
        f.write(b"TKS1" + struct.pack("<IIfIII", 1, t["kind"], t["r2"], q, n, len(lab)))
        f.write(lab + b"\0" * (((len(lab) + 3) & ~3) - len(lab)))
        f.write(struct.pack(f"<{q + 1}I", *t["offsets"]))
        f.write(t["d"])
        f.write(t["id"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ap_info = sub.add_parser("info")
    ap_info.add_argument("files", nargs="+")
    ap_sub = sub.add_parser("subsample")
    ap_sub.add_argument("--every", type=int, required=True)
    ap_sub.add_argument("--out", required=True)
    ap_sub.add_argument("files", nargs="+")
    a = ap.parse_args()
    if a.cmd == "info":
        print("file,kind,label,r2,queries,cands,mean_len,max_len")
        for f in a.files:
            t = read(f)
            o = t["offsets"]
            lens = [o[i + 1] - o[i] for i in range(len(o) - 1)]
            q = len(lens)
            print(f"{os.path.basename(f)},{KINDS[t['kind']]},\"{t['label']}\",{t['r2']:.8g},{q},{o[-1]},"
                  f"{(o[-1] / q if q else 0):.1f},{max(lens) if lens else 0}")
        return
    os.makedirs(a.out, exist_ok=True)
    for f in a.files:
        t = read(f)
        o = t["offsets"]
        d, ids = [], []
        offs = [0]
        for qi in range(0, len(o) - 1, a.every):
            d.append(t["d"][4 * o[qi]:4 * o[qi + 1]])
            ids.append(t["id"][4 * o[qi]:4 * o[qi + 1]])
            offs.append(offs[-1] + o[qi + 1] - o[qi])
        s = dict(t, offsets=offs, d=b"".join(d), id=b"".join(ids))
        if a.every > 1:
            s["label"] = t["label"] + f" | every {a.every}th query"
        write(os.path.join(a.out, os.path.basename(f)), s)
        print(f"{os.path.basename(f)}: {len(o) - 1} -> {len(offs) - 1} queries, {o[-1]} -> {offs[-1]} candidates", file=sys.stderr)


if __name__ == "__main__":
    main()
