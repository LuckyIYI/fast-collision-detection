#!/usr/bin/env python3
"""Generate the Top-K scaling microbenchmark kernels (issue #97) for Metal and CUDA.

One spec emits both `topk_kernels.metal` and `cuda/topk_kernels.cuh`, so every
(variant, K) is a separate kernel entry on both backends (per-PSO stats on Metal,
per-kernel `ptxas -v` on CUDA) and the two stay 1:1.

Every kernel computes, per query q, the K smallest candidates of its stream
cand[rng[q].x .. rng[q].y) under the total order (d, id) (distance, then id), keeping
only d < r2[q]. Slots that stay empty are written as (r2, 0xFFFFFFFF). Internally the
empty slot is the sentinel (r2, 0): (d, id) < (r2, 0) holds exactly when d < r2, so
the radius cut costs no extra compare. Thread variants write slot j of query q at
j * Q + q (coalesced across the SIMD group), team variants at q * K + j.

Variants (thread = one thread per query, team = W SIMD lanes per query):
  null   thread  streaming floor: reads the stream, keeps the minimum, writes K slots
  a      thread  unrolled scalar-register insertion, nested branches (today's StTop4)
  a2     thread  unrolled scalar-register insertion, branch-free compare/select chain
  b      thread  array insertion with a dynamic index (where thread-memory spills start)
  c32    team    W = 32: CAGRA itopk-style batched SIMD-group bitonic sort + merge
  c16    team    W = min(K, 16): same network on a team of min(K, 16) lanes
  cw     team    W = min(K, 32): same network on a team of min(K, 32) lanes
  e      team    W = min(K, 32): SIMD-group rank insertion (ballot rank + shuffle_up shift), no sort
  nullw  team    W = 32 streaming floor for the team mapping
On meshlet Top-M streams with K = M in {32, 64}, c32 is variant (d) of the issue:
32 lanes take one candidate each, sort with simd_shuffle_xor, merge into the Top-M.

Run `python3 bench/topk/gen_topk.py` after editing; `--check` fails if the
committed outputs are stale.
"""

import argparse
import os
import sys

KS = (4, 8, 16, 32, 64)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_METAL = os.path.join(HERE, "topk_kernels.metal")
OUT_CUDA = os.path.join(HERE, "cuda", "topk_kernels.cuh")


class Metal:
    name = "metal"
    u32 = "uint"
    fn = "inline"

    def kernel_open(self, name, team):
        lane = ",\n    uint lane [[thread_index_in_simdgroup]]" if team else ""
        return (
            f"kernel void {name}(\n"
            "    device const uint2* rng [[buffer(0)]],\n"
            "    device const float* cd [[buffer(1)]],\n"
            "    device const uint* cid [[buffer(2)]],\n"
            "    device const float* qr2 [[buffer(3)]],\n"
            "    device float* outD [[buffer(4)]],\n"
            "    device uint* outI [[buffer(5)]],\n"
            "    constant uint& Q [[buffer(6)]],\n"
            f"    uint gid [[thread_position_in_grid]]{lane}\n"
            ") {\n"
        )

    def range_load(self):
        return "    const uint2 r = rng[q];\n    const uint beg = r.x, end = r.y;\n"

    def team_prelude(self, W):
        return ""

    def shfl_xor(self, v, j):
        return f"simd_shuffle_xor({v}, ushort({j}))"

    def shfl_idx(self, v, src):
        return f"simd_shuffle({v}, ushort({src}))"

    def team_any(self, pred, W):
        if W == 32:
            return f"simd_any({pred})"
        return (f"((uint(simd_vote::vote_t(simd_ballot({pred}))) >> tb) & {(1 << W) - 1}u) != 0u")

    def team_bits(self, pred, W):
        if W == 32:
            return f"uint(simd_vote::vote_t(simd_ballot({pred})))"
        return f"((uint(simd_vote::vote_t(simd_ballot({pred}))) >> tb) & {(1 << W) - 1}u)"

    def shfl_up(self, v, W):
        return f"simd_shuffle_up({v}, ushort(1))"

    def ctz(self, x):
        return f"ctz({x})"

    def popc(self, x):
        return f"popcount({x})"

    def header(self):
        return (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n\n"
            "#define TK_INVALID 0xFFFFFFFFu\n\n"
            "// Total order shared by every variant and the CPU reference: distance, then id.\n"
            "inline bool tk_lt(float da, uint ia, float db, uint ib) {\n"
            "    return (da < db) || (da == db && ia < ib);\n"
            "}\n\n"
        )

    def array_decl(self, typ, name, n):
        return f"{typ} {name}[{n}]"


class Cuda:
    name = "cuda"
    u32 = "unsigned"
    fn = "__device__ __forceinline__"

    def kernel_open(self, name, team):
        return (
            f"extern \"C\" __global__ void {name}(\n"
            "    const uint2* __restrict__ rng,\n"
            "    const float* __restrict__ cd,\n"
            "    const unsigned* __restrict__ cid,\n"
            "    const float* __restrict__ qr2,\n"
            "    float* __restrict__ outD,\n"
            "    unsigned* __restrict__ outI,\n"
            "    unsigned Q\n"
            ") {\n"
            "    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;\n"
            + ("    const unsigned lane = threadIdx.x & 31u;\n" if team else "")
        )

    def range_load(self):
        return "    const uint2 r = rng[q];\n    const unsigned beg = r.x, end = r.y;\n"

    def team_prelude(self, W):
        if W == 32:
            return "    const unsigned tm = 0xFFFFFFFFu;\n"
        return f"    const unsigned tm = {(1 << W) - 1}u << tb;\n"

    def shfl_xor(self, v, j):
        return f"__shfl_xor_sync(tm, {v}, {j})"

    def shfl_idx(self, v, src):
        return f"__shfl_sync(tm, {v}, {src})"

    def team_any(self, pred, W):
        return f"(__ballot_sync(tm, {pred}) & tm) != 0u"

    def team_bits(self, pred, W):
        if W == 32:
            return f"__ballot_sync(tm, {pred})"
        return f"((__ballot_sync(tm, {pred}) & tm) >> tb)"

    def shfl_up(self, v, W):
        return f"__shfl_up_sync(tm, {v}, 1, {W})"

    def ctz(self, x):
        return f"(__ffs({x}) - 1)"

    def popc(self, x):
        return f"__popc({x})"

    def header(self):
        return (
            "#pragma once\n"
            "// Included by topk_bench.cu (nvcc) and by check_cuda_syntax.sh (clang -x cuda + stub header).\n\n"
            "#define TK_INVALID 0xFFFFFFFFu\n\n"
            "// Total order shared by every variant and the CPU reference: distance, then id.\n"
            "__device__ __forceinline__ bool tk_lt(float da, unsigned ia, float db, unsigned ib) {\n"
            "    return (da < db) || (da == db && ia < ib);\n"
            "}\n\n"
        )

    def array_decl(self, typ, name, n):
        return f"{typ} {name}[{n}]"


def ind(s, n):
    pad = " " * n
    return "".join(pad + line + "\n" if line else "\n" for line in s.split("\n"))


def thread_kernel(D, variant, K):
    u = D.u32
    name = f"topk_{variant}_k{K}"
    s = D.kernel_open(name, team=False)
    s += "    if (gid >= Q) return;\n    const " + u + " q = gid;\n"
    s += D.range_load()
    s += "    const float r2 = qr2[q];\n"
    body = ""
    if variant == "null":
        s += f"    float m = r2; {u} mi = 0u;\n"
        body = "if (tk_lt(c, ci, m, mi)) { m = c; mi = ci; }"
    elif variant in ("a", "a2"):
        s += "    float " + ", ".join(f"d{j} = r2" for j in range(K)) + ";\n"
        s += f"    {u} " + ", ".join(f"i{j} = 0u" for j in range(K)) + ";\n"
        if variant == "a":
            # StTop4 pattern: one rejection compare, then a nested shift chain.
            def nest(j):
                if j == 0:
                    return "d0 = c; i0 = ci;"
                return (f"if (tk_lt(c, ci, d{j-1}, i{j-1})) {{\n"
                        f"    d{j} = d{j-1}; i{j} = i{j-1};\n"
                        + ind(nest(j - 1), 4).rstrip("\n") + "\n"
                        f"}} else {{\n    d{j} = c; i{j} = ci;\n}}")
            body = f"if (tk_lt(c, ci, d{K-1}, i{K-1})) {{\n" + ind(nest(K - 1), 4).rstrip("\n") + "\n}"
        else:
            lines = [f"if (tk_lt(c, ci, d{K-1}, i{K-1})) {{"]
            for j in range(K - 1):
                lines.append(f"    const bool m{j} = tk_lt(c, ci, d{j}, i{j});")
            for j in range(K - 1, 0, -1):
                mj = "true" if j == K - 1 else f"m{j}"
                if j == K - 1:
                    lines.append(f"    d{j} = m{j-1} ? d{j-1} : c; i{j} = m{j-1} ? i{j-1} : ci;")
                else:
                    lines.append(f"    d{j} = m{j-1} ? d{j-1} : ({mj} ? c : d{j}); "
                                 f"i{j} = m{j-1} ? i{j-1} : ({mj} ? ci : i{j});")
            if K > 1:
                lines.append("    d0 = m0 ? c : d0; i0 = m0 ? ci : i0;")
            lines.append("}")
            body = "\n".join(lines)
    elif variant == "b":
        s += f"    {D.array_decl('float', 'dd', K)};\n    {D.array_decl(u, 'ii', K)};\n"
        s += f"    for ({u} j = 0u; j < {K}u; ++j) {{ dd[j] = r2; ii[j] = 0u; }}\n"
        body = (f"if (tk_lt(c, ci, dd[{K-1}], ii[{K-1}])) {{\n"
                f"    {u} j = {K-1}u;\n"
                "    while (j > 0u && tk_lt(c, ci, dd[j - 1u], ii[j - 1u])) {\n"
                "        dd[j] = dd[j - 1u]; ii[j] = ii[j - 1u]; --j;\n"
                "    }\n"
                "    dd[j] = c; ii[j] = ci;\n"
                "}")
    s += f"    for ({u} p = beg; p < end; ++p) {{\n"
    s += f"        const float c = cd[p]; const {u} ci = cid[p];\n"
    s += ind(body, 8)
    s += "    }\n"
    # Thread variants write slot j of query q at j * Q + q (structure of arrays): consecutive lanes
    # are consecutive queries, so every slot store is coalesced. Team variants write q * K + j.
    if variant == "null":
        s += "    outD[q] = m; outI[q] = (m < r2) ? mi : TK_INVALID;\n"
        s += f"    for ({u} j = 1u; j < {K}u; ++j) {{ outD[j * Q + q] = r2; outI[j * Q + q] = TK_INVALID; }}\n"
    elif variant == "b":
        s += f"    for ({u} j = 0u; j < {K}u; ++j) {{ outD[j * Q + q] = dd[j]; outI[j * Q + q] = (dd[j] < r2) ? ii[j] : TK_INVALID; }}\n"
    else:
        for j in range(K):
            o = "q" if j == 0 else f"{j}u * Q + q"
            s += f"    outD[{o}] = d{j}; outI[{o}] = (d{j} < r2) ? i{j} : TK_INVALID;\n"
    s += "}\n\n"
    return name, s


def team_width(variant, K):
    if variant in ("c32", "nullw"):
        return 32
    if variant == "c16":
        return min(K, 16)
    return min(K, 32)  # cw, e


def team_kernel(D, variant, K):
    """Team variants: W SIMD lanes own one query (bitonic c32/c16/cw, rank insertion e, floor nullw)."""
    u = D.u32
    W = team_width(variant, K)
    N = max(K, W)
    R = N // W
    name = f"topk_{variant}_k{K}"
    lg = W.bit_length() - 1
    s = D.kernel_open(name, team=True)
    s += f"    const {u} q = gid >> {lg}u;\n    if (q >= Q) return;\n"
    s += f"    const {u} t = lane & {W-1}u;\n"
    if W < 32:
        s += f"    const {u} tb = lane & {31 & ~(W-1)}u;\n"
    elif variant != "nullw":
        s += f"    const {u} tb = 0u;\n"
    s += D.team_prelude(W)
    s += D.range_load()
    s += "    const float r2 = qr2[q];\n"
    if variant == "nullw":
        s += f"    float m = r2; {u} mi = 0u;\n"
        s += f"    for ({u} base = beg; base < end; base += {W}u) {{\n"
        s += f"        const {u} p = base + t;\n"
        s += "        if (p < end) { const float c = cd[p]; const " + u + " ci = cid[p]; if (tk_lt(c, ci, m, mi)) { m = c; mi = ci; } }\n"
        s += "    }\n"
        for j in (16, 8, 4, 2, 1):
            s += (f"    {{ const float pm = {D.shfl_xor('m', j)}; const {u} pmi = {D.shfl_xor('mi', j)};"
                  f" if (tk_lt(pm, pmi, m, mi)) {{ m = pm; mi = pmi; }} }}\n")
        s += f"    const {u} o = q * {K}u;\n"
        s += f"    for ({u} j = t; j < {K}u; j += {W}u) {{ outD[o + j] = (j == 0u) ? m : r2; outI[o + j] = (j == 0u && m < r2) ? mi : TK_INVALID; }}\n"
        s += "}\n\n"
        return name, s
    if variant == "e":
        return name, s + rank_insert_body(D, K, W, R) 
    # List rows: element j = row * W + t; row r lives in (l{r}, li{r}).
    s += "    float " + ", ".join(f"l{r} = r2" for r in range(R)) + ";\n"
    s += f"    {u} " + ", ".join(f"li{r} = 0u" for r in range(R)) + ";\n"
    s += f"    float wd = r2; {u} wi = 0u;  // current K-th best (the rejection threshold)\n"
    s += f"    for ({u} base = beg; base < end; base += {W}u) {{\n"
    b = ""
    b += f"const {u} p = base + t;\n"
    b += f"float c = r2; {u} ci = 0u;\n"
    b += "if (p < end) { c = cd[p]; ci = cid[p]; }\n"
    b += "const bool acc = tk_lt(c, ci, wd, wi);\n"
    b += "if (!acc) { c = r2; ci = 0u; }\n"
    b += f"if (!({D.team_any('acc', W)})) continue;\n"
    b += f"// Bitonic sort of the W = {W} batch across lanes (ascending).\n"
    k = 2
    while k <= W:
        j = k // 2
        while j >= 1:
            up = "true" if k == W else f"((t & {k}u) == 0u)"
            b += "{\n"
            b += f"    const float pc = {D.shfl_xor('c', j)}; const {u} pci = {D.shfl_xor('ci', j)};\n"
            b += f"    const bool takeMin = (((t & {j}u) == 0u) == {up});\n"
            b += "    const bool sw = takeMin ? tk_lt(pc, pci, c, ci) : tk_lt(c, ci, pc, pci);\n"
            b += "    c = sw ? pc : c; ci = sw ? pci : ci;\n"
            b += "}\n"
            j //= 2
        k *= 2
    last = R - 1
    b += f"// Merge: min(list[j], batch[N-1-j]) is bitonic and holds the N = {N} smallest; only the last row meets the batch.\n"
    b += "{\n"
    b += f"    const float bc = {D.shfl_xor('c', W - 1)}; const {u} bci = {D.shfl_xor('ci', W - 1)};\n"
    b += f"    const bool sw = tk_lt(bc, bci, l{last}, li{last});\n"
    b += f"    l{last} = sw ? bc : l{last}; li{last} = sw ? bci : li{last};\n"
    b += "}\n"
    sstride = N // 2
    while sstride >= 1:
        if sstride >= W:
            m = sstride // W
            for r in range(R):
                if r & m:
                    continue
                r_hi = r | m
                b += (f"{{ const bool sw = tk_lt(l{r_hi}, li{r_hi}, l{r}, li{r});"
                      f" const float td = l{r}; const {u} ti = li{r};"
                      f" l{r} = sw ? l{r_hi} : l{r}; li{r} = sw ? li{r_hi} : li{r};"
                      f" l{r_hi} = sw ? td : l{r_hi}; li{r_hi} = sw ? ti : li{r_hi}; }}\n")
        else:
            for r in range(R):
                b += "{\n"
                b += f"    const float pc = {D.shfl_xor(f'l{r}', sstride)}; const {u} pci = {D.shfl_xor(f'li{r}', sstride)};\n"
                b += f"    const bool sw = ((t & {sstride}u) == 0u) ? tk_lt(pc, pci, l{r}, li{r}) : tk_lt(l{r}, li{r}, pc, pci);\n"
                b += f"    l{r} = sw ? pc : l{r}; li{r} = sw ? pci : li{r};\n"
                b += "}\n"
        sstride //= 2
    wr, wl = (K - 1) // W, (K - 1) % W
    b += f"wd = {D.shfl_idx(f'l{wr}', f'tb + {wl}u')}; wi = {D.shfl_idx(f'li{wr}', f'tb + {wl}u')};\n"
    s += ind(b.rstrip("\n"), 8)
    s += "    }\n"
    s += f"    const {u} o = q * {K}u;\n"
    for r in range(R):
        jexpr = f"{r * W}u + t" if r else "t"
        cond = f"if (t < {K}u) " if (K < W and r == 0) else ""
        s += f"    {cond}{{ outD[o + {jexpr}] = l{r}; outI[o + {jexpr}] = (l{r} < r2) ? li{r} : TK_INVALID; }}\n"
    s += "}\n\n"
    return name, s


def rank_insert_body(D, K, W, R):
    """SIMD-group rank insertion: the sorted Top-K is spread over the team (element j = row*W + t).
    Each batch of W candidates is filtered against the K-th best; every survivor is then broadcast,
    ranked with one ballot per row, and inserted by shifting the tail one slot (simd_shuffle_up)."""
    u = D.u32
    s = "    float " + ", ".join(f"l{r} = r2" for r in range(R)) + ";\n"
    s += f"    {u} " + ", ".join(f"li{r} = 0u" for r in range(R)) + ";\n"
    s += f"    float wd = r2; {u} wi = 0u;\n"
    wr, wl = (K - 1) // W, (K - 1) % W
    s += f"    for ({u} base = beg; base < end; base += {W}u) {{\n"
    b = f"const {u} p = base + t;\n"
    b += f"float c = r2; {u} ci = 0u;\n"
    b += "if (p < end) { c = cd[p]; ci = cid[p]; }\n"
    b += f"{u} am = {D.team_bits('tk_lt(c, ci, wd, wi)', W)};\n"
    b += "while (am != 0u) {\n"
    w = f"const {u} src = {D.ctz('am')}; am &= am - 1u;\n"
    w += f"const float x = {D.shfl_idx('c', 'tb + src')}; const {u} xi = {D.shfl_idx('ci', 'tb + src')};\n"
    w += "if (!tk_lt(x, xi, wd, wi)) continue;  // the threshold moved since the batch was loaded\n"
    w += f"{u} rank = 0u;\n"
    for r in range(R):
        w += f"rank += {D.popc(D.team_bits(f'tk_lt(l{r}, li{r}, x, xi)', W))};\n"
    for r in range(R):
        w += f"const float up{r} = {D.shfl_up(f'l{r}', W)}; const {u} upi{r} = {D.shfl_up(f'li{r}', W)};\n"
        if r > 0:
            w += f"const float cy{r} = {D.shfl_idx(f'l{r-1}', f'tb + {W-1}u')}; const {u} cyi{r} = {D.shfl_idx(f'li{r-1}', f'tb + {W-1}u')};\n"
    for r in range(R):
        j = f"{r * W}u + t" if r else "t"
        prev_d = f"((t == 0u) ? cy{r} : up{r})" if r else "up0"
        prev_i = f"((t == 0u) ? cyi{r} : upi{r})" if r else "upi0"
        w += "{\n"
        w += f"    const {u} j = {j};\n"
        w += f"    l{r} = (j < rank) ? l{r} : ((j == rank) ? x : {prev_d});\n"
        w += f"    li{r} = (j < rank) ? li{r} : ((j == rank) ? xi : {prev_i});\n"
        w += "}\n"
    w += f"wd = {D.shfl_idx(f'l{wr}', f'tb + {wl}u')}; wi = {D.shfl_idx(f'li{wr}', f'tb + {wl}u')};\n"
    b += ind(w.rstrip("\n"), 4) + "}\n"
    s += ind(b.rstrip("\n"), 8)
    s += "    }\n"
    s += f"    const {u} o = q * {K}u;\n"
    for r in range(R):
        jexpr = f"{r * W}u + t" if r else "t"
        s += f"    {{ outD[o + {jexpr}] = l{r}; outI[o + {jexpr}] = (l{r} < r2) ? li{r} : TK_INVALID; }}\n"
    s += "}\n\n"
    return s


THREAD_VARIANTS = ("null", "a", "a2", "b")
TEAM_VARIANTS = ("nullw", "c32", "c16", "cw", "e")


def generate(D):
    out = []
    out.append("// GENERATED by bench/topk/gen_topk.py -- do not edit by hand.\n")
    out.append("// Top-K scaling microbenchmark kernels (issue #97). See gen_topk.py for the variant list.\n")
    out.append(D.header())
    names = []
    table = []
    for K in KS:
        for v in THREAD_VARIANTS:
            n, src = thread_kernel(D, v, K)
            names.append(n)
            table.append((n, v, K, 1))
            out.append(src)
        for v in TEAM_VARIANTS:
            n, src = team_kernel(D, v, K)
            names.append(n)
            table.append((n, v, K, team_width(v, K)))
            out.append(src)
    if D.name == "cuda":
        out.append("// Kernel table for the runner: name, variant, K, lanes per query (1 = one thread per query).\n")
        out.append("struct TkKernel { const char* name; const char* variant; int k; int lanes; const void* fn; };\n")
        out.append("static const TkKernel tk_kernels[] = {\n")
        for n, v, K, W in table:
            out.append(f"    {{\"{n}\", \"{v}\", {K}, {W}, (const void*){n}}},\n")
        out.append("};\n")
        out.append(f"static const int tk_kernel_count = {len(table)};\n")
    return "".join(out), names


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="fail if the committed outputs differ from a fresh generation")
    args = ap.parse_args()
    status = 0
    for D, path in ((Metal(), OUT_METAL), (Cuda(), OUT_CUDA)):
        src, names = generate(D)
        if args.check:
            try:
                with open(path) as f:
                    cur = f.read()
            except FileNotFoundError:
                cur = None
            if cur != src:
                print(f"STALE: {os.path.relpath(path, HERE)} (run python3 bench/topk/gen_topk.py)")
                status = 1
            else:
                print(f"ok: {os.path.relpath(path, HERE)} ({len(names)} kernels)")
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(src)
            print(f"wrote {os.path.relpath(path, HERE)} ({len(names)} kernels)")
    sys.exit(status)


if __name__ == "__main__":
    main()
