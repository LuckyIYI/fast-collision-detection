"""Check the shape and scale tables against their committed raw results.

Run from any directory with Python 3.9+. No GPU, TeX or plotting dependencies.
"""
import csv
import json
from pathlib import Path
import re

PAPER = Path(__file__).resolve().parent
BENCH = PAPER.parent / 'bench'


def table(tex, label, columns):
    body = tex.split(r'\label{tab:' + label + '}', 1)[1].split(r'\end{tabular}', 1)[0]
    rows = {}
    for line in body.splitlines():
        if not line.strip().endswith(r'\\') or r'\textbf' in line:
            continue
        name, *values = [s.strip() for s in line.strip()[:-2].split('&')]
        if not name:
            continue
        if name in rows or len(values) != columns:
            raise ValueError(f'{label}: malformed or repeated row {line}')
        rows[name] = values
    return rows


def shapes(tex):
    rows = table(tex, 'vbd-shapes', 8)
    log = BENCH / 'closed_loop/results/a10_shapes.jsonl'
    data = [json.loads(line) for line in log.read_text().splitlines()]
    methods = [('Newton (native)', 'newton', None, [None]),
               ('BVH8 exact', 'bvh8', '1b3d1d3', [4, 8, 16]),
               (r'\STNCHash{}', 'st-knn', 'b07354e', [4, 8]),
               (r'\STNCMeshlet{}, high recall', 'meshlet-high', 'b07354e', [4, 8])]
    for label, arm, revision, sizes in methods:
        for k in sizes:
            if arm == 'meshlet-high' and k == 8:
                revision = '5d8340f'  # rerun after the duplicate vertex-triangle pair fix
            name = f'{label} ({k})' if k else label
            expected = []
            for scene, frames, ratio in [('crumple', 120, 1.2), ('twist', 800, .6)]:
                for mesh in ('right', 'equilateral', 'graded', 'sliver'):
                    trials = [r for r in data if r['arm'] == arm and r['top_k'] == k
                              and r['detectors'] == revision and r.get('frames') == frames
                              and r['scene'] == scene and r['mesh'] == mesh
                              and r['one_ring_filter'] == (True if k else None)
                              and abs(r['radius']/r['mean_edge'] - ratio) < .001]
                    n = 1 if not k else 8 if scene == 'crumple' else 2
                    # The original A10 Newton sliver trial had a non-zero capacity counter.
                    drops = sum(r['dropped_contacts'] for r in trials)
                    known = arm == 'newton' and scene == 'crumple' and mesh == 'sliver'
                    if len(trials) != n or drops != (7877 if known else 0):
                        raise ValueError(f'Unexpected trials for {name}, {scene}, {mesh}')
                    peak = max(r['worst'] for r in trials)
                    hits = sum(r['worst'] > 0 for r in trials)
                    expected.append(str(peak) if scene == 'twist' else
                                    f'{hits} / {n}' + (f' ({peak})' if peak else ''))
            if rows.pop(name, None) != expected:
                raise ValueError(f'Wrong shape results for {name}. Expected {expected}')
    if rows:
        raise ValueError(f'Unchecked rows {list(rows)}')


def sliver_capacity():
    log = BENCH / 'closed_loop/results/sliver_capacity_rtx.jsonl'
    runs = [json.loads(line) for line in log.read_text().splitlines()]
    if len(runs) != 9:
        raise ValueError('Expected nine native Newton sliver trials')
    for capacity in (128, 256, 512):
        trials = [r for r in runs if r['tag'] == f'rows{capacity}']
        if len(trials) != 3:
            raise ValueError(f'Expected three sliver trials at {capacity} slots')
        for r in trials:
            counts = r['penetrations']
            first = next((i for i, c in enumerate(counts) if i and c), None)
            if (r['arm'] != 'newton' or r['scene'] != 'crumple' or r['mesh'] != 'sliver'
                    or r.get('rows', capacity) != capacity or r['n'] != 180 or r['size'] != 1.25
                    or abs(r['radius']/r['mean_edge'] - 1.2) > .001 or r['per_iteration']
                    or len(counts) != 120 or r['frames'] != len(counts) or counts[0] != 1
                    or r['worst'] != max(counts) or r['final'] != counts[-1]
                    or r['penetrating_frames'] != sum(c > 0 for c in counts)
                    or first != (22 if capacity == 128 else None)
                    or (r['dropped_contacts'] > 0) != (capacity < 512)):
                raise ValueError(f'Inconsistent sliver result at {capacity} slots')


def scale(tex):
    rows = table(tex, 'scale', 12)
    names = {'bvh8': 'BVH8', 'st-knn': r'\STNCHash{}',
             'meshlet-knn': r'\STNCMeshlet{}', 'grid-hash': 'Grid hash'}
    for offset, gpu in [(0, 'rtx3090'), (6, 'v100')]:
        log = (BENCH / f'scale_sweep/results/{gpu}.md').read_text()
        data = {}
        for family in ('shear', 'shuffled'):
            block = log.split(f'### Summary — {family}: GPU ms/step', 1)[1]
            block = re.split(r'\n##+ ', block, maxsplit=1)[0]
            values = {}
            for line in block.splitlines():
                if not line.startswith('| '):
                    continue
                fields = [x.strip() for x in line.strip('|').split('|')]
                if fields[0] == 'Backend':
                    continue
                backend, config = fields[0][:-1].split(' (')
                key = names[backend] + r' \code{' + config + '}'
                if key in values:
                    raise ValueError(f'Duplicate {key} in {gpu}/{family}')
                values[key] = list(map(float, fields[1:6]))
            if values.keys() != rows.keys() or len(values) != 8:
                raise ValueError(f'Unexpected configurations in {gpu}/{family}')
            data[family] = values
        remap_hdr = '## Shuffled `st-knn` with the Morton re-index'
        if remap_hdr in log:
            rblock = re.split(r'\n##+ ', log.split(remap_hdr, 1)[1], maxsplit=1)[0]
            for line in rblock.splitlines():
                if not line.startswith('| '):
                    continue
                fields = [x.strip() for x in line.strip('|').split('|')]
                if fields[0] == 'Backend':
                    continue
                backend, config = fields[0][:-1].split(' (')
                key = names[backend] + r' \code{' + config + '}'
                data['shuffled'][key] = list(map(float, fields[1:6]))
        for name, cells in rows.items():
            vals = cells[offset:offset+6]
            small, _, medium, large, largest = data['shear'][name]
            if list(map(float, vals[:4])) != [small, medium, large, largest]:
                raise ValueError(f'{gpu} timings differ for {name}')
            # A ratio has two rounded inputs (three decimals) and a rounded
            # output (two decimals). Their possible intervals must overlap.
            for field, a, b in [(vals[4], largest, large),
                                (vals[5], data['shuffled'][name][-1], largest)]:
                ratio = float(re.fullmatch(r'([0-9.]+)\$\\times\$', field).group(1))
                if (ratio+.005 < (a-.0005)/(b+.0005) or ratio-.005 > (a+.0005)/(b-.0005)):
                    raise ValueError(f'{gpu} {name} inconsistent ratio {field}')


def directed_vt(tex):
    rows = table(tex, 'directed-vt', 9)
    log = (BENCH / 'directed_vt/results/rtx_pro_6000.md').read_text()
    names = {
        '`general-bvh8` (mega-mesh)': 'General BVH8 (mega-mesh)',
        '`general-meshlet` (mega-mesh)': r'General \STNCMeshlet{} (mega-mesh)',
        '`directed-bvh8`': 'Directed BVH8',
        '`directed-bvh8` + AABB mask': 'Directed BVH8 + AABB mask',
        '`directed-meshlet` (s=6)': r'Directed \STNCMeshlet{} \code{s=6}',
        '`directed-meshlet` (high)': r'Directed \STNCMeshlet{} \code{high}',
        '`directed-meshlet` + AABB mask': r'Directed \STNCMeshlet{} + AABB mask',
    }
    data = {}
    for key, hdr in [
        ('sub', '## Sub-CFL fine-substep contact (~0.06r/step, full s=6 reuse)'),
        ('fast', '## Fast lateral shear (~0.18r/step, frequent CFL resets)'),
    ]:
        block = re.split(r'\n## ', log.split(hdr, 1)[1], maxsplit=1)[0]
        cur = {}
        for line in block.splitlines():
            if not line.startswith('| `'):
                continue
            fields = [x.strip() for x in line.strip('|').split('|')]
            label = names[fields[0]]
            worlds = int(fields[1])
            cur[(label, worlds)] = fields[2:]
        data[key] = cur
    for label, vals in rows.items():
        expected = [
            data['sub'][(label, 1)][0],
            data['sub'][(label, 32)][0],
            data['sub'][(label, 128)][0],
            data['sub'][(label, 1024)][0],
            data['sub'][(label, 1024)][2],
            data['fast'][(label, 128)][0],
            data['fast'][(label, 1024)][0],
            '---' if data['sub'][(label, 32)][3] == '—' else data['sub'][(label, 32)][3].replace('%', r'\%'),
            '---' if data['sub'][(label, 32)][4] == '—' else data['sub'][(label, 32)][4].replace('%', r'\%'),
        ]
        if vals != expected:
            raise ValueError(f'directed-vt mismatch for {label}: got {vals}, expected {expected}')


def directed_vt_scaling(tex):
    path = BENCH / 'directed_vt/results/scaling_rtx_pro_6000.csv'
    rows = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            rows[(r['method'], int(r['worlds']))] = {
                'ms': float(r['batch_ms']),
                'wps': float(r['world_steps_per_s']),
                'vram': float(r['vram_mib']),
                'hits': int(r['last_hits']),
            }
    worlds = [1, 4, 16, 32, 64, 128, 256, 512, 1024]
    fcd_methods = (
        'fcd_directed_meshlet_mask', 'fcd_directed_meshlet',
        'fcd_directed_bvh8', 'fcd_general_bvh8',
    )
    warp_methods = (
        'warp_bvh_per_world', 'warp_bvh_per_world_mask',
        'warp_bvh_packed', 'warp_bvh_packed_mask',
        'warp_hashgrid', 'warp_hashgrid_mask',
    )
    for w in worlds:
        for m in fcd_methods + warp_methods:
            if (m, w) not in rows:
                raise ValueError(f'Missing scaling CSV row ({m}, {w})')
        fcd_hits = {rows[(m, w)]['hits'] for m in fcd_methods}
        warp_hits = {rows[(m, w)]['hits'] for m in warp_methods}
        if len(fcd_hits) != 1:
            raise ValueError(f'FCD hit mismatch at W={w}: {fcd_hits}')
        if len(warp_hits) != 1:
            raise ValueError(f'Warp hit mismatch at W={w}: {warp_hits}')

    block = tex.split('scaling\\_rtx\\_pro\\_6000.csv', 1)[1]
    fcd_m = rows[('fcd_directed_meshlet_mask', 1024)]
    fcd_b = rows[('fcd_directed_bvh8', 1024)]
    pk_m = rows[('warp_bvh_packed_mask', 1024)]
    pk_u = rows[('warp_bvh_packed', 1024)]
    pw_m = rows[('warp_bvh_per_world_mask', 1024)]
    hg_m = rows[('warp_hashgrid_mask', 1024)]
    hg_u = rows[('warp_hashgrid', 1024)]
    peak_w, peak_r = max(
        ((w, rows[('fcd_directed_meshlet_mask', w)]) for w in worlds),
        key=lambda item: item[1]['wps'],
    )
    expected_snippets = [
        f"${pw_m['ms']:.2f}$\\,ms",
        f"${pk_m['ms']:.3f}$\\,ms",
        f"${pk_u['ms']:.3f}$\\,ms",
        f"${hg_m['ms']:.3f}$\\,ms",
        f"${hg_u['ms']:.3f}$\\,ms",
        f"${peak_r['wps']/1e6:.2f}\\text{{M}}$ world-steps/s at $W={peak_w}$ (${peak_r['ms']:.3f}$\\,ms)",
        f"${fcd_m['ms']:.3f}$\\,ms",
        f"${fcd_m['wps']/1e6:.2f}\\text{{M}}$ world-steps/s",
        f"${pk_m['ms']/fcd_m['ms']:.1f}\\times$ faster than packed",
        f"${hg_m['ms']/fcd_m['ms']:.1f}\\times$ faster than",
        f"${pw_m['ms']/fcd_m['ms']:.1f}\\times$ faster than per-world",
        f"${fcd_b['ms']:.3f}$\\,ms",
        f"${pk_u['ms']/fcd_b['ms']:.2f}\\times$ faster than unmasked packed",
    ]
    for snippet in expected_snippets:
        if snippet not in block:
            raise ValueError(f'Missing or stale scaling claim in 06_evaluation.tex: {snippet}')

    top1_path = BENCH / 'directed_vt/results/scaling_rtx_pro_6000_top1.csv'
    t1 = {}
    with top1_path.open() as f:
        for r in csv.DictReader(f):
            t1[(r['method'], int(r['worlds']))] = {
                'ms': float(r['batch_ms']),
                'wps': float(r['world_steps_per_s']),
                'hits': int(r['last_hits']),
            }
    top1_methods = (
        'fcd_directed_bvh8_top1', 'fcd_directed_bvh8_top1_mask',
        'fcd_directed_meshlet_top1', 'fcd_directed_meshlet_top1_mask',
        'warp_bvh_packed', 'warp_bvh_packed_mask',
    )
    for w in worlds:
        hits = {t1[(m, w)]['hits'] for m in top1_methods}
        if len(hits) != 1:
            raise ValueError(f'Top-1 hit mismatch at W={w}: {hits}')
    b1m = t1[('fcd_directed_bvh8_top1_mask', 1024)]
    b1u = t1[('fcd_directed_bvh8_top1', 1024)]
    m1m = t1[('fcd_directed_meshlet_top1_mask', 1024)]
    m1p = t1[('fcd_directed_meshlet_top1_mask', 256)]
    pkm = t1[('warp_bvh_packed_mask', 1024)]
    for snippet in (
        f"${b1m['ms']:.3f}$\\,ms",
        f"${b1m['wps']/1e6:.2f}\\text{{M}}$ world-steps/s",
        f"${pkm['ms']/b1m['ms']:.2f}\\times$ faster than packed Warp Mesh BVH at ${pkm['ms']:.3f}$\\,ms",
        f"${b1u['ms']:.3f}$\\,ms unmasked",
        f"${m1m['ms']:.3f}$\\,ms",
        f"${m1m['wps']/1e6:.2f}\\text{{M}}$ world-steps/s, peaking at ${m1p['wps']/1e6:.2f}\\text{{M}}$ at $W=256$",
    ):
        if snippet not in block:
            raise ValueError(f'Missing or stale Top-1 scaling claim in 06_evaluation.tex: {snippet}')

    top1_32k_path = BENCH / 'directed_vt/results/scaling_rtx_pro_6000_top1_32k.csv'
    t32 = {}
    with top1_32k_path.open() as f:
        for r in csv.DictReader(f):
            t32[(r['method'], int(r['worlds']))] = {
                'ms': float(r['batch_ms']),
                'wps': float(r['world_steps_per_s']),
                'hits': int(r['last_hits']),
            }
    b32 = t32[('fcd_directed_bvh8_top1_mask', 1024)]
    m32 = t32[('fcd_directed_meshlet_top1_mask', 1024)]
    p32 = t32[('warp_bvh_packed_mask', 1024)]
    h32 = t32[('warp_hashgrid_mask', 1024)]
    for snippet in (
        f"${p32['ms']:.3f}$\\,ms masked; ${h32['ms']:.3f}$\\,ms for HashGrid",
        f"${p32['ms']/b32['ms']:.2f}\\times$ for exact \\code{{directed-bvh8}} (${b32['ms']:.3f}$\\,ms, ${b32['wps']/1e3:.1f}\\text{{k}}$ world-steps/s)",
        f"${p32['ms']/m32['ms']:.2f}\\times$ for \\code{{directed-meshlet}} (${m32['ms']:.3f}$\\,ms, ${m32['wps']/1e3:.1f}\\text{{k}}$ world-steps/s; ${h32['ms']/m32['ms']:.1f}\\times$ vs.\\ HashGrid)",
    ):
        if snippet not in block:
            raise ValueError(f'Missing or stale 32K Top-1 scaling claim in 06_evaluation.tex: {snippet}')


if __name__ == '__main__':
    source = (PAPER / 'sections/06_evaluation.tex').read_text()
    shapes(source)
    sliver_capacity()
    scale(source)
    directed_vt(source)
    directed_vt_scaling(source)
    print('Verified 64 shape cells, 9 capacity trials, 64 GPU times, 32 scale ratios, 63 directed-VT cells and 90 scaling rows.')
