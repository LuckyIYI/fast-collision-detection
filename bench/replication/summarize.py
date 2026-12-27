"""Validate and aggregate complete, repeated Suite v3 Metal or CUDA JSON logs."""
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

SCENES = {
    '8K Two-Layer Shear', '8K Folding Impact', '8K Single-Layer Fold', '8K Rotated Crossing',
    '32K Two-Layer Shear', '32K Single-Layer Fold', '8K Tight Twist', '8K Fast Flick',
    'Coarse X-Crossing', '10K Unstructured Fold', '12K Irregular Sleeve',
    'Coarse-on-Fine Contact', '8K Approaching Impact',
}
EXACT = 'bvh8 (exact, s=1)'
MODES = (EXACT, 'bvh8 (amort, s=2)', 'st-knn (hash s=1)', 'st-knn (hash s=2)',
         'st-knn (fast, s=6)', 'meshlet-knn (s=6)', 'meshlet-knn (s=6, high)', 'grid-hash (exact)')
RECALL = ['vt_crit', 'ee_crit', 'vt_top4', 'ee_top4']


def index(rows, name, expected):
    table = {row[name]: row for row in rows}
    if len(table) != len(rows) or set(table) != set(expected):
        raise ValueError(f'Incomplete, unexpected or duplicate {name}')
    return table


def validate(run):
    scenes = index(run['scenes'], 'name', SCENES)
    summaries = index(run['summary'], 'backend', MODES)
    results = [index(s['results'], 'backend', MODES) for s in scenes.values()]
    for mode in MODES:
        rows = [r[mode] for r in results]
        summary = summaries[mode]
        for row in rows:
            if not (row['invalid'] == 0 and 0 <= row['bloat'] <= 2.5 and row['gpu_ms'] >= 0
                    and math.isfinite(row['gpu_ms']) and all(0 <= row[k] <= 100 for k in RECALL)):
                raise ValueError(f'Invalid scene measurement for {mode}')
        if summary['status'] != 'PASS' or summary['invalid'] or not summary['sum_gpu_ms'] > 0:
            raise ValueError(f'Unexpected summary for {mode}')
        # CUDA serializes scene rows and summary independently to four decimal places.
        if not abs(sum(r['gpu_ms'] for r in rows)-summary['sum_gpu_ms']) <= (len(rows)+1)*5.01e-5:
            raise ValueError(f'Inconsistent GPU sum for {mode}')
        for key in RECALL + ['bloat']:
            if not abs(mean(r[key] for r in rows) - summary['avg_'+key]) <= 1.01e-4:
                raise ValueError(f'Inconsistent {key} for {mode}')
    return summaries


def report(folder):
    runs = []
    for path in sorted(folder.glob('*.json')):
        run = json.loads(path.read_text())
        try:
            runs.append((run['device'], validate(run)))
        except (KeyError, ValueError) as e:
            raise ValueError(f'{path} failed validation') from e
    if len(runs) < 3 or len({device for device, _ in runs}) != 1:
        raise ValueError(f'{folder} needs at least three complete runs on the same device')
    print(f'## {runs[0][0]} ({len(runs)} runs)\n')
    print('| Configuration | Sum GPU ms | Min–max | BVH8 / time | VT crit % | EE crit % | VT Top-4 % | EE Top-4 % |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for mode in MODES:
        times = [r[mode]['sum_gpu_ms'] for _, r in runs]
        ratios = [r[EXACT]['sum_gpu_ms']/r[mode]['sum_gpu_ms'] for _, r in runs]
        recall = ' | '.join(f'{mean(r[mode]["avg_"+key] for _, r in runs):.4f}' for key in RECALL)
        print(f'| {mode} | {median(times):.3f} | {min(times):.3f}–{max(times):.3f} '
              f'| {median(ratios):.2f}× | {recall} |')


if __name__ == '__main__':
    root = Path(__file__).with_name('results')
    folders = list(map(Path, sys.argv[1:])) or [root/'m5', root/'rtx', root/'m4pro', root/'m2max', root/'m5pro', root/'rtx5090', root/'rtx5090-laptop', root/'h20', root/'rtx3090', root/'v100', root/'m3', root/'t4', root/'h100', root/'h200']
    for i, folder in enumerate(folders):
        if i:
            print()
        report(folder)
