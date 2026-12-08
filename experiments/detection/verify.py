"""Recompute the native change-detection comparisons conditional on each fitted detector."""
import csv
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / 'data'
FIELDS = ('tp', 'fp', 'fn', 'owned', 'boundary_matched_pred', 'boundary_total_pred',
          'boundary_matched_gt', 'boundary_total_gt', 'bytes', 'wire_pixels', 'budget')


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def f1(counts):
    tp, fp, fn = np.moveaxis(counts[..., :3], -1, 0)
    return ratio(2 * tp, 2 * tp + fp + fn)


def verify_run(run, spec, rows):
    methods = list(spec['estimates'])
    groups = sorted({int(r['unit']) for r in rows})
    group_index = {g: i for i, g in enumerate(groups)}
    panel = {(int(r['unit']), r['method']): r for r in rows}
    if (len(panel) != len(rows) or len(groups) != spec['units'] or
            set(panel) != {(g, m) for g in groups for m in methods}):
        raise ValueError(f'Incomplete matched spatial units in {run}')
    pool = np.zeros((len(groups), len(methods), len(FIELDS)), dtype=np.int64)
    scenes = 0
    strata = {}
    for unit in groups:
        matched = [panel[unit, m] for m in methods]
        if len({(r['stratum'], r['n_scenes'], r['owned'], r['budget'], r['wire_pixels'], int(r['tp']) + int(r['fn'])) for r in matched}) != 1:
            raise ValueError(f'Budget, label mask or population differs for {run}/{unit}')
        scenes += int(matched[0]['n_scenes'])
        strata.setdefault(matched[0]['stratum'], []).append(group_index[unit])
        for j, row in enumerate(matched):
            counts = np.array([int(row[k]) for k in FIELDS])
            if counts.min() < 0 or counts[8] > counts[10] or counts[:3].sum() > counts[3]:
                raise ValueError(f'Invalid wire length or pixel counts for {run}/{unit}')
            pool[group_index[unit], j] = counts
    if scenes != spec['scenes']:
        raise ValueError(f'Number of source scenes differs for {run}')
    totals = pool.sum(axis=0)
    scores = f1(totals)
    edge_precision = ratio(totals[:, 4], totals[:, 5])
    edge_recall = ratio(totals[:, 6], totals[:, 7])
    boundary = ratio(2 * edge_precision * edge_recall, edge_precision + edge_recall)
    bpp = ratio(8 * totals[:, 8], totals[:, 9])
    for j, method in enumerate(methods):
        expected = spec['estimates'][method]
        np.testing.assert_allclose([scores[j], boundary[j], bpp[j]],
                                   [expected['f1'], expected['bf1'], expected['measured_bpp']], atol=1e-12, rtol=0)
    plan = spec['bootstrap']
    rng = np.random.default_rng(plan['seed'])
    n = plan['resamples']
    draws = np.empty((n, len(groups)), dtype=np.int16)
    for indices in strata.values():
        k = len(indices)
        draws[:, indices] = rng.multinomial(k, np.full(k, 1 / k), size=n)
    weighted = (draws.astype(float) @ pool[:, :, :3].reshape(len(groups), -1)).reshape(n, len(methods), 3)
    sampled_scores = f1(weighted)
    j = methods.index(spec['candidate'])
    for method, effect in spec['contrasts'].items():
        k = methods.index(method)
        bounds = np.quantile(sampled_scores[:, j] - sampled_scores[:, k], [.025, .975])
        np.testing.assert_allclose([scores[j] - scores[k], *bounds], [effect['delta'], *effect['ci95']], atol=1e-12, rtol=0)
    print(f"{run:23} {scenes:4} cases  micro-F1 = {100*scores[j]:.2f}%  "
          f"difference against {spec['reference']} = {100*(scores[j]-scores[methods.index(spec['reference'])]):+.3f} pp")


if __name__ == '__main__':
    expected = json.loads((DATA / 'expected.json').read_bytes())
    if {p.stem for p in DATA.glob('*.csv')} != set(expected):
        raise ValueError('Detector runs differ from the manifest.')
    for name, settings in expected.items():
        with (DATA / (name + '.csv')).open(encoding='utf-8', newline='') as stream:
            verify_run(name, settings, list(csv.DictReader(stream)))
