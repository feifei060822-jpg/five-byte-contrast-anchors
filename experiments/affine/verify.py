"""Recompute the randomized affine and native-stratum results from paired scene records."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / 'data'
PROTOCOL = json.loads((DATA / 'protocol.json').read_bytes())
EXPECTED = json.loads((DATA / 'expected.json').read_bytes())
BANDS = ('near_zero', 'small', 'near_limit')


def load_rows(name):
    with gzip.open(DATA / name, 'rt', encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def weights(units, cohort, rng, n):
    strata = {}
    for i, unit in enumerate(units):
        department = unit.split('|')[0] if cohort == 'FOTBCD' else 'all'
        strata.setdefault(department, []).append(i)
    draws = np.empty((n, len(units)), dtype=np.int16)
    for indices in strata.values():
        size = len(indices)
        draws[:, indices] = rng.multinomial(size, np.full(size, 1 / size), n)
    return draws.astype(float)


def batches():
    total = PROTOCOL['resamples']
    return (min(500, total - start) for start in range(0, total, 500))


def check(value, reference):
    np.testing.assert_allclose(value, reference, atol=1e-11, rtol=0)


def controlled():
    rows = load_rows('randomized_cases.csv.gz')
    panel = {(r['cohort'], r['scene'], r['map_id']): r for r in rows}
    expected_cells = {(c, s['scene'], m['id']) for c, scenes in PROTOCOL['selection'].items()
                      for s in scenes for m in PROTOCOL['maps']}
    if len(rows) != len(panel) or panel.keys() != expected_cells:
        raise ValueError('The randomized image × field panel is incomplete or contains duplicates.')
    rng = np.random.default_rng(PROTOCOL['bootstrap_seed'])
    summaries = {(s['cohort'], s['band']): s for s in EXPECTED['random']}
    per_map = {(r['cohort'], r['map_id']): r for r in EXPECTED['per_map']}
    for cohort, samples in PROTOCOL['selection'].items():
        units = [s['group'] for s in samples]
        side = 512 if cohort == 'FOTBCD' else 1024
        cap = int(PROTOCOL['geometry']['caps'][cohort] * side**2 / 8)
        for scene in samples:
            cells = [panel[cohort, scene['scene'], m['id']] for m in PROTOCOL['maps']]
            allocations = {(r['sha_anchor'], r['sha_ecc'], int(r['bytes_anchor']), int(r['bytes_ecc'])) for r in cells}
            if len(allocations) != 1 or max(next(iter(allocations))[2:]) > cap or any(r['group'] != scene['group'] for r in cells):
                raise ValueError(f'Inconsistent paired packets or geographic unit for {cohort}/{scene["scene"]}')
        for band in BANDS:
            maps = [m for m in PROTOCOL['maps'] if m['band'] == band]
            expected = summaries[cohort, band]
            metrics = {key: np.array([[float(panel[cohort, s['scene'], m['id']][key]) for m in maps] for s in samples])
                       for key in expected['mean']}
            for key, values in metrics.items():
                check(values.mean(), expected['mean'][key])
                if key in expected['p90']:
                    check(np.quantile(values, .90), expected['p90'][key])
            delta = metrics['anchor'] - metrics['ecc']
            delta_off = metrics['anchor'] - metrics['off']
            for j, m in enumerate(maps):
                estimate = per_map[cohort, m['id']]
                check([metrics['anchor'][:, j].mean(), metrics['ecc'][:, j].mean(), delta[:, j].mean()],
                      [estimate['anchor'], estimate['ecc'], estimate['delta']])
            check([delta.mean(), delta_off.mean(), np.sum(delta > 1e-6), metrics['trigger'].sum(), metrics['accepted'].sum()],
                  [expected['delta'], expected['delta_off'], expected['worse'], expected['trigger'], expected['accepted']])
            draws, draws_off = [], []
            for n in batches():
                image_weights = weights(units, cohort, rng, n)
                field_weights = rng.multinomial(len(maps), np.full(len(maps), 1 / len(maps)), n)
                for dist, values in ((draws, delta), (draws_off, delta_off)):
                    dist.extend(((image_weights @ values) * field_weights).sum(axis=1) / delta.size)
            check(np.quantile(draws, [.025, .975]), expected['ci'])
            check(np.quantile(draws_off, [.025, .975]), expected['ci_off'])
            print(f'{cohort:13} {band:10}  anchors - full-preview ECC = {delta.mean():+.3f} px')
    return len(rows)


def native():
    records = load_rows('native_strata_cases.csv.gz')
    if len({(r['cohort'], r['scene']) for r in records}) != len(records):
        raise ValueError('Duplicate native image identifiers.')
    rng = np.random.default_rng(PROTOCOL['bootstrap_seed'])
    strata = {(s['cohort'], s['large'], s['high']): s for s in EXPECTED['native']}
    for cohort in PROTOCOL['native']['cohorts']:
        rows = [r for r in records if r['cohort'] == cohort]
        totals = EXPECTED['native_totals'][cohort]
        check([len(rows), sum(r['share'] == '' for r in rows)], [totals['eligible'], totals['undefined']])
        units = sorted({r['group'] for r in rows})
        position = {u: i for i, u in enumerate(units)}
        cells = [(large, high) for large in (False, True) for high in (False, True)]
        counts = np.zeros((len(units), len(cells)))
        diffs = np.zeros_like(counts)
        for row in rows:
            if row['share']:
                j = cells.index((float(row['initial']) >= 2, float(row['share']) >= .5))
                i = position[row['group']]
                counts[i, j] += 1
                diffs[i, j] += float(row['on']) - float(row['off'])
        draws = []
        for size in batches():
            w = weights(units, cohort, rng, size)
            support = w @ counts
            draws.append(np.divide(w @ diffs, support, out=np.full_like(support, np.nan), where=support > 0))
        draws = np.concatenate(draws)
        for j, (large, high) in enumerate(cells):
            expected = strata[cohort, large, high]
            n, groups = counts[:, j].sum(), (counts[:, j] > 0).sum()
            check([n, groups], [expected['n'], expected['units']])
            if n:
                check(diffs[:, j].sum() / n, expected['delta'])
            if groups >= 5:
                check(np.nanquantile(draws[:, j], [.025, .975]), expected['ci'])
            elif expected['ci'] is not None:
                raise ValueError('A sparse stratum has an unexpected interval.')
    return len(records)


if __name__ == '__main__':
    if hashlib.sha256((DATA / 'protocol.json').read_bytes()).hexdigest() != EXPECTED['lock']:
        raise ValueError('The protocol differs from the recorded lock.')
    print(f'Checked {controlled()} randomized image-field cells and {native()} native image pairs.')
