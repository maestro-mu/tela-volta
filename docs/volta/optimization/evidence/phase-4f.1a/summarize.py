"""Recompute tables and conditional estimates from archived runs. No CUDA."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles
import sys

from oracle import SHAPES, fixture

STAGES = "weight activation gemm low_rank output total".split()


def read(name):
    return json.loads(Path(name + '.json').read_text())


def key(r):
    n, k = SHAPES[r['name']]
    assert (n, k) == (r['n'], r['k']) and r['m'] in (2278, 4096)
    return r['name'], r['m'], r['bits']


def validate(check_inputs):
    cpu, small, first, audit = map(read, ('cpu', 'small', 'first', 'audit'))
    assert cpu['bytes_tested'] == 256 and min(cpu['negative_controls_rel_l2'].values()) > .001
    assert len(small['rejected']) == 30 and all(small['rejected'].values())
    assert len(small['success']) == 14
    assert [key(r) for r in first] == [('qkv', 4096, 8), ('qkv', 4096, 4)]
    for r in list(small['success'].values()) + first:
        assert r['graph_bit_exact'] and r['relative_l2'] < .001 and r['status'] == 0
    assert not audit['resources']['hot_spill_count'] and audit['resources']['total_entries'] == 20
    assert not audit['missing_sgemm'] and len(audit['corrections']) == 16
    assert all(not v['stl'] and not v['ldl'] for v in audit['sass'].values())
    assert len(audit['products']) == 16
    assert all(audit['sass'][r['symbol']]['hmma'] for r in audit['products'])
    for tool in ('memcheck', 'initcheck', 'synccheck', 'racecheck'):
        log = Path(tool + '.log').read_text()
        assert 'exit 0\n' in log and ('0 hazards displayed (0 errors, 0 warnings)' if tool == 'racecheck'
                                      else 'ERROR SUMMARY: 0 errors') in log
    all_rows = read('exhaustive')
    exact = {key(r): r for r in all_rows}
    runs = read('bench')
    assert len(all_rows) == len(exact) == 16 and len(runs) == 32
    for name, (n, k) in SHAPES.items():
        for m in (4096, 2278):
            assert [r['bits'] for r in runs if key(r)[:2] == (name, m)] == [8, 4, 4, 8]
            if check_inputs:
                for bits, tensors in zip((4, 8), fixture(m, n, k)):
                    digest = hashlib.sha256()
                    for part in tensors:
                        if part is not None:
                            digest.update(part)
                    assert digest.hexdigest() == exact[name, m, bits]['input_sha256']
    for r in runs:
        ref = exact[key(r)]
        assert ref['count'] == r['m'] * r['n'] and ref['status'] == r['status'] == 0
        assert r['count'] == (630 if r['n'] == 5376 else 639)
        assert r['graph_bit_exact'] and len(r['ms']) == 15
        assert max(r['relative_l2'], ref['relative_l2']) < .001
        assert ref['max_row_relative_l2'] < .001 and ref['min_row_cosine'] >= .99999 and ref['max_abs'] <= .01
        assert max(r['max_bound_fraction'], ref['max_bound_fraction']) <= 1
        for row in r['ms']:
            assert len(row) == 6 and min(row) >= 0 and row[-1] > 0 and abs(sum(row[:-1])-row[-1]) < .0001
            assert (row[3] > 0) == (r['bits'] == 4)
    return runs, exact


def summarize(check_inputs):
    runs, exact = validate(check_inputs)
    totals, records = {}, []
    for case, ref in exact.items():
        name, m, bits = case
        n, k = SHAPES[name]
        pair = [r for r in runs if key(r) == case]
        mem = pair[0]['memory']
        payload = n*k + n*4 if bits == 8 else n*k//2 + 2*(n*k//256 + k + 32*(n+k))
        assert payload == mem['payload'] == mem['aligned']
        for r in pair:
            assert all(mem[t] == r['memory'][t] for t in ('payload', 'aligned', 'scratch', 'io'))
            assert r['memory']['allocation_delta'] > r['memory']['resident_delta'] > 0
        samples = pair[0]['ms'] + pair[1]['ms']
        stages = dict(zip(STAGES, map(median, zip(*samples))))
        p = quantiles([row[-1] for row in samples], n=10, method='inclusive')
        totals[case] = stages
        records.append(dict(name=name, m=m, n=n, k=k, bits=bits, **stages, p10=p[0], p90=p[-1],
                            tflops=2*m*n*k/1e9/stages['gemm'], rel_l2=ref['relative_l2'],
                            max_abs=ref['max_abs'], **{x: mem[x]/2**20 for x in mem if x != 'warm_delta'}))
    with Path('summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator='\n')
        writer.writeheader()
        for r in records:
            writer.writerow({k: format(v, '.9g') if isinstance(v, float) else v for k, v in r.items()})
    model = {}
    for bits in (8, 4):
        seconds = {}
        for t in STAGES:
            seconds[t] = 0.
            for name in SHAPES:
                a, b = totals[name, 4096, bits], totals[name, 2278, bits]
                cost = 7*a[t] + b[t]
                if name in ('qkv', 'out') and t in ('weight', 'total'):
                    cost -= 6*a['weight'] + b['weight']
                seconds[t] += 400 * cost / 1000
        payload = 50 * sum(r['payload'] * 2**20 for r in records if r['bits'] == bits and r['m'] == 4096)
        model[str(bits)] = dict(seconds=seconds, payload_bytes=int(payload),
                                compared=sum(r['count'] for r in exact.values() if r['bits'] == bits))
    diff = model['4']['seconds']['total'] - model['8']['seconds']['total']
    saved = model['8']['payload_bytes'] - model['4']['payload_bytes']
    assert saved == 9194035200
    model['estimate'] = dict(delta_seconds=diff, dense_seconds=435.748+diff, dense_percent=100*diff/435.748,
                             payload_saved_gib=saved/2**30, process_saved_gib=(27494-23582)/1024)
    return model


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    print(json.dumps(summarize('--inputs' in sys.argv), indent=2, allow_nan=False))
