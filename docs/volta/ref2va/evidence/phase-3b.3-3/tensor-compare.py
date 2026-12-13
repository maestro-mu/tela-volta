import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

work = Path(sys.argv[1])
scope = sys.argv[2]


def read(path):
    data = path.read_bytes()
    count = struct.unpack_from('<Q', data)[0]
    header = json.loads(data[8:8 + count])
    tensors = {}
    values = {}
    for name, spec in header.items():
        if name == '__metadata__':
            continue
        first, last = spec['data_offsets']
        payload = data[8 + count + first:8 + count + last]
        dtype = {'F32': '<f4', 'F64': '<f8', 'F16': '<f2', 'I32': '<i4', 'I64': '<i8', 'U8': 'u1'}[spec['dtype']]
        array = np.frombuffer(payload, dtype=dtype).reshape(spec['shape'])
        finite = bool(np.isfinite(array).all())
        if not finite:
            raise RuntimeError('nonfinite tensor: ' + str(path) + ':' + name)
        tensors[name] = {'dtype': spec['dtype'], 'shape': spec['shape'], 'bytes': len(payload),
                         'sha256': hashlib.sha256(payload).hexdigest(), 'finite': finite}
        values[name] = array
    return {'path': str(path), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'tensors': tensors}, values


def pair(a, b):
    left, _ = read(a)
    right, _ = read(b)
    exact = left['sha256'] == right['sha256']
    if not exact:
        raise RuntimeError('file bytes differ: ' + str(a) + ' vs ' + str(b))
    return {'a': left, 'b': right, 'file_bit_exact': exact}


def trace_names(steps):
    return {name + '.safetensors' for name in
            ['attention-scales', 'audio', 'block-samples', 'embed-values', 'head-inputs', 'head-values',
             'reference', 'refined', 'video'] +
            [kind + '-' + str(step) for kind in ['prediction', 'latent'] for step in range(steps)]}


if scope == 'full':
    first = work / 'reference-native-1/result'
    second = work / 'reference-native-2/result'
    names = sorted(p.name for p in first.glob('*.safetensors'))
    if set(names) != trace_names(8) or names != sorted(p.name for p in second.glob('*.safetensors')):
        raise RuntimeError('full trace file set mismatch')
    result = {'repeat': {name: pair(first / name, second / name) for name in names}}
    one = work / 'full-one/result'
    result['one_vs_eight_step0'] = {name: pair(one / name, first / name) for name in
                                  ['prediction-0.safetensors', 'latent-0.safetensors', 'refined.safetensors',
                                   'embed-values.safetensors', 'reference.safetensors']}
    result['one_vs_eight_trace_prefix'] = {}
    for name in ['head-inputs.safetensors', 'head-values.safetensors', 'block-samples.safetensors', 'attention-scales.safetensors']:
        a, av = read(one / name)
        b, bv = read(first / name)
        exact = all(av[key].tobytes() == bv[key][:1].tobytes() for key in av)
        if not exact:
            raise RuntimeError('one/eight step0 trace mismatch: ' + name)
        result['one_vs_eight_trace_prefix'][name] = {'a': a, 'b': b, 'step0_bit_exact': exact}
    manifest = json.loads((work / 'fixture/fixture-manifest.json').read_text())
    result['frozen_fixture_files'] = []
    for path, spec in list(manifest['files'].items()) + [(spec['path'], spec) for spec in
            [*manifest['packed_requests'].values(), manifest['t2va_refiner_probe']]]:
        actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if actual != spec['sha256']:
            raise RuntimeError('frozen fixture file changed: ' + path)
        result['frozen_fixture_files'].append({'path': path, 'sha256': actual, 'matches_manifest': True})
    expected = manifest['packed_requests']['full']['tensors']['cond_video']['sha256']
    reference, _ = read(first / 'reference.safetensors')
    result['reference_matches_packed_input'] = reference['tensors']['rows']['sha256'] == expected
    if not result['reference_matches_packed_input']:
        raise RuntimeError('device reference conditioning changed')
elif scope == 't2va':
    old = Path('/home/mune/tela-phase3b3-2/candidate-latents')
    result = {name: pair(old / (name + '.safetensors'), work / 't2va-latents' / (name + '.safetensors'))
              for name in ['video', 'audio']}
elif scope == 'verifier':
    result = {}
    for mode in ['one', 'eight']:
        a = work / ('short-final-' + mode) / 'result'
        b = work / ('byte-check-' + mode) / 'result'
        names = sorted(p.name for p in a.glob('*.safetensors'))
        if set(names) != trace_names(1 if mode == 'one' else 8) or names != sorted(p.name for p in b.glob('*.safetensors')):
            raise RuntimeError('verifier trace file set mismatch')
        result[mode] = {name: pair(a / name, b / name) for name in names}
    for name in ['video', 'audio']:
        result['retry_' + name] = pair(work / 'byte-check-lifecycle/result' / (name + '.safetensors'),
                                      work / 'byte-check-lifecycle/retry' / (name + '.safetensors'))
else:
    raise ValueError('unknown comparison scope')
result['all_bit_exact'] = True
(work / 'logs' / (scope + '-tensor-comparison.json')).write_text(json.dumps(result, indent=2) + '\n')
print(scope + ': all compared file/tensor bytes identical; all saved tensor values finite')
