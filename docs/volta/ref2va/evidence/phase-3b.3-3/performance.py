import json
from pathlib import Path
import re
import sys

logs = Path(sys.argv[1])
result = {'measurement_commit': '007e7ed', 'units': {'time': 'seconds except trace fields ending in _ms',
          'memory_and_io': 'MiB, including profiler fields ending in _mb'},
          'ref2va_rows': {'text': 180, 'reference': 60, 'video': 30240, 'audio': 470, 'total': 30950,
                          'max_timesteps': 3},
          't2va_rows': {'text': 91, 'reference': 0, 'video': 30240, 'audio': 470, 'total': 30801},
          'row_delta': {'text': 89, 'reference': 60, 'total': 149},
          'ref2va_actual_unique_timesteps_per_step': [2, 3, 3, 3, 3, 3, 3, 3],
          'timestep_count_evidence': 'fixture-pack.log; shared assign_modulation, endpoint sigma0 is not an executed step',
          'ref2va_storage_bytes': {'scratch': 7564058112, 'arena': 732975884, 'weights': 20207000320,
                                  'initial_weight_payload_upload': 20206999648},
          'transfer_scope': 'DiT weight payload only; 50/50 resident, per-step weight streaming0. Does not count input, modulation or sampler noise uploads.',
          'comparison_limit': 'Ref2VA starts from fixed Request, excluding fixture Encoder time; ordinary T2VA includes text Encoder. No causal token-only speed comparison.'}
ref_log = (logs / 'ref2va-repeat2.log').read_text()
ref_stages = re.findall(r'fixed_request_dit_process_s=\s+([\d.]+) decode_process_s=\s+([\d.]+) fixed_request_total_s=\s+([\d.]+)', ref_log)
cli_log = (logs / 't2va-repeat2.log').read_text()
cli_stages = re.findall(r'clip i=1/1 guide=none out=(\S+) hit=(\d+) encode_ms=([\d.]+) sample_ms=([\d.]+) decode_ms=([\d.]+) s=([\d.]+)', cli_log)
if len(ref_stages) != 2 or len(cli_stages) != 2:
    raise RuntimeError('two complete stage records required for each workload')
for name, stages in [('ref2va', ref_stages), ('t2va', cli_stages)]:
    memory = json.loads((logs / (name + '-memory.json')).read_text())
    prewarm = json.loads((logs / (name + '-prewarm.json')).read_text())
    if not memory['passed'] or len(memory['runs']) != 2 or len(prewarm) != 2:
        raise RuntimeError('profile gate did not pass twice')
    runs = []
    for index, (run, stage, cache) in enumerate(zip(memory['runs'], stages, prewarm), 1):
        residency = json.loads(cache['fincore'])['fincore']
        if len(residency) != 4 or any(int(row['res']) < int(row['size']) for row in residency):
            raise RuntimeError('incomplete prewarm residency')
        entry = dict(run)
        entry['all_four_models_fully_resident_before_run'] = True
        entry['prewarm_s_excluded_from_wall'] = cache['seconds']
        if name == 'ref2va':
            entry['stages'] = dict(zip(['fixed_request_dit_process_s', 'native_decode_process_s', 'wrapper_interval_s'], map(float, stage)))
        else:
            output, hit, encode, sample, decode, interval = stage
            entry['stages'] = {'actual_output': output, 'prompt_cache_hit': bool(int(hit)), 'encode_s': float(encode) / 1000,
                               'dit_sample_s': float(sample) / 1000, 'decode_s': float(decode) / 1000, 'cli_interval_s': float(interval)}
        runs.append(entry)
    result[name] = {'command': memory['command'], 'ram_cap': memory['ram_cap'], 'runs': runs}
steps = []
for line in ref_log.splitlines():
    if line.startswith('step='):
        steps.append({key: float(value) if '.' in value or 'e' in value.lower() else int(value)
                      for key, value in re.findall(r'(\w+)=([-+\d.eE]+)', line)})
if len(steps) != 16 or any(step[key] != 0 for step in steps for key in
                         ['linear_status', 'attention_status', 'epilogue_status', 'warnings']):
    raise RuntimeError('normal full-model trace/status gate failed')
result['ref2va']['step_trace'] = [steps[:8], steps[8:]]
result['ref2va']['trace_interval_mean_ms'] = [{key: sum(step[key] for step in run) / 8 for key in
    ['embed_ms', 'blocks_ms', 'attention_ms', 'qkv_out_ms', 'mlp_ms', 'head_ms', 'sampler_ms', 'wall_ms']}
    for run in [steps[:8], steps[8:]]]
result['trace_interval_note'] = 'Attention includes status aggregation; QKV/out includes residual Gate; MLP includes norm, A16 preparation and residual. Not pure GEMM timings. wall_ms is host steady-clock wall, not a CUDA Event interval.'
(logs / 'performance.json').write_text(json.dumps(result, indent=2) + '\n')
print('two profiles, prewarm identities, stage intervals and 16 Ref2VA step statuses verified')
