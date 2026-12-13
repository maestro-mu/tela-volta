import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

work = Path('/home/mune/tela-phase3b3-3')
logs = work / 'logs'
if json.loads((logs / 'full-status.json').read_text())['state'] != 'completed':
    raise RuntimeError('full measurements must finish before changing the verifier')
measurement = json.loads((logs / 'provenance.json').read_text())
binary = work / 'build-sm70/test_volta_ref2va_request'
saved_binary = work / 'test_volta_ref2va_request-measured'
expected = next(entry['sha256'] for entry in measurement['binaries'] if entry['path'] == str(binary))
if saved_binary.exists():
    raise RuntimeError('measurement binary already preserved; inspect previous attempt before retry')
if hashlib.sha256(binary.read_bytes()).hexdigest() != expected:
    raise RuntimeError('measurement binary identity changed')
shutil.copyfile(binary, saved_binary)
shutil.copyfile(logs / 'provenance.json', logs / 'measurement-provenance.json')
source = work / 'source/native/tests/volta/ref2va_request.cpp'
shutil.copyfile(source, work / 'ref2va_request-measured.cpp')
shutil.copyfile(work / 'ref2va_request-final.cpp', source)
commands = []


def run(name, args):
    start = time.monotonic()
    with (logs / (name + '.log')).open('w') as output:
        result = subprocess.run(list(map(str, args)), stdout=output, stderr=subprocess.STDOUT)
    commands.append({'name': name, 'argv': list(map(str, args)), 'exit_code': result.returncode,
                     'wall_s': time.monotonic() - start})
    (logs / 'final-byte-check.json').write_text(json.dumps(commands, indent=2) + '\n')
    if result.returncode:
        raise RuntimeError(name + ' failed')


os.environ['TMPDIR'] = str(work / 'tmp')
run('build-byte-check', ['cmake', '--build', work / 'build-sm70', '--target', 'test_volta_ref2va_request', '--parallel', '4'])
checkpoint = '/home/mune/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors'
for mode in ['one', 'eight', 'lifecycle']:
    run('byte-check-' + mode, [binary, checkpoint, work / 'fixture/short-request.safetensors', work / ('byte-check-' + mode), mode])
run('byte-check-tensors', ['/home/mune/venvs/comfy-v100/bin/python', work / 'tensor-compare.py', work, 'verifier'])
shutil.copyfile(logs / 'short-comparison.json', logs / 'short-comparison-before-byte-check.json')
run('short-byte-comparison', ['/home/mune/venvs/comfy-v100/bin/python', work / 'fixture-freeze.py', '--compare-only'])
run('strict-host-compile', ['python3', work / 'strict-host-compile.py', work])
run('final-provenance', ['python3', work / 'provenance.py'])
print('final byte verifier: build, one/eight, cancel/retry, saved tensor bytes all passed')
