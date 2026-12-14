#!/usr/bin/env bash
set -euo pipefail
here=$(realpath "$(dirname "$0")")
export PATH=/usr/local/cuda-12.9/bin:/usr/local/bin:/usr/bin:/bin TMPDIR=$PWD/tmp
for arch in 75 89 120; do
  b=sm$arch
  bash "$here/configure.sh" "$b" "$arch" Release OFF -G Ninja -DTELA_WARNINGS_AS_ERRORS=ON >"logs/$b-config.log"
  python3 "$here/closure.py" "$b" >"logs/$b.json"
  python3 - "$b" "$arch" "$here" <<'PY'
import json,sys
from pathlib import Path
build,arch,here = sys.argv[1:]
model = json.load(open(f'logs/{build}.json'))
paths=set(model['paths'])
baseline=set(json.load(open(Path(here)/'before-86.json'))['paths'])
extra = sorted(paths - baseline)
assert not baseline - paths and all(p.endswith('_120a.cu') for p in extra)
assert bool(extra) == (arch == '120')
assert ('TELA_HAVE_SM120_ARCH' in model['targets']['tela_kernels']['defines']) == bool(extra)
assert not any(name.startswith('test_') for name in model['targets'])
cmds=json.load(open(f'{build}/compile_commands.json'))
print(arch, len(paths), extra)
print(next(c['command'] for c in cmds if c['file'].endswith('/gpu/capability.cpp')))
if extra:
    print(next(c['command'] for c in cmds if c['file'].endswith(extra[0])))
PY
done
