import json
from pathlib import Path
import shlex
import subprocess
import sys

work = Path(sys.argv[1])
commands = json.loads((work / 'build-sm70/compile_commands.json').read_text())
changed = json.loads((work / 'changed-source-files.json').read_text())
results = []
outside = []
for name in changed:
    if not name.endswith('.cpp'):
        continue
    source = work / 'source' / name
    entry = next((entry for entry in commands if Path(entry['file']) == source), None)
    if entry is None:
        outside.append(name)
        continue
    args = shlex.split(entry['command'])
    output = args.index('-o')
    del args[output:output + 2]
    args.remove('-c')
    args.extend(['-fsyntax-only', '-Werror'])
    log = work / 'logs' / ('strict-host-' + source.name + '.log')
    with log.open('w') as stream:
        code = subprocess.run(args, cwd=entry['directory'], stdout=stream, stderr=subprocess.STDOUT).returncode
    results.append({'source': name, 'argv': args, 'exit_code': code, 'log': str(log)})
record = {'checks': results, 'outside_volta_closure': outside,
          'scope': 'actual SM70 build host compile flags plus -Werror and -fsyntax-only; no measured binary replaced'}
(work / 'logs/strict-host-compile.json').write_text(json.dumps(record, indent=2) + '\n')
if len(results) != 9 or any(result['exit_code'] for result in results) or set(outside) != {
    'native/src/models/h3/dit.cpp', 'native/src/models/h3/dit_sampler.cpp'}:
    raise RuntimeError('changed host compile gate failed or source closure changed')
print('9 changed SM70 host sources pass -Werror; 2 modern-only callers covered by modern-common.json')
