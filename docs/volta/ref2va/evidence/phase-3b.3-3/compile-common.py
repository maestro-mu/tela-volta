import json
from pathlib import Path
import shlex
import subprocess
import time

work=Path('/home/mune/tela-phase3b3-3')
old=Path('/home/mune/tela-phase3b3-2')
commands=json.loads((old/'build-modern/compile_commands.json').read_text())
files=['dit.cpp','dit_sampler.cpp','dit_io.cpp','dit_step.cpp','dit_linears.cpp']
original={Path(e['file']).name:e for e in commands if '/src/models/h3/' in e['file']}
output=work/'modern-objects'
output.mkdir(exist_ok=True)
results=[]
for name in files:
    template=original.get(name,original['dit.cpp'])
    args=shlex.split(template['command'])
    args=[arg.replace(str(old/'source'),str(work/'source')) for arg in args]
    args[args.index('-o')+1]=str(output/(name+'.o'))
    args[args.index('-c')+1]=str(work/'source/native/src/models/h3'/name)
    args=['ccache',*args]
    start=time.monotonic()
    result=subprocess.run(args,cwd=work,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (work/'logs'/('modern-'+name+'.log')).write_text(result.stdout)
    results.append({'file':name,'argv':args,'exit_code':result.returncode,'seconds':time.monotonic()-start})
    if result.returncode: break
(work/'logs/modern-common.json').write_text(json.dumps(results,indent=2)+'\n')
if len(results)!=len(files) or any(r['exit_code'] for r in results): raise SystemExit(1)
