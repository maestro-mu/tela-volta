import json
from pathlib import Path
import subprocess
import time

work=Path('/home/mune/tela-phase3b3-3')
build=work/'build-sm70'
logs=work/'logs'
models=Path('/home/mune/ComfyUI/models')
checkpoint=models/'diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors'
results=[]

def run(name,args,timeout=1800,required=True,expected=0):
    args=list(map(str,args))
    print('START',name,flush=True)
    start=time.monotonic()
    with (logs/(name+'.log')).open('w') as log:
        code=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,timeout=timeout).returncode
    results.append({'name':name,'argv':args,'exit_code':code,'expected_exit_code':expected,'wall_s':time.monotonic()-start})
    (logs/'gpu-gates.json').write_text(json.dumps(results,indent=2)+'\n')
    print('END',name,code,round(results[-1]['wall_s'],3),flush=True)
    if code!=expected and required:
        raise RuntimeError(name+' failed')

for name in ['carry','mapping']:
    run('mutation-'+name,[work/('mutation-'+name)],expected=1)
run('l0',['ctest','--test-dir',build,'--output-on-failure','-L','l0','--no-tests=error'])
sanitizer='/usr/local/cuda-12.9/bin/compute-sanitizer'
for mode in ['memcheck','initcheck','racecheck','synccheck']:
    for test in ['ref2va','integration']:
        args=[sanitizer,'--tool',mode,'--error-exitcode','99']
        if mode=='memcheck': args+=['--leak-check','full']
        run(mode+'-'+test,args+[build/('test_volta_'+test)])
reference=Path('/home/mune/tela-phase3b3-2/fresh-fixture/inputs.safetensors')
api_args=[build/'test_volta_pipeline',checkpoint,models,work/'source/native/tests/fixtures/volta_t2va.txt',work/'api-lifecycle',reference,'--request-only']
run('api-lifecycle',api_args)
api_args[4]=work/'api-memcheck'
run('memcheck-api',[sanitizer,'--tool','memcheck','--error-exitcode','99','--leak-check','full',*api_args])
for mode in ['one','eight','zero-reference','strict']:
    run('short-'+mode,[build/'test_volta_ref2va_request',checkpoint,work/'fixture/short-request.safetensors',work/('short-'+mode),mode],required=mode!='strict')
run('short-decode',[work/'decode',models,work/'short-eight/result',work/'short.mp4'])
