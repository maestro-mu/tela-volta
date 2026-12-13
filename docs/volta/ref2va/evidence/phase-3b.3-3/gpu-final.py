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
def run(name,args,expected=0,timeout=1800):
    args=list(map(str,args))
    print('START',name,flush=True)
    start=time.monotonic()
    with (logs/(name+'.log')).open('w') as log:
        code=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,timeout=timeout).returncode
    results.append({'name':name,'argv':args,'exit_code':code,'expected_exit_code':expected,'wall_s':time.monotonic()-start})
    (logs/'gpu-final.json').write_text(json.dumps(results,indent=2)+'\n')
    print('END',name,code,round(results[-1]['wall_s'],3),flush=True)
    if code!=expected: raise RuntimeError(name+' failed')

run('l0-final',['ctest','--test-dir',build,'--output-on-failure','-L','l0','--no-tests=error'])
for version in ['old','current']:
    run('refiner-'+version+'-strict',[work/('refiner-probe-'+version),checkpoint,work/'fixture/conditioning.safetensors','strict'],expected=1)
run('refiner-current-diagnostic',[work/'refiner-probe-current',checkpoint,work/'fixture/conditioning.safetensors','diagnostic'])
run('short-final-strict',[build/'test_volta_ref2va_request',checkpoint,work/'fixture/short-request.safetensors',work/'short-final-strict','strict'],expected=1)
for mode in ['one','eight','diagnostic','zero-reference','lifecycle']:
    run('short-final-'+mode,[build/'test_volta_ref2va_request',checkpoint,work/'fixture/short-request.safetensors',work/('short-final-'+mode),mode])
sanitizer='/usr/local/cuda-12.9/bin/compute-sanitizer'
for mode in ['memcheck','initcheck','racecheck','synccheck']:
    args=[sanitizer,'--tool',mode,'--error-exitcode','99']
    if mode=='memcheck': args+=['--leak-check','full']
    run(mode+'-reference-block',args+[build/'test_volta_integration','--reference-only'])
run('memcheck-reference-lifecycle',[sanitizer,'--tool','memcheck','--error-exitcode','99','--leak-check','full',build/'test_volta_ref2va_request',checkpoint,work/'fixture/short-request.safetensors',work/'reference-memcheck','lifecycle'])
run('memcheck-reference-trace',[sanitizer,'--tool','memcheck','--error-exitcode','99','--leak-check','full',build/'test_volta_ref2va_request',checkpoint,work/'fixture/short-request.safetensors',work/'reference-trace-memcheck','one'])
run('reference-cli',[build/'tela','render','--checkpoint',checkpoint,'--models',models,'--request',work/'fixture/short-request.safetensors','--cfg','1','--lora','none','--quant','dit=int8','--quant','text=int8','--cuda-graph','off','-o',work/'reference-cli.safetensors'])
run('short-final-decode',[work/'decode',models,work/'short-final-eight/result',work/'short-final.mp4'])
