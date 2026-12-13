import json
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

work=Path('/home/mune/tela-phase3b3-3')
build=work/'build-sm70'
logs=work/'logs'
models=Path('/home/mune/ComfyUI/models')
checkpoint=models/'diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors'
results=[]
status={'state':'running','started_utc':datetime.now(timezone.utc).isoformat()}
def save_status():
    (logs/'full-status.json').write_text(json.dumps(status,indent=2)+'\n')
def run(name,args,expected=0,timeout=3600):
    args=list(map(str,args))
    status['current']=name
    save_status()
    print('START',name,flush=True)
    start=time.monotonic()
    with (logs/(name+'.log')).open('w') as log:
        code=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,timeout=timeout).returncode
    results.append({'name':name,'argv':args,'exit_code':code,'expected_exit_code':expected,'wall_s':time.monotonic()-start})
    (logs/'gpu-full.json').write_text(json.dumps(results,indent=2)+'\n')
    print('END',name,code,round(results[-1]['wall_s'],3),flush=True)
    if expected is not None and code!=expected:
        raise RuntimeError(name+' failed')
try:
    save_status()
    for version in ['old','current']:
        run('t2va-refiner-'+version+'-strict',[work/('refiner-probe-'+version),checkpoint,work/'fixture/t2va-refiner-text.safetensors','strict'],expected=None)
    run('full-one',[build/'test_volta_ref2va_request',checkpoint,work/'fixture/full-request.safetensors',work/'full-one','one'])
    run('ref2va-repeat2',['python3',work/'profile-repeat.py',work,'ref2va','python3',work/'render-fixed.py',checkpoint,work/'fixture/full-request.safetensors',str(work/'reference-native-{run}'),models])
    run('t2va-latents',[work/'native-request','run',checkpoint,'/home/mune/tela-phase3b3-2/fresh-fixture/request.safetensors',work/'t2va-latents'])
    knots='1,0.9882352948188782,0.9729729890823364,0.9523809552192688,0.9230769276618958,0.8780487775802612,0.800000011920929,0.6315789222717285,0'
    command=[build/'tela','render','--checkpoint',checkpoint,'--models',models,'--prompt','@'+str(work/'source/native/tests/fixtures/volta_t2va.txt'),
             '--size','640x1152','--frames','141','--seed','702026','--sampler','lcm','--knots',knots,
             '--cfg','1','--shift','12/3','--spark','off','--reuse','off','--audio','generate','--lora','none',
             '--quant','dit=int8','--quant','text=int8','--quant','vae-video-dec=fp16','--cuda-graph','off','-o',work/'native.mp4']
    run('t2va-repeat2',['python3',work/'profile-repeat.py',work,'t2va',*command])
    status['state']='completed'
except Exception as error:
    status['state']='failed'
    status['error']=str(error)
    raise
finally:
    status['finished_utc']=datetime.now(timezone.utc).isoformat()
    save_status()
