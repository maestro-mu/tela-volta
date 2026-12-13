import hashlib
import json
from pathlib import Path
import platform
import subprocess

work=Path('/home/mune/tela-phase3b3-3')
record={'host':'sweet','platform':platform.platform(),'timezone_of_report':'Asia/Tokyo',
        'requester_gpu_exclusivity_confirmed':True,'gpu_lock':'/tmp/tela-volta-phase2a.lock'}
for key,args in [('compiler',['g++-14','--version']),('cuda',['/usr/local/cuda-12.9/bin/nvcc','--version']),
                 ('cmake',['cmake','--version']),('gpu',['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'])]:
    record[key]=subprocess.check_output(args,text=True).strip()
record['dependencies']=[]
for name in ['tela-phase2c-1cat','tela-phase2c-cutlass']:
    path=Path('/home/mune')/name
    record['dependencies'].append({'path':str(path),'revision':subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip(),
                                   'tracked_status':subprocess.check_output(['git','-C',str(path),'diff','--name-only','HEAD','--'],text=True)})
record['source_files']=[]
for name in json.loads((work/'changed-source-files.json').read_text()):
    path=work/'source'/name
    record['source_files'].append({'path':name,'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
record['binaries']=[]
for name in ['tela','libtela.so','test_volta_ref2va','test_volta_ref2va_request','test_volta_integration']:
    path=work/'build-sm70'/name
    record['binaries'].append({'path':str(path),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
(work/'logs/provenance.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
