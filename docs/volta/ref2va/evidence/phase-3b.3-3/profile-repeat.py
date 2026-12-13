import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

work=Path(sys.argv[1])
label=sys.argv[2]
spec=importlib.util.spec_from_file_location('tela_profile',work/'source/scripts/profile_mem.py')
profile=importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)
original=profile.run_once
models=Path('/home/mune/ComfyUI/models')
files=[models/'diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors',
       models/'text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors',
       models/'vae/minimax_h3_video_vae_fp16.safetensors',models/'vae/minimax_h3_audio_vae_fp32.safetensors']
expected=['267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2',
          'bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923',
          '7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522',
          '8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48']
prewarms=[]
def run_once(command,index,run_label,*args):
    start=time.monotonic()
    identities=[]
    for path in files+[work/'build-sm70/tela',work/'build-sm70/libtela.so',work/'build-sm70/test_volta_ref2va_request']:
        with path.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        identities.append({'path':str(path),'bytes':path.stat().st_size,'sha256':digest})
    for entry,wanted in zip(identities,expected):
        if entry['sha256']!=wanted: raise RuntimeError('model mismatch '+entry['path'])
    cached=subprocess.run(['fincore','--bytes','--json',*map(str,files)],capture_output=True,text=True)
    residency=json.loads(cached.stdout) if cached.returncode==0 else {}
    if cached.returncode or not residency.get('fincore') or any(int(row['res'])<int(row['size']) for row in residency['fincore']):
        raise RuntimeError('model pages are not fully resident after prewarm')
    prewarms.append({'run':index,'seconds':time.monotonic()-start,'files':identities,
                    'fincore_exit':cached.returncode,'fincore':cached.stdout,'fincore_error':cached.stderr})
    (work/'logs'/f'{label}-prewarm.json').write_text(json.dumps(prewarms,indent=2)+'\n')
    actual=[str(arg).replace('{run}',str(index)) for arg in command]
    before={p for p in work.glob('native*.mp4') if re.fullmatch(r'native(?:_\d+)?\.mp4',p.name)}
    result=original(actual,index,run_label,*args)
    if label=='t2va' and result['exit_code']==0:
        after={p for p in work.glob('native*.mp4') if re.fullmatch(r'native(?:_\d+)?\.mp4',p.name)}
        created=after-before
        if len(created)!=1: raise RuntimeError('ambiguous CLI output')
        shutil.copyfile(created.pop(),work/f'native-repeat-{index}.mp4')
    return result
profile.run_once=run_once
sys.exit(profile.main(['--repeat','2','--max-swap-mb','0','--max-vram-leak-mb','0',
                       '--warm-max-write-mb','16' if label=='t2va' else '300',
                       '--max-rss-mb','23000','--forbid-nonzero','--forbid-oom','--forbid-orphans',
                       '--timeout-s','1200','--json',str(work/'logs'/f'{label}-memory.json'),'--',*sys.argv[3:]]))
