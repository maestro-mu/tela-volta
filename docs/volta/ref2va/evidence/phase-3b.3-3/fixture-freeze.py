import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

work=Path('/home/mune/tela-phase3b3-3')
fixture=work/'fixture'
def inspect(path):
    with path.open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0]
        header=json.loads(f.read(size))
        start=8+size
        tensors={}
        for name,value in header.items():
            if name=='__metadata__': continue
            a,b=value['data_offsets']
            f.seek(start+a)
            data=f.read(b-a)
            entry={'dtype':value['dtype'],'shape':value['shape'],'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
            if name in ['sigmas','segments','tags']:
                dtype={'F32':'<f4','I32':'<i4','I64':'<i8','U8':'u1'}[value['dtype']]
                entry['values']=np.frombuffer(data,dtype=dtype).reshape(value['shape']).tolist()
            tensors[name]=entry
    with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    return {'path':str(path),'bytes':path.stat().st_size,'sha256':digest,'metadata':header.get('__metadata__',{}),'tensors':tensors}
if '--compare-only' in sys.argv[1:]:
    manifest=json.loads((fixture/'fixture-manifest.json').read_text())
else:
    manifest=json.loads((fixture/'manifest.json').read_text())
    manifest['packed_requests']={name:inspect(fixture/(name+'-request.safetensors')) for name in ['short','full']}
    manifest['conditioning']=inspect(fixture/'conditioning.safetensors')
    manifest['packing_source_files']={str(p.relative_to(work/'source')):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [work/'source/native/src/models/h3/pack.cpp',work/'source/native/src/models/h3/layout.cpp',work/'source/native/src/models/h3/timestep.cpp']}
    with safe_open('/home/mune/tela-phase3b3-2/fresh-fixture/inputs.safetensors',framework='np') as f:
        text=f.get_tensor('text_states')
    save_file({'text':text},str(fixture/'t2va-refiner-text.safetensors'))
    manifest['t2va_refiner_probe']=inspect(fixture/'t2va-refiner-text.safetensors')
    (fixture/'fixture-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
comparison={}
for key,old,new in [('video','short-eight/result/video.safetensors','short-final-eight/result/video.safetensors'),
                    ('audio','short-eight/result/audio.safetensors','short-final-eight/result/audio.safetensors'),
                    ('diagnostic_video','short-final-diagnostic/result/video.safetensors','short-final-eight/result/video.safetensors'),
                    ('diagnostic_audio','short-final-diagnostic/result/audio.safetensors','short-final-eight/result/audio.safetensors')]:
    a,b=inspect(work/old),inspect(work/new)
    comparison[key]={'a':a,'b':b,'file_bit_exact':a['sha256']==b['sha256']}
    if not comparison[key]['file_bit_exact']: raise RuntimeError('changed numeric output '+key)
for name in ['one','eight']:
    device=inspect(work/f'short-final-{name}/result/reference.safetensors')
    expected=manifest['packed_requests']['short']['tensors']['cond_video']['sha256']
    comparison['device_reference_'+name]={'tensor':device,'matches_input':device['tensors']['rows']['sha256']==expected}
    if not comparison['device_reference_'+name]['matches_input']: raise RuntimeError('reference changed')
with safe_open(str(work/'reference-cli.safetensors'),framework='np') as f: cli=f.get_tensor('video')
with safe_open(str(work/'short-final-eight/result/video.safetensors'),framework='np') as f: direct=f.get_tensor('latent')
comparison['cli_video']={'bit_exact':cli.dtype==direct.dtype and cli.size==direct.size and cli.tobytes()==direct.tobytes(),'cli_shape':list(cli.shape),'direct_shape':list(direct.shape)}
if not comparison['cli_video']['bit_exact']: raise RuntimeError('CLI reference output mismatch')
with safe_open(str(work/'short-final-one/result/prediction-0.safetensors'),framework='np') as f: original=f.get_tensor('packed')
with safe_open(str(work/'short-final-zero-reference/result/prediction-0.safetensors'),framework='np') as f: zero=f.get_tensor('packed')
for name,a,b in [('video',original[:40320],zero[:40320]),('audio',original[40320:],zero[40320:])]:
    delta=a.astype(np.float64)-b.astype(np.float64)
    comparison['reference_effect_'+name]={'changed_elements':int(np.count_nonzero(delta)),'max_abs':float(np.abs(delta).max()),'relative_l2':float(np.linalg.norm(delta)/np.linalg.norm(a)),'finite':bool(np.isfinite(a).all() and np.isfinite(b).all())}
    if not comparison['reference_effect_'+name]['changed_elements']: raise RuntimeError('reference ignored '+name)
comparison['short_mp4_bit_exact']=hashlib.sha256((work/'short.mp4').read_bytes()).digest()==hashlib.sha256((work/'short-final.mp4').read_bytes()).digest()
if not comparison['short_mp4_bit_exact']: raise RuntimeError('short MP4 bytes differ')
(work/'logs/short-comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
print(json.dumps({k:v for k,v in comparison.items() if k.startswith('reference_effect_') or k.startswith('cli_') or k.startswith('short_mp4')},indent=2))
