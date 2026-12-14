"""Sparse synthetic schema tests. Only the public tensor dictionary is taken from the fixture."""
from copy import deepcopy
import json
from math import prod
from pathlib import Path
import struct
import sys


def write(path, tensors, patches):
    size = 0
    for t in tensors.values():
        n = prod(t['shape']) * dict(I8=1, U8=1, BF16=2, F32=4)[t['dtype']]
        t['data_offsets'] = [size, size+n]
        size += n
    header = json.dumps(tensors, separators=(',', ':')).encode()
    header += b' ' * (-len(header) % 8)
    with path.open('xb') as f:
        f.write(struct.pack('<Q', len(header)))
        f.write(header)
        f.truncate(f.tell()+size)
        for key, t in tensors.items():
            a, b = t['data_offsets']
            data = patches.get(key)
            if data is None and key.endswith('.comfy_quant'):
                data = schema
            if data is None and key.endswith('.weight_scale'):
                data = struct.pack('<f', 1) * ((b-a)//4)
            if data is not None:
                assert len(data) <= b-a
                f.seek(8+len(header)+a)
                f.write(data)


schema = b'{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}'
last = 'token_refiner.blocks.1.mlp.fc2'
with Path(sys.argv[1]).open('rb') as src:
    layout = json.loads(src.read(int.from_bytes(src.read(8), 'little')))
layout.pop('__metadata__', None)
folder = Path(sys.argv[2])
with (folder/'cases').open('x') as out:
    def case(label, error, *, remove=(), add=None, data=None):
        doc = deepcopy(layout)
        for name in remove:
            del doc[name]
        if add:
            doc.update(deepcopy(add))
        write(folder/label, doc, data or {})
        print(label, error, file=out)

    case('missing', last+'.weight', remove=[last+'.weight'])
    case('shape', last+'.weight', add={last+'.weight': dict(dtype='I8', shape=[5376, 14335])})
    case('bias', 'condition_proj.bias', add={'condition_proj.bias': dict(dtype='BF16', shape=[1])})
    case('head', 'final_layer.audio_out.bias', remove=['final_layer.audio_out.bias'])
    case('scale-shape', last+'.weight_scale', add={last+'.weight_scale': dict(dtype='F32', shape=[1])})
    for key, value in [('negative', -1), ('zero', 0), ('nan', float('nan')), ('inf', float('inf'))]:
        case(key, 'scale at row 5375', data={last+'.weight_scale': struct.pack('<f', 1)*5375+struct.pack('<f', value)})
    cq = last+'.comfy_quant'
    case('group', 'requires convrot_groupsize=256', data={cq: schema.replace(b'256', b'128')})
    case('schema', 'unsupported H3 quantization metadata', data={cq: schema.replace(b': ', b' :')})
    case('condition-quant', 'unexpected quantization metadata', add={'condition_proj.comfy_quant': layout[cq]})
    for tag, key in [('main', 'blocks.49.mlp.fc2'), ('refiner', last)]:
        case(tag, 'mixed block projection formats', remove=[key+'.weight_scale', key+'.comfy_quant'],
             add={key+'.weight': dict(dtype='BF16', shape=layout[key+'.weight']['shape'])})
    for label, prefix in [('extra', 'blocks.50'), ('index', 'blocks.00'), ('extra-refiner', 'token_refiner.blocks.2')]:
        case(label, 'extra or invalid checkpoint block', add={prefix+'.norm1.weight': layout['blocks.0.norm1.weight']})
    case('root', 'expected unprefixed', remove=['adaln_t_table'],
         add={'model.diffusion_model.adaln_t_table': layout['adaln_t_table']})
    case('overlay', 'unsupported checkpoint schema', add={'blocks.0.lora_A': layout['adaln_t_table']})
    case('late', 'nonfinite checkpoint tensor: blocks.49.norm2.weight',
         data={'blocks.49.norm2.weight': struct.pack('<H', 0x7f80)})
