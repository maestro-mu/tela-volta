"""Join actual V100 launches to SM70 SASS from the same cuBLASLt installation."""
import ctypes
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from experiment import full

sys.path.insert(0, 'source/docs/volta/optimization/evidence/phase-4a')
from sass import inspect

db = sqlite3.connect('file:balanced.nvvp?mode=ro', uri=True)
rows = db.execute("""SELECT value, registersPerThread, gridX, gridY, gridZ, blockX
                     FROM CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL
                     JOIN StringTable ON StringTable._id_=name ORDER BY start""")
calls = json.loads(Path('trace.json').read_text())
products, corrections = [], []
for name, regs, gx, gy, gz, threads in rows:
    if 'gemm' not in name:
        continue
    fact = dict(symbol=name, registers=regs, grid=[gx, gy, gz], threads=threads)
    if 'sgemm' in name:
        assert products and products[-1]['bits'] == 4
        corrections.append(dict(case=len(products)-1, **fact))
    else:
        call = calls[len(products)]
        products.append(dict(name=call['name'], m=call['m'], bits=call['bits'], **fact))
db.close()
assert len(products) == len(calls) == len(corrections) == 16
assert [v['case'] for v in corrections] == [i for i in range(1, 16, 2) for _ in range(2)]
main = {v['symbol'] for v in products}
names = main | {v['symbol'] for v in corrections}
result = {}
with tempfile.TemporaryDirectory(dir='tmp') as tmp:
    capture = ctypes.CDLL('./capture.so').capture
    start = Path.cwd()
    os.chdir(tmp)
    try:
        if capture(1):
            raise RuntimeError('CUPTI module callback unavailable')
        full('trace')
        if capture(0):
            raise RuntimeError('CUPTI module capture failed')
    finally:
        os.chdir(start)
    for path in sorted(Path(tmp).glob('*.cubin')):
        code = path.read_bytes()
        selected = sorted(name for name in names if name.encode() + b'\0' in code)
        if selected:
            result.update(inspect(path, selected))
assert names == result.keys()
assert all(result[key]['hmma'] for key in main)
assert all(not v['stl'] and not v['ldl'] for v in result.values())
res = json.loads(Path('resources.json').read_text())
assert res['arches'] == ['sm_70'] and not res['hot_spill_count']
assert len([v for v in res['all'] if v['name'].startswith('lab::')]) == 7
for entry in res['all']:
    entry['file'] = Path(entry['file']).name
data = dict(library=Path('/usr/local/cuda-12.9/lib64/libcublasLt.so').resolve().name,
            products=products, corrections=corrections, sass=result, missing_sgemm=sorted(names-result.keys()),
            resources=res)
Path('audit.json').write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
print('SASS', result, 'missing', data['missing_sgemm'])
