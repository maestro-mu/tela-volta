import csv
import json
import os
from pathlib import Path
import numpy as np

from inputs import private, public, sha, source, packed, fixture, toy, reference
from convert import moments

record=json.loads((public/"split.json").read_text())
models=Path(os.environ["MODELS"])
frozen=record["expected_4e"]
verified={}
for key,expected in frozen.items():
    if key==source.name:
        p=source
    elif key.startswith("qwen3vl_"):
        p=models/"text_encoders"/key
    elif key.endswith("safetensors"):
        p=models/"vae"/key
    elif key in ("prompt.txt","reference.png"):
        p=fixture/key
    else:
        p=Path("source/native/assets/qwen2-tokenizer")/key
    verified[key]=sha(p)
    assert verified[key]==expected
for p in (toy,Path(os.environ["TOY"]),reference,private/"cal.txt"):
    verified[p.name]=sha(p)
    assert verified[p.name]==record["inputs"][p.name]
verified[packed.name]=sha(packed)
assert verified[packed.name]==json.loads((public/"ledger.json").read_text())["checkpoint"]
moments()
summary={}
for name in ("cal_t","cal_r"):
    folder=private/name
    path=folder/"ops.csv"
    (public/(name+".csv")).write_bytes(path.read_bytes())
    sums=np.fromfile(folder/"sums.f64","<f8")
    offset=0
    for op in csv.DictReader(path.open()):
        if op["rms"]:
            k=int(op["cols"])
            rms=np.sqrt(sums[offset:offset+k].mean()/int(op["rows"]))
            assert np.isclose(rms,float(op["rms"]),rtol=5e-6,atol=0)
            offset+=k
    assert offset==len(sums)
    summary[name]=dict(sums=sha(folder/"sums.f64"),ops=sha(path),count=offset)
(public/"verified.json").write_text(json.dumps(dict(files=verified,calibration=summary),indent=2))
