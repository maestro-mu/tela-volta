"""Verify the previously saved inputs without writing to them."""
import collections
import hashlib
import json
from pathlib import Path
import re
import struct

root = Path.home()
source = Path("source")
evidence = Path(__file__).resolve().parent.parent
fixture = root / "tela-phase3b3-3/fixture"
toy = root / "tela-phase3b3-2/fresh-fixture/inputs.safetensors"
manifest = json.loads((evidence / "phase-3b.3-3/fixture-manifest.json").read_text())
checks = {}
def verify(path, expected):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    assert actual == expected, (path, actual, expected)
    checks[path.name] = actual

for name in ["reference.png", "prompt.txt", "conditioning.safetensors"]:
    verify(fixture / name, manifest["files"][str(fixture / name)]["sha256"])
verify(toy, json.loads((evidence / "phase-3b.3-2/fresh-fixture.json").read_text())[toy.name]["sha256"])
verify(root / "tela-phase3b3-5/traced/rgb/latent.f32", "035f33611d7c39e6c240ea5f464d5575335212deedf431ca0d41f9e786cf61ea")
for record in json.loads((evidence / "phase-3b.3-2/prewarm.json").read_text())[0]["files"]:
    path = Path(record["path"])
    if path.suffix == ".safetensors":
        verify(path, record["sha256"])
        if "qwen3vl" in path.name:
            qwen = path
    elif "qwen2-tokenizer" in path.parts:
        verify(source / "native/assets/qwen2-tokenizer" / path.name, record["sha256"])

def header(f):
    return json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
def read(f, base, view):
    a,b = view["data_offsets"]
    f.seek(base+a)
    return f.read(b-a)

for path,n,sha in [(toy,91,"8992710926bb2ad87c0ce7028633a1c129c2e02f8fe70b14816f0c9d12da7770"),
                   (fixture / "conditioning.safetensors",180,"d1f96b324d4aecb90daef8244369ca0848174384b17af6a9686c25765e8ceece")]:
    with path.open("rb") as f:
        v = header(f)["text_states" if path == toy else "text"]
        assert v["dtype"] == "F32" and v["shape"] == [n,5120]
        assert hashlib.sha256(read(f,f.tell(),v)).hexdigest() == sha
        checks[path.name + "/text"] = sha

groups = collections.Counter()
with qwen.open("rb") as f:
    h = header(f)
    base = f.tell()
    metadata = h.pop("__metadata__")
    schemas = set()
    for name,v in sorted(h.items()):
        groups[(re.sub(r"\.\d+\.", ".*.", name),v["dtype"],str(v["shape"]))] += 1
        if name.endswith(".comfy_quant"):
            schemas.add(read(f,base,v).decode())
    assert len(schemas)==1 and len(h)==1602
    schema = json.loads(schemas.pop())
    assert schema["convrot"] and schema["convrot_groupsize"] == 256
print(json.dumps(dict(files=checks, metadata=metadata, quant=schema, tensors=len(h),
                      groups=[[*k,v] for k,v in groups.items()]),indent=2))
