"""Check the CUDA objects in the original and final Release build directories."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

def objects(folder):
    root = Path(folder) / "CMakeFiles"
    result = {}
    for obj in root.glob("tela*.dir/**/*.cu.o"):
        name = str(obj.relative_to(root))
        if sys.argv[1] == "70":
            name = name.split(".dir/")[1]
        if name in result:
            raise ValueError(name)
        result[name] = {"object": sha256(obj.read_bytes()).hexdigest()}
        if sys.argv[1] == "70":
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", obj])
            if b"Fatbin elf code:" not in sass or b"sm_70" not in sass:
                raise ValueError(f"invalid disassembly: {name}")
            result[name]["functions"] = sass.count(b"Function :")
            result[name]["sass"] = sha256(sass).hexdigest()
    if not result:
        raise RuntimeError("no CUDA objects found")
    return result

before = objects("old")
after = objects({"70": "build-sm70", "86": "modern"}[sys.argv[1]])
if before.keys() != after.keys():
    raise ValueError(before.keys() ^ after.keys())
print(json.dumps({name: [before[name], after[name]] for name in sorted(before)}, indent=2))
