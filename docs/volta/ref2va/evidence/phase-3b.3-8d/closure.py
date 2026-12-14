"""Capture compile units and dependency closure for every CMake File API target."""
import json
import sys
from pathlib import Path

reply = Path(sys.argv[1]) / ".cmake/api/v1/reply"


def read(name):
    return json.loads((reply / name).read_text())


index = read(max(reply.glob("index-*.json")).name)
model = read(index["reply"]["codemodel-v2"]["jsonFile"])
config, = model["configurations"]
files = {t["id"]: read(t["jsonFile"]) for t in config["targets"]}
targets = {}
for target in files.values():
    name = target["name"]
    if target["type"] == "UTILITY":
        continue
    deps = sorted(files[d["id"]]["name"] for d in target.get("dependencies", []))
    units = sorted(s["path"] for s in target.get("sources", []) if "compileGroupIndex" in s)
    defines = sorted({d["define"].split("=")[0] for group in target.get("compileGroups", [])
                      for d in group.get("defines", []) if d["define"].startswith("TELA_")})
    targets[name] = dict(dependencies=deps, sources=units, defines=defines)


def closure(roots):
    seen = set()
    todo = list(roots)
    while todo:
        name = todo.pop()
        if name not in seen:
            seen.add(name)
            todo.extend(targets[name]["dependencies"])
    return sorted(seen)


for name, t in targets.items():
    t["closure"] = closure([name])
product = closure(["tela", "tela-cli"])
paths = [src for name in product for src in targets[name]["sources"]]
print(json.dumps(dict(product=product, units=len(paths), paths=sorted(set(paths)),
                      targets=targets), sort_keys=True))
