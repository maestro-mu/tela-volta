"""List product sources by owning target, including transitive dependencies."""
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def closure(build):
    reply = Path(build) / ".cmake/api/v1/reply"
    index = read(max(reply.glob("index-*.json")))
    model = read(reply / index["reply"]["codemodel-v2"]["jsonFile"])
    config, = model["configurations"]
    targets = {t["id"]: t for t in config["targets"]}
    todo = [k for k, v in targets.items() if v["name"] in {"tela", "tela-cli"}]
    assert len(todo) == 2
    found = {}
    while todo:
        key = todo.pop()
        if key in found:
            continue
        t = read(reply / targets[key]["jsonFile"])
        found[key] = (t["name"], sorted(s["path"] for s in t.get("sources", []) if "compileGroupIndex" in s))
        todo.extend(d["id"] for d in t.get("dependencies", []))
    return dict(sorted(found.values()))


print(json.dumps({d: closure(d) for d in ("build-sm70", "modern")}, indent=2))
