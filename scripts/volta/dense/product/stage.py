"""Prepare the private directory from tracked scripts, without changing the release build."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess as sp

here = Path(__file__).resolve().parent
root = Path("source/docs/volta/optimization/evidence")
for d in ("bin", "tmp", "logs", "profiles", "public", "run"):
    Path(d).mkdir(exist_ok=True)
assets = Path.home() / "tela-phase4a/source/native/assets"
if not Path("assets").exists():
    Path("assets").symlink_to(assets, target_is_directory=True)
assert Path("assets").samefile(assets)
reference = json.loads((root / "phase-4c.4/identity.json").read_text())["inputs"]
prompt = Path("source/docs/volta/ref2va/evidence/phase-3b.3-3/prompt.txt")
for p in [prompt, *Path("source/native/assets/qwen2-tokenizer").iterdir()]:
    if hashlib.sha256(p.read_bytes()).hexdigest() != reference[p.name]:
        raise ValueError(f"Check Git LF bytes of the fixed fixture {p}")
shutil.copy2("build/tela", "bin/tela")
shutil.copy2(Path.home() / "tela-phase4a/baseline.py", "prior.py")
shutil.copy2(Path.home() / "tela-phase4a/identity.json", "phase4a.json")
for name in ("relink.py", "observe.cpp", "identity.py", "run.py", "normal.py", "numerics.py"):
    shutil.copy2(root / "phase-4c.4" / name, name)
for name in ("profile_product.py", "short.py", "collect.py"):
    shutil.copy2(here / name, name)
timing = (root / "phase-4c.4/timings.py").read_text()
old = 'k.name.split("::")[-1].split("<")[0]'
assert timing.count(old) == 1
Path("timings.py").write_text(timing.replace(old, 'k.name.split("<")[0].split("::")[-1]'))
sp.run(["python3", "relink.py"], check=True)
