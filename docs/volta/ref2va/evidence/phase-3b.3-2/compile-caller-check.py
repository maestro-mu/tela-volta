import concurrent.futures
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

work = Path(sys.argv[1])
source = work / "source"
commands = json.loads((work / "build-modern/compile_commands.json").read_text())
changed = json.loads((work / "changed-source-files.json").read_text())
selected = {}
for entry in commands:
    file = Path(entry["file"])
    relative = str(file.relative_to(source))
    if relative in changed and file.suffix in (".cpp", ".cu"):
        selected.setdefault(relative, entry)
output = work / "compat-objects"
output.mkdir(exist_ok=True)

def compile_one(item):
    relative, entry = item
    name = hashlib.sha256(relative.encode()).hexdigest()[:16]
    args = shlex.split(entry["command"])
    args[args.index("-o") + 1] = str(output / (name + ".o"))
    args.insert(0, "/usr/bin/ccache")
    result = subprocess.run(args, cwd=entry["directory"], capture_output=True, text=True)
    (output / (name + ".log")).write_text(result.stdout + result.stderr)
    return {"file": relative, "argv": args, "exit_code": result.returncode, "log": str(output / (name + ".log"))}

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(compile_one, selected.items()))
(work / "logs/modern-callers.json").write_text(json.dumps(results, indent=2) + "\n")
for result in results:
    print(result["exit_code"], result["file"], flush=True)
sys.exit(any(result["exit_code"] for result in results))
