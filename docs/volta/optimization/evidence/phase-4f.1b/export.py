"""Export only measurements and test logs. Do not include requests or generated model files."""
import json
import os
from pathlib import Path

assert __debug__
folder = Path("export")
folder.mkdir(exist_ok=True)
names = """schema layout admission sass w4 w8 cpu gpu routes api life-w4 life-w8 c4 c8 memcheck initcheck
synccheck racecheck block-memcheck ring-memcheck spills w4-spills style lint verified""".split()
aliases = [(str(Path.cwd()), "$WORK")]
aliases += [(os.environ[key], "$"+key) for key in ("CHECKPOINT", "SAFETY", "FIXTURE", "MODELS")]
aliases += [(str(Path.home()), "$HOME")]


def save(name, text):
    for path, label in sorted(aliases, key=lambda p: -len(p[0])):
        text = text.replace(path, label)
    assert "/home/" not in text
    clean = "\n".join(line.rstrip() for line in text.splitlines()).rstrip() + "\n"
    (folder/name).write_text(clean)


for kind in names:
    f = Path(kind+".log")
    data = f.read_text()
    if kind in ("api", "c4", "c8"):
        data = "\n".join(line for line in data.splitlines() if line.startswith(
            ("idle ", "locked ", "exit ", "[tela:perf] backend=", "W4", "W8", "volta_pipeline", "rejected ")))
    if kind in ("cpu", "gpu"):
        assert data.count("Passed") == 13 and "100% tests passed" in data and "Skipped" not in data
    if "locked /tmp/" in data:
        assert data.count("locked /tmp/") == data.count("exit 0")
    if kind == "schema":
        assert sum(row.split()[1] == "1" for row in data.splitlines()) == 44
    if kind == "verified":
        assert data.count("OK") == 3
    save(f.name, data)

for kind in "small bench exhaustive projections blocks estimate memory memory-w8".split():
    f = Path(kind+".json")
    data = f.read_text()
    obj = json.loads(data)
    if kind.startswith("memory"):
        assert obj["passed"] and len(obj["runs"]) == 2
    if kind == "projections":
        assert len(obj) == 4 and all(x["status"] == 0 and x["graph"] for x in obj.values())
    save(f.name, data)
save("binaries.sha256", Path("binaries.sha256").read_text())
save("summary.csv", Path("summary.csv").read_text())
save("inputs.sha256", "\n".join(s[:66]+Path(s[66:]).name for s in Path("inputs.sha256").read_text().splitlines()))
