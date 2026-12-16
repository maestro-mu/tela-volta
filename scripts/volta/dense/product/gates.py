"""Export bounded test evidence. Neither tool logs nor host paths are published."""
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path.cwd()))
import identity

identity.BASE = sys.argv[1]
identity.main()
root = Path("public")
info = json.loads((root / "identity.json").read_text())
info["build"] = [line.replace(str(Path.home()) + "/", "$HOME/") for line in info["build"]]
info["short_prompt_sha256"] = identity.sha("source/native/tests/fixtures/volta_t2va.txt")
info["binaries"].update({name: identity.sha(name) for name in ("product", "build/libtela_kernels.a", "build/dense/demand.h")})
(root / "identity.json").write_text(json.dumps(info, indent=2) + "\n")
spills = json.loads(Path("spills.json").read_text())
attn = []
for row in spills.pop("all"):
    if "kernels/attn/compat/" not in row["file"] or row["file"].endswith("sparse.cu.o"):
        continue
    rec = {k: v for k, v in row.items() if k not in ("mangled", "allowlisted")}
    rec["name"] = rec["name"].split("tela::attn::compat::", 1)[-1]
    rec["name"] = re.sub("cutlass::gemm::kernel::H3FMHAKernel<.*", "legacy>", rec["name"])
    rec["name"] = re.sub("cutlass::gemm::kernel::H3DemandKernel<false,.*", "demand>", rec["name"])
    rec["name"] = re.sub("cutlass::gemm::kernel::H3DemandKernel<true,.*", "demand-k>", rec["name"])
    attn.append(rec)
spills["attention"] = attn
(root / "spills.json").write_text(json.dumps(spills, indent=2) + "\n")


def log(name, locked=True):
    text = Path("logs", name + ".log").read_text()
    if locked:
        assert text.count("idle [") == 2 and "exit 0\n" in text
    return text


tests = {}
for group in ("cpu", "ctest"):
    text = log(group, group != "cpu")
    assert "100% tests passed" in text and "Skipped" not in text and "Not Run" not in text
    tests[group] = re.findall(r"Test\s+#\d+: (\w+)\s+\.+\s+Passed", text)
for name in ("dense-memcheck", "dense-initcheck", "dense-racecheck", "dense-synccheck", "spark-memcheck"):
    text = log(name)
    result, = re.findall(r"^========= ((?:RACECHECK|ERROR) SUMMARY: .*)", text, re.M)
    tests[name] = result
for name, pattern in [("final-oracle", r"^component (?:head_selection_replay|policy_replay) .+"),
                      ("final-quick", r"^(?:.*\bok|dense=\d+ miss=\d+ hit=\d+)$"),
                      ("trajectory", r"^(?:memory before=.+|resident/stream/graph/.+)$")]:
    tests[name] = re.findall(pattern, log(name), re.M)
for name in ("pin", "requests", "short", "memory"):
    log(name)
    tests[name] = "exit 0"
tests["switch"] = [line for line in log("switch").splitlines() if line.startswith("render frames=")]
tests["switch_mp4"] = identity.sha("run/switch.mp4")
tests["lifecycle"] = "volta_ref2va_api ok" in log("lifecycle")
tests["style"] = [l.strip() for l in log("style", False).splitlines() if "dirty files" in l]
tests["perf"] = log("perf", False).strip()
tests["repeat"] = json.loads(Path("memory.json").read_text())["runs"]
(root / "tests.json").write_text(json.dumps(tests, indent=2) + "\n")
