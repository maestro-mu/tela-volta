"""Static inspection of Tela and the cuBLASLt kernels named by the actual trace."""
from collections import Counter
import json
from pathlib import Path
import re
import sqlite3
import subprocess as sp
import tempfile


def inspect(binary, selected):
    result = {}
    output = sp.check_output(["cuobjdump", "-arch", "sm_70", "-sass", "-fun", ",".join(selected), binary], text=True)
    for part in re.split(r"Function\s*:\s*", output)[1:]:
        name = part.split()[0]
        if name in selected:
            ops = Counter(re.findall(r"\b(HMMA[.\w]*|STL|LDL)\b", part))
            result[name] = dict(hmma={k: v for k, v in ops.items() if k.startswith("HMMA")},
                                stl=ops["STL"], ldl=ops["LDL"])
    if set(result) != set(selected):
        raise RuntimeError(f"missing SASS for {set(selected) - result.keys()}")
    return result


if __name__ == "__main__":
    data = json.loads(Path("resources.json").read_text())
    all_rows = data.pop("all")
    if not all_rows or data["hot_spill_count"] or data["arches"] != ["sm_70"]:
        raise RuntimeError("SM70 spill audit failed")
    data["selected"] = [row for row in all_rows if "/attn/compat/" in row["file"] or "/linear/compat/" in row["file"]]
    leaves = [row for row in all_rows if "/attn/compat/leaf.cu.o" in row["file"]]
    data["leaf"] = inspect(Path("build-sm70") / leaves[0]["file"], [row["mangled"] for row in leaves])
    c = sqlite3.connect("file:full.nvvp?mode=ro", uri=True)
    repeated = [i for i, in c.execute("SELECT eventId FROM CUPTI_ACTIVITY_KIND_CUDA_EVENT GROUP BY eventId HAVING count(*)=8")]
    rows = c.execute("SELECT deviceTimestamp FROM CUPTI_ACTIVITY_KIND_CUDA_EVENT WHERE eventId BETWEEN ? AND ?",
                     (min(repeated) - 2, max(repeated)))
    times = [t for t, in rows]
    gems = {s for s, in c.execute("""SELECT DISTINCT value FROM StringTable JOIN CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL
            ON StringTable._id_ = name WHERE start BETWEEN ? AND ? AND value LIKE '%gemm%' AND value NOT LIKE '%tela%'""", (min(times), max(times)))}
    c.close()
    data["library"] = Path("/usr/local/cuda-12.9/lib64/libcublasLt.so").resolve().name
    data["gemm"] = {}
    with tempfile.TemporaryDirectory(dir="tmp") as tmp:
        sp.run([Path("observed/reference").resolve(), "modules"], cwd=tmp, check=True)
        for path in Path(tmp).glob("*.cubin"):
            code = path.read_bytes()
            selected = sorted(name for name in gems if name.encode() + b"\0" in code)
            if selected:
                data["gemm"].update(inspect(path, selected))
    if not gems or data["gemm"].keys() != gems:
        raise RuntimeError(f"incomplete GEMM SASS: {gems - data['gemm'].keys()}")
    Path("sass.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
