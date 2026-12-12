import importlib.util
import json
from pathlib import Path
import subprocess
import sys

work = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("spill_parser", work / "source/scripts/check_spills.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
records = []
for name in ["tela", "libtela.so", "test_volta_a16", "test_volta_component", "test_volta_integration", "test_volta_text", "test_volta_trajectory", "test_volta_video_ops"]:
    path = work / "build-sm70" / name
    record = {"path": str(path)}
    for option, parser in [("--dump-resource-usage", module.parse_resource_usage), ("--dump-sass", module.parse_sass_spills)]:
        p = subprocess.run(["/usr/local/cuda-12.9/bin/cuobjdump", option, path], capture_output=True, text=True)
        parsed = parser(p.stdout)
        record[option] = {"exit_code": p.returncode, "entries": len(parsed), "arches": sorted({arch for arch, _ in parsed})}
        if p.returncode or not parsed or {arch for arch, _ in parsed} != {"sm_70"}:
            raise RuntimeError("unreadable or unexpected CUDA image: " + str(record))
    records.append(record)
(work / "logs/spill-read-check.json").write_text(json.dumps(records, indent=2) + "\n")
