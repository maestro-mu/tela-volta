"""Verify that both cuobjdump modes can read the objects counted in the spill audit."""
from pathlib import Path
import json
import subprocess
import sys

sys.path.insert(0, "source/scripts")
import check_spills as scan

for name, report, arches in (("build-sm70", "spills", {"sm_70"}), ("modern", "modern-spills", {"sm_75", "sm_86"})):
    count = 0
    files = scan.discover_targets([name], False)
    for file in files:
        resources = scan.parse_resource_usage(subprocess.check_output(
            ["cuobjdump", "--dump-resource-usage", file], text=True))
        assembly = scan.parse_sass_spills(subprocess.check_output(
            ["cuobjdump", "--dump-sass", file], text=True))
        print(file.relative_to(Path.cwd()), len(resources), len(assembly), "equal keys", resources.keys() == assembly.keys())
        assert resources.keys() == assembly.keys()
        if file.name == "l2.cu.o":
            # common/l2.cu contains only two host queries. Check that the cubin really has no code.
            assert not resources
            elf = subprocess.check_output(["cuobjdump", "--dump-elf", file], text=True)
            assert "arch = sm_70" in elf and ".text." not in elf
            print("verified empty SM70 code sections", file.name)
        else:
            assert {arch for arch, symbol in resources} == arches
        count += len(resources)
    summary = json.loads(Path("logs", report + ".json").read_text())
    assert count == summary["total_entries"] and len(files) == summary["targets"]
    print(name, count, "verified")
