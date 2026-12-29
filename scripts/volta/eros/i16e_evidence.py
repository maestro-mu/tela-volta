"""Collect audit evidence from the private build, after the comparisons and before render."""
import json
from pathlib import Path
import re
import subprocess as sp

from i16e_inputs import OUT, pilot, v
from w4_screen import read_csv, save_json

JOB = Path("..").resolve()
LOGS = JOB/"logs"
ROOT = pilot.ROOT


def log(name):
    return (LOGS/(name+".log")).read_text()


def main():
    ctests = {}
    for label, count in (("cpu", 16), ("gpu", 13)):
        passed = re.findall(r"Test\s+#\d+: (\w+) \.+ +Passed", log(label))
        assert len(passed) == count and "100% tests passed" in log(label)
        ctests[label] = passed
    checks = {}
    for name in ("memcheck", "initcheck", "racecheck", "synccheck", "blockcheck", "ringcheck"):
        lines = log(name).splitlines()
        result = next(s for s in lines if "SUMMARY:" in s)
        assert "SUMMARY: 0" in result and "exit 0" in lines
        checks[name] = result
    spills = json.loads((LOGS/"spills.json").read_text())
    assert spills["hot_spill_count"] == 0 and spills["arches"] == ["sm_70"]
    assert log("style_final").count("0 / ") >= 4 and "perf-lint OK" in log("lint")
    layout = [s for s in log("loaders").splitlines() if "payload=" in s]
    assert len(layout) == 4 and layout[1] == layout[2]
    assert log("loaders").count("checkpoint does not match requested DiT path") == 2
    memory = json.loads((LOGS/"memory.json").read_text())
    assert memory["passed"] and len(memory["runs"]) == 2
    ring = next(s for s in log("ringcheck").splitlines() if s.startswith("verified=144 "))
    assert len(read_csv(OUT/"bench.csv")) == 60
    sass = log("sass").splitlines()
    assert len(sass) == 20 and sum("compat2w4" in s for s in sass) == 7
    diff = JOB/"i16e-changes.diff"
    paths = re.findall(r"^\+\+\+ b/(.*)$", diff.read_text(), re.M)
    assert len(paths) == 9
    sources = [ROOT / p for p in paths] + list(sorted(Path(__file__).parent.glob("i16e_*.*")))
    other = ("phase-4f.1b/probe.cpp", "phase-4f.1b/inspect.cpp", "phase-4f.1b/eros.py",
             "phase-4f.1a/oracle.py", "phase-4f.1b/schema.py")
    sources.extend(pilot.PRIOR.parent / s for s in other)
    for name in ("observe.h", "relink.py", "run.py", "analysis.py", "media.py", "inputs.py", "w4_short.py", "w4_all.py"):
        sources.append(Path(__file__).with_name(name))
    hashes = {str(p.relative_to(ROOT)): v.sha(p) for p in sources}
    binaries = ("build/tela", "build/libtela.so", "build/test_volta_w4a16", "build/test_volta_contract",
                "read/baseprobe.so", "read/strictprobe.so", "read/probe.so", "read/inspect", "read/ring", "observer/tela")
    deps = {}
    for key in ("1cat", "cutlass"):
        path = Path.home()/("tela-phase2c-"+key)
        assert not sp.check_output(["git", "-C", path, "status", "--porcelain"])
        deps[key] = sp.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    save_json(OUT/"tests.json", dict(ctest=ctests, sanitizer=checks, spills=spills,
              lint=log("lint").strip(), style=log("style_final").splitlines()[1:5], layouts=layout, wrong_path_rejected=2,
              memory=memory, ring=ring, sass=sass, config=log("config").splitlines()[:2],
              dependencies=deps, native_diff_sha256=v.sha(diff), sources=hashes,
              binaries={p: v.sha(JOB/p) for p in binaries}, base=(LOGS/"base.sha256").read_text().splitlines(),
              pilot=(LOGS/"pilot_binaries.sha256").read_text().splitlines(), pre_render_pass=True))


if __name__ == "__main__":
    main()
