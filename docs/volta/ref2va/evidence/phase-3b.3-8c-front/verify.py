"""Offline checks for the recorded SM70 regression. No model, GPU or media needed."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

here = Path(__file__).resolve().parent
a = here.parent / "phase-3b.3-8a"
b = here.parent / "phase-3b.3-8b"
logs = here / "logs"


def read_json(name, directory=here):
    return json.loads((directory / (name + ".json")).read_text())


def log(name):
    return (logs / (name + ".log")).read_text()


def checked(name):
    text = log(name)
    assert "locked /tmp/tela-volta-phase2a.lock" in text and "\nexit 0\nidle " in text, name
    return text


if not __debug__:
    raise RuntimeError("run without -O")
for path in here.glob("*.json"):
    read_json(path.stem)
for record in (here / "production.sha256").read_text().splitlines():
    digest, filename = record.split()
    assert sha256((here.parents[4] / filename).read_bytes()).hexdigest() == digest, filename

table = (here / "views.tsv").read_bytes()
views = {}
for line in table.decode().splitlines():
    marker, key, dtype, r, c, n, digest = line.split()
    assert marker == "view" and key not in views and re.fullmatch("[0-9a-f]{64}", digest)
    assert int(n) == int(r)*int(c)*dict(BF16=2, I8=1, F32=4)[dtype]
    views[key] = dtype, int(n)
assert len(views) == 740 and sum(n for _, n in views.values()) == 20206999648
assert sum((n+255)//256*256 for _, n in views.values()) == 20207000320 == 926129920+50*385617408
assert views["condition_proj.weight"] == ("BF16", 5376*5120*2)
for prefix, count in [("blocks.", 200), ("token_refiner.blocks.", 8)]:
    codes = [key for key in views if key.startswith(prefix) and views[key][0] == "I8"]
    assert len(codes) == count and all(views[key+"_scale"][0] == "F32" for key in codes)
    assert sum(views[key][1] for key in codes) == count//4*385351680
summary = (here / "views.log").read_text()
for run in ["old", "shared", "staged", "invalid", "green-staged", "final", "final-staged"]:
    assert f"{sha256(table).hexdigest()}  {run}.tsv" in summary
assert summary.count("\nreject ") == 20 and "all 20 rejected" in summary
print("740 bound views, 20 rejections and successful retry")

short = read_json("short")
assert short == read_json("short", a)
for label, row in short.items():
    for name in ["c1", "formats", "c2", "c3", "short-suite", "checked/short-suite"]:
        assert row["mp4"] in log(name), (label, name)
    checked(label)
    checked(label+"-cli")
boundary = read_json("boundary")
prior = read_json("boundary", b)
assert boundary.keys() == prior.keys()
for name, values in boundary.items():
    assert values["weight_transfer_bytes"] == 20206999648 and values["nfe"] == 8
    for field, value in values.items():
        if field == "stage_bytes":
            assert list(value) == list(prior[name][field])
            for stage, counts in value.items():
                for key in ("h2d", "d2h", "pinned"):
                    assert counts[key] == prior[name][field][stage][key], (name, stage, key)
        else:
            assert value == prior[name][field], (name, field)
for label in ["lcm-full", "res", "toy"]:
    decoded = read_json(label+"-decoded")
    assert decoded == read_json(label+"-decoded", b)
    profile = checked(label+"-profile")
    observer = checked("observed-"+label)
    for row in decoded.values():
        assert row["matching_frame_hashes"] == 141 and row["pcm_finite"]
        assert row["file_sha256"] in profile and row["file_sha256"] in observer
    for r in read_json(label+"-memory")["runs"]:
        io = r["io_bytes"]
        assert sum(io["at_write_peak"]["live"].values()) + io["at_write_peak"]["dead"] == io["tree_peak"]["write_bytes"]
assert subprocess.check_output([sys.executable, here / "performance.py"]) == (here / "performance.json").read_bytes()
before = here / "before-map"
assert subprocess.check_output([sys.executable, here / "performance.py", "--before"]) == (before / "performance.json").read_bytes()
assert (here / "boundary.json").read_bytes() == (b / "boundary.json").read_bytes()
for name in ["boundary", "short", "lcm-full-decoded", "res-decoded", "toy-decoded"]:
    assert read_json(name) == read_json(name, before), name
for folder in [before, here]:
    timing = (folder / "logs/timing.log").read_text()
    assert timing.count(short["lcm"]["mp4"]) == 6 and timing.count("timing grow ms=") == 2
    assert timing.count("exit 0") == 6
for tag in ["pair-base", "pair-build-sm70"]:
    metrics = read_json(tag)
    assert metrics["passed"] and len(metrics["runs"]) == 1
    assert metrics["runs"][0]["status"] == "OK"
assert checked("pair").count(read_json("lcm-full-decoded")["lcm-full"]["file_sha256"]) == 2
print("short diagnostics, full decodes, NFE, transfers and performance records")

for name, count in [("cpu", 13), ("l0", 10), ("shapes", 1), ("modern-cpu", 8), ("modern-extra", 3), ("modern-plan", 10)]:
    contents = log(name)
    assert f"0 tests failed out of {count}\n" in contents and not re.search("Skipped|Not Run", contents), name
for name in ["l0", "shapes", "vae", "pipeline", "samplers", "lifecycle", "request", "reject", "short-api",
             "transfer", "after", "checked-trajectory", "pin-green", "final-trajectory"]:
    checked(name)
for name in ["vae-memcheck", "cancel-memcheck", "leak"]:
    assert "ERROR SUMMARY: 0 errors" in checked(name)
for stage in ["vision", "upload", "lm", "vae", "video", "audio"]:
    assert f"cancel_at={stage} " in checked("cancel-"+stage)
assert "injected DiT H2D failure after 39" in log("transfer")
assert "refused " in log("transfer") and "hit=1 blocks=400" in log("transfer")
assert "resident/stream/graph/cancel/retry/VRAM/pin gates passed" in log("final-trajectory")
assert "**0** hot spill(s)" in log("spills") and "223" in log("spills")
assert "#define TELA_ABI_VERSION 5u" in log("install-check")
assert len(re.findall(r"^tela_\w+$", log("install-check"), re.M)) == 21
assert "perf-lint OK" in log("perf") and log("relink") == log("observe")
assert "dit_sampler.cpp FAILED" in log("modern-final")
assert (logs / "sampler-final.log.errors").read_bytes() == (b / "sampler-final.log.errors").read_bytes()
assert (logs / "sampler-start.log.errors").read_bytes() == (logs / "sampler-final.log.errors").read_bytes()
assert len(re.findall(r"^[a-f0-9]{64}  CMakeFiles/", log("modern-final"), re.M)) == 19
for filename, expected in [("alloc-trace", short["lcm"]["mp4"]),
                           ("alloc-trace-full", read_json("lcm-full-decoded")["lcm-full"]["file_sha256"])]:
    trace = log(filename)
    assert trace.count(expected) == 2 and trace.count("exit 0") == 2
    assert trace.count("bytes=4847787008 ") == 2
print("CPU, SM70 tests, memcheck scope and known Modern Release diagnostic")
