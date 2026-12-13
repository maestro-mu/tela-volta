"""Offline consistency checks for the committed evidence. Use Python without -O."""
from hashlib import sha256
import json
from pathlib import Path
import re

if not __debug__:
    raise RuntimeError("assertions required")
here = Path(__file__).resolve().parent
root = here.parents[4]
prev = here.parent / "phase-3b.3-6"
original = here.parent / "phase-3b.3-3"


def read(name):
    return (here / name).read_text()


def data(name):
    return json.loads(read(name))


def listing(name):
    return {path: digest for digest, path in re.findall(r"^([0-9a-f]{64})  (.+)$", read(name), re.M)}


for path, digest in listing("source.sha256").items():
    assert sha256((root / path).read_bytes()).hexdigest() == digest, path
prior = data(prev / "short.json")["short"]["D"]
files = data(prev / "fixture.json")["files"]
fixtures = data(original / "fixture-manifest.json")["packed_requests"]
known = {**files, **{Path(v["path"]).name: v["sha256"] for v in fixtures.values()}}
known["volta_t2va.txt"] = sha256((root / "native/tests/fixtures/volta_t2va.txt").read_bytes()).hexdigest()
inputs = listing("inputs.log")
assert len(inputs) == 13
for path, value in inputs.items():
    assert known[Path(path).name] == value, path

identities = listing("identity.log")
assert identities["base/test_volta_ref2va_request"] == identities["build-sm70/test_volta_ref2va_request"]
assert len(set(re.findall(r"^tela_\w+$", read("identity.log"), re.M))) == 21
assert "reported peak below resident INT8 LM projections" in read("peak-before.log")
assert "volta_ref2va_api ok" in read("final-api.log")
raw = re.search(r"rgb24_sha256=(\w+) native_pcm_sha256=(\w+)", read(prev / "D-decode.log")).groups()
short = listing("short.log")
for key in ("cli", "api"):
    prefix = "run/short-" + key
    log = read("short-" + key + ".log")
    assert f"raw rgb={raw[0]} pcm={raw[1]}" in log
    assert "rows=734 ref_begin=674 ref_end=734 engine_180=674 timesteps=23333333" in log
    assert "vision=60 tags=62 kept=180 sha256=" + prior["text"] in log
    assert "sheet h=12 w=20 sha256=" + files["latent.f32"] in log
    assert short[prefix + "/request.safetensors"] == prior["request"]
    assert short[prefix + ".mp4"] == identities["run/final-" + key + ".mp4"] == prior["media"]["file_sha256"]
    for name, value in prior["eight"].items():
        assert short[prefix + "/result/" + name] == value, name
    for kind in ("prediction-0", "latent-0", "reference"):
        name = kind + ".safetensors"
        assert prior["one"][name] == prior["eight"][name]

for label in ("native", "release", "toy", "toy-observed"):
    report = data(label + "-memory.json")
    assert report["passed"] and not report["failures"]
    assert len(report["runs"]) == (2 if label in ("release", "native") else 1)
    for run in report["runs"]:
        assert run["peak_swap_mb"] == run["orphan_count"] == run["vram_leak_mb"] == 0
        assert 0 < run["peak_vram_mb"] <= run["peak_gpu_total_mb"] < 32768

fixed = listing("fixed.log")
for name, record in data(original / "full-tensor-comparison.json")["repeat"].items():
    assert fixed["run/fixed/result/" + name] == record["a"]["sha256"], name
request = data("request.json")
assert request["fixed"] == fixtures["full"]["sha256"]
assert set(request["different"]) == {"text", "cond_video"}
assert request["fields"]["text"]["native"] == prior["text"]
assert request["fields"]["cond_video"]["native"] == prior["reference"]
for name, hashes in request["fields"].items():
    assert hashes["fixed"] == fixtures["full"]["tensors"][name]["sha256"]
    assert (hashes["native"] != hashes["fixed"]) == (name in request["different"])
media = data("media.json")
for field in media["equal_native_fields"]:
    assert media["native"][field] == media["repeat"][field]
    for current, old_name in ((media["fixed"], "ref2va"), (data("toy-media.json"), "t2va")):
        assert current[field] == data(original / (old_name + "-media-comparison.json"))["media"][0][field]
assert set(request["mp4"].values()) == {media["native"]["file_sha256"]}
assert len(request["mp4"]) == 5 and media["owner_approval"] == "pending"
for stage in ("vision", "upload", "lm", "vae", "video", "audio"):
    log = read("cancel-" + stage + ".log")
    assert "cancel_at=" + stage + " " in log and "volta_ref2va_api ok" in log
    assert log.count(f"rgb={raw[0]} pcm={raw[1]}") == 2
assert "volta_ref2va_api ok" in read("lifecycle-final.log") and "volta_ref2va_api ok" in read("switch.log")
for test, count in (("cpu", 12), ("l0", 10), ("encoder-l1", 1)):
    log = read(test + ".log")
    assert f"100% tests passed, 0 tests failed out of {count}" in log and "Skipped" not in log
for test in ("memcheck", "initcheck", "synccheck", "racecheck", "leak", "vae-memcheck"):
    assert re.search(r"SUMMARY: 0 (errors|hazards)", read(test + ".log"))
assert "0** hot spill" in read("spills.log")
assert read("modern.log").count("compiled CMakeFiles/") == 18
assert read("lifecycle-final.log").count("render frames=22") == 13
assert read("cli.log").count("tela: ") == 13
for test in ("leak", "vae-memcheck"):
    assert "LEAK SUMMARY: 0 bytes leaked in 0 allocations" in read(test + ".log")
for test in ("asan", "leak"):
    assert "volta_ref2va_api ok" in read(test + ".log")
assert "perf-lint OK (0 violations" in read("perf.log")
assert listing("toy-request.log")["run/toy/inputs.safetensors"] == files["inputs.safetensors"]
assert listing("toy-request.log")["run/toy/request.safetensors"] in read(prev / "toy-request.log")
assert "8992710926bb2ad87c0ce7028633a1c129c2e02f8fe70b14816f0c9d12da7770" in read("toy-observed.log")
for name in ("video", "audio"):
    latent = data(original / "t2va-tensor-comparison.json")[name]["a"]["tensors"]["latent"]["sha256"]
    assert data("toy-media.json")[name + "_latent_sha256"] == latent
    assert latent in read("toy-observed.log")
print("Source, fixture, ABI count, native and saved comparisons, lifecycle, profiling and focused gates verified")
