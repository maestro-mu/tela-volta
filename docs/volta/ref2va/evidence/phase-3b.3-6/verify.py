"""Recheck the small recorded evidence locally with the Python standard library."""
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
def read(name):
    return (here/name).read_text()
def load(name):
    return json.loads(read(name))

for line in read("source.sha256").splitlines():
    digest,path = line.split("  ")
    assert hashlib.sha256((here.parents[4]/path).read_bytes()).hexdigest()==digest,path
o = load("oracle.json")
limits = load("limits.json")
bars = limits["oracle"]
native = o["hash"]["final"]
assert native == o["hash"]["lm49"] and o["non_bf16"]>0
assert o["scatter_exact"] and not o["failed_local_gates"]
assert o["local"]["rgb"]["max_abs"] <= bars["rgb_exact_size_max_abs"]
for i in range(27):
    assert o["local"]["block"+str(i)]["relative"] <= bars["vision_block_same_input_rel_l2"]
for k in ("patch","qkv0"):
    assert o["local"][k]["relative"] <= bars["vision_w16_rel_l2"]
    assert o["local"][k]["max_row"] <= bars["vision_w16_max_row_rel_l2"]
for k in ("ds0","ds1","ds2","merged"):
    assert o["local"][k]["relative"] <= bars["merger_same_input_rel_l2"]
for k in ("plain","mirror","tiles","no_stack","no_merged"):
    assert o["effects"][k]["relative"]>0
for k in ("ids_i32","positions_f32","tags_u8"):
    assert limits["tokens"][k] in read("rows.log")
assert o["position_diagnostic"]["torch.bfloat16"]["different_values"]==0

d = load("short.json")
cases = d["short"]
assert d["first_step_and_reference_exact"]
for code,case in cases.items():
    assert case["tags"] == limits["tokens"]["tags_u8"]
    assert case["text"] == (native if code in "BD" else load("fixture.json")["files"]["conditioning.safetensors/text"])
    assert case["reference"] == cases["A" if code in "AB" else "C"]["reference"]
    assert case["media"]["frame_count"] == 22 and case["media"]["pcm_floats"]>0
    for key in ("latent-0","prediction-0","reference","refined"):
        assert case["one"][key+".safetensors"]==case["eight"][key+".safetensors"]
for key,comp in d["difference"].items():
    a,b = key.split("_vs_")
    changed = sorted(k for k in ("text","reference") if cases[a][k]!=cases[b][k])
    assert sorted("reference" if x=="cond_video" else x for x in comp["changed_request_fields"])==changed
    for step in ("one","eight"):
        assert all(comp[step][v]["nonfinite"]==0 for v in ("refined","video","audio"))
assert d["difference"]["D_vs_A"]["changed_request_fields"]==["cond_video","text"]
for name,count in (("cpu",12),("l0",10),("encoder-l1",1)):
    assert f"100% tests passed, 0 tests failed out of {count}" in read(name+".log")
for name in ("vision","text","component","asan","vae","toy-request","stages","bench","trace","effects","lifecycle",
             "leak","memcheck","racecheck","initcheck","synccheck","memory","t2va"):
    assert "\nexit 0\n" in read(name+".log"),name
for name in ("leak","memcheck","initcheck","synccheck"):
    assert "ERROR SUMMARY: 0 errors" in read(name+".log")
assert "0 hazards displayed (0 errors, 0 warnings)" in read("racecheck.log")
assert "LEAK SUMMARY: 0 bytes leaked" in read("leak.log")
assert "Summary: **0** hot spill(s)" in read("spills.log")
for name in ("bench","trace","lifecycle","asan","leak"):
    assert "pinned=0 text="+native in read(name+".log")
assert read("memory.log").count("pinned=0 text="+native)==2
assert read("recheck.log").count(": OK")==53
assert load("memory.json")["passed"] and len(load("memory.json")["runs"])==2
assert load("t2va-memory.json")["passed"]
assert all(item["samples"]>0 for item in load("stages.json").values())
identity = read("identity.log")
assert "downstream byte comparison passed" in identity
for n in "BD":
    assert cases[n]["request"] in identity
fresh = load("../phase-3b.3-2/fresh-fixture.json")
assert fresh["request.safetensors"]["text_sha256"] == o["hash"]["toy"]
for k in ("request.safetensors","inputs.safetensors"):
    assert fresh[k]["sha256"] in read("toy-request.log")
for r in load("../phase-3b.3-3/fixture-manifest.json")["packed_requests"].values():
    assert r["sha256"] in identity
for kind in ("video","audio"):
    assert load("../phase-3b.3-3/full-tensor-comparison.json")["repeat"][kind+".safetensors"]["a"]["sha256"] in identity
    assert load("../phase-3b.3-3/t2va-tensor-comparison.json")[kind]["b"]["sha256"] in identity
for k in ("file_sha256","rgb24_sha256","pcm_f32le_sha256"):
    assert load("../phase-3b.3-3/t2va-media-comparison.json")["media"][0][k] in read("t2va.log")
print("Local gates, saved input/output identities, regression and recorded diagnostics verified.")
print("ComfyUI end-to-end relative L2", o["external"]["final"]["relative"], "(no compatibility verdict)")
