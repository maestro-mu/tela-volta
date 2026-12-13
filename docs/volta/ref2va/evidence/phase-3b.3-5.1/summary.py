"""Cross-check old and new results without using a trial as an acceptance reference."""
import hashlib
import json
import platform

import numpy as np
import torch

from common import digest, limits, metrics, native, prior, refs, run, save, sha, tmp

prior_run = json.loads((prior / "identity.json").read_text())["input_plus_34_on_two_tiles_and_latent"]
for name, expected in prior_run.items():
    files = {p.name: sha(p) for p in sorted(run.with_name(name).iterdir())}
    assert len(files) == 71 and hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() == expected

data = {k: f.get_tensor("latent") for k, f in refs.items()}
data["native"] = native("latent")
layers = {}
sites = {}
for mode in "ABCDHSTE":
    rows = json.load(open(mode + ".json"))
    layers[mode] = rows
    data[mode] = np.fromfile(tmp / f"{mode}.latent", np.float32).reshape(data["native"].shape)
    assert digest(data[mode]) == rows["latent"]["sha256"]
    sites[mode] = {}
    for name in ("down5.block1", "conv_out", "quant_conv"):
        key = "tile1." + name
        a = np.fromfile(tmp / f"{mode}.{key}", np.float16).reshape(limits["comparisons"][key]["shape"])
        assert digest(a) == rows[key]["sha256"]
        err = (a.astype(float) - refs["comfy"].get_tensor(key)) ** 2
        sites[mode][key] = err[:, 0, 2, 6].sum()/err.sum()
    err = (data[mode].astype(float)-data["comfy"]) ** 2
    sites[mode]["latent"] = err[0, :, 0, 2, 10].sum()/err.sum()

host = {k: json.load(open("cpu" + k + ".json"))["latent"] for k in "ABCDH"}
assert layers["H"] == layers["S"]
pairwise = {i:{j:metrics(a, b) for j,b in data.items() if i != j}
            for i,a in data.items() if i in ("A", "native", "fp32", "fp64", "comfy")}
verdict = json.loads((prior / "verdict.json").read_text())
assert pairwise["native"]["comfy"]["rel_l2"] == verdict["rgb"]["relative_l2"] > .002
assert verdict["external_encoder_parity"] == "FAIL"
save("summary.json", dict(start="a0696c15e1d4ece50c74dcbafa13935463dd1d1f",
                          implementation="7a03534794d676cfcbc51132689d3392dba4df78",
                          runtime=dict(python=platform.python_version(), torch=torch.__version__,
                                       cuda=torch.version.cuda, numpy=np.__version__, cpu_threads=torch.get_num_threads()),
                          diagnostic_sha256={k:sha(tmp/k) for k in ("moments.so", "probe")},
                          saved_run_verified=prior_run, unchanged_verdict=verdict,
                          row_vs_column=pairwise, right_site_vs_comfy=sites,
                          host_math_diagnostic=host))
