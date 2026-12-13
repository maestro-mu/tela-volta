"""Offline consistency check. Success means the evidence agrees, including the external FAIL."""
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

here = Path(__file__).resolve().parent
prior = here.with_name("phase-3b.3-5")


def load(name, directory=here):
    return json.loads((directory / (name + ".json")).read_text(),
                      parse_constant=lambda x: sys.exit("invalid JSON number " + x))


def close(x, y):
    assert math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12), (x, y)


def half(x):
    return struct.unpack("e", struct.pack("e", x))[0]


def verify():
    if not __debug__:
        raise RuntimeError("run without -O")
    frozen = subprocess.run([sys.executable, "-B", prior / "verify.py"], capture_output=True, text=True)
    assert frozen.returncode == 1 and not frozen.stderr, frozen.stderr
    summary = load("summary")
    verdict = json.loads(frozen.stdout)
    assert verdict == load("verdict", prior) == summary["unchanged_verdict"]
    assert verdict["external_encoder_parity"] == "FAIL"
    inputs = load("inputs")
    limits = load("limits", prior)
    assert inputs["revision"] == limits["comfy_revision"]
    assert inputs["reference"] == limits["reference_latent_sha256"]
    assert inputs["native"] == verdict["rgb"]["latent_sha256"]
    assert inputs["sha256"]["reference/limits.json"] == hashlib.sha256((prior / "limits.json").read_bytes()).hexdigest()
    for k, h in limits["source_sha256"].items():
        assert inputs["sha256"][k] == h
    for k, h in limits["files"].items():
        assert inputs["sha256"]["reference/" + k] == h
    assert load("dispatch")["matching_taps"] == inputs["matching_points_per_path"] == 42
    replay = load("replay")
    assert len(replay) == 50 and sum(v["elements"] for v in replay.values()) == 83951616
    assert all(v[k] == 0 for v in replay.values() for k in ("stats_diff", "activation_diff", "external_diff"))
    trials = {mode: load(mode) for mode in "ABCDHSTE"}
    assert trials["H"] == trials["S"]
    matrix = summary["row_vs_column"]
    counts = {}
    for name, taps in trials.items():
        assert taps.keys() == limits["comparisons"].keys()
        counts[name] = 0
        for key, row in taps.items():
            for m in (row["vs_native"], row["vs_comfy"]):
                assert m["nonfinite"] == 0 and all(math.isfinite(x) for x in m.values())
                assert m["rel_l2"] >= 0 and m["max_abs"] >= m["rms"] >= 0
                assert abs(m["cosine"]) <= 1 + 1e-12
            counts[name] += row["vs_comfy"]["rel_l2"] > limits["comparisons"][key]["limit"]
            if key.endswith(".input"):
                assert row["sha256"] == limits["comparisons"][key]["comfy_sha256"]
        for dst in ("comfy", "native"):
            close(matrix[dst][name]["rms"], taps["latent"]["vs_" + dst]["rms"])
    assert matrix["native"]["comfy"]["rel_l2"] == verdict["rgb"]["relative_l2"] > .002
    assert matrix["A"]["comfy"] == trials["A"]["latent"]["vs_comfy"]
    local = load("local")
    assert len(local) == 8 and sum("norm" in row for row in local.values()) == 5
    for row in local.values():
        assert row["status"] == 0 and row["epilogue_rebuilt"] and row["ratio"] <= 1.05
        if "norm" in row:
            n = row["norm"]
            assert n["replay_stats_exact"] and n["replay_prepared_exact"]
    stitch = load("stitch")
    assert stitch["native"]["final_vs_comfy"]["tela"] == matrix["native"]["comfy"]
    assert stitch["comfy"]["final_vs_comfy"]["external"]["rel_l2"] == 0
    points = load("points")
    close(points["sse"], 5760 * matrix["native"]["comfy"]["rms"]**2)
    old = load("rounding", prior)
    for k in ("1", "10", "100"):
        close(points["fraction"][k], old["energy_fraction"][k])
    assert len(points["top"]) == 10 and points["top"][0]["index"] == old["worst_index"]
    close(sum(p["sse_fraction"] for p in points["top"]), points["fraction"]["10"])
    for p in points["top"]:
        _, ch, t, y, x = p["index"]
        assert (t, y, x) == (0, 2, 10)
        assert p["mean"] == limits["latents_mean"][ch] and p["std"] == limits["latents_std"][ch]
        for side in ("native", "comfy"):
            a, b = (t["quant_fp16"][side] for t in p["tiles"])
            assert half((a+b)/2) == p["joined_fp16"][side]
            assert abs((p["joined_fp16"][side]-p["mean"])/p["std"]-p["latent"][side]) < 2e-7
        close(p["latent"]["delta"]**2, p["sse_fraction"]*points["sse"])
        for tile in p["tiles"]:
            close(tile["quant_fp16"]["delta"], tile["projected_delta"]+tile["local_remainder"])
    for v in load("propagation").values():
        if "projection" in v:
            p = v["projection"]
            close(p["total"], sum(map(sum, p["spatial_sum"])))
            close(p["delta"], p["total"]+p["skip"]+p["remainder"])
    print("Evidence consistent. Diagnostic counts above old limits (42 points per trial)", counts)
    print("Frozen Native vs ComfyUI", verdict["external_encoder_parity"], verdict["rgb"]["relative_l2"])


if __name__ == "__main__":
    verify()
