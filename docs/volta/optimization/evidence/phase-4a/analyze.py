"""Recompute derived tables from the small committed evidence. Does not execute CUDA."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def table(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def describe(numbers):
    return {fn.__name__: round(fn(numbers), 6) for fn in (mean, median, min, max)}


def statistics():
    telemetry = table("telemetry")
    baseline = read("baseline")
    assert len(baseline) == 3
    summaries, values = [], []
    for i, item in enumerate(baseline, 1):
        record = item["memory"]
        assert record["run_index"] == i and record["status"] == "OK" and not record["failures"]
        assert record["peak_swap_mb"] == record["vram_leak_mb"] == record["orphan_count"] == 0
        v = {name: record[name] for name in ("wall_s", "peak_rss_mb", "peak_vram_mb", "peak_gpu_total_mb")}
        v.update(item["stages"], nfe=item["nfe_from_lcm_schedule"])
        v["outer_s"] = round(v["wall_s"] - sum(v[k + "_ms"] for k in ("encode", "pack", "sample", "decode")) / 1e3, 6)
        v["vs_453.008_s"] = round(v["wall_s"] - 453.008, 6)
        samples = [s for s in telemetry if int(s["run"]) == i]
        assert abs(float(samples[-1]["elapsed_s"]) - v["wall_s"]) < 1
        summary = {key: describe([float(s[key]) for s in samples]) for key in list(samples[0])[2:]}
        summaries.append({"samples": len(samples), **summary})
        values.append({**v, **{k + "_avg": d["mean"] for k, d in summary.items()}})
    return dict(run_telemetry=summaries, runs=values, across_runs={k: describe([r[k] for r in values]) for k in values[0]})


def profile(label):
    trace = read(label + "-trace")
    stats = read(label + "-stats")
    steps, blocks = table(label + "-steps"), table(label + "-blocks")
    assert len(steps) == 8 and len(blocks) == 400 and len(stats["finish_us"]) == 33
    assert [(int(r["step"]), int(r["block"])) for r in blocks] == [(s, b) for s in range(1, 9) for b in range(50)]
    assert stats["refiner_status"] == [0] * 4 and all(s["status"] == [0] * 4 for s in stats["steps"])
    assert stats["fp16_fp32"] and stats["audio_scale"] == 4 and stats["nfe"] == 8
    for i, s in enumerate(steps):
        part = blocks[i * 50:(i + 1) * 50]
        assert abs(sum(float(b["native_ms"]) for b in part) - float(s["blocks_ms"])) < 1
        assert abs(sum(float(v) for k, v in s.items() if k.startswith("gpu_")) - float(s["kernel_ms"])) < 1e-5
    loop = trace["loop"]
    assert abs(stats["denoise_ms"] - loop["span_ms"]) < 1
    assert abs(sum(trace["kernels_ms"]["loop"].values()) - loop["kernel_ms"]) < 1e-5
    assert abs(sum(trace["roles_ms"]["loop"].values()) - loop["kernel_ms"]) < 1e-5
    assert abs(loop["gpu_union_ms"] + loop["uncovered"]["sum_ms"] - loop["span_ms"]) < 1e-5
    gemms = [r for r in table(label + "-gemm") if r["scope"] == "loop"]
    assert sum(int(r["count"]) for r in gemms) == 400 * 4 * math.ceil(stats["rows"] / 4096)
    assert all(r["format"] == "W8A16" for r in gemms)
    assert loop["copy"]["D2H"]["bytes"] == 512
    k = trace["kernels_ms"]["loop"]
    n = stats["rows"]
    # These dispatches partition the heads. Two launches may exit early.
    core_ms = sum(k[kind] for kind in ("full", "mixed", "semantic"))
    slow = [r for r in blocks if float(r["mixed_ms"]) > float(r["full_ms"])]
    assert len(blocks) == 400 and len(slow) < len(blocks)
    paths = {}
    for name, group in (("full_dominant", [r for r in blocks if r not in slow]), ("mixed_dominant", slow)):
        if not group:
            continue
        paths[name] = dict(count=len(group), positions=Counter(int(r["block"]) for r in group),
                           attention_ms=describe([sum(float(r[k + "_ms"]) for k in ("full", "mixed", "semantic"))
                                                  for r in group]))
    attn_flops = 4 * n * n * 7168 * 400
    attn_min_bytes = (10 * 7168 + 4 * 56) * n * 400
    attn_tile_bytes = attn_min_bytes + 4 * 7168 * n * (math.ceil(n / 64) - 1) * 400
    dims = Counter({(int(r["N"]), int(r["K"])): 1 for r in gemms})
    assert len(dims) == 4
    gemm_flops = sum(2 * n * a * b * 400 for a, b in dims)
    gemm_bytes = sum(int(r["logical_B"]) * int(r["count"]) for r in gemms)
    codes = sum(a * b * (math.ceil(n / 4096) if 14336 in (a, b) or a == 28672 else 1) for a, b in dims) * 400
    reads = n * sum(b for a, b in dims) * 400
    writes = n * sum(a for a, b in dims) * 400

    def roof(ms, size, flops=0):
        v = dict(ms=ms, logical_B=size, logical_GB_s=round(size / ms / 1e6, 4))
        if flops:
            rate = flops / ms / 1e9
            v.update(FLOP=flops, logical_FLOP_B=round(flops / size, 4), TFLOP_s=round(rate, 4),
                     pct_spec112=round(rate / 112 * 100, 4), ideal_at_112_s=round(flops / 112e12, 6))
        return v

    return dict(steps_ms={name: describe([float(r[name]) for r in steps]) for name in steps[0] if name.endswith("_ms")},
                block_ms=describe([float(r["native_ms"]) for r in blocks]),
                position_mean_ms=[round(mean(float(r["native_ms"]) for r in blocks[j::50]), 6) for j in range(50)],
                finish_ms=dict(refiner=stats["finish_us"][0] / 1000,
                               **{name: sum(stats["finish_us"][i + 1::4]) / 1000
                                  for i, name in enumerate(("blocks", "head", "scheduler", "stats"))}),
                paths=paths, attention_unique=roof(core_ms, attn_min_bytes, attn_flops),
                attention_tile_model=roof(core_ms, attn_tile_bytes, attn_flops),
                gemm=roof(k["gemm"], gemm_bytes, gemm_flops),
                weight_decode=roof(k["int8_decode"], 3 * codes),
                activation_pack=roof(k["activation_pack"], 10 * reads),
                rescale=roof(k["rescale_bias_check"], 8 * writes),
                quantize_v=roof(k["scale_v"], 10 * n * 7168 * 400),
                quantize_qk=roof(k["scale_qk"], 12 * n * 7168 * 400))


def analyze():
    result = statistics()
    result["calibration"] = {",".join(r[:4]): describe([float(x) for x in r[4:]])
                             for r in csv.reader((ROOT / "rates.log").read_text().splitlines())
                             if r and r[0] in ("copy_GB_s", "gemm_TFLOP_s")}
    assert len(result["calibration"]) == 9
    for label in ("probe", "full"):
        result[label] = profile(label)
    avg = result["across_runs"]
    wall = avg["wall_s"]["mean"]
    trace = read("full-trace")
    loop, kinds = trace["loop"], trace["kernels_ms"]["loop"]
    factor = avg["denoise_ms"]["mean"] / loop["span_ms"]
    copy = sum(loop["copy"][d]["sum_ms"] for d in ("H2D", "D2H", "D2D"))
    gaps = loop["uncovered"]["sum_ms"]
    core_ms = result["full"]["attention_unique"]["ms"]
    pointwise = sum(kinds[name] for name in ("rescale_bias_check", "gate_add", "swiglu"))
    # Independent sensitivity tests. The normal timing scale comes only from the three reference runs.
    result["loop_scale"] = factor
    result["bounds"] = {}
    for name, ms, floor in (("sparse_core", core_ms, 0),
                            ("w4_weight_decode", kinds["int8_decode"], 0),
                            ("dense_core_112", core_ms, result["full"]["attention_unique"]["ideal_at_112_s"]),
                            ("gemm_112", kinds["gemm"], result["full"]["gemm"]["ideal_at_112_s"]),
                            ("loop_gaps_and_copies", gaps + copy, 0), ("graph_gaps", gaps, 0),
                            ("fusion_subset", pointwise, 0), ("video", avg["video_decode_ms"]["mean"], 0)):
        target = ms * (1 if name == "video" else factor) / 1000
        result["bounds"][name] = dict(target_s=round(target, 6), floor_s=floor, removable_s=round(target - floor, 6),
                                      upper_x=round(wall / (wall - target + floor), 6))
    regression = read("regression")
    assert len({regression[k]["file_sha256"] for k in ("full", "base1", "base2", "base3")}) == 1
    assert len({regression[k]["file_sha256"] for k in ("warmup", "short", "probe")}) == 1
    for label in ("full", "probe"):
        assert regression[label]["latent_hashes_match_8d"]
    return result


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O to verify the evidence")
    print(json.dumps(analyze(), indent=2, allow_nan=False))
