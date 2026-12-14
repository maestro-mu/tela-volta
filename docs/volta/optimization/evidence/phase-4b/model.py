"""Offline Phase 4B estimates. Pass the repository root when running outside its tree."""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
GIB = 2**30


def weights(root):
    groups = collections.defaultdict(lambda: [0, 0])
    views = root / "docs/volta/ref2va/evidence/phase-3b.3-8c-front/views.tsv"
    for line in views.read_text().splitlines():
        marker, name, dtype, rows, cols, size, digest = line.split()
        assert marker == "view"
        family = ("dit" if name.startswith("blocks.") else "refiner" if name.startswith("token_refiner.")
                  else "condition" if name.startswith("condition_proj.") else "other")
        kind = "code" if dtype == "I8" else "scale" if name.endswith("weight_scale") else "other"
        item = groups[f"{family}/{kind}"]
        item[0] += 1
        item[1] += int(size)
    original = sum(size for count, size in groups.values())
    assert original == 20206999648
    published = json.loads((HERE / "int4-header.json").read_text())
    included = ("q_weight/U8", "w_scale/F16", "smooth_scale/BF16", "lora_up/BF16", "lora_down/BF16")
    replacements = sum(published["groups"]["block/" + name][1] for name in included)
    saved = groups["dit/code"][1] + groups["dit/scale"][1] - replacements
    return dict(eros=groups, replaced_bytes=replacements, savings_bytes=saved,
                hybrid_payload_GiB=(original - saved) / GIB,
                dit_peak_process_GiB=27494 / 1024 - saved / GIB)


def attention():
    rows, video, heads, width, tile = 30950, 30240, 56, 128, 64
    blocks, sparse = math.ceil(rows / tile), video // tile
    sinks = blocks - sparse
    top = round(.2 * sparse)
    exact_pairs = (sparse * (top + sinks) + sinks * blocks) * tile**2
    # Conservative physical model: each sparse query visits every group of 64 summaries.
    summary_pairs = sparse * math.ceil(blocks / tile) * tile**2
    rho = (exact_pairs + summary_pairs) / rows**2
    wall = 453.338
    core = 232.311 * 413.579 / 414.265
    base = wall - core
    fractions = [.25, .75]
    scenarios = []
    for rate in (30, 47.29, 65):
        for overhead in (0, 10, 25):
            t = base + core * (fractions[0] + fractions[1] * rho * 47.29 / rate) + overhead
            scenarios.append(dict(sparse_TF_s=rate, added_s=overhead, wall_s=round(t, 3)))
    return dict(tiles=blocks, video_tiles=sparse, top=top, sink_tiles=sinks, dense_flops=4*rows**2*heads*width*400,
                exact_ratio=exact_pairs / rows**2, summary_padded_ratio=summary_pairs / rows**2,
                sparse_ratio=rho, mixed_flops=4*heads*width*(100*rows**2+300*(exact_pairs+summary_pairs)),
                normal_core_s=core, fixed_s=base, warmup_floor_s=base + core/4,
                goal_effective_core_speed={goal: core/(goal-base) for goal in (300,225)}, scenarios=scenarios)


def stage_samples(root):
    # Interior windows in each process; no subsecond stage boundary is inferred.
    windows = {"prompt": (1.2, 2.5), "denoise": (10, 410), "video_decode": (425, 445)}
    data = root / "docs/volta/optimization/evidence/phase-4a/telemetry.csv"
    result = {}
    with data.open() as f:
        points = list(csv.DictReader(f))
    for name, (lo, hi) in windows.items():
        result[name] = [max(float(p["device_MiB"]) for p in points
                            if p["run"] == str(run) and lo <= float(p["elapsed_s"]) <= hi)
                        for run in (1, 2, 3)]
    return result


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("root", nargs="?", type=Path, default=HERE.parents[4])
    root = arg.parse_args().root
    result = dict(weights=weights(root), attention=attention(), sampled_device_MiB=stage_samples(root))
    print(json.dumps(result, indent=2, sort_keys=True))
