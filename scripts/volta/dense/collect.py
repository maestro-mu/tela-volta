"""Export only aggregate counters and numeric/timing records, never tensors."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

public = Path("public")
public.mkdir(exist_ok=True)
variants = Path("variants").read_text().split()
primary = "k64" in variants
kernels = ["full", "mixed_full", "semantic"]
fields = {
    "duration_ns": "gpu__time_duration.sum",
    "ctas": "sm__ctas_launched.sum",
    "hmma": "sm__inst_executed_pipe_tensor_op_hmma.sum",
    "tensor_pct": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "eligible": "smsp__warps_eligible.avg.per_cycle_active",
    "long_scoreboard_pct": "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "short_scoreboard_pct": "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "barrier_pct": "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "bank_ld": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "bank_st": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "bank_atom": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_atom.sum",
    "config_B": "launch__shared_mem_config_size",
    "read_B": "dram__bytes_read.sum",
    "write_B": "dram__bytes_write.sum",
    "l2_pct": "lts__t_sector_hit_rate.pct",
    "local": "sm__sass_inst_executed_op_local.sum",
    "instructions": "smsp__inst_executed.sum",
    "alu": "smsp__inst_executed_pipe_alu.sum",
    "registers": "launch__registers_per_thread",
    "dynamic_B": "launch__shared_mem_per_block_dynamic",
    "static_B": "launch__shared_mem_per_block_static",
}


def counters(rep):
    suffix = f"-{rep}"
    rows = 30950
    for layout in variants:
        for case in (("ordinary", "mixed") if rep == 1 else ("ordinary",)):
            path = Path(f"tmp/{rows}-{case}-{layout}{suffix}.log")
            lines = path.read_text().splitlines()
            start = next(i for i, line in enumerate(lines) if line.startswith('"ID",'))
            values = {}
            for row in csv.DictReader(lines[start:]):
                if not row["ID"].isdigit():
                    continue
                name = kernels[int(row["ID"])]
                expected = ("" if layout == "current" or name == "semantic" else layout + "_") + name
                if (row["Process Name"] != "l0" or row["CC"] != "7.0" or
                        row["Block Size"] != "(128, 1, 1)" or
                        not re.search(rf"\b{expected}\b", row["Kernel Name"])):
                    raise ValueError(row)
                dims = tuple(map(int, re.findall(r"\d+", row["Grid Size"])))
                item = values.setdefault(name, {"grid": "x".join(map(str, dims))})
                metric = row["Metric Name"]
                if metric in item or (metric == fields["duration_ns"] and row["Metric Unit"] not in ("ns", "nsecond")):
                    raise ValueError(row)
                item[metric] = float(row["Metric Value"].replace(",", ""))
            for k in kernels:
                v = values[k]
                if set(v) != set(fields.values()) | {"grid"}:
                    raise ValueError(v)
                yield [rep, rows, case, layout, k, v["grid"], *(v[m] for m in fields.values())]


def readings():
    with open("telemetry.csv") as f:
        samples = [row for row in csv.reader(f, skipinitialspace=True) if len(row) == 9]
    stats = {"gpu": samples[0][1], "driver": samples[0][2], "samples": len(samples)}
    for index, name in enumerate(("temperature_C", "sm_MHz", "memory_MHz", "power_W", "busy_pct", "used_MiB"), 3):
        values = [float(row[index]) for row in samples]
        stats[name] = {"min": min(values), "mean": math.fsum(values) / len(values), "max": max(values)}
    return stats


def build_info():
    check = json.loads(Path("spills.json").read_text())
    if check["arches"] != ["sm_70"] or check["spills"] or check["hot_spill_count"]:
        raise ValueError("unexpected arch or spill")
    hashes = {}
    logs = Path("build.log").read_text()
    for name in ["l0", "oracle", *(v + ".cu" for v in variants), *map(str, Path(".").glob("*_fmha.h"))]:
        digest = hashlib.sha256(Path(name).read_bytes()).hexdigest()
        if f"{digest}  {name}" not in logs:
            raise ValueError(name)
        hashes[name] = digest
    hashes["core"] = re.search(r"([a-f0-9]{64})  .*libtela_core.a", logs)[1]
    if primary:
        hashes["quality"] = hashlib.sha256(Path("quality").read_bytes()).hexdigest()
    with (public / "ptxas.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("variant,kernel,linked,regs,stack,spill_stores,spill_loads".split(","))
        for name in [*variants, "late"]:
            text = Path(f"tmp/{name}.log").read_text()
            for block in text.split("Compiling entry function ")[1:]:
                symbol = block.split("'")[1]
                kind = ("diagnostic" if "ILb1E" in symbol else "plain") if "semantic" in symbol else (
                    "mixed_full" if "mixed_full" in symbol else "full")
                regs = re.search(r"Used (\d+) registers", block)[1]
                sizes = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", block)
                if name != "late":
                    entry, = [e for e in check["all"] if e["mangled"] == symbol]
                    if entry["regs"] != int(regs) or any(entry[k] for k in ("stl", "ldl", "local", "stack")):
                        raise ValueError(entry)
                writer.writerow([name, kind, int(name != "late"), regs, *sizes.groups()])
    return dict(pins=logs.splitlines()[:4], sha256=hashes, arch="sm_70", checked=check["total_entries"],
                hot_spills=check["hot_spill_count"])


def export():
    totals = {"build": build_info(), "timing": readings(), "component_sha256": {}}
    with (public / "oracle.csv").open("w", newline="") as f:
        columns = "q k h kv d dv b layout raw_max raw_l2 raw_p99 near0 raw_lse prepared_max prepared_lse head_max row_max graph_diff".split()
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["variant", "case", *columns])
        for variant in variants:
            output = Path(f"tmp/oracle-{variant}.log").read_bytes()
            totals["component_sha256"][variant] = hashlib.sha256(output).hexdigest()
            for line in output.decode().splitlines():
                if line.startswith("component ") and " graph_diff=" in line:
                    _, name, *items = line.split()
                    metrics = dict(item.split("=") for item in items)
                    table.writerow([variant, name, *(metrics[k] for k in columns)])
    with (public / "counters.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["rep", "rows", "case", "variant", "kernel", "grid", *fields])
        for rep in (1, 2, 3):
            writer.writerows(counters(rep))
    for file in ("samples", "edges", "shapes", "real", "occupancy", "storage", "live"):
        shutil.copyfile(f"{file}.csv", public / f"{file}.csv")
    if primary:
        # Only FP32 outputs are subject to the A-E acceptance tests.
        with open("quality.csv") as raw, (public / "quality.csv").open("w", newline="") as f:
            rows = csv.DictReader(raw)
            result = csv.DictWriter(f, fieldnames=rows.fieldnames, lineterminator="\n")
            result.writeheader()
            for row in rows:
                if row["comparison"] in ("conversion", "delta"):
                    row["pass"] = ""
                result.writerow(row)
        with (public / "audit.csv").open("w") as f:
            print("case,rows,rows_checked,worst_scaled_abs", file=f)
            for line in Path("quality.log").read_text().splitlines():
                if line.startswith("audit,"):
                    print(line[6:], file=f)
    stages = "resources focus edges shapes timing real oracle sanitize profile".split()
    if primary:
        stages.append("quality")
    with (public / "checks.log").open("w") as log:
        if primary:
            for line in Path("cpu.log").read_text().splitlines():
                if " Passed " in line or "tests passed" in line:
                    print(line.rstrip(), file=log)
        for stage in stages:
            lines = Path(stage + ".log").read_text().splitlines()
            if f"after {stage}" not in lines:
                raise ValueError(stage)
            for line in lines:
                if (line.startswith(("before ", "after ", "2026/", "SwapFree:", "Version ")) or
                        line in ("memcheck", "initcheck", "racecheck", "synccheck") or
                        "SUMMARY:" in line or (stage == "oracle" and
                        (line in variants or "volta_component" in line))):
                    print(line.rstrip(), file=log)
    (public / "environment.json").write_text(json.dumps(totals, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    export()
