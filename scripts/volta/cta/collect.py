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
variants = "current query head g4 g16 g64 g128 q64".split()
kernels = ["full", "mixed_full", "semantic"]
fields = {
    "duration_ns": "gpu__time_duration.sum",
    "ctas": "sm__ctas_launched.sum",
    "hmma": "sm__inst_executed_pipe_tensor_op_hmma.sum",
    "tensor_pct": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "eligible": "smsp__warps_eligible.avg.per_cycle_active",
    "long_scoreboard_pct": "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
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
    suffix = "" if rep == 1 else f"-{rep}"
    for rows in ((734, 30950) if rep == 1 else (30950,)):
        for layout in (variants if rep == 1 else ("current", "query", "head", "g64", "q64")):
            for case in (("ordinary", "mixed") if rep == 1 else ("ordinary",)):
                path = Path(f"tmp/{rows}-{case}-{layout}{suffix}.log")
                lines = path.read_text().splitlines()
                start = next(i for i, line in enumerate(lines) if line.startswith('"ID",'))
                values = {}
                for row in csv.DictReader(lines[start:]):
                    if not row["ID"].isdigit():
                        continue
                    name = kernels[int(row["ID"])]
                    expected = ("" if layout == "current" else "mapped_") + name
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


def resources():
    spills = json.loads(Path("spills.json").read_text())
    if spills["arches"] != ["sm_70"] or spills["hot_spill_count"] or spills["spills"]:
        raise ValueError("unexpected arch or spill")
    data = {}
    current = None
    for line in Path("tmp/sass").read_text().splitlines():
        if "Function :" in line:
            match = re.search(r"::((?:mapped_)?(?:mixed_full|full|semantic<(?:true|false)>))\(", line)
            current = None
            if match:
                name = match[1]
                record, = [v for v in spills["all"] if v["name"] == "tela::attn::compat::" + name]
                current = {k: record[k] for k in ("regs", "smem", "stack", "local", "stl", "ldl")}
                current.update(hmma=0, imad=0, ctaid=0)
                data[name] = current
        elif current is not None:
            current["hmma"] += "HMMA.884.F32.F32" in line
            current["imad"] += "IMAD" in line
            current["ctaid"] += "SR_CTAID." in line
    if len(data) != 8 or not all(v["hmma"] for v in data.values()):
        raise ValueError(data)
    return {"arch": "sm_70", "checked": spills["total_entries"], "hot_spills": spills["hot_spill_count"],
            "kernels": data}


def provenance():
    build = Path("build.log").read_text()
    hashes = {}
    for name in ("l0", "oracle", "mapped.cu", "mapped_fmha.h"):
        digest = hashlib.sha256(Path(name).read_bytes()).hexdigest()
        if f"{digest}  {name}" not in build:
            raise ValueError(name)
        hashes[name] = digest
    hashes["libtela_core.a"] = re.search(r"([a-f0-9]{64})  .*libtela_core.a", build)[1]
    return {"pins": build.splitlines()[:4], "sha256": hashes, **resources()}


def readings():
    with open("telemetry.csv") as f:
        samples = [row for row in csv.reader(f, skipinitialspace=True) if len(row) == 9]
    stats = {"gpu": samples[0][1], "driver": samples[0][2], "samples": len(samples)}
    for index, name in enumerate(("temperature_C", "sm_MHz", "memory_MHz", "power_W", "busy_pct", "used_MiB"), 3):
        values = [float(row[index]) for row in samples]
        stats[name] = {"min": min(values), "mean": math.fsum(values) / len(values), "max": max(values)}
    return stats


def export():
    totals = {"build": provenance(), "timing": readings()}
    reference = Path("tmp/oracle-current.log").read_bytes()
    for layout in variants:
        if Path(f"tmp/oracle-{layout}.log").read_bytes() != reference:
            raise ValueError(f"component suite output changed for {layout}")
    totals["oracle_log_sha256"] = hashlib.sha256(reference).hexdigest()
    with (public / "oracle.csv").open("w", newline="") as f:
        columns = "q k h kv d dv b layout raw_max raw_l2 raw_p99 near0 raw_lse prepared_max prepared_lse head_max row_max graph_diff".split()
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["case", *columns])
        for line in reference.decode().splitlines():
            if line.startswith("component ") and " graph_diff=" in line:
                _, name, *items = line.split()
                metrics = dict(item.split("=") for item in items)
                table.writerow([name, *(metrics[k] for k in columns)])
    with (public / "counters.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["rep", "rows", "case", "layout", "kernel", "grid", *fields])
        for rep in (1, 2, 3):
            writer.writerows(counters(rep))
    for file in ("samples", "edges", "shapes", "real"):
        shutil.copyfile(f"{file}.csv", public / f"{file}.csv")
    stages = "focus edges shapes timing real oracle sanitize profile repeat".split()
    with (public / "checks.log").open("w") as log:
        for line in Path("cpu.log").read_text().splitlines():
            if " Passed " in line or "tests passed" in line:
                print(line.rstrip(), file=log)
        for stage in stages:
            lines = Path(stage + ".log").read_text().splitlines()
            if stage == "repeat":
                print("counter repeat", file=log)
            if f"after {'profile' if stage == 'repeat' else stage}" not in lines:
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
