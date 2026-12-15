"""Use the same checked Nsight invocation for a separate SASS pass."""
import csv
from pathlib import Path
import re
import subprocess

import collect

fields = {"ctas": "sm__ctas_launched.sum"}
for op in ("ld", "st"):
    fields[op + "_pct"] = f"smsp__sass_average_data_bytes_per_sector_mem_global_op_{op}.pct"
    fields[op + "_B"] = f"smsp__sass_data_bytes_mem_global_op_{op}.sum"
    fields[op + "_sectors"] = f"smsp__sass_l1tex_t_sectors_pipe_lsu_mem_global_op_{op}.sum"


def measure():
    # Keep the binary checks, guard, metric validation, probe, TMPDIR and
    # cleanup from the local layout harness. Only the metric set and list
    # of synthetic cases change. One pass per condition.
    script = Path("profile.sh").read_text()
    start = script.index("metrics=(")
    check = script.index("for metric in")
    end = script.index("for rep in")
    script = script[:start] + "metrics=(" + " ".join(fields.values()) + ")\n" + script[check:end]
    script = script.replace("metrics+=(launch__registers_per_thread launch__shared_mem_per_block_dynamic "
                            "launch__shared_mem_per_block_static launch__shared_mem_config_size)", "")
    script += """
for n in 734 30950; do
  for index in "${variants[@]}"; do
    for kind in ordinary mixed; do
      profile "$n" "$kind" "$index" "$group" "tmp/sass-$n-$kind-$index.log"
    done
  done
done
"""
    Path("tmp/transactions.sh").write_text(script)
    runner = Path("gpu.sh").read_text().replace("profile) bash profile.sh", "transactions) bash tmp/transactions.sh")
    with Path("transactions.log").open("w") as log:
        subprocess.run(["bash", "-s", "--", "transactions"], input=runner, stdout=log,
                       stderr=subprocess.STDOUT, text=True, check=True)


def result(n, case, v):
    path = Path(f"tmp/sass-{n}-{case}-{v}.log")
    lines = path.read_text().splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith('"ID",'))
    pack = list(v[5:]) if v.startswith("head_") and not Path("prepare.cu").exists() else []
    seq = ["pack_" + p for p in pack] + ["full", "mixed_full", "semantic"]
    rows = {k: {} for k in seq}
    for r in csv.DictReader(lines[at:]):
        if not r["ID"].isdigit():
            continue
        name = seq[int(r["ID"])]
        expected = "pack_rows" if name.startswith("pack_") else name
        if name == "semantic" and Path("prepare.cu").exists() and v.startswith("head_"):
            expected = "stored_semantic"
        if name in ("full", "mixed_full") and v != "current":
            expected = v + "_" + name
        values = rows[name]
        metric = r["Metric Name"]
        if (r["Process Name"] != "l0" or r["CC"] != "7.0" or
                not re.search(rf"\b{expected}\b", r["Kernel Name"]) or metric in values):
            raise ValueError(r)
        values[metric] = r["Metric Value"].replace(",", "")
    for name, values in rows.items():
        if set(values) != set(fields.values()):
            raise ValueError(values)
        yield [n, case, v, name, *(values[m] for m in fields.values())]


if __name__ == "__main__":
    measure()
    with Path("public/transactions.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["rows", "case", "variant", "kernel", *fields])
        for n in (734, 30950):
            for v in collect.variants:
                for case in ("ordinary", "mixed"):
                    writer.writerows(result(n, case, v))
    with Path("public/transactions.log").open("x") as out:
        for line in Path("transactions.log").read_text().splitlines():
            if line.startswith(("before ", "after ", "2026/", "SwapFree:", "Version ")):
                print(line, file=out)
