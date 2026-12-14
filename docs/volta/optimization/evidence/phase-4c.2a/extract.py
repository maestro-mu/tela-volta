"""Extract only launch identity, units and measured values from single-launch ncu CSV."""
import csv
from pathlib import Path

from performance import check


def collect():
    for group in ("compute", "memory", "stalls", "locality"):
        for label, kernel in (("A", "dense_body"), ("B", "mask_only"),
                              ("C", "mask_float<1>"), ("all", "mask_float<1>")):
            control = group == "locality"
            if control and label != "C":
                continue
            path = Path("tmp/locality.log" if control else f"tmp/{group}-{label}.log")
            lines = path.read_text().splitlines()
            check(not any("==ERROR==" in line for line in lines))
            fields = next(i for i, line in enumerate(lines) if line.startswith('"ID",'))
            mode = {"A": "dense", "all": "all"}.get(label, "p20")
            if control:
                mode = "fixed"
            fixture = "locality" if control else "full"
            variant = "C" if label == "all" else label
            check(any(line.startswith(f"{fixture},30950,56,{mode},{variant},0,") for line in lines))
            for row in csv.DictReader(lines[fields:]):
                check(row["ID"] == "0" and row["Process Name"] == "l0")
                check(row["CC"] == "7.0" and row["Grid Size"] == "(484, 56, 1)")
                check(row["Block Size"] == "(128, 1, 1)" and kernel in row["Kernel Name"])
                yield [group, variant, mode, kernel, row["Metric Name"], row["Metric Unit"],
                       row["Metric Value"].replace(",", "")]


if __name__ == "__main__":
    data = list(collect())
    with open("counters.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["group", "variant", "mode", "kernel", "metric", "unit", "value"])
        writer.writerows(data)
    print(len(data), "counter values")
