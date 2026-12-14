"""Verify the identity of each replay and retain counters only."""
import csv
from pathlib import Path

TARGETS = [("full","fast",484), ("full","add_summary",1935), ("v","fast",484),
           ("v","restore_values",1024), ("qk","selected",484), ("qk","merge_scaled",1935)]


def extract():
    for name, kernel, grid in TARGETS:
        lines = Path(f"tmp/{name}-{kernel}.log").read_text().splitlines()
        if any("==ERROR==" in line for line in lines):
            raise ValueError(lines[-5:])
        start = next(i for i, line in enumerate(lines) if line.startswith('"ID",'))
        found = {}
        for row in csv.DictReader(lines[start:]):
            if not row["ID"].isdigit():
                continue
            if not (row["Process Name"] == "l0" and row["CC"] == "7.0" and
                    row["Grid Size"] == f"({grid}, 56, 1)" and row["Block Size"] == "(128, 1, 1)" and
                    kernel in row["Kernel Name"]):
                raise ValueError(row)
            key = row["Metric Name"]
            value = float(row["Metric Value"].replace(",", ""))
            if key in found:
                raise ValueError(key)
            found[key] = value
            yield name, kernel, key, row["Metric Unit"], value
        if len(found) != 12 or found["sm__ctas_launched.sum"] != grid*56:
            raise ValueError(found)


if __name__ == "__main__":
    rows = list(extract())
    with open("counters.csv","w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["case","kernel","metric","unit","value"])
        w.writerows(rows)
    print(len(rows), "metrics")
