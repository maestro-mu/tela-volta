"""Verify the identity of each replay and retain counters only."""
import csv
from pathlib import Path

TARGETS = [
    ("means",0,484,(128,1,1)), ("means",1,484,(128,1,1)),
    ("anchor",0,1,(128,1,1)), ("scores",0,31*31,(16,16,1)),
    ("select_keys",0,484,(512,1,1)), ("complement",0,484,(512,1,1)),
    ("summarize",0,484,(128,1,1)), ("convert",0,496,(128,1,1))]


def extract():
    for kernel, skip, grid, block in TARGETS:
        dims = (31,31,56) if kernel == "scores" else (56,1,1) if kernel == "anchor" else (496*56,1,1) if kernel == "convert" else (484,56,1)
        lines = Path(f"tmp/full-{kernel}-{skip}.log").read_text().splitlines()
        if any("==ERROR==" in line for line in lines):
            raise ValueError(lines[-5:])
        start = next(i for i, line in enumerate(lines) if line.startswith('"ID",'))
        found = {}
        for row in csv.DictReader(lines[start:]):
            if not row["ID"].isdigit():
                continue
            if not (row["Process Name"] == "l0" and row["CC"] == "7.0" and
                    row["Grid Size"] == str(dims) and row["Block Size"] == str(block) and
                    kernel in row["Kernel Name"]):
                raise ValueError(row)
            key = row["Metric Name"]
            value = float(row["Metric Value"].replace(",", ""))
            if key in found:
                raise ValueError(key)
            found[key] = value
            yield "full", ("pool" if skip else kernel), key, row["Metric Unit"], value
        if len(found) != 15 or found["sm__ctas_launched.sum"] != grid*56:
            raise ValueError(found)


if __name__ == "__main__":
    rows = list(extract())
    with open("counters.csv","w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["case","kernel","metric","unit","value"])
        w.writerows(rows)
    print(len(rows), "metrics")
