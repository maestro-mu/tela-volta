"""Check launch identity and save only counter results, without replay time."""
import csv
from pathlib import Path
from performance import check


def collect():
    for group in ("compute", "memory", "stalls"):
        for kind, kernel, grid in (("M", "mask_float<1>", 484), ("S", "add_summary", 1935)):
            lines = Path(f"tmp/{group}-{kind}.log").read_text().splitlines()
            check(not any("==ERROR==" in line for line in lines))
            start = next(i for i, line in enumerate(lines) if line.startswith('"ID",'))
            check(any(line.startswith(f"full,30950,56,p20,{kind},0,") for line in lines))
            for row in csv.DictReader(lines[start:]):
                check(row["Process Name"] == "l0" and row["CC"] == "7.0")
                check(row["Grid Size"] == f"({grid}, 56, 1)" and row["Block Size"] == "(128, 1, 1)")
                check(kernel in row["Kernel Name"])
                yield [group, kind, kernel, row["Metric Name"], row["Metric Unit"],
                       row["Metric Value"].replace(",", "")]


if __name__ == "__main__":
    data = list(collect())
    with open("counters.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("group variant kernel metric unit value".split())
        writer.writerows(data)
    print(len(data), "counter values")
