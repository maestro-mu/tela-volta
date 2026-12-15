"""Read-only CUDA 12.9 nvprof traces. Count kernels by block, without host/API waiting."""
from bisect import bisect_left
from collections import Counter
import csv
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path.home() / "tela-phase4a"))
from trace import read_activities, MS

COLUMNS = ("dense_full dense_mixed dense_semantic visibility transform scale_qk scale_v check_restore "
           "project_partition map routing make_summary fused_exact_summary selected apply_summary other").split()
CATEGORIES = {
    "full": "dense_full", "mixed_full": "dense_mixed", "semantic": "dense_semantic",
    "key_metadata": "visibility", "visibility": "visibility", "transform_rows": "transform",
    "quantize_rows": "scale_qk", "quantize_values": "scale_v", "value_peaks": "scale_v",
    "value_scale": "scale_v", "pack_v": "scale_v", "mapping": "map",
    "check_output": "check_restore", "finish": "check_restore", "check_result": "check_restore",
    "restore_scatter": "check_restore", "invalidate": "check_restore",
    "means": "routing", "scores": "routing", "select_keys": "routing", "complement": "routing", "cluster": "routing",
    "anchor": "make_summary", "summarize": "make_summary", "convert": "make_summary",
    "fused": "fused_exact_summary", "selected": "selected", "apply": "apply_summary",
}
PERM_BYTES = 30240 * 56 * 4


def interval(records):
    times = [r.start for r in records]
    return lambda a, b: records[bisect_left(times, a):bisect_left(times, b)]


def blocks(label, path, stats):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        _, kernels, copies, _, events = read_activities(db)
    ks, cp = interval(kernels), interval(sorted(copies))
    # Same 5 step, 3 head, 51 block events as Phase 4A. Ignore copy stream events.
    count = Counter(i for _, i, _ in events)
    repeated = [e for e in events if count[e[1]] == 8]
    pattern = [0, 1, *range(8, 59), 2, 5, 6, 7, 3, 4]
    anchor = repeated[0][1]
    assert [i-anchor for _, i, _ in repeated] == pattern*8, count
    for step in range(8):
        marks = [t for t, _, _ in repeated[step*59+2:step*59+53]]
        for block, (a, b) in enumerate(zip(marks, marks[1:])):
            expected = "dense" if label[0] == "A" or step < 2 else "hit" if label[0] == "C" and step % 2 else "miss"
            ns, names = Counter(), Counter()
            projecting = False
            for k in ks(a, b):
                short = k.name.split("::")[-1].split("<")[0]
                if short == "sample_q":
                    projecting = True
                if short == "mapping":
                    projecting = False
                if projecting:  # Includes the two internal cuBLAS FP64 multiplications.
                    key = "project_partition"
                elif k.name.startswith("attn::compat::"):
                    key = CATEGORIES[short]
                else:
                    key = "other"
                names[short] += 1
                ns[key] += k.end-k.start
            assert not projecting and names["project_kernel"] == 1
            if expected == "dense":
                assert names["full"] == names["mixed_full"] == names["semantic"] == 1 and not names["fused"]
            else:
                assert names["fused"] == names["selected"] == names["select_keys"] == names["mapping"] == 1
                assert names["sample_q"] == int(expected == "miss") and not names["full"]
            transfers = Counter()
            for c in cp(a, b):
                if c.bytes == PERM_BYTES and c.name in ("H2D", "D2H"):
                    transfers[c.name] += c.end - c.start
                elif c.name == "D2H":
                    transfers["observer"] += c.end - c.start
                elif c.name == "D2D":
                    transfers["D2D"] += c.end - c.start
            assert bool(transfers["H2D"]) == (expected == "hit")
            assert bool(transfers["D2H"]) == (label[0] == "C" and expected == "miss")
            native = stats["steps"][step]["block_ms"][block]
            assert abs(native - (b-a)/MS) < 1
            yield dict(run=label, step=step, block=block, route=expected, native_ms=native, event_ms=(b-a)/MS,
                       **{c+"_ms": ns[c]/MS for c in COLUMNS},
                       **{c+"_ms": transfers[c]/MS for c in ("H2D", "D2H", "D2D", "observer")})


def main():
    rows = []
    for label in sys.argv[1:] or "ABC":
        root = Path("profiles", label)
        data = list(blocks(label, root / "clip.nvvp", json.loads((root / "stats.json").read_text())))
        rows.extend(data)
        for phase in ("dense", "miss", "hit"):
            group = [r for r in data if r["route"] == phase]
            if group:
                print(label, phase, len(group), {k: round(sum(r[k] for r in group)/len(group), 3)
                                                for k in data[0] if k.endswith("_ms")})
    with Path("public/blocks.csv").open("w") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
