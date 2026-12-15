"""Recompute Phase 4D.2 tables and validate completeness without CUDA."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median, mean

here = Path(__file__).resolve().parent
root = here.parents[2]
evidence = root / "docs/volta/optimization/evidence/phase-4d.2"
cases = ("ordinary", "mixed")
lengths = (734, 30950)
stress = "v_only round vanish cancel split zero subnormal rnzero".split()
series = {"": "current slim demand reuse compact sync joint k64".split(),
          "pairs": "current demand direct shared".split()}


def require(value, where):
    if not value:
        raise ValueError(where)


def read(base, name):
    with (base / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def compare(path, content, write):
    if write:
        with path.open("x", newline="\n", encoding="utf8") as f:
            f.write(content)
    require(path.read_text(encoding="utf8") == content, path)


def table(base, name, rows, write):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    for row in rows:
        writer.writerow(f"{v:.12g}" if isinstance(v, float) else v for v in row)
    compare(base / (name + ".csv"), buf.getvalue(), write)


def timings(base, variants, write):
    values = {}
    for row in read(base, "samples"):
        n, r, p = (int(row[k]) for k in ("rows", "round", "position"))
        v = row["variant"]
        require(0 <= r < 16 and 0 <= p < len(variants) and v == variants[(p + 3*r) % len(variants)], row)
        key = n, row["case"], v, r
        core, total = float(row["ms"]), float(row["total_ms"])
        require(key not in values and 0 < core < total < math.inf, row)
        values[key] = core, total, int(row["scratch_B"])
    require(len(values) == len(variants)*64, "timing count")
    out = ["rows case variant n median_ms mean_ms min_ms max_ms TFLOPS paired_ms wins total_ms total_paired_ms total_wins scratch_B".split()]
    times = {}
    for n in lengths:
        for case in cases:
            for v in variants:
                a, b, scratch = zip(*(values[n, case, v, i] for i in range(16)))
                da = [t - values[n, case, "current", i][0] for i, t in enumerate(a)]
                db = [t - values[n, case, "current", i][1] for i, t in enumerate(b)]
                require(all(s == values[n, case, "current", 0][2] > 0 for s in scratch), v)
                t = median(a)
                out.append([n, case, v, len(a), t, mean(a), min(a), max(a), 4*n*n*56*128/t/1e9,
                            median(da), sum(d < 0 for d in da), median(b), median(db), sum(d < 0 for d in db), scratch[0]])
                if n == 30950 and case == "ordinary":
                    times[v] = t, median(b)
    table(base, "summary", out, write)
    return times


def routes(write):
    old = evidence.parent / "phase-4c.4"
    blocks = {(r["run"], r["step"], r["block"]): r for r in read(old, "blocks")}
    routes = read(old, "routes")
    out = ["run group blocks heads corrected fraction_pct full_s mixed_full_s semantic_s".split()]
    weights = {}
    for run in ("A", "B", "C", "Aalt", "Calt"):
        data = [r for r in routes if r["run"] == run and r["route"] == "dense"]
        count = 400 if run.startswith("A") else 100
        require(len(data) == count, run)
        for r in data:
            require((int(r["q_mask"], 16) | int(r["k_mask"], 16)).bit_count() == int(r["scaled_heads"]), r)
            require(not int(r["scaled_heads"]) or r["block"] in ("45", "48", "49"), r)
        for group in ("all", "ordinary", "45", "48", "49"):
            rows = [r for r in data if group == "all" or r["block"] == group or
                    (group == "ordinary" and r["scaled_heads"] == "0")]
            corrected = sum(int(r["scaled_heads"]) for r in rows)
            times = ["", "", ""]
            if not run.endswith("alt"):
                stage = [blocks[run, r["step"], r["block"]] for r in rows]
                times = [sum(float(r[k]) for r in stage)/1000
                         for k in ("dense_full_ms", "dense_mixed_ms", "dense_semantic_ms")]
            out.append([run, group, len(rows), 56*len(rows), corrected, 100*corrected/(56*len(rows)), *times])
            if group == "all":
                weights[run] = count, count - corrected/56
    table(evidence, "semantic", out, write)
    return weights


def project(base, times, weights, write):
    out = ["variant run dense_blocks unweighted_s fast_weighted_s total_weighted_s".split()]
    for v, (ms, total) in times.items():
        for run, (n, w) in weights.items():
            delta = (times["current"][0] - ms) / 1000
            out.append([v, run, n, n*delta, w*delta, w*(times["current"][1] - total)/1000])
    table(base, "projection", out, write)


def regressions(base, variants):
    total = 0
    for name in ("edges", "shapes", "real"):
        def key(r):
            return r["case"], int(r["rows"]), r["policy"]

        def data(r):
            return tuple(r[k] for k in ("batches", "heads", "kv_heads", "admission", "warnings",
                                         "corrected_heads", "out_words", "lse_words"))

        old = {key(r): data(r) for r in read(evidence.parent / "phase-4d.1", name) if r["layout"] == "query"}
        require(len(old) == {"edges": 57, "shapes": 12, "real": 36}[name], name)
        expected = set(old)
        if name == "edges":
            expected |= {(c, 129, p) for c in stress for p in ("normal", "diagnostic", "strict")}
        pending = {(k, v) for k in expected for v in variants[1:]}
        for row in read(base, name):
            v = row["variant"]
            pending.remove((key(row), v))
            if key(row) in old:
                require(data(row) == old[key(row)], row)
            else:
                flags = 64 if row["case"] == "v_only" else 0
                require(int(row["admission"]) == (flags if row["policy"] == "strict" else 0) and
                        int(row["warnings"]) == (flags if row["policy"] == "diagnostic" else 0) and
                        row["corrected_heads"] == "0", row)
            for field in ("status_diff", "scale_diff", "scratch_diff", "semantic_diff"):
                require(int(row[field]) == 0, row)
            exact = (v != "k64" or int(row["admission"]) or row["heads"] != row["kv_heads"] or
                     row["case"] in ("prefix", "empty_prefix", "causal", "weighted", "mask"))
            for field in ("out", "lse"):
                diff = int(row[field + "_diff"])
                require(0 <= diff <= int(row[field + "_words"]) and (not exact or diff == 0), row)
            total += 1
        require(not pending, pending)
    print(base.name, total, "regression rows")


def quality(write):
    groups = {}
    modes = "operand_current operand_k64 raw_current raw_k64 conversion delta".split()
    for r in read(evidence, "quality"):
        key = tuple(r[k] for k in ("case", "rows", "batch", "head", "group"))
        mode = r["comparison"]
        require(mode in modes and mode not in groups.setdefault(key, {}), r)
        rel, cos, err, peak, lse = (float(r[k]) for k in ("relative", "cosine", "max_abs", "peak", "lse"))
        cat = r["class"]
        require(cat in "ABCD" and r["nonfinite"] == "0", r)
        ok = err <= .01 * max(1., peak) and lse <= .01 and (
            (cat == "A" and rel <= .002 and cos >= .99999) or
            (cat == "B" and peak == err == 0) or (cat == "C" and err == peak and rel == 1))
        if mode in ("conversion", "delta"):
            require(r["pass"] == "", r)
        else:
            require(ok == bool(int(r["pass"])), r)
        groups[key][mode] = r
    expected = set()
    for name in ("edges", "shapes", "real"):
        for row in read(evidence, name):
            if row["policy"] != "normal" or row["variant"] != "k64" or int(row["admission"]) or not int(row["rows"]):
                continue
            if row["case"] in ("prefix", "empty_prefix", "causal", "weighted", "mask"):
                continue
            real = name == "real"
            for batch in range(int(row["batches"])):
                for head in ([0, 27, 55] if real else range(int(row["heads"]))):
                    for group in (["text", "audio", "video", "sheet"] if real else ["all"]):
                        expected.add((row["case"], row["rows"], str(batch), str(head), group))
    require(set(groups) == expected and len(groups) == 448, set(groups) ^ expected)
    report = ["subset mode groups failed nonfinite max_relative min_cosine max_abs max_lse".split()]
    buckets = {}
    for key, entries in groups.items():
        require(set(entries) == set(modes), key)
        c, n, _, _, group = key
        subset = ("real" if group != "all" else c + "_" + n if c in cases else
                  "stress" if c in stress and c != "v_only" else "edges")
        for mode, r in entries.items():
            require(int(r["queries"]) == dict(text=180, audio=470, video=30240, sheet=60, all=int(n))[group], r)
            buckets.setdefault((subset, mode), []).append(r)
    for (subset, mode), rows in sorted(buckets.items()):
        def extrema(k, func):
            return func((float(r[k]) for r in rows if math.isfinite(float(r[k]))), default=math.nan)
        failed = sum(r["pass"] == "0" for r in rows) if mode not in ("conversion", "delta") else ""
        report.append([subset, mode, len(rows), failed,
                       sum(int(r["nonfinite"]) for r in rows), extrema("relative", max),
                       extrema("cosine", min), extrema("max_abs", max), extrema("lse", max)])
    def failed_groups(mode):
        return {k for k, g in groups.items() if g[mode]["pass"] == "0"}

    for variant, failures in (("current", {"vanish", "split"}), ("k64", {"cancel", "split"})):
        bad = failed_groups("operand_" + variant)
        require(len(bad) == 2 and {k[0] for k in bad} == failures, bad)
    raw = [{k for k in failed_groups("raw_" + v) if k[-1] != "all"} for v in ("current", "k64")]
    require(len(raw[0]) == 11 and raw[0] == raw[1], raw)
    table(evidence, "quality-summary", report, write)
    audit = read(evidence, "audit")
    require(len(audit) == 34 and all(int(r["rows_checked"]) > 0 and
                                   float(r["worst_scaled_abs"]) < 1e-7 for r in audit), "CPU audit")


def resources(base, variants):
    env = json.loads((base / "environment.json").read_text())
    require(env["build"]["arch"] == "sm_70" and env["build"]["hot_spills"] == 0 and
            env["build"]["checked"] == 23 + len(variants)*2, base)
    require(set(env["component_sha256"]) == set(variants), "component coverage")
    for v in variants:
        if v != "k64":
            require(env["component_sha256"][v] == env["component_sha256"]["current"], v)
    log = (base / "checks.log").read_text()
    require(log.count("volta_component ok") == len(variants) and log.count("ERROR SUMMARY: 0 errors") == 3
            and "RACECHECK SUMMARY: 0 hazards" in log, "component or sanitizer")
    if "k64" in variants:
        require("100% tests passed, 0 tests failed out of 13" in log, "CPU tests")
    suite = read(base, "oracle")
    for v in variants:
        rows = [r for r in suite if r["variant"] == v]
        require(len(rows) == 49 and all(int(r["graph_diff"]) == 0 for r in rows), v)
    occ = {}
    for row in read(base, "occupancy"):
        name = row["variant"], row["kernel"]
        a = {k: int(v) for k, v in row.items() if k not in ("variant", "kernel")}
        require(name not in occ and a["sm_regs"] == 65536 and a["sm_bytes"] == 98304 and
                a["max_blocks"] == 32 and a["max_threads"] == 2048 and a["sms"] == 80 and
                a["carveout_pct"] == 100 and not a["local_B"], row)
        regs = ((a["regs"]*32 + 255)//256)*256
        shared = ((a["dynamic_B"] + a["static_B"] + 255)//256)*256
        require(a["ctas"] == min(16, 16384//regs, 98304//shared) == 2, row)
        occ[name] = a
    require(len(occ) == len(variants)*2 + 2, "occupancy count")
    seen = set()
    for row in read(base, "ptxas"):
        name = row["variant"], row["kernel"]
        require(name not in seen, row)
        seen.add(name)
        spills = tuple(int(row[k]) for k in ("stack", "spill_stores", "spill_loads"))
        if name[0] == "late":
            require(row["linked"] == "0" and spills == (48, 40, 40), row)
        else:
            require(row["linked"] == "1" and not any(spills) and int(row["regs"]) == occ[name]["regs"], row)
    require(seen == set(occ) | {("late", k) for k in ("full", "mixed_full")}, "ptxas coverage")
    storage = read(base, "storage")
    require(len(storage) == len(variants) and set(r["variant"] for r in storage) == set(variants), "storage")
    for r in storage:
        size = int(r["scaling"]) + max(int(r["qk"]), int(r["p"]) + int(r["v"]), int(r["epilogue"]))
        require(int(r["output"]) == 256 and occ[r["variant"], "full"]["dynamic_B"] == size, r)
    slots = {(v, k) for v in variants for k in ("full", "mixed_full")}
    for r in read(base, "live"):
        v = r["variant"]
        slots.remove((v, r["kernel"]))
        a = 32 if v == "k64" else 64
        require(int(r["hmma_qk"]) == int(r["ptx_qk"])*4 == 4*a and
                int(r["hmma_pv"]) == int(r["ptx_pv"])*4 == 256 and
                int(r["half"]) == int(r["ptx_half"]) == int(r["score_live"]) == a and
                int(r["output_live"]) == 64 and int(r["local"]) == 0, r)
        require(int(r["qk_peak"]) == sum(int(r[k + "_regs"]) for k in ("score", "pv", "lds", "ldg", "other")), r)
    require(not slots, slots)
    return occ


def counters(base, variants, occ, write):
    launches = {(rep, c, v, k) for rep in (1, 2, 3) for c in cases if rep == 1 or c == "ordinary"
                for v in variants for k in ("full", "mixed_full", "semantic")}
    buckets = {}
    for r in read(base, "counters"):
        v, c, k = r["variant"], r["case"], r["kernel"]
        launches.remove((int(r["rep"]), c, v, k))
        a = occ[("current", "plain") if k == "semantic" else (v, k)]
        require(r["rows"] == "30950" and r["grid"] == "484x56x1" and float(r["ctas"]) == 484*56 and
                float(r["duration_ns"]) > 0 and float(r["config_B"]) == 98304 and float(r["local"]) == 0 and
                float(r["registers"]) == a["regs"] and float(r["dynamic_B"]) == a["dynamic_B"] and
                float(r["static_B"]) == a["static_B"], r)
        heads = ({"full": 56} if c == "ordinary" else {"mixed_full": 41, "semantic": 15}).get(k, 0)
        require(float(r["hmma"]) == 484*heads*4*2048*242, r)
        if heads:
            buckets.setdefault((v, c, k), []).append(r)
    require(not launches, launches)
    fields = list(r)[6:]
    out = [["variant", "case", "kernel", "n", *fields]]
    for key, rows in buckets.items():
        out.append([*key, len(rows), *(median(float(x[k]) for x in rows) for k in fields)])
    table(base, "counter-summary", out, write)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="create new derived tables and manifest once")
    write = parser.parse_args().write
    weights = routes(write)
    for folder, variants in series.items():
        base = evidence / folder
        regressions(base, variants)
        project(base, timings(base, variants, write), weights, write)
        counters(base, variants, resources(base, variants), write)
    quality(write)
    files = [p for p in here.iterdir() if p.is_file()]
    files += [here.parent / "cta" / name for name in ("l0.cpp", "compare.cu")]
    files += [p for p in evidence.rglob("*") if p.suffix in (".csv", ".log", ".json")]
    digest = "".join(hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() +
                     "  " + p.relative_to(root).as_posix() + "\n" for p in sorted(files, key=lambda p: p.as_posix()))
    compare(evidence / "evidence.sha256", digest, write)
    print("768 timed samples, 144 profiled launches, 448 quality groups, checks and hashes OK")


if __name__ == "__main__":
    main()
