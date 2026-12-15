"""Audit Phase 4D.3 records, compute paired effects and regenerate CSVs without CUDA."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
root = here.parents[3]
evidence = root / "docs/volta/optimization/evidence/phase-4d.3"
prior = evidence.parent / "phase-4d.2/pairs"
planes = {"current": 0, "demand": 0, "head_k": 1, "head_v": 2, "head_kv": 3}
lengths = {734: 95042816, 30950: 4007531264}
cases = ("ordinary", "mixed")
policies = ("normal", "strict", "diagnostic")


def require(ok, item):
    if not ok:
        raise ValueError(item)


def read(base, name):
    with (base / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def check_file(path, content, write):
    if write and not path.exists():
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(content)
    require(path.read_text(encoding="utf8") == content, path)


def table(base, name, data, write):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    for row in data:
        writer.writerow([f"{x:.12g}" if isinstance(x, float) else x for x in row])
    check_file(base / (name + ".csv"), out.getvalue(), write)


def regressions(base, variants):
    def key(r):
        return r["case"], int(r["rows"]), r["policy"]

    def data(r):
        return tuple(int(r[k]) for k in ("batches", "heads", "kv_heads", "admission", "warnings",
                                         "corrected_heads", "out_words", "lse_words"))

    count = 0
    for name in ("focus", "edges", "shapes", "real"):
        expected = {} if name == "focus" else {key(r): data(r) for r in read(prior, name) if r["variant"] == "demand"}
        extra = {"focus": [("fast", 65, 1, 2, 2), ("scaled", 65, 1, 4, 4)],
                 "edges": [("gqa", 129, 2, 6, 2), ("causal", 129, 2, 4, 4), ("weighted", 129, 2, 4, 4)]}
        for case, n, b, h, kv in extra.get(name, []):
            for p in policies:
                flag = 64 if case == "scaled" else 0
                expected[case, n, p] = (b, h, kv, flag if p == "strict" else 0, flag if p == "diagnostic" else 0,
                                        2 if flag else 0, b*n*h*128, b*n*h)
        require(len(expected) == {"focus": 6, "edges": 90, "shapes": 12, "real": 36}[name], name)
        pending = {(k, v) for k in expected for v in variants[1:]}
        for r in read(base, name):
            k, v = key(r), r["variant"]
            pending.remove((k, v))
            require(data(r) == expected[k], r)
            fast = (k[1] > 0 and r["heads"] == r["kv_heads"] and
                    k[0] not in ("prefix", "empty_prefix", "causal", "weighted", "mask", "bad_weight"))
            require(int(r["packed_mask"]) == (planes[v] if fast else 0), r)
            require(all(int(r[x + "_diff"]) == 0 for x in ("k", "v", "out", "lse", "status", "scale", "scratch")), r)
            count += 1
        require(not pending, pending)
    earlier = read(base, "before")
    results = [r for file in ("edges", "shapes", "real") for r in read(base, file)]
    checked = 0
    for r, e in zip(results, earlier, strict=True):
        words = int(r["out_words"]) if int(r["admission"]) == 0 else 0
        require(key(r) == key(e) and r["variant"] == e["variant"] and
                int(e["before_diff"]) == 0 and int(e["before_words"]) == words, e)
        checked += words
    log = (base / "before.log").read_text(encoding="utf8")
    require(all("after " + name in log for name in ("edges", "shapes", "real")), log)
    print(base.name, count, "exact comparisons incl. focus,", checked, "FP32 words before restore")


def extra_bytes(store, n, v):
    return 0 if store else planes[v].bit_count() * n * 56 * 128 * 2


def paired(samples, control):
    delta = [x-y for x, y in zip(samples, control, strict=True)]
    wins = sum(x < 0 for x in delta)
    losses = sum(x > 0 for x in delta)
    n = wins + losses
    # Two-sided exact sign test; descriptive only, no multiplicity correction.
    p = min(1., 2*sum(math.comb(n, i) for i in range(min(wins, losses)+1))/2**n)
    return median(delta), wins, p


def timings(base, variants, store, write):
    data = {}
    for r in read(base, "samples"):
        n, i, j = (int(r[k]) for k in ("rows", "round", "position"))
        v = r["variant"]
        require(0 <= i < 16 and 0 <= j < len(variants) and variants[(j + 3*i) % len(variants)] == v, r)
        key = n, r["case"], v, i
        prep, pack, ms, post, total = (float(r[k]) for k in ("prepare_ms", "pack_ms", "ms", "finish_ms", "total_ms"))
        extra = extra_bytes(store, n, v)
        require(key not in data and int(r["extra_B"]) == extra and int(r["scratch_B"]) == lengths[n], r)
        require(min(ms, prep, post) > 0 and (pack > 0 if extra else pack == 0) and
                abs(total - (prep + pack + ms + post)) < 0.001, r)
        data[key] = prep, pack, ms, post, total
    require(len(data) == 64*len(variants), "timing count")
    mem = {}
    for r in read(base, "memory"):
        n, i, v = int(r["rows"]), int(r["rep"]), r["variant"]
        key = n, r["case"], v, i
        extra = extra_bytes(store, n, v)
        require(key not in mem and int(r["extra_B"]) == extra and int(r["scratch_B"]) == lengths[n], r)
        before, alloc, done, after = (int(r[k + "_B"]) for k in ("before", "allocated", "completed", "released"))
        require(0 < before <= max(alloc, done) and alloc - before >= extra and after == before, r)
        mem[key] = max(alloc, done), after-before
    require(len(mem) == 8*len(variants), "memory count")
    expected = {(v, label) for v in variants for label in ("cold", "warm-1")}
    peaks_by_run = {}
    for r in read(base, "residency"):
        expected.remove((r["variant"], r["label"]))
        require(int(r["exit_code"]) == 0 and int(r["orphan_count"]) == 0 and
                float(r["peak_gpu_total_mb"]) >= float(r["peak_vram_mb"]) > 0 and
                float(r["peak_swap_mb"]) == 0 and float(r["vram_leak_mb"]) == 0, r)
        peaks_by_run[r["variant"], r["label"]] = float(r["peak_vram_mb"])
        if r["label"] == "warm-1":
            require(float(r["write_mb"]) == 0, r)
    log = (base / "residency.log").read_text(encoding="utf8")
    require(not expected and "after residency" in log, log)
    for (v, label), peak in peaks_by_run.items():
        delta = peak - peaks_by_run["demand", label]
        extra = extra_bytes(store, 30950, v) / 2**20
        # Same binary and workload. Allow up to 2 MiB of allocation rounding per plane.
        require(extra <= delta <= extra + (2*planes[v].bit_count() if extra else 0), (v, label, delta))
    out = ["rows case variant n prepare_ms pack_ms ms finish_ms total_ms TFLOPS body_delta wins body_p total_delta total_wins total_p total_vs_current_ms scratch_B extra_B peak_used_B max_abs_release_delta_B".split()]
    for n in lengths:
        for c in cases:
            samples = {v: list(zip(*(data[n, c, v, i] for i in range(16)))) for v in variants}
            for v, values in samples.items():
                times = list(map(median, values))
                ref = samples["demand"]
                peaks, changes = zip(*(mem[n, c, v, i] for i in range(2)))
                out.append([n, c, v, 16, *times, 4*n*n*56*128/times[2]/1e9,
                            *paired(values[2], ref[2]), *paired(values[4], ref[4]),
                            paired(values[4], samples["current"][4])[0], lengths[n], extra_bytes(store, n, v),
                            max(peaks), max(map(abs, changes))])
    table(base, "summary", out, write)


def resources(base, variants, store):
    env = json.loads((base / "environment.json").read_text(encoding="utf8"))
    old = json.loads((prior / "environment.json").read_text(encoding="utf8"))
    build = env["build"]
    require(build["arch"] == "sm_70" and build["hot_spills"] == 0 and build["checked"] == (39 if store else 34), build)
    require(build["pins"] == old["build"]["pins"], build["pins"])
    if store:
        first = json.loads((evidence / "environment.json").read_text(encoding="utf8"))
        for name in ("head_k.cu", "head_k_fmha.h", "head_kv.cu", "head_kv_fmha.h"):
            require(build["sha256"][name] == first["build"]["sha256"][name], name)
    else:
        require(build["sha256"]["current.cu"] == old["build"]["sha256"]["current.cu"], "control")
    for name in ("core", "demand.cu", "demand_fmha.h"):
        require(build["sha256"][name] == old["build"]["sha256"][name], name)
    require(set(env["component_sha256"]) == set(variants) and
            set(env["component_sha256"].values()) == {old["component_sha256"]["current"]}, "component log")
    suite = read(base, "oracle")
    control = [list(r.values())[1:] for r in read(prior, "oracle") if r["variant"] == "current"]
    require(len(control) == 49 and len(suite) == 49*len(variants), "oracle size")
    for v in variants:
        require([list(r.values())[1:] for r in suite if r["variant"] == v] == control, v)
    log = (base / "checks.log").read_text(encoding="utf8")
    require(log.count("volta_component ok") == len(variants) and log.count("ERROR SUMMARY: 0 errors") == 3
            and "RACECHECK SUMMARY: 0 hazards" in log and "100% tests passed, 0 tests failed out of 13" in log, log)
    for stage in "resources focus edges shapes timing real oracle sanitize memory profile".split():
        require("before " + stage in log and "after " + stage in log, stage)
    occ = {}
    expected = {(v, k) for v in variants for k in ("full", "mixed_full")}
    expected |= {(v, k) for v in (["current", "head_k", "head_kv"] if store else ["current"])
                 for k in ("plain", "diagnostic")}
    for r in read(base, "occupancy"):
        key = r["variant"], r["kernel"]
        expected.remove(key)
        require(r["ctas"] == "2" and r["local_B"] == "0" and r["sms"] == "80" and
                int(r["dynamic_B"]) == (34304 if "full" in key[1] else 26112), r)
        occ[key] = (int(r["regs"]), int(r["dynamic_B"]), int(r["static_B"]))
    require(not expected, expected)
    if not store:
        occ["pack", "pack_rows"] = (14, 0, 0)
    occ["pack", "check_rows"] = (28, 0, 0)
    seen = set()
    for r in read(base, "ptxas"):
        key = r["variant"], r["kernel"]
        require(key not in seen and int(r["regs"]) == occ[key][0] and r["linked"] == "1" and
                not any(int(r[x]) for x in ("stack", "spill_stores", "spill_loads")), r)
        seen.add(key)
    require(seen == set(occ), seen)
    return occ


def counters(base, variants, store, occ, write):
    expected = set()
    for v in variants:
        kernels = ["full", "mixed_full", "semantic"]
        if not store:
            kernels += [k for i, k in enumerate(("pack_k", "pack_v")) if planes[v] & (1 << i)]
        for n in lengths:
            for c in cases:
                for rep in range(1, 4 if n == 30950 and c == "ordinary" else 2):
                    expected.update((n, c, v, k, rep) for k in kernels)
    transactions = {}
    for r in read(base, "transactions"):
        key = int(r["rows"]), r["case"], r["variant"], r["kernel"]
        require(key not in transactions, r)
        transactions[key] = r
    require(set(transactions) == {k[:-1] for k in expected}, "transaction coverage")
    log = (base / "transactions.log").read_text(encoding="utf8")
    require("before transactions" in log and "after transactions" in log, log)
    buckets = {}
    for r in read(base, "counters"):
        n, c, v, k = int(r["rows"]), r["case"], r["variant"], r["kernel"]
        expected.remove((n, c, v, k, int(r["rep"])))
        pack = k.startswith("pack_")
        semantic = k == "semantic"
        q = math.ceil(n / 64)
        x = math.ceil(n / 16) if pack else q
        owner = (v if store and planes[v] else "current", "plain") if semantic else (v, k)
        # pack_rows has 14 in ptxas/cuobjdump, 16 in launch__registers_per_thread.
        attrs = (16, 0, 0) if pack else occ[owner]
        require(tuple(float(r[f]) for f in ("registers", "dynamic_B", "static_B")) == attrs, r)
        require(r["grid"] == f"{x}x56x1" and float(r["ctas"]) == x*56 and float(r["local"]) == 0 and
                float(r["duration_ns"]) > 0 and all(math.isfinite(float(i)) for i in list(r.values())[6:]), r)
        heads = ({"full": 56} if c == "ordinary" else {"mixed_full": 41, "semantic": 15}).get(k, 0)
        tile = 64 if semantic else 128
        tiles = math.ceil(n / tile)
        hmma = q*heads*4*(tiles*tile*8 + math.ceil(n/32)*256)
        require(float(r["hmma"]) == hmma, r)
        metrics = {f: float(r[f]) for f in list(r)[6:]}
        key = n, c, v, k
        sass = transactions[key]
        require(float(sass["ctas"]) == x*56, sass)
        if not (pack or heads):
            require(float(sass["st_B"]) == float(sass["st_sectors"]) == 0, sass)
            continue
        for op in ("ld", "st"):
            metrics[op + "_sectors_per_request"] = metrics[op + "_sectors"] / metrics[op + "_requests"]
            # SASS measurements are a single separate pass for each active kernel.
            pct = float(sass[op + "_pct"])
            ratio = float(sass[op + "_B"]) / (32 * float(sass[op + "_sectors"]))
            require(math.isfinite(pct) and pct > 0 and abs(100*ratio - pct) < .01, sass)
            metrics[op + "_pct"] = pct
        buckets.setdefault((n, c, v, k), []).append(metrics)
    require(not expected, expected)
    # A trailing inactive launch has no sector ratios. Take the columns
    # from an active launch and check the full set in every bucket.
    columns = tuple(next(iter(buckets.values()))[0])
    for op in ("ld", "st"):
        require({op + "_pct", op + "_sectors_per_request"}.issubset(columns), columns)
    out = [["rows", "case", "variant", "kernel", "n", *columns]]
    for key, rows in sorted(buckets.items()):
        require(all(tuple(row) == columns for row in rows), key)
        out.append([*key, len(rows), *(median(row[f] for row in rows) for f in columns)])
    table(base, "counter-summary", out, write)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="create missing summaries and manifest once")
    write = parser.parse_args().write
    for store in (False, True):
        base = evidence / "store" if store else evidence
        variants = [v for v in planes if not store or v != "head_v"]
        regressions(base, variants)
        occ = resources(base, variants, store)
        counters(base, variants, store, occ, write)
        timings(base, variants, store, write)
    files = [p for p in here.iterdir() if p.is_file()]
    files += [here.parent / name for name in ("bench.cpp", "build.sh", "collect.py", "generate.py",
                                             "gpu.sh", "occupancy.h", "profile.sh", "route.cpp")]
    files += [here.parents[1] / "cta" / name for name in ("compare.cu", "l0.cpp")]
    files += [p for p in evidence.rglob("*") if p.suffix in (".csv", ".log", ".json")]
    digest = "".join(hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() +
                     "  " + p.relative_to(root).as_posix() + "\n" for p in sorted(files, key=lambda p: p.as_posix()))
    check_file(evidence / "evidence.sha256", digest, write)
    print("576 timings, 72 memory trials, 18 process measurements, 186 counter and 124 transaction launches, 441 oracle rows and hashes OK")


if __name__ == "__main__":
    main()
