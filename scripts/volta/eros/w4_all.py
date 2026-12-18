"""Phase 0B-2/3. Patch only verified INT4 codes and scales in a new private copy."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

import w4_quality as q
from w4_screen import BASE, OUT, save_csv, save_json

WORK = Path("work")
STATE = WORK/"progress.json"
TEMP = WORK/"pending.safetensors"
FINAL = WORK/"eros-v1-orthfix-w4-r32-phase0b.safetensors"
FIELDS = ("q_weight", "w_scale")


def ensure_bytes(actual, expected, key):
    if memoryview(actual).cast("B") != memoryview(expected).cast("B"):
        raise ValueError(f"changed bytes: {key}")


def read_header(path):
    with path.open("rb") as f:
        prefix = f.read(8)
        size = int.from_bytes(prefix, "little")
        if not 0 < size < 16 * 1024**2:
            raise ValueError("bad header length")
        return prefix + f.read(size)


def checkpoint(state):
    with tempfile.NamedTemporaryFile(dir=WORK, mode="w", delete=False) as f:
        json.dump(state, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, STATE)


def resume(config, src):
    if FINAL.exists():
        raise FileExistsError(FINAL)
    if STATE.exists():
        state = json.loads(STATE.read_text())
        if state["config"] != config or TEMP.is_symlink() or TEMP.samefile(src):
            raise ValueError("resume configuration or file mismatch")
        assert TEMP.stat().st_size == src.stat().st_size and TEMP.stat().st_nlink == 1
        return state
    if TEMP.exists() or TEMP.is_symlink():
        raise FileExistsError(TEMP)
    if shutil.disk_usage(WORK).free < src.stat().st_size + 7 * 1024**3:
        raise OSError("need space for a copy and short capture")
    with tempfile.NamedTemporaryFile(dir=WORK, delete=False) as f, src.open("rb") as origin:
        shutil.copyfileobj(origin, f, length=8*1024**2)
        f.flush()
        os.fsync(f.fileno())
    os.link(f.name, TEMP)
    os.unlink(f.name)
    state = dict(config=config, records=[])
    checkpoint(state)
    return state


def parameters(v, ledger, screen, config):
    assert v.sha(v.packed) == ledger["checkpoint"] == screen["inputs"]["w4"]
    assert v.sha(v.source) == v.expected == ledger["source"] == screen["inputs"]["w8"]
    assert screen["base"] == BASE and screen["choice"] in ("B", "X")
    assert screen["ratios"] == list(q.EXTENDED)
    weights = {p["index"]: p["outputs"][screen["choice"]] for p in screen["projections"]}
    assert set(weights) == set(q.INDICES)
    config.update(base=BASE, source=ledger["source"], old_w4=ledger["checkpoint"],
                  method=screen["choice"], ratios=list(q.EXTENDED if screen["choice"] == "X" else q.RATIOS),
                  screen=v.sha(OUT/"screen.json"), ledger=v.sha(v.public/"ledger.json"),
                  scripts={p.name: v.sha(p) for p in (Path(__file__), Path(q.__file__), Path(v.__file__))},
                  torch=str(q.torch.__version__), numpy=np.__version__)
    return weights


def check_codes(v, path, i, record, expected):
    key = v.stems[i]
    assert record["index"] == i and record["stem"] == key
    for part in FIELDS:
        value = v.tensor(path, key+"."+part)
        assert v.digest(value) == record[part], (i, part)
        if i in expected:
            assert record[part] == expected[i][part], (i, part, "screen mismatch")


def convert(v, ledger, screen, limit):
    WORK.mkdir(exist_ok=True)
    config = {}
    selected = parameters(v, ledger, screen, config)
    assert q.torch.cuda.get_device_capability() == (7, 0)
    state = resume(config, v.packed)
    records = state["records"]
    assert len(records) <= limit <= 200
    ensure_bytes(read_header(TEMP), read_header(v.packed), "header")
    header, start = v.header(v.packed)
    for i, record in enumerate(records):
        check_codes(v, TEMP, i, record, selected)
    print("verified prefix", len(records), flush=True)
    extended = config["method"] == "X"
    with TEMP.open("r+b") as f:
        for i in range(len(records), limit):
            stem = v.stems[i]
            doc = ledger["projections"][i]
            assert doc["stem"] == stem and doc["index"] == i
            w, scales, cfg = v.arrays(i)
            assert dict(zip(v.source_parts, map(v.digest, (w, scales, cfg)))) == doc["inputs"]
            items = {s: v.tensor(v.packed, stem+"."+s) for s in v.parts}
            assert v.check(i, items) == doc["outputs"]
            results, counters, timing = q.quantize(w, scales, items, None, extended=extended)
            # quantize verifies every A byte before returning a projection.
            code, scale = results[config["method"]]
            hashes = v.check(i, dict(items, q_weight=code, w_scale=scale))
            c = counters[config["method"]]
            assert c["selected"] <= c["initial"]
            rec = dict(index=i, stem=stem, seconds=timing["seconds"], peak_bytes=timing["peak_bytes"],
                       elements=w.size, mse_a=c["initial"]/w.size, mse=c["selected"]/w.size,
                       clipped=c["clipped"], clip_rate=c["clipped"]/w.size,
                       **{f"groups_{r:.3f}": x for r, x in zip(config["ratios"], c["histogram"])},
                       **{s: hashes[s] for s in FIELDS})
            for part, value in zip(FIELDS, (code, scale)):
                lo, hi = header[stem+"."+part]["data_offsets"]
                assert hi-lo == value.nbytes
                f.seek(start+lo)
                if f.write(memoryview(value).cast("B")) != hi-lo:
                    raise IOError("short write")
            f.flush()
            os.fsync(f.fileno())
            check_codes(v, TEMP, i, rec, selected)
            records.append(rec)
            checkpoint(state)
            if i in selected or (i+1) % 10 == 0:
                print("verified", i+1, stem, flush=True)
    if limit == 200:
        print("conversion seconds", sum(r["seconds"] for r in records), flush=True)


def audit(v, path, ledger, state, selected):
    from assemble import layout

    keep, buf, length = layout()
    assert path.stat().st_size == len(buf)+length == ledger["size"]
    # Canonical header equality checks names, duplicates, types, shapes, order and exact extents.
    ensure_bytes(read_header(v.packed), buf, "old header")
    ensure_bytes(read_header(path), buf, "new header")
    for key in keep:
        old, new = v.tensor(v.packed, key), v.tensor(path, key)
        ensure_bytes(new, old, key)
        assert v.digest(new) == ledger["unchanged"][key]
        if new.dtype == np.uint16:
            assert not ((new & 0x7f80) == 0x7f80).any()
        else:
            assert np.isfinite(new).all()
        if key.endswith("weight_scale"):
            assert new.min() > 0
    records = state["records"]
    assert len(records) == len(v.stems) == 200
    for i, stem in enumerate(v.stems):
        check_codes(v, path, i, records[i], selected)
        items = {s: v.tensor(path, stem+"."+s) for s in v.parts}
        hashes = v.check(i, items)
        for part in v.parts[2:]:
            ensure_bytes(items[part], v.tensor(v.packed, stem+"."+part), stem+"."+part)
        for part in v.parts:
            assert (hashes[part] != ledger["projections"][i]["outputs"][part]) == (part in FIELDS)
    for part in FIELDS:
        assert len({r[part] for r in records}) == 200
    return len(keep) + 3*len(records)


def finish(v, ledger, screen, inspector):
    config = {}
    selected = parameters(v, ledger, screen, config)
    state = json.loads(STATE.read_text())
    if config != state["config"] or FINAL.exists() or TEMP.is_symlink() or TEMP.stat().st_nlink != 1:
        raise ValueError("wrong finalization state")
    start = time.perf_counter()
    unchanged = audit(v, TEMP, ledger, state, selected)
    assert unchanged == 948
    expected = (v.public/"after.sha256").read_text().splitlines()
    assert v.sha(inspector)+"  inspect" in expected
    subprocess.run([inspector, "schema", TEMP], check=True)
    layout = subprocess.check_output([inspector, "w4", TEMP], text=True).strip()
    assert layout in (v.public/"layout.log").read_text().splitlines()
    digest = v.sha(TEMP)
    assert digest != config["old_w4"]
    TEMP.chmod(0o400)
    os.link(TEMP, FINAL)
    TEMP.unlink()
    save_csv(OUT/"conversion.csv", state["records"])
    save_json(OUT/"model.json", dict(**config, size=FINAL.stat().st_size, sha256=digest,
                                   name=FINAL.name, unchanged=unchanged, changed=400,
                                   loader=layout, inspect_sha256=v.sha(inspector),
                                   audit_seconds=time.perf_counter()-start))
    print(FINAL.resolve(), FINAL.stat().st_size, digest, layout, flush=True)


if __name__ == "__main__":
    import convert as v

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=200, choices=range(1, 201), metavar="N")
    parser.add_argument("--finish", type=Path, metavar="INSPECT")
    args = parser.parse_args()
    prior = json.loads((v.public/"ledger.json").read_text())
    screen = json.loads((OUT/"screen.json").read_text())
    if args.finish:
        finish(v, prior, screen, args.finish.resolve())
    else:
        convert(v, prior, screen, args.limit)
