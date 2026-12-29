"""Convert only I16E, one output inode and an atomic, checked prefix journal."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time

import numpy as np
import torch

import convert as v
from i16e_inputs import BASE, LEDGER, OUT, REF, pilot
from w4_all import WORK, TEMP, STATE, checkpoint, read_header
from w4_screen import save_json

q = pilot.q
FINAL = WORK / "eros-v1-orthfix-i16e-r32.safetensors"
ORDER = [*q.INDICES, *(i for i in range(200) if i not in q.INDICES)]
SHARED = v.parts[2:]
PARTS = ["q_weight", "w_scale", "global_scale", *SHARED]
META = dict(v.meta, format="tela_w4_i16e_v1", group_size="16", walsh_size="256")
PILOTS = {p["index"]: p for p in json.loads((REF / "summary.json").read_text())["projections"]}


def layout():
    specs = {}
    end = 0

    def add(name, dtype, shape):
        nonlocal end
        stop = end + int(np.prod(shape)) * np.dtype(v.types[dtype]).itemsize
        assert name not in specs
        specs[name] = dict(dtype=dtype, shape=shape, data_offsets=[end, stop])
        end = stop

    old, _ = v.header(v.packed)
    for key in sorted(LEDGER["unchanged"]):
        add(key, old[key]["dtype"], old[key]["shape"])
    for i, stem in enumerate(v.stems):
        n, k = v.shapes[i]
        fields = dict(v.spec(i), w_scale=("U8", [n, k//16]), global_scale=("F32", [1]))
        for key in PARTS:
            add(stem + "." + key, *fields[key])
    assert len(LEDGER["unchanged"]) == 348 and len(specs) == 1548
    data = json.dumps(dict(__metadata__=META, **specs), separators=(",", ":")).encode()
    size = (len(data) + 255)//256*256
    return specs, struct.pack("<Q", size) + data.ljust(size), end


def capacity(extra=0):
    free = shutil.disk_usage(WORK).free
    minimum = extra + 512*1024**2 + 1024**3
    if free < minimum:
        raise OSError(f"need {minimum} B, short {minimum-free} B")
    return free


def sync_dir():
    fd = os.open(WORK, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def encode(i):
    doc = LEDGER["projections"][i]
    w, scales, cfg = v.arrays(i)
    assert dict(zip(v.source_parts, map(v.digest, (w, scales, cfg)))) == doc["inputs"]
    items = {s: v.tensor(v.packed, v.stems[i]+"."+s) for s in SHARED}
    assert all(v.digest(a) == doc["outputs"][key] for key, a in items.items())
    raw = pilot.nv.residual(w, scales, items)
    bmax, g = pilot.int_global(raw)
    n, k = w.shape
    code = np.empty((n, k//2), "u1")
    local = np.empty((n, k//16), "u1")
    counts = np.zeros(7, dtype=np.int64)
    distinct = np.zeros_like(counts)
    clipped = lost = 0
    sse = peak = energy = 0.
    levels = raw.new_tensor(pilot.nv.E4) * float(g[0])
    for lo in range(0, n, q.CHUNK):
        sl = slice(lo, lo+q.CHUNK)
        tile = raw[sl].view(-1, k//16, 16)
        packed, scale, choice, over, kinds, zero = pilot.search_i16e(tile, g)
        code[sl], local[sl] = packed.cpu().numpy(), scale.cpu().numpy()
        counts += np.bincount(choice.cpu().numpy().ravel(), minlength=7)
        distinct += np.bincount(kinds.cpu().numpy().ravel(), minlength=8)[1:]
        clipped += over
        lost += zero
        digits = torch.stack((packed & 15, packed >> 4), -1).view_as(tile)
        error = ((digits ^ 8).double()-8) * levels[scale.long()].unsqueeze(-1) - tile
        sse += error.square().sum().item()
        energy += tile.square().sum().item()
        peak = max(peak, error.abs().max().item())
    assert local.max() <= 126 and not code.reshape(-1, 8)[local.ravel() == 0].any()
    assert counts.sum() == distinct.sum() == n*k//16
    items.update(q_weight=code, w_scale=local, global_scale=g)
    record = dict(index=i, stem=v.stems[i], shape=[n, k], inputs=doc["inputs"],
                  hashes={s: v.digest(a) for s, a in items.items()}, bmax=bmax, g=float(g[0]),
                  ratio_counts=counts.tolist(), distinct_counts=distinct.tolist(), clipped=clipped,
                  zero_scales=int((local == 0).sum()), nonzero_groups_zero_scale=lost,
                  residual_diff_sq=sse, residual_ref_sq=energy, max_abs=peak)
    if i in PILOTS:
        assert record["hashes"] == PILOTS[i]["methods"]["I16E"]["hashes"]
        assert all(record[key] == PILOTS[i]["search"]["I16E"][key]
                   for key in ("ratio_counts", "clipped", "distinct_counts", "nonzero_groups_zero_scale"))
    return items, record


def verify_record(rec, i):
    assert rec["index"] == i and rec["stem"] == v.stems[i]
    assert set(rec["hashes"]) == set(PARTS)
    for key in PARTS:
        digest = v.digest(v.tensor(TEMP, v.stems[i]+"."+key))
        assert digest == rec["hashes"][key]
        if key in SHARED:
            assert digest == LEDGER["projections"][i]["outputs"][key]
        if i in PILOTS:
            assert digest == PILOTS[i]["methods"]["I16E"]["hashes"][key]


def convert(limit, inspector):
    specs, header, length = layout()
    size = length + len(header)
    prior = json.loads((OUT / "before.json").read_text())
    assert prior["base"] == BASE and prior["inputs"]["ledger"] == v.sha(v.public/"ledger.json")
    config = dict(base=BASE, inputs=v.sha(OUT / "before.json"), recipe=META, ratios=list(q.RATIOS),
                  chunk=q.CHUNK, size=size, header_bytes=len(header), header_sha256=v.digest(header),
                  torch=str(torch.__version__), numpy=np.__version__,
                  scripts={f.name: v.sha(f) for f in map(Path, (__file__, v.__file__, pilot.__file__,
                                                               q.__file__, pilot.nv.__file__))})
    if FINAL.exists() or FINAL.is_symlink() or TEMP.is_symlink():
        raise FileExistsError("refusing to replace model")

    def write(f, name, a):
        spec = specs[name]
        lo, hi = spec["data_offsets"]
        assert a.dtype == np.dtype(v.types[spec["dtype"]]) and list(a.shape) == spec["shape"]
        f.seek(len(header) + lo)
        assert f.write(memoryview(a).cast("B")) == hi-lo == a.nbytes

    if not STATE.exists():
        assert not inspector
        start = time.monotonic()
        state = dict(config=config, free_before=capacity(size), records=[], resumes=[])
        with TEMP.open("xb") as f:
            os.posix_fallocate(f.fileno(), 0, size)
            assert f.write(header) == len(header)
            for key in sorted(LEDGER["unchanged"]):
                a = v.tensor(v.source, key)
                assert v.digest(a) == LEDGER["unchanged"][key]
                write(f, key, a)
            f.flush()
            os.fsync(f.fileno())
        state["setup_s"] = time.monotonic()-start
        checkpoint(state)
        sync_dir()
    state = json.loads(STATE.read_text())
    assert state["config"] == config and TEMP.stat().st_nlink == 1
    assert TEMP.stat().st_size == size and read_header(TEMP) == header
    for key, digest in LEDGER["unchanged"].items():
        assert v.digest(v.tensor(TEMP, key)) == digest
    records = state["records"]
    assert len(records) <= limit
    for j, rec in enumerate(records):
        verify_record(rec, ORDER[j])
    state["resumes"].append(len(records))
    print("verified prefix", len(records), "free", capacity(), flush=True)
    if inspector:
        assert len(records) == limit == 200
        assert json.loads((OUT / "after.json").read_text()) == prior
        state["free_at_commit"] = capacity()
        subprocess.run([inspector, "schema", TEMP], check=True)
        state["loader"] = subprocess.check_output([inspector, "w4", TEMP], text=True).strip()
        state["inspector"] = v.sha(inspector)
        state["sha256"] = v.sha(TEMP)
        checkpoint(state)
        TEMP.chmod(0o400)
        os.link(TEMP, FINAL)
        TEMP.unlink()
        sync_dir()
        save_json(OUT / "model.json", state)
        print(FINAL.resolve(), size, state["sha256"], state["loader"])
        return

    assert torch.cuda.get_device_capability() == (7, 0)
    if limit > 8:
        check = json.loads((OUT / "pilots.json").read_text())
        assert check["verified"] == list(q.INDICES) and check["header"] == config["header_sha256"]
    with TEMP.open("r+b") as f:
        for j in range(len(records), limit):
            i = ORDER[j]
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            items, rec = encode(i)
            rec["encode_s"] = time.monotonic()-start
            rec["peak_bytes"] = torch.cuda.max_memory_allocated()
            for key in PARTS:
                write(f, rec["stem"]+"."+key, items[key])
            del items
            f.flush()
            os.fsync(f.fileno())
            verify_record(rec, i)
            rec["seconds"] = time.monotonic()-start
            records.append(rec)
            checkpoint(state)
            sync_dir()
            print(j+1, i, rec["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("limit", type=int, choices=(2, 8, 200))
    parser.add_argument("--finish", type=Path)
    args = parser.parse_args()
    WORK.mkdir(mode=0o700, exist_ok=True)
    with (WORK / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        convert(args.limit, args.finish)
