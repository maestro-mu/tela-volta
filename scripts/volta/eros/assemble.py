"""Build a new file. Reopen before publication, never replace an existing checkpoint."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess as sp
import tempfile

import numpy as np
from convert import (arrays, check, digest, expected, header, meta, moments, packed, parts, private,
                     provenance, public, sha, shard, source, source_parts, spec, stems, tensor, types)

assert __debug__


def layout():
    old, _ = header(source)
    consumed = {stem+"."+suffix for stem in stems for suffix in source_parts}
    assert consumed <= old.keys() and len(consumed) == 600
    keep = sorted(old.keys() - consumed)
    new = {"__metadata__": meta}
    end = 0

    def add(key, dtype, shape):
        nonlocal end
        length = int(np.prod(shape)) * np.dtype(types[dtype]).itemsize
        assert key not in new
        new[key] = dict(shape=shape, dtype=dtype, data_offsets=[end, end+length])
        end += length

    for name in keep:
        add(name, old[name]["dtype"], old[name]["shape"])
    for i, stem in enumerate(stems):
        for part, (dtype, shape) in spec(i).items():
            add(stem+"."+part, dtype, shape)
    assert len(new) == 1349 and len(keep) == 348
    buf = json.dumps(new, separators=(",", ":")).encode()
    size = (len(buf)+255)//256*256
    return keep, struct.pack("<Q", size) + buf.ljust(size), end


def assemble():
    assert not packed.exists() and sha(source) == expected
    keep, buf, length = layout()
    rms, count = moments()
    ledger, preserved = [], {}
    hash_all = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=private, delete=False, suffix=".safetensors") as f:
        tmp = Path(f.name)

        def write(data):
            view = memoryview(data).cast("B")
            hash_all.update(view)
            size = f.write(view)
            assert size == len(view)

        write(buf)
        for name in keep:
            a = tensor(source, name)
            preserved[name] = digest(a)
            write(a)
        for i, stem in enumerate(stems):
            info = provenance(i, rms[i], count, arrays(i))
            record, items = shard(i, info)
            ledger.append(record)
            for s in parts:
                write(items[s])
        f.flush()
        os.fsync(f.fileno())
    assert tmp.stat().st_size == len(buf) + length
    with tmp.open("rb") as f:
        assert f.read(len(buf)) == buf
    assert sha(tmp) == hash_all.hexdigest()
    for name in keep:
        value = tensor(tmp, name)
        assert digest(value) == preserved[name] == digest(tensor(source, name))
        if value.dtype == np.uint16:
            assert np.all((value & 0x7f80) != 0x7f80)
        else:
            assert np.isfinite(value).all()
        if name.endswith("weight_scale"):
            assert value.min() > 0
    for i, stem in enumerate(stems):
        values = {s: tensor(tmp, stem+"."+s) for s in parts}
        assert check(i, values) == ledger[i]["outputs"]
    assert len(set(entry["outputs"]["q_weight"] for entry in ledger)) == 200
    sp.run(["./inspect", "schema", tmp], check=True)
    assert sha(source) == expected
    data = dict(checkpoint=hash_all.hexdigest(), source=expected, size=tmp.stat().st_size,
                metadata=meta, unchanged=preserved, projections=ledger)
    with (public / "ledger.json").open("w") as out:
        json.dump(data, out, indent=2, allow_nan=False)
    tmp.chmod(0o400)
    os.link(tmp, packed)
    tmp.unlink()
    print("verified", len(ledger), len(keep), data["size"], data["checkpoint"], flush=True)


if __name__ == "__main__":
    assemble()
