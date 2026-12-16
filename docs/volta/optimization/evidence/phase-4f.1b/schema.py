"""A sparse fixture. Only block 0 receives trial weights in the later experiment."""
import json
import os
from pathlib import Path
import struct
import subprocess
import numpy as np

model = Path(os.environ["CHECKPOINT"])
packed = Path("trial.safetensors")
stems = ["blocks.0." + s for s in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")]
parts = ["q_weight", "w_scale", "smooth_scale", "lora_down", "lora_up"]
types = {"U8": "u1", "I8": "i1", "F32": "<f4", "F16": "<f2", "BF16": "<u2"}
meta = dict(format="tela_w4a4_v1", group_size="256", rank="32", hadamard="walsh",
            self_contained="true", symmetric_7="False")


def header(path):
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        h = json.loads(f.read(size))
    h.pop("__metadata__", None)
    return h, size + 8


def tensor(path, key, mode="r"):
    assert path == packed or mode == "r"
    h, start = header(path)
    spec = h[key]
    return np.memmap(path, dtype=types[spec["dtype"]], mode=mode, shape=tuple(spec["shape"]),
                     offset=start + spec["data_offsets"][0])


def create():
    src, _ = header(model)
    out = {"__metadata__": meta}
    offset = 0

    def add(name, dtype, shape):
        nonlocal offset
        size = int(np.prod(shape)) * np.dtype(types[dtype]).itemsize
        out[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + size])
        offset += size

    for name, spec in src.items():
        if name.startswith("blocks.") and spec["dtype"] in ("F32", "U8", "I8"):
            if spec["dtype"] == "I8":
                n, k = spec["shape"]
                for suffix, dtype, shape in zip(parts, ("U8", "F16", "BF16", "BF16", "BF16"),
                                                ([n, k//2], [n, k//256], [k], [32, k], [n, 32])):
                    add(name[:-6] + suffix, dtype, shape)
        else:
            add(name, spec["dtype"], spec["shape"])
    assert len(out) == 1349
    with packed.open("xb") as f:
        f.write(struct.pack("<Q", 262144))
        f.write(json.dumps(out).encode().ljust(262144))
        f.truncate(262152 + offset)
    for key in list(out)[1:]:
        if key.endswith(".w_scale"):
            tensor(packed, key, "r+").fill(.001)
        elif key.endswith(".smooth_scale"):
            tensor(packed, key, "r+").fill(0x3f80)
        elif key in src:
            tensor(packed, key, "r+")[:] = tensor(model, key)
    return out


def checks(h):
    def check(name, data, ok=False):
        data = data.encode() if isinstance(data, str) else json.dumps(data).encode()
        assert len(data) < 262144
        with packed.open("r+b") as f:
            f.seek(8)
            f.write(data.ljust(262144))
        result = subprocess.run(["./inspect", "schema", packed], capture_output=True, text=True)
        print(name, result.returncode, (result.stdout + result.stderr).strip(), flush=True)
        assert result.returncode == (0 if ok else 1)

    check("valid", h, True)
    for key, val in dict(format="unknown", group_size="128", rank="16", symmetric_7="True",
                         hadamard="convrot", self_contained="false", convrot="true", type=32).items():
        changes = {key: val} if key != "type" else {"rank": val}
        check(key, {**h, "__metadata__": {**meta, **changes}})
    check("transform", {**h, "__metadata__": {**meta, "transform": "ConvRot"}})
    check("duplicate", json.dumps(h).replace('"rank":', '"rank":"64","rank":'))
    stem = stems[0] + "."
    for part in parts:
        key = stem + part
        check("missing_" + part, {"misplaced": h[key], **{k: v for k, v in h.items() if k != key}})
        spec = h[key]
        check("shape_" + part, {**h, key: {**spec, "shape": [int(np.prod(spec["shape"])), 1]}})
        bad = dict(U8="I8", BF16="F16", F16="BF16")[spec["dtype"]]
        check("dtype_" + part, {**h, key: {**spec, "dtype": bad}})
    key = stem + "w_scale"
    check("overlap", {**h, key: {**h[key], "data_offsets": [0, int(np.prod(h[key]["shape"])) * 2]}})
    ref = "token_refiner.blocks.0.attn.qkv_proj."
    for k, wrong in ((ref+"weight", "U8"), (ref+"weight_scale", "U8"), ("condition_proj.weight", "U8")):
        spec = h[k]
        start, end = spec["data_offsets"]
        check("format_" + k, {**h, k: {**spec, "dtype": wrong, "shape": [end-start]}})
    check("refiner_missing", {"displaced": h[ref+"comfy_quant"], **{k:v for k,v in h.items() if k != ref+"comfy_quant"}})
    with packed.open("ab") as f:
        off = f.tell() - 262152
        f.write(b"\0")
    check("trailing", h)
    for extra in ("user.lora_up", stem+"comfy_quant", stem+"weight", stem+"weight_scale", stem+"basis_proj"):
        check(extra, {**h, extra: dict(dtype="U8", shape=[1], data_offsets=[off, off+1])})
    with packed.open("r+b") as f:
        f.truncate(f.seek(0, 2)-1)
    check("restore", h, True)
    for part, val in (("w_scale", 0), ("w_scale", -1), ("w_scale", np.nan), ("w_scale", np.inf), ("smooth_scale", 0),
                      ("smooth_scale", 0x7f80), ("lora_up", 0xff80), ("lora_down", 0x7fc1)):
        a = tensor(packed, stem + part, "r+")
        prev = a.flat[-1]
        a.flat[-1] = val
        check(part + "_" + str(val), h)
        a.flat[-1] = prev
    check("final", h, True)


if __name__ == "__main__":
    assert __debug__
    checks(create())
