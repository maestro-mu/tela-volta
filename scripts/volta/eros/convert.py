"""FP64 conversion. Run in an isolated directory under locked.py; do not use -O."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np

from inputs import packed, private, public, source, sha
from oracle import C, H, SHAPES, bf, real
from schema import header, meta, parts, tensor, types

assert __debug__
names = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
stems = [f"blocks.{b}.{name}" for b in range(50) for name in names]
shapes = list(SHAPES.values()) * 50
source_parts = ["weight", "weight_scale", "comfy_quant"]
root = private / "converted"
expected = "267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2"
recipe = dict(convrot_inverse=1, group=256, smooth="sqrt((rms/peak)/median), clamp .25..4 BF16",
              rank=32, oversample=16, power=2, factor="BF16", transform="Walsh/16",
              scale="FP16 max(max/7,-min/8)", code="int4 RNE even-low", rng="PCG64")
split = json.loads((public / "split.json").read_text())


def digest(a):
    return hashlib.sha256(memoryview(a).cast("B")).hexdigest()


def arrays(i):
    w, scales, cfg = [tensor(source, stems[i]+"."+s) for s in source_parts]
    assert json.loads(cfg.tobytes()) == dict(format="int8_tensorwise", convrot=True, convrot_groupsize=256)
    assert w.shape == shapes[i] and w.dtype == np.int8 and scales.shape == (len(w), 1)
    assert scales.dtype == np.float32 and np.all(np.isfinite(scales) & (scales > 0))
    return w, scales, cfg


def moments():
    total = np.zeros((50, sum(k for n, k in shapes[:4])), dtype=np.float64)
    count = 0
    for tag in ("cal_t", "cal_r"):
        folder = private / tag
        records = list(csv.DictReader((folder / "ops.csv").open()))
        assert len(records) == 2011 and not any(int(r["fatal"]) for r in records)
        rows = int(records[11]["rows"])
        main = [r for r in records if r["step"] != "-1" and r["operation"] != "attention"]
        assert len(main) == 1600
        for j, r in enumerate(main):
            step, i = divmod(j, 200)
            assert (int(r["step"]), int(r["block"]), r["operation"], int(r["cols"]), int(r["rows"])) == (
                step, i//4, list(SHAPES)[i%4], shapes[i][1], rows)
        data = np.fromfile(folder / "sums.f64", "<f8").reshape(8, *total.shape)
        assert np.all(np.isfinite(data) & (data >= 0))
        total += data.sum(0)
        count += 8*rows
    rms = np.sqrt(total.ravel()/count)
    return np.split(rms, np.cumsum([k for n, k in shapes])[:-1]), count


def spec(i):
    n, k = shapes[i]
    return dict(zip(parts, [("U8", [n,k//2]), ("F16", [n,k//256]), ("BF16", [k]),
                            ("BF16", [32,k]), ("BF16", [n,32])]))


def check(i, items):
    assert set(items) == set(parts)
    for key, (dtype, shape) in spec(i).items():
        value = items[key]
        assert value.dtype == np.dtype(types[dtype]) and list(value.shape) == shape
        value = real(value) if dtype == "BF16" else value
        assert np.isfinite(value).all() and np.any(value != 0)
        if key.endswith("scale"):
            assert value.min() > 0
        elif key == "q_weight":
            assert np.all(value.any(1)) and value.max() != value.min()
        else:
            assert value.any(0).all() and value.any(1).all()
    assert .25 <= real(items["smooth_scale"]).min() <= real(items["smooth_scale"]).max() <= 4
    return {key: digest(items[key]) for key in parts}


def convert(i, rms, w, scales, seed):
    import torch as t
    def gpu(a):
        return t.from_numpy(np.ascontiguousarray(a)).to(device="cuda", dtype=t.float64)
    def rotate(x, matrix):
        return (x.reshape(-1, 256) @ gpu(matrix)).view_as(x)
    def unit(a):
        return t.linalg.qr(a, mode="reduced")[0]
    n, k = w.shape
    target = rotate(gpu(w) * gpu(scales), C.T)
    ratio = np.maximum(rms, 1e-8) / np.maximum(target.abs().amax(0).cpu().numpy(), 1e-8)
    sm = bf(np.clip(np.sqrt(ratio/np.median(ratio)), .25, 4.))
    smooth = gpu(real(sm))
    weight = target * smooth
    a = weight @ gpu(np.random.default_rng(seed).standard_normal((k, 48)))
    for _ in range(2):
        a = weight @ (weight.T @ unit(a))
    basis = unit(a)
    u, s, v = np.linalg.svd((basis.T @ weight).cpu().numpy(), full_matrices=False)
    up = bf(((basis @ gpu(u[:, :32])) * gpu(s[:32])).cpu().numpy())
    down = bf(v[:32])
    residual = gpu(real(up)) @ gpu(real(down))
    raw = rotate(weight - residual, H).reshape(n, -1, 256)
    scale = t.maximum(raw.amax(2)/7, -raw.amin(2)/8).clamp(2.**-24, 65504).half()
    assert t.isfinite(raw).all().item() and t.isfinite(scale).all().item()
    q = (raw/scale.unsqueeze(2)).round().clamp(-8,7).to(t.int8).reshape(n,k)
    code = ((q[:, ::2] & 15) | (q[:, 1::2] << 4)).byte()
    # Decode actual packed bytes back through the stored factors for the full weight error.
    digits = t.stack([code & 15, code >> 4], dim=2).view(n, -1, 256).double()
    digits -= (digits >= 8).double()*16
    restored = rotate((digits * scale.unsqueeze(2)).reshape(n,k), H.T)
    delta = ((restored + residual)/smooth - target)
    worst = int(delta.abs().argmax())
    error = dict(rel=(delta.norm()/target.norm()).item(), max_abs=delta.abs().max().item(),
                 row=worst//k, col=worst%k, scale_min=scale.min().item(), scale_max=scale.max().item())
    items = dict(zip(parts, (code.cpu().numpy(), scale.cpu().numpy(), sm, down, up)))
    return items, error


def provenance(i, rms, count, arrays8):
    return dict(index=i, stem=stems[i], shape=list(shapes[i]), seed=70410+i, source=expected,
                script=sha(Path(__file__)), split=sha(public/"split.json"), rows=count, rms_sha=digest(rms),
                inputs=dict(zip(source_parts, map(digest, arrays8))), recipe=recipe)


def shard(i, info, create=False):
    fn = root / f"{i:03}.npz"
    if not fn.exists() and create:
        items, error = create()
        doc = dict(info, outputs=check(i, items), weight=error)
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
            np.savez(f, **items, doc=json.dumps(doc, allow_nan=False))
            f.flush()
            os.fsync(f.fileno())
        os.link(f.name, fn)
        os.unlink(f.name)
    with np.load(fn, allow_pickle=False) as f:
        doc = json.loads(f["doc"].item())
        assert all(doc[key] == value for key, value in info.items())
        items = {s: f[s] for s in parts}
    assert doc["outputs"] == check(i, items)
    return doc, items


if __name__ == "__main__":
    import torch
    assert not packed.exists() and torch.cuda.get_device_capability() == (7, 0)
    root.mkdir(exist_ok=True)
    assert sha(source) == expected
    rms, count = moments()
    print(torch.__version__, np.__version__, count, flush=True)
    for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 200):
        a = arrays(i)
        info = provenance(i, rms[i], count, a)
        doc, _ = shard(i, info, lambda: convert(i, rms[i], *a[:2], info["seed"]))
        print(i, stems[i], doc["weight"], flush=True)
