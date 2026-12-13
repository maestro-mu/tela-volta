"""CPU comparison for compare_reference.py OUTPUT, one Native run directory and a JSON report."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
        return h.hexdigest()


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def metrics(got, ref):
    if got.shape != ref.shape or not np.isfinite(ref).all():
        raise ValueError("shape mismatch or nonfinite reference")
    count = int(got.size - np.isfinite(got).sum())
    if count:
        return dict(nonfinite=count, rel_l2=None, max_abs=None, rms=None, cosine=None)
    x, y = got.astype(np.float64), ref.astype(np.float64)
    d = x - y
    norm = lambda t: float(np.sqrt(np.sum(t * t)))
    nx, ny, nd = norm(x), norm(y), norm(d)
    return dict(nonfinite=0, rel_l2=nd / ny if ny else nd, max_abs=float(np.max(np.abs(d))),
                rms=nd / np.sqrt(d.size), cosine=float(np.sum(x * y)) / (nx * ny) if nx * ny else None)


def join(left, right, dtype):
    # Fixed 192 x 320 sheet, x starts 0 and 64. 192 pixels overlap at ratio 16.
    w = np.arange(12, dtype=dtype) / 12
    center = left[..., 4:].astype(dtype) * (1 - w) + right[..., :12].astype(dtype) * w
    return np.concatenate((left[..., :4], center, right[..., 12:]), axis=-1)


def read(run, name, shape, dtype=np.float16):
    path = run / (name + (".f16" if dtype == np.float16 else ".f32"))
    if path.stat().st_size != np.prod(shape) * np.dtype(dtype).itemsize:
        raise ValueError(f"{path} does not match {shape}, {dtype}")
    return np.fromfile(path, dtype=dtype).reshape(shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "run", "report"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    frozen = a.reference / "limits.json"
    limits = json.loads(frozen.read_text())
    files = {k: a.reference / (k + ".safetensors") for k in ("comfy", "fp32", "fp64")}
    for path in files.values():
        if sha(path) != limits["files"][path.name]:
            raise ValueError(f"changed reference {path}")
    refs = {k: safe_open(str(p), framework="numpy") for k, p in files.items()}
    passed = {}
    rows = {}

    def score(name, x):
        row = dict(shape=list(x.shape), sha256=digest(x))
        for k, f in refs.items():
            row[k] = metrics(x, f.get_tensor(name))
        row["limit"] = limits["comparisons"][name]["limit"]
        m = row["comfy"]
        row["passed"] = passed[name] = not m["nonfinite"] and m["rel_l2"] <= row["limit"]
        rows[name] = row

    quant = []
    for name, info in limits["comparisons"].items():
        if name.startswith("tile"):
            x = read(a.run, name, info["shape"])
            score(name, x)
            if name.endswith(".quant_conv"):
                quant.append(x)
    if len(rows) != 40 or len(quant) != 2:
        raise ValueError("expected two inputs and 19 taps per tile")
    # The pre-normalization canvas isn't exported by Encoder. Reassemble the actual
    # quant_conv taps in the host stitch precision and check against its real result.
    joined = join(*quant, np.float32).astype(np.float16)
    score("joined", joined)
    latent = read(a.run, "latent", (1, 24, 1, 12, 20), np.float32)
    score("latent", latent)
    mean, std = (np.asarray(limits[s], np.float32).reshape(24, 1, 1, 1)
                 for s in ("latents_mean", "latents_std"))
    rebuilt = ((joined[:24].astype(np.float32) - mean) * (1 / std))[None]
    reconstruction = dict(metrics=metrics(latent, rebuilt), bit_exact=digest(latent) == digest(rebuilt))
    report = dict(run=a.run.name, limits_sha256=sha(frozen), comparisons=rows,
                  joined_source="reconstructed from both native quant_conv taps",
                  reconstruction=reconstruction, failed=[k for k in rows if not passed[k]])
    a.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(latent=rows["latent"], reconstruction=reconstruction, failed=report["failed"])))
    if report["failed"] or not reconstruction["bit_exact"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
