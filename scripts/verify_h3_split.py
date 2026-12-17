#!/usr/bin/env python3
"""Compare one local H3 --capture-dir against the split job and its raw decode."""

import argparse
import hashlib
import json
import struct
from pathlib import Path


def identity(path):
    with path.open("rb") as f:
        return {"sha256": hashlib.file_digest(f, "sha256").hexdigest(), "bytes": path.stat().st_size}


def compare(ref, job, filename):
    expected = identity(ref / filename)
    actual = identity(job / filename)
    if actual != expected:
        with (ref / filename).open("rb") as a, (job / filename).open("rb") as b:
            offset = 0
            while True:
                left, right = a.read(1 << 20), b.read(1 << 20)
                if left != right:
                    delta = next((i for i, (x, y) in enumerate(zip(left, right)) if x != y), min(len(left), len(right)))
                    raise ValueError(f"{filename} first differing byte {offset + delta}, expected {expected}, got {actual}")
                if not left:
                    raise ValueError(f"{filename} changed while comparing")
                offset += len(left)
    return actual


def inspect(path):
    with path.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        if size > 65536:
            raise ValueError("oversize header")
        header = json.loads(f.read(size))
        data = f.tell()
        fields = {}
        for key, info in header.items():
            if key == "__metadata__":
                continue
            start, end = info["data_offsets"]
            f.seek(data + start)
            raw = f.read(end - start)
            if len(raw) != end - start:
                raise ValueError(f"truncated {key}")
            fields[key] = dict(dtype=info["dtype"], shape=info["shape"], bytes=len(raw),
                               sha256=hashlib.sha256(raw).hexdigest())
        return dict(header_bytes=data, tensors=fields)


def verify(ref, root):
    job = json.loads((root / "job.json").read_text())
    result = json.loads((root / "result.json").read_text())
    if result["job_id"] != job["job_id"] or result["job_sha256"] != identity(root / "job.json")["sha256"]:
        raise ValueError("job does not match result")
    report = {}
    for key in ("request", "av"):
        name = key + ".safetensors"
        artifact = compare(ref, root, name)
        if artifact != result[key] or (key == "request" and artifact != job[key]):
            raise ValueError(f"{key} receipt mismatch")
        report[name] = artifact | inspect(root / name)
    g = job["media"]
    for filename, size in (("frames.rgb", g["width"] * g["height"] * g["frames"] * 3),
                           ("stereo.f32", g["samples"] * 2 * 4)):
        item = compare(ref / "raw", root / "raw", filename)
        if item["bytes"] != size:
            raise ValueError(f"{filename} geometry mismatch")
        report[filename] = item
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.capture, args.job), indent=2))
