"""Read only the pinned public test files. No encoder or service calls."""
import hashlib
import json
from pathlib import Path

import numpy as np

prior = Path("source/docs/volta/ref2va/evidence/phase-3b.3-3")
manifest = json.loads((prior / "fixture-manifest.json").read_text())
checkpoint = Path.home() / "ComfyUI/models/diffusion_models" / manifest["checkpoint"]
fixtures = {"A": Path(manifest["t2va_refiner_probe"]["path"]),
            "B": Path(manifest["packed_requests"]["short"]["path"]).with_name("conditioning.safetensors")}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class File:
    def __init__(self, path):
        self.path = path
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            self.header = json.loads(f.read(size))
            self.base = size + 8

    def get(self, key):
        desc = self.header[key]
        dtype = desc["dtype"]
        data = np.memmap(self.path, dtype={"I8": "i1", "BF16": "<u2", "F32": "<f4", "I64": "<i8"}[dtype],
                         mode="r", offset=self.base + desc["data_offsets"][0], shape=tuple(desc["shape"]))
        if dtype == "BF16":
            return (data.astype("<u4") << 16).view("<f4")
        return data


def verify():
    a = manifest["t2va_refiner_probe"]
    b = manifest["packed_requests"]["short"]
    result = {}
    for key, path, expected, payload, rows in [
            ("A", fixtures["A"], a["sha256"], a["tensors"]["text"]["sha256"], 91),
            ("B", fixtures["B"], manifest["files"][str(fixtures["B"])]["sha256"], b["tensors"]["text"]["sha256"], 180)]:
        t = File(path)
        text = t.get("text")
        file_hash = digest(path)
        text_hash = hashlib.sha256(text).hexdigest()
        assert file_hash == expected and text_hash == payload
        assert text.shape == (rows, 5120) and text.dtype == np.float32 and np.isfinite(text).all()
        result[key] = dict(file=str(path), sha256=file_hash, shape=text.shape, text_sha256=text_hash)
        if key == "B":
            tags = t.get("tags")
            result[key].update(tags_sha256=hashlib.sha256(tags).hexdigest(), vision_rows=np.flatnonzero(tags == 0).tolist())
            assert len(result[key]["vision_rows"]) == 62
    assert result["A"]["text_sha256"] == "8992710926bb2ad87c0ce7028633a1c129c2e02f8fe70b14816f0c9d12da7770"
    sha = digest(checkpoint)
    assert sha == manifest["checkpoint_sha256"]
    model = File(checkpoint)
    descriptors = {k: [v["dtype"], v["shape"]] for k, v in model.header.items()
                   if k.startswith(("condition_proj.", "token_refiner."))}
    result["checkpoint"] = dict(name=checkpoint.name, bytes=checkpoint.stat().st_size, sha256=sha, tensors=descriptors)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    verify()
