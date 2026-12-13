"""Read only the safetensors headers of the two approved checkpoints."""
from collections import Counter
import json
from pathlib import Path
import sys


def header(path):
    with Path(path).open("rb") as fp:
        length = int.from_bytes(fp.read(8), "little")
        if not 0 < length <= 100_000_000:
            raise ValueError(length)
        return json.loads(fp.read(length))


def summarize(source, keys):
    counts = Counter()
    elements = 0
    for key in keys:
        t = source[key + ".weight"]
        rows, cols = t["shape"]
        if t["dtype"] == "I8":
            scale = source[key + ".weight_scale"]
            assert scale["dtype"] == "F32" and scale["shape"] == [rows, 1]
        counts[f"{t['dtype']} {rows}x{cols}"] += 1
        elements += rows * cols
    return {"weight_counts": counts, "elements": elements}


dit, lm = map(header, sys.argv[1:])
proj = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"]
report = {
    "dit_block": summarize(dit, (f"blocks.{i}.{k}" for i in range(50) for k in proj)),
    "dit_refiner": summarize(dit, (f"token_refiner.blocks.{i}.{k}" for i in range(2) for k in proj)),
    "condition": summarize(dit, ["condition_proj"]),
    "lm_q": summarize(lm, (f"model.layers.{i}.self_attn.q_proj" for i in range(50))),
    "embedding": summarize(lm, ["model.embed_tokens"])
}
print(json.dumps(report, indent=2))
