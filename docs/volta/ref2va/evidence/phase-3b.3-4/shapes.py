"""Static cost model for the fixed still. Read only the two approved checkpoint headers."""
from hashlib import sha256
import json
from pathlib import Path

report = {"estimate_only": True, "headers": {}}


def header(name):
    path = Path.home() / "ComfyUI/models" / name
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        assert 0 < n < min(path.stat().st_size, 10_000_000)
        data = f.read(n)
    report["headers"][path.name] = {"bytes": n, "sha256_json_header": sha256(data).hexdigest()}
    return json.loads(data)


def align(n):
    return (n + 255) // 256 * 256


qwen = header("text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
entry = qwen["model.embed_tokens.weight"]
report["model.embed_tokens.weight"] = {field: entry[field] for field in ("dtype", "shape")}
vae = header("vae/minimax_h3_video_vae_fp16.safetensors")
specs = {}
norms = []
for name, entry in sorted(vae.items()):
    if not name.endswith(".weight") or not name.startswith(("encoder.", "quant_conv.")):
        continue
    layer = name.removesuffix(".weight")
    bias = vae[layer + ".bias"]
    shape = entry["shape"]
    assert entry["dtype"] == bias["dtype"] == "F16" and bias["shape"] == shape[:1]
    if len(shape) == 1:
        norms.append(shape[0])
        continue
    k, c, t, r, s = shape
    # Output positions per 192 x 256 tile. Four spatial halvings in forward_batch().
    div = 1
    if layer.startswith("encoder.down."):
        level = int(layer.split(".")[2])
        div = 2 ** min(4, level + int("downsample" in layer))
    elif layer != "encoder.conv_in":
        div = 16
    m = (192 // div) * (256 // div)
    inner = ((c + 7) // 8) * 8 * r * s
    rows = min(m, 1024)
    gather = 0 if r * s == 1 else 2 * rows * inner
    specs[layer] = dict(kctrs=shape, m_per_tile=m, inner=inner, single_t_begin=t - 1,
                        prepared_bytes=align(2 * k * inner + 4 * k),
                        staging_bytes=align(2 * k * c * t * r * s) + 2 * k,
                        transient_bytes=align(gather) + align(4 * rows * k))
assert len(specs) == 34 and len(norms) == 25
norm_bytes = align(4 * sum(norms))
weights = norm_bytes + sum(x["prepared_bytes"] for x in specs.values())
staging = max(x["staging_bytes"] for x in specs.values())
extra = (4 << 20) + max(x["transient_bytes"] for x in specs.values())
report.update(norm_bytes=norm_bytes, device_weights_bytes=weights, raw_stage_bytes=staging,
              pinned_parameters_bytes=norm_bytes + sum(align(x["staging_bytes"]) for x in specs.values()),
              gemm_workspace_with_buffers_bytes=extra, plans={})
for b in (1, 2):
    prep = max(b * 194 * 258 * 128 * 2, align(b * 98 * 130 * 256 * 2) + b * 96 * 128 * 256 * 2)
    stats = b * 32 * 8 * (1 + 96)
    parts = [b * 192 * 256 * 128 * 2] * 2 + [prep, stats, b * 192 * 256 * 3 * 2,
                                            192 * 320 * 3 * 2, 2 * 8, 2 * 12 * 16 * 48 * 2]
    act = sum(align(x) for x in parts)
    report["plans"][b] = dict(act_bytes=act, original_bytes=weights + max(act, staging),
                              proposed_bytes=weights + max(act + extra, staging))
report["per_conv"] = specs
print(json.dumps(report, indent=2))
