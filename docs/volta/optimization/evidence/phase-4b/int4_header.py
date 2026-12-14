"""Inspect only the length word and JSON header of the pinned Ref2VA distribution."""
import collections
import hashlib
import json
import struct
import urllib.request

REV = "7b3aca37f1a8447cf60e64108a0e6ae12a5cec2b"
URL = f"https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/resolve/{REV}/dit/minimax-h3-ref2va-int4.safetensors"


def read_range(start, stop):
    request = urllib.request.Request(f"{URL}?header_start={start}", headers={"Range": f"bytes={start}-{stop}"})
    with urllib.request.urlopen(request, timeout=40) as response:
        expected = f"bytes {start}-{stop}/11773628456"
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError("Server did not honor the exact byte range")
        data = response.read(stop - start + 1)
        if len(data) != stop - start + 1:
            raise ValueError("Truncated range")
        return data


def main():
    size, = struct.unpack("<Q", read_range(0, 7))
    if not 0 < size <= 2**20:
        raise ValueError("Unexpected safetensors header length")
    raw = read_range(8, size + 7)
    header = json.loads(raw)
    metadata = header.pop("__metadata__", {})
    groups = collections.defaultdict(lambda: [0, 0])
    shapes = collections.Counter()
    for name, tensor in header.items():
        suffix = name.rsplit(".", 1)[-1]
        segment = "refiner" if "refiner" in name else "block" if "blocks." in name else "other"
        key = f"{segment}/{suffix}/{tensor['dtype']}"
        begin, end = tensor["data_offsets"]
        groups[key][0] += 1
        groups[key][1] += end - begin
        if suffix == "q_weight":
            prefix = name.rsplit(".", 1)[0]
            rows, packed_k = tensor["shape"]
            scale_cols = header[prefix + ".w_scale"]["shape"][1]
            rank = header[prefix + ".lora_up"]["shape"][1]
            shapes[str((rows, packed_k * 2, packed_k * 2 // scale_cols, rank))] += 1
    total = sum(group[1] for group in groups.values())
    assert total + size + 8 == 11773628456
    print(json.dumps(dict(revision=REV, header_bytes=size, header_sha256=hashlib.sha256(raw).hexdigest(),
                          payload_bytes=total, tensors=len(header), groups=groups, w4_N_K_group_rank=shapes,
                          quant_metadata={k: v for k, v in metadata.items() if len(v) < 120}),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
