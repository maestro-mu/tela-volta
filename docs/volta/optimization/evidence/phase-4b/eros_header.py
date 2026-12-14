"""Summarize the licensed Eros-Max checkpoint header in place on its host."""
import collections
import hashlib
import json
from pathlib import Path
import struct
import sys


def main(path):
    with Path(path).open("rb") as handle:
        size, = struct.unpack("<Q", handle.read(8))
        if not 0 < size <= 8 * 2**20:
            raise ValueError("Unexpected header size")
        raw = handle.read(size)
    tensors = json.loads(raw)
    tensors.pop("__metadata__", None)
    groups = collections.defaultdict(lambda: [0, 0])
    for name, tensor in tensors.items():
        suffix = name.rsplit(".", 1)[-1]
        group = "refiner" if "token_refiner" in name else "main" if "blocks." in name else "other"
        key = f"{group}/{suffix}/{tensor['dtype']}"
        start, stop = tensor["data_offsets"]
        groups[key][0] += 1
        groups[key][1] += stop - start
    print(json.dumps(dict(header_bytes=size, header_sha256=hashlib.sha256(raw).hexdigest(),
                          tensors=len(tensors), groups=groups), indent=2, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
