"""Fixed per-head key lists isolate inter-CTA locality. Performance control only."""
import hashlib

import numpy as np
from fixtures import DATA, shape
from oracle import require

n, h, tiles = shape("full")
first_sink = 472
base, root = DATA / "full", DATA / "locality"
root.mkdir()
for filename in ("qkv", "p20"):
    (root / filename).hardlink_to(base / filename)
mask = np.fromfile(root / "p20", np.uint8).reshape(h, tiles, tiles)
fixed = mask.copy()
fixed[:, :first_sink, :] = mask[:, :1, :]
require(np.array_equal(fixed.sum(2), mask.sum(2)), "different work")
require(fixed[:, first_sink:].all() and fixed[:, :, first_sink:].all(), "missing sink")
require(np.all(fixed[:, :first_sink].sum(2) == 106), "count")
fixed.tofile(root / "fixed")
(root / "description").write_text(f"{n} {h} p20 fixed\n")
for m in (mask, fixed):
    shared = (m[:, 1:first_sink] & m[:, :first_sink-1]).sum(2)
    print(hashlib.sha256(m).hexdigest(), "adjacent mean common tiles", float(shared.mean()))
