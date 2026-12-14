"""Small deterministic tests of the unmodified 4C.2D SM70 attention path."""
from pathlib import Path

import numpy as np


# V has support either inside the selected tile or only on the skipped tile.
# Q*K=256 is constant across the two exponent paths. Q*K=64 is a positive control.
CASES = {
    "fast_exact": (16, 16, slice(1, 2)),
    "fast_summary": (16, 16, slice(64, 128)),
    "scaled_exact": (64, 4, slice(1, 2)),
    "scaled_summary": (64, 4, slice(64, 128)),
    "live_exact": (8, 8, slice(1, 2)),
    "live_summary": (8, 8, slice(64, 128)),
}
POLICIES = ("normal", "diagnostic", "strict")
MODES = ("p20", "all")


def fixture(case):
    query, key, support = CASES[case]
    x = np.zeros((3, 129, 128), dtype="<f4")
    x[0, :, 0] = query
    x[1, 0, 0] = key
    x[2, support, 0] = 1
    return x


if __name__ == "__main__":
    jobs = []
    for name in CASES:
        root = Path("data")/name
        root.mkdir(parents=True)
        (root/"description").write_text("129 1 129\n")
        fixture(name).tofile(root/"fp")
        for mode in MODES:
            for policy in POLICIES:
                jobs.append(f"{name} {mode} {policy} dump D 1")
    Path("numeric.jobs").write_text("\n".join(jobs)+"\n")
