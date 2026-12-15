"""Adjust only the Graph snapshot point and the oracle's physical FP16 reads."""
import hashlib
import os
from pathlib import Path

suite = (Path(os.environ["SRC"]) / "native/tests/volta/component.cpp").read_text()
data = suite.encode()
if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != "e17fc3596eed167d30a9e6a622a596a2728be93c":
    raise ValueError("unexpected component suite")
route = Path("route.cpp").read_text()
marker = "  const auto fast = packing::convert(e, layout_index, stream);"
if route.count(marker) != 1:
    raise ValueError("unexpected dispatch")
Path("observed.cpp").write_text("unsigned observed_planes = 0;\n" + route.replace(
    marker, marker + "\n  observed_planes = e.fast ? packing::planes(layout_index) : 0;"))

if "#define STORE" in Path("variants.h").read_text():
    # The exponent still follows the original logical ordering.
    old = "target[item * dim + d] = std::ldexp(check::scalar_f64(half[item * 128 + d]),"
    if suite.count(old) != 1:
        raise ValueError("unexpected operand oracle")
    suite = suite.replace(old, """const bool major = (data == buffers.half_k && (observed_planes & 1)) ||
                           (data == buffers.half_v && (observed_planes & 2));
        const auto physical = major ? (std::size_t(b) * heads + h) * rows + row : item;
        target[item * dim + d] = std::ldexp(check::scalar_f64(half[physical * 128 + d]),""")
else:
    # Sample after full + mixed_full, before semantic, also for 1/2 copies.
    for name in ("snapshot", "log_snapshot"):
        old = f"{name}.data, {name}.count, 2);"
        if suite.count(old) != 1:
            raise ValueError("unexpected Graph observer")
        suite = suite.replace(old, f"{name}.data, {name}.count, 2 + int(observed_planes & 1) + int(observed_planes >> 1));")
Path("suite.cpp").write_text("extern unsigned observed_planes;\n" + suite)
