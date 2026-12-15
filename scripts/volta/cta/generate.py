"""Build-only variants. Fail closed on source drift. Keep every original notice."""
import hashlib
import re
import sys
from pathlib import Path

root, h3 = map(Path, sys.argv[1:])
compat = root / "native/src/kernels/attn/compat"


def pinned(file, blob):
    data = file.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != blob:
        raise ValueError(file)
    return data.decode()


def edit(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(old)
    return text.replace(old, new)


pinned(compat / "prepare.cu", "98fc36b67b1eeded858d8767a6d361b14ce1193f")
pinned(compat / "component.cpp", "5f2783cc0d5bdd383b0bbbeb05c1d1c0fc7de41b")
pinned(root / "scripts/check_spills.py", "b3c72a92f8be5784bf0f3286e1330fd962461545")
pinned(root / "native/tests/volta/component.cpp", "e17fc3596eed167d30a9e6a622a596a2728be93c")
kernel = pinned(compat / "kernel.cuh", "e408cee65c48ae2c27c406b72a4e33311d6cc47d")
leaf = pinned(compat / "leaf.cu", "0f59d50fcfbbcd9f8503a1ffa42c4e2a51581b1c")
fmha = (h3 / "fmha.h").read_text()
if hashlib.sha256(fmha.encode()).hexdigest() != "c3b88f0a080c88f56622e0a4490aee28c623ee5fa05516f3d57e2f3ffcd3bd34":
    raise ValueError("unexpected 1Cat header")


def logical(text, x, y):
    text = edit(text, "blockIdx.x", "coord.x", x)
    return edit(text, "blockIdx.y", "coord.y", y)


# Original default_fmha.h and Kernel stay intact. A second class in the same
# translation unit takes the logical coordinate explicitly (no global macros).
fmha = edit(fmha, "H3FMHAKernel", "MappedFMHA", 2)
fmha = fmha.replace("atomicMaxFloat", "mappedAtomicMaxFloat")
fmha = edit(fmha, "SharedStorage& shared_storage) {", "SharedStorage& shared_storage, uint2 coord) {")
Path("mapped_fmha.h").write_text(logical(fmha, 1, 1))

part = kernel[kernel.index("using Kernel ="):]
part = edit(part, "H3FMHAKernel", "MappedFMHA")
part = part.replace("Kernel", "MappedKernel").replace("full_attention", "mapped_attention")
part = edit(part, "SharedStorage& shared)", "SharedStorage& shared, uint2 coord)")
part = edit(part, "kernel(params, shared)", "kernel(params, shared, coord)")
part = logical(part, 1, 1)

leaf = edit(leaf, "Kernel::DirectParams params", "MappedKernel::DirectParams params", 3)
leaf = edit(leaf, "Kernel::SharedStorage", "MappedKernel::SharedStorage", 4)
leaf = edit(leaf, "namespace tela::attn::compat {", """#include "layout.cuh"
#include "mapped_fmha.h"
namespace tela::attn::compat {
""" + part + "\nnamespace tela::attn::compat {")
leaf = edit(leaf, "full_attention(params, lse, shared)", "mapped_attention(params, lse, shared, coord)", 2)
leaf = logical(leaf, 1, 4)
guard = """, Mapping map) {
  const uint2 coord = map(blockIdx);
  if (coord.x >= map.tiles) return;"""
for arg in ("const unsigned* scaled", "const unsigned* any_scaled", "bool causal"):
    leaf = edit(leaf, arg + ") {", arg + guard)
leaf = edit(leaf, "void configure()", "void configure_mapped()")
leaf = edit(leaf, "void dispatch(", "void dispatch_mapped(int index, ")
leaf = edit(leaf, "const dim3 grid(", "const auto map = mapping(index, ")
leaf = edit(leaf, "<<<grid,", "<<<map.grid,", 4)
leaf = edit(leaf, ", any_scaled);", ", any_scaled, map);", 2)
leaf = edit(leaf, ", causal);", ", causal, map);", 2)
for name in ("mixed_full", "full", "semantic"):
    leaf = re.sub(r"\b" + name + r"\b", "mapped_" + name, leaf)
if "blockIdx." in leaf or leaf.count("map(blockIdx)") != 3:
    raise ValueError("unmapped physical index")
Path("mapped.cu").write_text(leaf)
