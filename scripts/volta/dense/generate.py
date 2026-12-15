"""Generate private SM70 translation units from pinned sources. Preserve notices."""
import hashlib
import os
import re
import sys
from pathlib import Path

root, h3 = map(Path, sys.argv[1:])
compat = root / "native/src/kernels/attn/compat"


def pinned(path, blob):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != blob:
        raise ValueError(path)
    return data.decode()


def edit(src, old, new, count=1):
    if src.count(old) != count:
        raise ValueError(old)
    return src.replace(old, new)


pinned(compat / "prepare.cu", "98fc36b67b1eeded858d8767a6d361b14ce1193f")
pinned(compat / "component.cpp", "5f2783cc0d5bdd383b0bbbeb05c1d1c0fc7de41b")
pinned(root / "scripts/check_spills.py", "b3c72a92f8be5784bf0f3286e1330fd962461545")
pinned(root / "native/tests/volta/component.cpp", "e17fc3596eed167d30a9e6a622a596a2728be93c")
kernel = pinned(compat / "kernel.cuh", "e408cee65c48ae2c27c406b72a4e33311d6cc47d")
leaf = pinned(compat / "leaf.cu", "0f59d50fcfbbcd9f8503a1ffa42c4e2a51581b1c")
fmha = (h3 / "fmha.h").read_text()
if hashlib.sha256(fmha.encode()).hexdigest() != "c3b88f0a080c88f56622e0a4490aee28c623ee5fa05516f3d57e2f3ffcd3bd34":
    raise ValueError("unexpected 1Cat header")


def specialize(name):
    code = edit(fmha, "H3FMHAKernel", f"Dense_{name}", 2)
    code = code.replace("atomicMaxFloat", f"atomicMax_{name}")
    begin = code.index("        typename MM1::Mma::FragmentB prefetched_v;")
    end = code.index("        // Update " + chr(96) + "mi", begin)
    prefetch = code[begin:end]
    if name in ("late", "demand", "direct"):
        code = edit(code, prefetch, "")
        if name == "late":
            at = code.index("        // Output results to shared-memory", begin)
            code = code[:at] + prefetch + code[at:]
        else:
            code = edit(code, "iterator_V, accum_o,\n                 &prefetched_v", "iterator_V, accum_o")
    if name == "slim":
        start = code.index("    const int* block_indices = nullptr;", code.index("struct DirectParams"))
        stop = code.index("    static constexpr bool causal", start)
        code = code[:start] + code[stop:]
        start = code.index("      const int num_queries =")
        stop = code.index("      auto createOutputIter", start)
        code = code[:start] + """      static_assert(!Sparse);
      const int num_queries = TileParams::num_queries(threadblock_idx, problem_size0);
""" + code[stop:]
        start = code.index("      const int block_row = group")
        stop = code.index("        int32_t problem_size_0_m", start)
        code = code[:start] + """      const int key_tiles = (num_keys + kKeysPerBlock - 1) / kKeysPerBlock;
      for (int key_tile = 0; key_tile < key_tiles; ++key_tile) {
        const int iter_key_start = key_tile * kKeysPerBlock;
        const int keys_remaining = num_keys - iter_key_start;
        const int64_t tile_base = kv_offset + iter_key_start * stride;
""" + code[stop:]
        for operand in ("v", "k"):
            code = code.replace(f"(params.{operand} + kv_offset) + iter_key_start * stride",
                                f"params.{operand} + tile_base")
        code = edit(code, "params.v + kv_offset + iter_key_start * stride", "params.v + tile_base")
    if name in ("reuse", "joint", "shared"):
        # One N iteration. H3PrefetchMma resets the residual predicate before advancing.
        start = code.index("          typename MM1::Mma::IteratorB iterator_V(", end)
        stop = code.index("          typename MM1::Mma mma_pv(", start)
        code = code[:start] + code[stop:]
        shared_iter = prefetch.replace("        {\n", "").replace("        }\n", "")
        code = edit(code, prefetch, shared_iter.replace("early_v", "iterator_V"))
    if name in ("compact", "joint", "direct", "shared"):
        # Partial sums die before the P-store barrier, V is first staged after it.
        start = code.index("    cutlass::Array<ElementAccumulator,\n", code.index("struct ScalingCoefs"))
        stop = code.index("  };", start)
        sums = code[start:stop]
        code = code[:start] + code[stop:]
        v = "      typename MM1::Mma::SharedStorage mm1;"
        code = code.replace(v, "      union {\n" + v + "\n" + sums + "      };", 1)
        code = edit(code, "shared_storage.addition_storage", "shared_storage.after_mm0.addition_storage", 2)
    if name in ("sync", "joint"):
        start = code.index("          if (!kPreloadV) {")
        stop = code.index("          }\n", start) + len("          }\n")
        code = code[:start] + code[stop:]
        code = edit(code, "          __syncthreads();\n\n          if (kPreloadV &&",
                    "          if (kPreloadV &&")
    return code


def probe(name, tag):
    return f"""
void inspect_{name}() {{
  using A = Base::MM0;
  using B = Base::MM1;
  static_assert(A::Mma::WarpCount::kM == 2 && A::Mma::WarpCount::kN == 2);
  static_assert(B::Mma::WarpCount::kM == 2 && B::Mma::WarpCount::kN == 2);
  static_assert(B::Mma::Shape::kN == 128 && sizeof(B::Mma::FragmentC) == 256);
  static_assert(A::Mma::Shape::kK == 32 && B::Mma::Shape::kK == 32);
  report("{name}", "full", {tag}full, sizeof(Kernel::SharedStorage));
  report("{name}", "mixed_full", {tag}mixed_full, sizeof(Kernel::SharedStorage));
  std::fprintf(stderr, "{name},%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\\n",
      sizeof(Kernel::ScalingCoefs), sizeof(A::Mma::SharedStorage),
      sizeof(A::AccumulatorSharedStorage), sizeof(B::Mma::SharedStorage),
      sizeof(B::DefaultEpilogue::SharedStorage), sizeof(A::Mma::FragmentC), sizeof(B::Mma::FragmentC),
      sizeof(A::Mma::Operator::FragmentA), sizeof(A::Mma::Operator::FragmentB),
      sizeof(A::IteratorA::Fragment), sizeof(A::IteratorB::Fragment),
      sizeof(B::Mma::Operator::FragmentA), sizeof(B::Mma::Operator::FragmentB),
      sizeof(B::Mma::FragmentB), sizeof(A::SmallIteratorC::Fragment), sizeof(Kernel::DirectParams));
}}
"""


# Append host-only API probes and an entry to the original semantic launches.
dispatch = leaf[leaf.index("void dispatch("):]
start, stop = dispatch.index("  if (e.fast)"), dispatch.index("  if (e.policy")
semantic = edit(dispatch[:start] + dispatch[stop:], "void dispatch(", "void fallback(")
namespace = "namespace tela::attn::compat {\n"
base = leaf + '\n#include "occupancy.h"\n' + namespace + probe("current", "")
base += """void inspect_semantic() {
  report("current", "plain", semantic<false>, sizeof(Storage));
  report("current", "diagnostic", semantic<true>, sizeof(Storage));
}
""" + semantic
Path("current.cu").write_text(base)

variants = "slim demand reuse compact sync joint k64".split()
if os.environ.get("SERIES") == "pairs":
    variants = ["demand", "direct", "shared"]
for name in [*variants, "late"]:
    tag = name + "_"
    Path(tag + "fmha.h").write_text(specialize(name))
    spec = edit(kernel, "H3FMHAKernel", f"Dense_{name}")
    if name == "k64":
        spec = edit(spec, "true, 64, 128, 128", "true, 64, 64, 128")
    spec = spec.replace("#pragma once", "").replace(namespace, f'#include "{tag}fmha.h"\n' + namespace)
    # All variant-specific types and functions have distinct linkage.
    code = leaf[:leaf.index("using General")]
    code = edit(code, '#include "kernels/attn/compat/kernel.cuh"', spec + '\n#include "occupancy.h"')
    code += leaf[leaf.index("__global__"):leaf.index("template<bool diagnostics>")]
    code += leaf[leaf.index("}\n\nvoid configure()"):leaf.index("  CUDA_CHECK(cudaFuncSetAttribute(semantic")]
    code += "}\n\n" + dispatch[:stop] + "}\n}\n"
    code = edit(code, "void dispatch(", f"void launch_{name}(")
    code = edit(code, "void configure()", f"void configure_{name}()")
    code = re.sub(r"\b(mixed_full|full)\b", tag + r"\1", code)
    code += namespace + probe(name, tag) + "}\n"
    code = re.sub(r"\b(Base|Kernel|TileOutput|full_attention)\b", tag + r"\1", code)
    Path(name + ".cu").write_text(code)

Path("variants.h").write_text("#pragma once\n" + ("#define PAIRS\n" if "direct" in variants else "") +
                              "#define VARIANTS(X) " +
                              " ".join(f"X({v})" for v in variants) + "\n")
Path("variants").write_text("current " + " ".join(variants) + "\n")

# Use exactly the 4D.1 fixture, archived-shift check and cases without changing that benchmark.
suite = pinned(Path("l0.cpp"), "c59d825ef7bcc6b09f613419de6bf6efe2c29d79")
fixture = suite[suite.index("using Policy"):suite.index("void validate_mapping")]
fixture += suite[suite.index("struct Case"):suite.index("  for (int i = 1; i < count; ++i)")]
fixture = edit(fixture, "    a.set(data);", "    challenge(c, seed, data);\n    a.set(data);")
fixture = edit(fixture, "Array<unsigned> diff(5)", "Array<unsigned> diff(6)")
Path("fixture.inc").write_text(fixture)
cases = suite[suite.index("void check_case"):suite.index("void timing")]
cases += suite[suite.index("Case workload"):suite.index("int run(")]
Path("cases.inc").write_text(cases)
Path("actions.inc").write_text(suite[suite.index('  if (action == "focus")'):suite.index("  } else return 2;")] +
                               "  } else return 2;\n")
