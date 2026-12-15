"""Generate only in the L0 work directory, after the 4D.2 blob checks."""


from pathlib import Path


def generate(edit, compat, leaf, fallback):
    # All exponent, source, flag and error indices stay interleaved.
    # Only the final half store changes. Leave mapped (Spark) code alone.
    code = (compat / "prepare.cu").read_text()
    code = "extern int layout_index;\n" + code
    code = edit(code, "bool mapped = false>", "bool mapped = false, bool store_k = false>")
    code = edit(code, "  (query ? e.memory.half_q : e.memory.half_k)[at] = half;", """
  if constexpr (store_k) {
    const auto group = row / e.shape.kv_heads / e.keys * e.shape.kv_heads + row % e.shape.kv_heads;
    const auto key = row / e.shape.kv_heads % e.keys;
    e.memory.half_k[(group * e.keys + key) * 128 + threadIdx.x] = half;
  } else (query ? e.memory.half_q : e.memory.half_k)[at] = half;""")
    code = edit(code, "template<bool diagnostics>\n__global__ void quantize_values",
                "template<bool diagnostics, bool store_v>\n__global__ void quantize_values")
    code = edit(code, "    e.memory.half_v[at] = half;", """
    const auto dst = store_v ? (std::size_t(blockIdx.x) * e.keys + row) * 128 + threadIdx.x : at;
    e.memory.half_v[dst] = half;""")
    code = edit(code, "template<bool diagnostics>\nvoid prepare(",
                "template<bool diagnostics, bool store_k, bool store_v>\nvoid prepare(")
    code = edit(code, "quantize_rows<diagnostics><<<k,", "quantize_rows<diagnostics, false, store_k><<<k,")
    code = edit(code, "quantize_values<diagnostics><<<", "quantize_values<diagnostics, store_v><<<")
    code = edit(code, """  if (a.policy == NumericPolicy::normal) prepare<false>(e, stream);
  else prepare<true>(e, stream);""", """  auto convert = [&]<bool diagnostics>() {
    if (e.fast && layout_index == 3) prepare<diagnostics, true, true>(e, stream);
    else if (e.fast && layout_index == 2) prepare<diagnostics, true, false>(e, stream);
    else prepare<diagnostics, false, false>(e, stream);
  };
  if (a.policy == NumericPolicy::normal) convert.template operator()<false>();
  else convert.template operator()<true>();""")
    Path("prepare.cu").write_text(code)

    # For a mixed request there is no longer an interleaved K to fall back
    # to. Specialize just the two half iterators of the original semantic.
    begin = leaf.index("template<bool diagnostics>")
    end = leaf.index("\n}\n\nvoid configure()", begin)
    body = edit(leaf[begin:end], "template<bool diagnostics>", "template<bool diagnostics, bool packed_v>")
    body = edit(body, "void semantic(", "void stored_semantic(")
    body = edit(body, "      const auto k_offset =", """      const auto packed = (std::int64_t(blockIdx.y) * e.keys + first) * 128;
      const auto k_offset =""")
    body = edit(body, "QK::MmaCore::LayoutB(k_stride)", "QK::MmaCore::LayoutB(128)")
    body = edit(body, "e.memory.half_k) + k_offset", "e.memory.half_k) + packed")
    body = edit(body, "PV::LayoutB(k_stride)", "PV::LayoutB(packed_v ? 128 : k_stride)")
    body = edit(body, "e.memory.half_v) + k_offset", "e.memory.half_v) + (packed_v ? packed : k_offset)")
    current = Path("current.cu").read_text()
    current = edit(current, leaf[begin:end], leaf[begin:end] + "\n" + body)
    configure, inspect, functions = [], [], []
    for variant, flag in (("head_k", "false"), ("head_kv", "true")):
        fn = edit(fallback, "void fallback(", f"void fallback_{variant}(")
        for policy, kind in (("false", "plain"), ("true", "diagnostic")):
            symbol = f"stored_semantic<{policy}, {flag}>"
            fn = edit(fn, f"semantic<{policy}>", symbol)
            configure.append(f"  CUDA_CHECK(cudaFuncSetAttribute({symbol}, cudaFuncAttributePreferredSharedMemoryCarveout, 100));")
            inspect.append(f'  report("{variant}", "{kind}", {symbol}, sizeof(Storage));')
        functions.append(fn[:fn.rindex("}")])
    current = edit(current, "void configure() {", "void configure() {\n" + "\n".join(configure))
    current = edit(current, "void inspect_semantic() {", "void inspect_semantic() {\n" + "\n".join(inspect))
    Path("current.cu").write_text(current + "\nnamespace tela::attn::compat {\n" + "\n".join(functions) + "}\n")
