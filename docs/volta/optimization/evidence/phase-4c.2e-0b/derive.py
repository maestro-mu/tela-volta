"""Generate private derivatives only. Keep the complete upstream notices in place."""
import hashlib
import os
from pathlib import Path
from shutil import copyfile

d = Path(os.environ["D"])
h3 = Path(os.environ["H3"])
assert Path.cwd().stat().st_mode & 0o777 == 0o700


def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(old)
    return s.replace(old, new)


def branch(s, begin, end, simt, prefix=""):
    i = s.index(begin)
    j = s.index(end, i)
    return s[:i]+"#if PV_K < 0\n"+simt+"\n#else\n"+prefix+s[i:j]+"#endif\n"+s[j:]


# Copy the includer too, so quoted includes resolve to the private derivative.
copyfile(h3/"default_fmha.h", "default_fmha.h")
h = (h3/"fmha.h").read_text()
assert hashlib.sha256(h.encode()).hexdigest() == "c3b88f0a080c88f56622e0a4490aee28c623ee5fa05516f3d57e2f3ffcd3bd34"
h = replace(h, "      SharedStorageAfterMM0 after_mm0;\n      typename MM1::DefaultEpilogue",
            "      SharedStorageAfterMM0 after_mm0;\n#if PV_K < 0\n      float p32[64*64];\n#endif\n      typename MM1::DefaultEpilogue")
h = branch(h, "        typename MM1::Mma::FragmentB prefetched_v;", "        // Update `mi` from accum", "")
h = branch(h, "        MM0::B2bGemm::accumToSmem", "        __syncthreads();  // we modify", """
        if constexpr (Sparse) {
          static_assert(kKeepOutputInRF && kKeysPerBlock == 64);
          using Values = typename DefaultMmaAccumLambdaIterator<
              typename MM1::Mma::Operator::IteratorC, float, 32>::Iterator;
          ::pv::simt<typename MM0::AccumLambdaIterator, Values>(
              shared_storage.p32, accum, accum_o, output_tile_coords,
              reinterpret_cast<const __half*>(params.v + kv_offset + iter_key_start * stride),
              problem_size_1_k, stride);
        }""", "        ::pv::multiply(accum, ::pv::scale);\n")
h = replace(h, "        epilogue(rescale, dest_iter, accum_o);",
            "        ::pv::multiply(accum_o, ::pv::inverse);\n        epilogue(rescale, dest_iter, accum_o);")
Path("fmha.h").write_text(h)

s = Path("shared.inc").read_text()
Path("shared.inc").write_text(replace(s, "float(cutlass::half_t(score[i]))", "pv::rounded(score[i])"))
s = Path("scaled.cuh").read_text()
s = branch(s, "    QK::B2bGemm::accumToSmem", "  }\n  if (owner)", """
    pv::simt<QueryIterator, ValueIterator>(shared.p32, score, output, tile,
        e.memory.half_v + k0, keys, stride);""", "    ::pv::multiply(score, ::pv::scale);\n")
s = replace(s, "output[i]/shared.s_prime[r]", "(output[i]*::pv::inverse)/shared.s_prime[r]")
Path("scaled.cuh").write_text(s)

m = Path("merge.cuh").read_text()
m = replace(m, "  __shared__ __align__(32) __half probability[16 * max_width];",
            "#if PV_K >= 0\n  __shared__ __align__(32) __half probability[16 * max_width];\n#endif")
m = replace(m, "        probability[r * width + t] = __float2half_rn(p);", """
#if PV_K < 0
        work[r * width + t] = p;
#else
        probability[r * width + t] = __float2half_rn(p * pv::scale);
#endif""")
m = replace(m, "__half2float(__float2half_rn(p))", "pv::rounded(p)")
m = branch(m, "  // PV. Reuse", "}\n}  // namespace experiment", """
  // Each thread owns a channel. Each warp has finished reading its logits.
  float sums[16] = {};
  for (int k = 0; k < width; ++k) {
    const float v = __half2float(s.value[(offset+k)*channels+tid]);
#pragma unroll
    for (int r = 0; r < 16; ++r) sums[r] = __fmaf_rn(work[r*width+k], v, sums[r]);
  }
#pragma unroll
  for (int r = 0; r < 16; ++r) if (first+r < rows) {
    float& x = out[base+r*stride+tid];
    x = fmaf(x, exact[r], sums[r]) * inverse[r];
  }""")
m = replace(m, "work[r * channels + tid])", "work[r * channels + tid] * pv::inverse)")
Path("merge.cuh").write_text(m)

s = (d/"dense.cu").read_text()
s = replace(s, "rows = 30950", "rows = 129")
s = replace(s, 'if (policy == "normal") {', '{')
s = replace(s, 'path+"dense"', 'path+"dense."+policy')
Path("dense.cu").write_text(s)
