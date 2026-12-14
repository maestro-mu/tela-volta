"""Instrument only the synthetic 129 x 1 sweep. Never link this probe into timing binaries."""
from pathlib import Path
from shutil import copyfile

folder = Path("trace")
folder.mkdir(exist_ok=True)
for f in ("fmha.h", "scaled.cuh", "merge.cuh", "l0.cu", "shared.inc",
          "pv.cuh", "generate.cuh", "default_fmha.h"):
    copyfile(f, folder/f)


def inject(name, marker, code):
    path = folder/name
    s = path.read_text()
    assert s.count(marker) == 1
    path.write_text(s.replace(marker, code+"\n"+marker))


inject("pv.cuh", "namespace pv {", """
namespace pv {
__device__ float weights[3][138];

template<class Query, class Tile, class Fragment>
__device__ void snapshot(Tile tile, const Fragment& a, int first, int keys,
                         float rescale, float den) {
  float* p = weights[blockIdx.x];
  if (!threadIdx.x) {
    p[129 + first/64] = rescale;
    p[132] = den;
  }
  auto from = Query::get_lane_offset(threadIdx.x % 32, threadIdx.x / 32, tile);
  Query::iterateRows(from, [&](int) {}, [&](int r, int col, int i) {
    if (r == 0 && col < keys) p[first + col] = a[i];
  }, [&](int) {});
}
}
""")
inject("fmha.h", "        ::pv::multiply(accum, ::pv::scale);", """
        if constexpr (Sparse)
          ::pv::snapshot<typename MM0::AccumLambdaIterator>(
              output_tile_coords, accum, iter_key_start, problem_size_1_k,
              key_tile ? out_rescale[0] : 0.f, s_prime[0]);""")
inject("scaled.cuh", "    ::pv::multiply(score, ::pv::scale);", """
    ::pv::snapshot<QueryIterator>(tile, score, first, keys,
        j ? shared.out_rescale[0] : 0.f, shared.s_prime[0]);""")
inject("merge.cuh", "        probability[r * width + t] = __float2half_rn(p * pv::scale);", """
        if (first%64 == 0 && r == 0 && t < s.tiles) pv::weights[first/64][133+t] = p;""")
inject("merge.cuh", "      exact[r] = weight;", """
      if (first%64 == 0 && r == 0) {
        pv::weights[first/64][136] = weight;
        pv::weights[first/64][137] = 1.f / den;
      }""")
inject("l0.cu", "  const int n = (rows+63)/64", """
  if (rows != 129 || heads != 1 || job.policy != "normal" || job.action != "dump")
    throw std::runtime_error("probe shape/policy");
  float trace[3][138] = {};
  check(cudaMemcpyToSymbol(pv::weights, trace, sizeof(trace)));""")
inject("l0.cu", '    out.save(prefix+"out");', """
    check(cudaMemcpyFromSymbol(trace, pv::weights, sizeof(trace)));
    std::ofstream save(prefix+"trace", std::ios::binary);
    if (!save.write(reinterpret_cast<char*>(trace), sizeof(trace))) throw std::runtime_error("trace");""")
