"""Private, single-head instrumentation. Compile after the timing runner."""
from pathlib import Path
import shutil

shutil.copyfile("observe.cuh", "observation.inc")
with open("pv.cuh", "a") as f:
    f.write('\n#include "observation.inc"\n')


def before(file, marker, code):
    p = Path(file)
    s = p.read_text()
    assert s.count(marker) == 1, marker
    p.write_text(s.replace(marker, code+"\n"+marker))


before("fmha.h", "        // Update `mi` from accum stored in registers\n        // Also", """
        if constexpr (Sparse) ::watch::capture<typename MM0::AccumLambdaIterator>(
            iteratorC_tile_offset, accum, iter_key_start, problem_size_1_k,
            params.scale * 1.4426950408889634074f);""")
before("fmha.h", "        ::pv::multiply(accum, ::pv::scale);", """
        if constexpr (Sparse) ::watch::observe<typename MM0::AccumLambdaIterator>(
            output_tile_coords, accum, num_queries, problem_size_1_k,
            key_tile, out_rescale, s_prime);""")
before("scaled.cuh", "    softmax<diagnostics>", """
    watch::capture<QueryIterator>(tile,score,first,keys,1.f);""")
before("scaled.cuh", "    ::pv::multiply(score, ::pv::scale);", """
    watch::observe<QueryIterator>(tile,score,queries,keys,j,shared.out_rescale,shared.s_prime);""")
before("merge.cuh", "      logits[j] = z;", """
      if (rows == 129 && row%64 == 0 && live) watch::logits[row/64][129+t] = z;""")
before("merge.cuh", "    float sum = 0;", "    double zero = 0, lost = 0, under = 0, err = 0;")
before("merge.cuh", "        sum += p;", """
        if (isfinite(logits[j])) {
          const float y = pv::rounded(p);
          under += p == 0;
          zero += p && !y;
          lost += !y ? p : 0;
          err += fabsf(y-p);
        }""")
before("merge.cuh", "    if (!lane) {\n      if (row < rows", """
    for (int n = 16; n; n /= 2) {
      zero += __shfl_down_sync(0xffffffff, zero, n);
      lost += __shfl_down_sync(0xffffffff, lost, n);
      under += __shfl_down_sync(0xffffffff, under, n);
      err += __shfl_down_sync(0xffffffff, err, n);
    }
    if (!lane && row < rows) {
      auto& x = watch::stats[row];
      x.zero += zero;
      x.under += under;
      x.alpha += weight == 0;
      x.mass = (x.mass * weight / x.den + lost) / den;
      x.err = (x.err * weight / x.den + err) / den;
      x.den = 1;
    }""")
before("l0.cu", "  const int n = (rows+63)/64", """
  if (heads != 1 || job.policy != "normal" || job.action != "dump")
    throw std::runtime_error("single-head normal probe");
  float trace[3][132] = {};
  check(cudaMemcpyToSymbol(watch::logits,trace,sizeof(trace)));""")
before("l0.cu", '    out.save(prefix+"out");', """
    std::vector<watch::Stats> values(rows);
    check(cudaMemcpyFromSymbol(values.data(),watch::stats,rows*sizeof(watch::Stats)));
    std::ofstream file(prefix+"observed", std::ios::binary);
    if (!file.write(reinterpret_cast<char*>(values.data()),rows*sizeof(watch::Stats)))
      throw std::runtime_error("stats");
    if (rows == 129) {
      check(cudaMemcpyFromSymbol(trace,watch::logits,sizeof(trace)));
      std::ofstream z(prefix+"logits", std::ios::binary);
      if (!z.write(reinterpret_cast<char*>(trace),sizeof(trace))) throw std::runtime_error("logits");
    }""")
