"""Derive the independent runner from the unmodified 0B private tree."""
from pathlib import Path
import hashlib
import os
import shutil

b = Path(os.environ['B'])
assert b.resolve() != Path.cwd() and Path.cwd().stat().st_mode & 0o777 == 0o700
for name in 'l0.cu pv.cuh shared.inc generate.cuh scaled.cuh merge.cuh fmha.h default_fmha.h'.split():
    shutil.copyfile(b/name, name)
    print(hashlib.sha256(Path(name).read_bytes()).hexdigest(), name, sep='  ')
p = Path("l0.cu")
s = p.read_text()


def edit(token, code):
    global s
    assert s.count(token) == 1, token
    s = s.replace(token, code)


edit('#include <array>', '''#include <array>
#include "repair.cuh"''')
edit('  check(cudaMemGetInfo(&after, &total));', '''
  Buffer<unsigned> peaks(heads);
  Buffer<unsigned char> mark(items);
  Buffer<int> jobs(items+1);
  const char* rate = std::getenv("PERMILLE");
  int force = rate ? int(std::llround(double(items)*std::stoi(rate)/1000)) : -1;
  if (job.action == "profile") force = (items+99)/100;
  if (force > items || force < -1) throw std::runtime_error("rate");
  bool narrow = std::getenv("NARROW") != nullptr;
  check(cudaMemGetInfo(&after, &total));''')
edit('const auto scratch = stage.bytes', 'const auto scratch = peaks.bytes+mark.bytes+jobs.bytes+stage.bytes')
edit('std::array<Event,17> times;', 'std::array<Event,17> times; std::array<Event,7> cost;')
edit('      spark::restore_values', '''
      check(cudaMemsetAsync(peaks.ptr,0,peaks.bytes));
      repair::head_peak<<<dim3(std::min(rows,1024),heads),128>>>(e,peaks.ptr);
      cost[0].record();
      repair::detect<<<(items+7)/8,256>>>(e,peaks.ptr,mark.ptr);
      cost[1].record();
      check(cudaMemsetAsync(jobs.ptr,0,sizeof(int)));
      repair::compact<<<(items+255)/256,256>>>(mark.ptr,jobs.ptr,items,force,at(generate::selection).admission);
      cost[2].record();
      repair::empty_launch<<<1,1>>>();
      cost[3].record();
      spark::restore_values''')
edit('      spark::check_result', '''
      const int blocks = std::min(4096,items);
      if (narrow) repair::replay<float><<<blocks,128>>>(e,map,s,ks.ptr,jobs.ptr,out.ptr);
      else repair::replay<double><<<blocks,128>>>(e,map,s,ks.ptr,jobs.ptr,out.ptr);
      cost[4].record();
      repair::install_rows<<<blocks,128>>>(stage.ptr,out.ptr,jobs.ptr);
      cost[5].record();
      spark::check_result''')
edit('      for (int j = 9;', '      for (auto& c : cost) c.record();\n      for (int j = 9;')
edit('    const int end = 2*generate::stages;', '''
    int selected = 0;
    if (!stats && !rank_only) {
      check(cudaMemcpy(&selected,jobs.ptr,sizeof(int),cudaMemcpyDeviceToHost));
      if (force >= 0 && force != selected) throw std::runtime_error("target count");
      if (job.action != "profile" && !timed) {
        mark.save(prefix+"mark");
        if (force < 0 && !codes[2*generate::selection]) {
          auto ids_used = download(jobs);
          auto flags_used = download(mark);
          for (int j = 1; j <= selected; ++j)
            if (!flags_used.at(ids_used.at(j))--) throw std::runtime_error("invalid ID");
          for (auto x : flags_used) if (x) throw std::runtime_error("missed ID");
        }
      }
    }
    const int end = 2*generate::stages;''')
edit('<< wait << \',\' << download_ms << std::endl;', '''<< wait << ',' << download_ms
              << ',' << selected << ',' << elapsed(times[12],cost[0]) << ',' << elapsed(cost[0],cost[1])
              << ',' << elapsed(cost[1],cost[2]) << ',' << elapsed(cost[2],cost[3])
              << ',' << elapsed(cost[3],times[13]) << ',' << elapsed(times[13],cost[4])
              << ',' << elapsed(cost[4],cost[5]) << ',' << elapsed(cost[5],times[14]) << std::endl;''')
edit('wait_ms,status_ms', 'wait_ms,status_ms,targets,peak_ms,detect_ms,compact_ms,empty_ms,restore_only_ms,replay_ms,install_ms,validate_ms')
p.write_text(s)
