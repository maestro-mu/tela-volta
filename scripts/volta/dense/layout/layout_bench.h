// Phase 4D.3 only. The main rotation reserves two planes once, so CUDA
// allocation and release do not affect the event times. Measure actual
// per-variant residency separately with only the selected planes allocated.
float elapsed(cudaEvent_t a, cudaEvent_t b) {
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  return ms;
}

void timing(Case c, int only = -1) {
  Fixture f(c);
  gpu::Stream stream(true, true);
  Run run(f, Policy::normal, true, stream);
  gpu::Event start(cudaEventDefault), prepared(cudaEventDefault), packed(cudaEventDefault);
  gpu::Event end(cudaEventDefault), finish(cudaEventDefault);
  packing::Workspace workspace(only < 0 ? f.k.bytes() : packing::extra(only, f.k.size), packed);
  gpu::StreamSyncGuard guard(stream);
  const int rounds = only < 0 ? 16 : 1;
  for (int round = only < 0 ? -2 : 0; round < rounds; ++round) {
    for (int j = 0; j < (only < 0 ? count : 1); ++j) {
      const int i = only < 0 ? (j + 3 * (round + count)) % count : only;
      CUDA_CHECK(cudaEventRecord(start, stream));
      run.execute(i, stream, {.prepared = prepared, .attended = end, .finished = finish});
      gpu::sync_download(stream);
      const auto state = run.status.get();
      TELA_CHECK(!state[0] && !state[1] && workspace.mask == packing::planes(i), "timing status");
      const cudaEvent_t begin = workspace.mask ? packed : prepared;
      if (round >= 0) std::printf("%s,%d,%d,%d,%s,%.9g,%.9g,%zu,%.9g,%zu,%.9g,%.9g\n",
          c.name.c_str(), c.rows, round, j, layouts[i], elapsed(begin, end), elapsed(start, finish),
          run.plan.scratch_bytes(), workspace.mask ? elapsed(prepared, packed) : 0.f,
          packing::extra(i, f.k.size), elapsed(start, prepared), elapsed(end, finish));
    }
    std::fflush(stdout);
  }
}

std::size_t used_bytes() {
  std::size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  return total - free;
}

int memory() {
  std::puts("rows,case,rep,variant,scratch_B,extra_B,before_B,allocated_B,completed_B,released_B");
  for (int r : {short_rows, full}) {
    for (bool mixed : {false, true}) {
      Fixture f(workload(r, mixed));
      gpu::Stream stream(true, true);
      Run run(f, Policy::normal, true, stream);
      for (int rep = 0; rep < 2; ++rep) {
        for (int i = 0; i < count; ++i) {
          const auto extra = packing::extra(i, f.k.size);
          const auto before = used_bytes();
          std::size_t allocated = 0, completed = 0;
          {
            packing::Workspace workspace(extra);
            gpu::StreamSyncGuard guard(stream);
            allocated = used_bytes();
            run.execute(i, stream);
            gpu::sync_download(stream);
            const auto state = run.status.get();
            TELA_CHECK(!state[0] && !state[1] && workspace.mask == packing::planes(i), "memory status");
            completed = used_bytes();
          }
          std::printf("%d,%s,%d,%s,%zu,%zu,%zu,%zu,%zu,%zu\n", r, f.c.name.c_str(), rep, layouts[i],
              run.plan.scratch_bytes(), extra, before, allocated, completed, used_bytes());
        }
      }
    }
  }
  return 0;
}
