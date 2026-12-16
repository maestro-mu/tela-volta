  if (s.input.rope && source == 1) {
    const int rows = s.shape.rows;
    const auto prefix = std::to_string(rows) + (s.backend.path == linear::Path::w4a16 ? "-w4-" : "-w8-");
    const auto dump = [&](const std::string& name, const auto* src, std::size_t count) {
      const auto bytes = count * sizeof(*src);
      std::vector<char> buf(bytes);
      CUDA_CHECK(cudaMemcpyAsync(buf.data(), src, bytes, cudaMemcpyDeviceToHost, s.stream));
      gpu::sync_download(s.stream);
      std::ofstream out(prefix+name, std::ios::binary);
      out.exceptions(std::ios::badbit | std::ios::failbit);
      out.write(buf.data(), bytes);
    };
    const auto bytes = std::size_t(rows) * hidden * sizeof(float);
    Arena original;
    original.resize(bytes);
    const auto x = s.input.hidden;
    CUDA_CHECK(cudaMemcpyAsync(original.at(0), x, bytes, cudaMemcpyDeviceToDevice, s.stream));
    dump("input", x, rows*hidden);
    dump("map", s.input.map.row_mod, rows);
    dump("ada", s.input.modulation, s.input.map.mods * s.input.map.stride);
    dump("rope", s.input.rope, rows*4*3*rope_freqs);
    std::cout << prefix << "scratch=" << allocated_bytes() << " ms=";
    auto start = gpu::Event::create(cudaEventDefault), stop = gpu::Event::create(cudaEventDefault);
    for (int it = -3; it < 15; ++it) {
      CUDA_CHECK(cudaMemcpyAsync(x, original.at(0), bytes, cudaMemcpyDeviceToDevice, s.stream));
      start.record(s.stream);
      s.forward({});
      stop.record(s.stream);
      stop.sync();
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
      if (it >= 0) std::cout << ms << ' ';
    }
    auto status = finish();
    std::cout << "status=" << status.linear << ',' << status.attention << ',' << status.epilogue
              << " warnings=" << status.warnings << '\n';
    TELA_CHECK(status.ok(), "block status");
    dump("output", x, rows*hidden);
    throw std::runtime_error("end-of-observation");
  }
