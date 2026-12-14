  if (trace.observe && image && std::getenv("CHECK_PAYLOAD")) {
    std::vector<std::byte> host(8 << 20);
    std::size_t count = 0, bytes = 0;
    const auto check = [&](const std::string& name, const void* device_ptr) {
      const auto& value = file.at(name);
      for (std::size_t at = 0; at < value.bytes; at += host.size()) {
        const auto n = std::min(host.size(), value.bytes - at);
        CUDA_CHECK(cudaMemcpyAsync(host.data(), static_cast<const std::byte*>(device_ptr) + at, n,
                                   cudaMemcpyDeviceToHost, stream));
        gpu::sync_download(stream);
        if (std::memcmp(host.data(), value.data + at, n)) throw std::runtime_error(name);
      }
      ++count;
      bytes += value.bytes;
    };
    for (int i = 0; i < cfg.layers; ++i) {
      const auto prefix = std::string(cfg.lm_root()) + "layers." + std::to_string(i) + ".";
      const auto verify = [&](const linear::Weight& w, std::initializer_list<const char*> names) {
        std::size_t codes = 0, scales = 0;
        for (const auto* name : names) {
          const auto key = prefix + name;
          check(key + ".weight", static_cast<const std::byte*>(w.codes) + codes);
          check(key + ".weight_scale", w.scale + scales);
          codes += file.at(key + ".weight").bytes;
          scales += file.at(key + ".weight_scale").bytes / sizeof(float);
        }
        if (codes != std::size_t(w.rows) * w.cols || scales != std::size_t(w.rows)) throw std::runtime_error(prefix);
      };
      const auto& l = resident.blocks[i];
      verify(l.qkv, {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"});
      verify(l.o, {"self_attn.o_proj"});
      verify(l.gate_up, {"mlp.gate_proj", "mlp.up_proj"});
      verify(l.down, {"mlp.down_proj"});
      check(prefix+"input_layernorm.weight", l.ln1);
      check(prefix+"post_attention_layernorm.weight", l.ln2);
      check(prefix+"self_attn.q_norm.weight", l.q_norm);
      check(prefix+"self_attn.k_norm.weight", l.k_norm);
    }
    std::cout << "matched_lm_tensors=" << count << " bytes=" << bytes << '\n';
  }
  if (std::getenv("CHECK_PAYLOAD")) {
    const auto digest = [](const auto& rows) { return Sha256::hex_of(rows.data(), rows.size()*sizeof(rows[0])); };
    std::cout << "stack rows=" << stack.rows << " text=" << stack.text.size() << " vision=" << stack.vision.size()
              << " bf16=" << digest(stack.embeds) << " rope=" << digest(stack.rope) << " text_rows=" << digest(stack.text) << '\n';
  }
