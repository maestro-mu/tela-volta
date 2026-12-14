  probe::fixed(w);
  for (int i = 0; i < refiner_block_count; ++i)
    probe::block("token_refiner.blocks." + std::to_string(i) + ".", refiners[i].bind(ref_bases[i]));
  for (int i = 0; i < block_count; ++i) {
    auto block = blocks[i].bind(weights.at(offsets[i]));
    block.adaln = adaln_weight[i];
    block.adaln_bias = adaln_bias[i];
    probe::main_block(i, block);
  }
