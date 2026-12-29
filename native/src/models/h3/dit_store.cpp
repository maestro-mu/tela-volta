#include "models/h3/dit_weights_internal.h"

#include "kernels/linear/compat/w4.h"

#include <cstring>

namespace tela::model::detail {
using linear::Format;

void upload_linear_stored(const Load& l, const lora::Linear& linear, Format stored, linear::Weight& dst) {
  const std::string rel = strip_diffusion_prefix(linear.key);
  const ResolvedTensor res = resolve_tensor(l, rel + ".weight");
  const TensorView& codes = res.file->at(res.name);
  auto upload_raw = [&](void* to, const TensorView& view) {
    if (!res.swap_row_halves) {
      upload(l, to, res.file->slice(view));
      return;
    }
    if (linear.rows <= 0 || view.bytes % std::size_t(linear.rows) != 0)
      throw std::runtime_error("swap_row_halves: byte size not divisible by rows for " + res.name);
    std::vector<std::byte> swapped(view.bytes);
    std::memcpy(swapped.data(), view.data, view.bytes);
    swap_row_halves(swapped.data(), linear.rows, view.bytes / std::size_t(linear.rows));
    upload(l, to, swapped.data(), swapped.size());
  };
  if (l.conversions && stored == Format::bf16) {
    const auto& values = convert<__nv_bfloat16>(l, res, std::size_t(linear.rows) * linear.cols);
    upload(l, dst.codes, values.data(), values.size() * sizeof(__nv_bfloat16));
    if (l.block_host_direct || l.layout) l.conversions->bf16.pop_back();
  } else if (stored == Format::bf16 && codes.dtype != Dtype::bf16) {
    const std::size_t count = std::size_t(linear.rows) * linear.cols;
    std::vector<__nv_bfloat16> converted(count);
    read_into(*res.file, res.name, converted.data(), count);
    if (res.swap_row_halves) swap_row_halves(converted.data(), linear.rows, std::size_t(linear.cols));
    upload(l, dst.codes, converted.data(), count * sizeof(__nv_bfloat16));
  } else if (!res.swap_row_halves && dst.scale && !l.block_host_direct && !l.block_dev_copies && l.uploader) {
    const TensorView& sc = res.file->at(res.name + "_scale");
    const DevCopy pair[2] = {{dst.codes, res.file->slice(codes)}, {dst.scale, res.file->slice(sc)}};
    l.uploader->upload_batch(pair, l.stream);
    return;
  } else {
    upload_raw(dst.codes, codes);
  }
  if (dst.scale) upload_raw(dst.scale, res.file->at(res.name + "_scale"));
}


linear::Weight load_stored_linear(const Load& l, const lora::Linear& linear, Format target) {
  if (target == Format::int4) {
    namespace w4 = linear::compat::w4;
    if (!l.conversions || l.overlay || !l.root.empty()) throw std::runtime_error("W4A16: unsupported source");
    const auto p = checkpoint::packed_projection(l.file, linear);
    const auto store = [&](const TensorView& view) {
      const auto src = l.file.slice(view);
      if (l.block_host_direct && l.block_borrow && l.checkpoint_owner.get() == &l.file && src.file)
        return l.alloc(src.bytes, 256, {l.checkpoint_owner, src.file}, src.offset_bytes);
      auto* dst = l.alloc(src.bytes);
      if (!l.measuring()) upload(l, dst, src);
      return dst;
    };
    linear::Weight w{.codes = store(p.codes), .rows = linear.rows, .cols = linear.cols};
    if (p.global_scale) {
      w.block_scale = static_cast<const std::uint8_t*>(store(p.scales));
      w.scale = static_cast<float*>(store(*p.global_scale));
      w.group_size = w4::i16e_group;
    } else {
      w.w_scale = static_cast<const __half*>(store(p.scales));
      w.group_size = w4::group;
    }
    w.smooth_scale = static_cast<const __nv_bfloat16*>(store(p.smooth));
    w.lora_down = static_cast<const __nv_bfloat16*>(store(p.down));
    w.lora_up = static_cast<const __nv_bfloat16*>(store(p.up));
    w.rank = w4::rank;
    w.hadamard = w4::walsh;
    w.scale_stride = linear.cols / w.group_size;
    return w;
  }
  if (l.block_host_direct && l.block_borrow && l.checkpoint_owner) {
    const ResolvedTensor res = resolve_tensor(l, strip_diffusion_prefix(linear.key) + ".weight", false);
    const TensorView& codes = res.file->at(res.name);
    if (res.file == l.checkpoint_owner.get() && !res.swap_row_halves) {
      if (!l.conversions && target == Format::bf16 && codes.dtype == Dtype::bf16) {
        const ByteSource src = res.file->slice(codes);
        if (src.file) {
          void* va = l.alloc(codes.bytes, 256, {l.checkpoint_owner, src.file}, src.offset_bytes);
          return wrap_weight(va, target, linear.rows, linear.cols);
        }
      } else if (target == Format::int8 && codes.dtype == Dtype::i8) {
        const TensorView& sc = res.file->at(res.name + "_scale");
        const ByteSource c_src = res.file->slice(codes);
        const ByteSource s_src = res.file->slice(sc);
        if (c_src.file && s_src.file && sc.dtype == Dtype::f32) {
          void* c_va = l.alloc(codes.bytes, 256, {l.checkpoint_owner, c_src.file}, c_src.offset_bytes);
          void* s_va = l.alloc(sc.bytes, 256, {l.checkpoint_owner, s_src.file}, s_src.offset_bytes);
          return {.codes = c_va, .scale = static_cast<float*>(s_va), .rows = linear.rows, .cols = linear.cols};
        }
      }
    }
  }
  void* data = l.alloc(linear::stored_bytes(target, linear.rows, linear.cols));
  if (l.measuring()) return {};
  auto w = wrap_weight(data, target, linear.rows, linear.cols);
  upload_linear_stored(l, linear, target, w);
  return w;
}

void upload(const Load& l, void* to, const ByteSource& src) {
  if (src.bytes == 0) return;
  if (l.block_host_direct || l.layout) {
    if (src.file && l.block_host_copies) l.block_host_copies->push_back({to, src});
    else os::copy_stream(to, src.ptr(), src.bytes);
    return;
  }
  if (l.conversions) {
    l.conversions->copies.push_back({to, src});
    return;
  }
  if (l.block_dev_copies && src.file) {
    l.block_dev_copies->push_back({to, src});
    return;
  }
  if (l.uploader) l.uploader->upload(to, src, l.stream);
  else CUDA_CHECK(cudaMemcpyAsync(to, src.ptr(), src.bytes, cudaMemcpyHostToDevice, l.stream));
}

void read_host_batch(const Load& l, std::span<const HostCopy> copies) {
  if (copies.empty()) return;
  if (l.uploader) {
    l.uploader->read_host_batch(copies);
    return;
  }
  for (const HostCopy& c : copies) {
    if (c.src.bytes > 0) os::copy_stream(c.dst_host, c.src.ptr(), c.src.bytes);
  }
}

void upload(const Load& l, void* to, const void* from, std::size_t bytes) {
  upload(l, to, ByteSource{static_cast<const std::byte*>(from), bytes, nullptr, 0});
}

void upload_batch(const Load& l, std::span<const DevCopy> copies) {
  if (copies.empty()) return;
  if (l.uploader) {
    l.uploader->upload_batch(copies, l.stream);
    return;
  }
  for (const DevCopy& c : copies) {
    if (c.src.bytes > 0) CUDA_CHECK(cudaMemcpyAsync(c.dst_dev, c.src.ptr(), c.src.bytes, cudaMemcpyHostToDevice, l.stream));
  }
}

linear::Weight wrap_weight(void* memory, Format format, int rows, int cols) {
  const std::size_t scales = linear::stored_bytes(format, rows, 0);
  const std::size_t codes = linear::stored_bytes(format, rows, cols) - scales;
  auto* bytes = static_cast<std::byte*>(memory);
  return {.codes = bytes, .scale = scales ? reinterpret_cast<float*>(bytes + codes) : nullptr, .rows = rows, .cols = cols};
}

std::size_t block_header_bytes(bool with_adaln) {
  std::size_t off = 0;
  auto add = [&](std::size_t b) { off = round_up(off, std::size_t(256)) + b; };
  add(std::size_t(hidden) * sizeof(__nv_bfloat16));
  add(std::size_t(hidden) * sizeof(__nv_bfloat16));
  add(std::size_t(head_dim) * sizeof(__nv_bfloat16));
  add(std::size_t(head_dim) * sizeof(__nv_bfloat16));
  if (!with_adaln) return off;
  constexpr auto k_adaln_rows = 6 * modalities * hidden;
  add(std::size_t(k_adaln_rows) * curve_dim * sizeof(__nv_bfloat16));
  add(std::size_t(k_adaln_rows) * sizeof(float));
  return off;
}

void load_norms(const Load& l, int i, Block& block) {
  using bf16 = __nv_bfloat16;
  const auto at = "blocks." + std::to_string(i) + ".";
  block.norm1 = upload<bf16>(l, at + "norm1.weight", {hidden});
  block.norm2 = upload<bf16>(l, at + "norm2.weight", {hidden});
  block.q_norm = upload<bf16>(l, at + "attn.q_norm.weight", {head_dim});
  block.k_norm = upload<bf16>(l, at + "attn.k_norm.weight", {head_dim});
}

void finish_block(WeightStorage& model, Load& l, int i, std::byte* stage_buf) {
  Weights& w = model.weights;
  w.block_bytes[i] = model.heap.used() - w.block_offset[i];
  if (l.block_dev_copies && !l.block_dev_copies->empty()) {
    upload_batch(l, *l.block_dev_copies);
    l.block_dev_copies->clear();
    l.block_dev_copies = nullptr;
  }
  if (l.block_host_direct) {
    if (l.block_host_copies && !l.block_host_copies->empty()) {
      read_host_batch(l, *l.block_host_copies);
      l.block_host_copies->clear();
    }
    std::byte* host_blk = model.heap.host_mut_at(w.block_offset[i]);
    w.blocks[i] = rebase_block(w.blocks[i], reinterpret_cast<std::uintptr_t>(host_blk),
                               model.heap.base_address() + w.block_offset[i]);
    l.block_host_direct = false;
    l.block_host_copies = nullptr;
  } else if (l.block_stage) {
    if (l.block_spill && (!l.block_host_copies || l.block_host_copies->empty())) {
      if (l.block_d2h_ranges) {
        for (const auto& [off, len] : *l.block_d2h_ranges) {
          if (len > 0)
            model.heap.spill_device_range(w.block_offset[i] + off, len, stage_buf + off, l.stream);
        }
        l.block_d2h_ranges->clear();
      } else {
        model.heap.spill_device_range(w.block_offset[i], w.block_bytes[i], stage_buf, l.stream);
      }
    } else {
      std::byte* host_blk = model.heap.host_mut_at(w.block_offset[i]);
      if (l.block_d2h_ranges) {
        for (const auto& [off, len] : *l.block_d2h_ranges) {
          if (len == 0) continue;
          if (l.uploader && len >= (std::size_t(4) << 20)) l.uploader->download(host_blk + off, stage_buf + off, len, l.stream);
          else CUDA_CHECK(cudaMemcpyAsync(host_blk + off, stage_buf + off, len, cudaMemcpyDeviceToHost, l.stream));
        }
        l.block_d2h_ranges->clear();
        if (l.block_host_copies && !l.block_host_copies->empty()) {
          try {
            read_host_batch(l, *l.block_host_copies);
          } catch (...) {
            gpu::drain_teardown(l.stream);
            throw;
          }
          l.block_host_copies->clear();
        }
      } else if (l.uploader && w.block_bytes[i] >= (std::size_t(4) << 20)) {
        l.uploader->download(host_blk, stage_buf, w.block_bytes[i], l.stream);
      } else {
        CUDA_CHECK(cudaMemcpyAsync(host_blk, stage_buf, w.block_bytes[i], cudaMemcpyDeviceToHost, l.stream));
      }
      gpu::sync_download(l.stream);
    }
    w.blocks[i] = rebase_block(w.blocks[i], reinterpret_cast<std::uintptr_t>(stage_buf),
                               model.heap.base_address() + w.block_offset[i]);
    l.block_stage = nullptr;
    l.block_d2h_ranges = nullptr;
    l.block_host_copies = nullptr;
  }
}

void download_stage_range(const Load& l, std::byte* host_dst, const std::byte* stage_src, std::size_t bytes) {
  if (bytes == 0) return;
  if (l.uploader && bytes >= (std::size_t(4) << 20)) l.uploader->download(host_dst, stage_src, bytes, l.stream);
  else CUDA_CHECK(cudaMemcpyAsync(host_dst, stage_src, bytes, cudaMemcpyDeviceToHost, l.stream));
  gpu::sync_download(l.stream);
}

void save_stage_range(WeightStorage& model, const Load& l, std::size_t heap_off, const std::byte* stage_src,
                      std::size_t bytes) {
  if (bytes == 0) return;
  if (l.block_spill) {
    model.heap.spill_device_range(heap_off, bytes, stage_src, l.stream);
    return;
  }
  download_stage_range(l, model.heap.host_mut_at(heap_off), stage_src, bytes);
}

void stream_pieces(WeightStorage& model, bool staged) {
  const auto& w = model.weights;
  const int resident = model.resident_blocks;
  model.stream_pieces = {};
  if (resident < block_count) {
    std::size_t max_blk = 0;
    for (int i = 0; i < block_count; ++i) max_blk = std::max(max_blk, w.block_bytes[i]);
    model.stream_pieces.slot_bytes = round_up(max_blk, std::size_t(256));
    model.stream_pieces.copies.reserve(block_count - resident);
    for (int i = resident; i < block_count; ++i) {
      auto batch = model.heap.host_copies(w.block_offset[i], w.block_bytes[i]);
      if (staged && batch.size() == 1 && !batch.front().file) {
        const auto header = w.block_span[i].header_bytes;
        if (!header || header >= batch.front().bytes) throw std::logic_error("invalid streamed block header");
        const auto payload = batch.front().bytes - header;
        batch.front().bytes = header;
        batch.push_back({batch.front().host + header, header, payload});
      }
      model.stream_pieces.copies.push_back(std::move(batch));
    }
  }
}

}

namespace tela::model {
namespace {

template <class T>
T* shift_ptr(T* ptr, std::intptr_t delta) noexcept {
  return ptr ? reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(ptr) + delta) : nullptr;
}

}

linear::Weight rebase_linear(linear::Weight w, std::uintptr_t old_base, std::uintptr_t new_base) {
  const std::intptr_t d = std::intptr_t(new_base) - std::intptr_t(old_base);
  w.codes = shift_ptr(w.codes, d); w.scale = shift_ptr(w.scale, d); w.bias = shift_ptr(w.bias, d);
  w.w_scale = shift_ptr(w.w_scale, d); w.block_scale = shift_ptr(w.block_scale, d);
  w.lora_up = shift_ptr(w.lora_up, d); w.lora_down = shift_ptr(w.lora_down, d);
  w.smooth_scale = shift_ptr(w.smooth_scale, d);
  return w;
}

Block rebase_block_header(const Block& src, std::uintptr_t old_base, std::uintptr_t new_base) {
  const std::intptr_t d = std::intptr_t(new_base) - std::intptr_t(old_base);
  Block dst = src;
  dst.norm1 = shift_ptr(src.norm1, d); dst.norm2 = shift_ptr(src.norm2, d);
  dst.q_norm = shift_ptr(src.q_norm, d); dst.k_norm = shift_ptr(src.k_norm, d);
  if (src.base_adaln == nullptr || src.adaln == src.base_adaln) dst.adaln = shift_ptr(src.adaln, d);
  if (src.base_adaln_bias == nullptr || src.adaln_bias == src.base_adaln_bias) dst.adaln_bias = shift_ptr(src.adaln_bias, d);
  return dst;
}

Block rebase_block(const Block& src, std::uintptr_t old_base, std::uintptr_t new_base) {
  Block dst = rebase_block_header(src, old_base, new_base);
  dst.qkv = rebase_linear(src.qkv, old_base, new_base);
  dst.out = rebase_linear(src.out, old_base, new_base);
  dst.fc1 = rebase_linear(src.fc1, old_base, new_base);
  dst.fc2 = rebase_linear(src.fc2, old_base, new_base);
  return dst;
}

}
