#include "models/h3/dit_fp32.h"
#include "models/h3/dit_weights_internal.h"

#include <chrono>
#include <numeric>

namespace tela::model::detail {

ResolvedTensor resolve_tensor(const Load& l, std::string_view name, bool) {
  if (l.overlay || !l.root.empty()) throw std::runtime_error("Volta native: unexpected overlay or root");
  return {&l.file, &l.path, std::string(name)};
}

}

namespace tela::model::dense {
namespace {

using bf16 = __nv_bfloat16;
using detail::Load;

linear::Weight projection(const Load& l, const lora::Linear& lin, linear::Format format) {
  auto weight = detail::load_stored_linear(l, lin, format);
  const auto bias = detail::strip_diffusion_prefix(lin.key) + ".bias";
  if (l.file.has(bias)) weight.bias = detail::upload<bf16>(l, bias, {lin.rows});
  return weight;
}

void load_fixed(const Load& l, Weights& w, const H3Linears& linears) {
  const auto pair = [&](const lora::Linear& lin, const bf16*& weight, const float*& bias, bool round_bias) {
    const auto key = detail::strip_diffusion_prefix(lin.key);
    weight = detail::upload<bf16>(l, key + ".weight", {lin.rows, lin.cols});
    bias = detail::upload<float>(l, key + ".bias", {lin.rows}, round_bias);
  };
  detail::load_non_block_weights(l, w, linears, pair);
  w.refiner_norm = detail::upload<bf16>(l, "token_refiner.final_norm.weight", {hidden});
  for (int i = 0; i < block_count; ++i)
    pair(linears.block_adalns()[i], w.blocks[i].base_adaln, w.blocks[i].base_adaln_bias, true);
}

void load_refiner(const Load& l, Weights& w, const H3Linears& linears) {
  detail::load_refiner(w, linears,
      [&](const std::string& key, std::initializer_list<std::int64_t> shape) {
        return detail::upload<bf16>(l, key, shape);
      },
      [&](const lora::Linear& lin, linear::Format format) { return projection(l, lin, format); });
}

void require_pin_budget(std::size_t bytes) {
  const PinBudget budget{.span_bytes = bytes, .headroom_bytes = os::host_pin_headroom_bytes(),
                         .pinned_bytes = Pinned::total_pinned_bytes(), .pin_limit_bytes = os::host_pin_limit_bytes(),
                         .mem = os::host_mem_info(), .is_reserved = true};
  const auto plan = check_pin_budget(budget);
  if (plan == PinPlan::low_host_ram || plan == PinPlan::pin_limit)
    throw std::runtime_error("model::load: host pin budget exceeded");
}

void stage_refiner(WeightStorage& model, Load l, const H3Linears& linears, void* stage, std::size_t bytes) {
  require_pin_budget(bytes);
  auto host = Pinned::unpinned(bytes);
  auto layout = Bump::over(host->data(), bytes);
  l.layout = &layout;
  auto& w = model.weights;
  load_refiner(l, w, linears);
  if (layout.bytes() != bytes || !host->pin(0, bytes)) throw std::runtime_error("model::load: Refiner pin failed");
  const auto src = reinterpret_cast<std::uintptr_t>(host->data());
  const auto dst = reinterpret_cast<std::uintptr_t>(stage);
  for (auto& block : w.refiner) block = rebase_block(block, src, dst);
  w.condition = rebase_linear(w.condition, src, dst);
  l.conversions->copies.push_back({stage, {host->data(), bytes, nullptr, 0}});
  model.refiner_pinned = std::move(host);
}

void place_blocks(WeightStorage& model, Load& l, const H3Linears& linears,
                  const detail::BlockLayout& plan, WeightSource source, int steps) {
  Weights& w = model.weights;
  const int resident = model.resident_blocks;
  const int tail = block_count - resident;
  const auto end = plan.aligned_bytes.end();
  const auto tail_bytes = round_up(std::accumulate(end - tail, end, std::size_t(0)), model.heap.granularity());
  if (tail && source == WeightSource::pinned) require_pin_budget(tail_bytes);
  const detail::BlockPlacement placement{.resident = resident, .stage_bytes = plan.max_block_raw,
      .total_logical = model.heap.mapped() + tail_bytes, .host_direct_non_resident = true,
      .single_linear_stage = false, .borrow_non_resident = source != WeightSource::pinned,
      .spill_non_resident = false, .per_block_mapping = false};
  Heap scratch;
  detail::place_dit_blocks(model, l, scratch, placement, detail::load_norms,
      [&](int, int, std::size_t idx) { return projection(l, linears.block_gemms()[idx], w.formats.blocks); },
      [&](int i) {
        if (w.block_bytes[i] != plan.aligned_bytes[i]) throw std::logic_error("H3 block layout mismatch");
        w.blocks[i].adaln = w.blocks[i].base_adaln;
        w.blocks[i].adaln_bias = w.blocks[i].base_adaln_bias;
      });
  if (!tail) return;
  if (source == WeightSource::pinned) {
    model.heap.pin_host_tail(model.heap.mapped());
    if (!model.heap.host_is_pinned()) throw std::runtime_error("model::load: pinned tail unavailable");
  }
  detail::stream_pieces(model, source == WeightSource::staged);
  auto& copies = model.stream_pieces.copies;
  if (source == WeightSource::pageable)
    for (auto& batch : copies)
      for (auto& copy : batch) copy.file = nullptr;
  copies.reserve(std::size_t(steps) * tail);
  for (int step = 1; step < steps; ++step)
    for (int i = 0; i < tail; ++i) copies.push_back(copies[i]);
}

std::size_t prepare_dit_plan(Slots& slots, DitModel<float>& model, const detail::DitShape& s,
                             const TrajectoryOptions& options) {
  auto& b = model.buffers;
  b.timesteps = s.timesteps;
  b.swiglu_chunk = options.chunk_rows;
  detail::layout_state(slots, b, s);
  detail::layout_hidden(slots, b, s, false);
  detail::layout_head(slots, b, s);
  slots.add(b.row_mod, std::size_t(s.rows), detail::setup, detail::head);
  const Shape main{.rows = s.rows, .chunk_rows = options.chunk_rows, .sparse_rows = s.max_sparse_rows, .path = options.path};
  const Shape refiner{s.text, hidden, heads, ffn, options.chunk_rows};
  auto measure = nn::Ctx::measure();
  const linear::Weight dims{.rows = hidden, .cols = text_dim};
  nn::f32::Linear{dims, model.weights.formats.condition, options.chunk_rows}.forward(measure,
      nn::Tensor<const float>{nullptr, s.text, text_dim}, {nullptr, s.text, hidden}, {.policy = options.policy});
  const auto work = dense::scratch_bytes(main, options.policy);
  if (dense::scratch_bytes(refiner, options.policy) > work || measure.total_bytes() > work)
    throw std::logic_error("model::prepare: Refiner exceeds shared FP32 workspace");
  return 256 + work;
}

void plan_dit_residency(WeightStorage& model, const TrajectoryOptions& options, const detail::BlockLayout& blocks,
                        std::size_t arena_bytes, TrajectoryStats& result) {
  const auto prefix = std::span(blocks.aligned_bytes).first(options.resident);
  const auto resident = std::accumulate(prefix.begin(), prefix.end(), std::size_t(0));
  result.weight_bytes = round_up(model.weights.non_block_bytes + resident, model.heap.ensure_granularity());
  result.ring_bytes = options.resident < block_count ? blocks.max_block_raw * options.slots : 0;
  CUDA_CHECK(cudaMemGetInfo(&result.free_before, &result.total_bytes));
  const auto external = result.total_bytes - result.free_before;
  const auto capped = options.cap_bytes ? vram::sat_sub(options.cap_bytes, external) : result.free_before;
  const auto limit = vram::sat_sub(std::min(result.free_before, capped), options.margin_bytes);
  const auto need = result.weight_bytes + result.ring_bytes + arena_bytes + result.scratch_bytes;
  const vram::Option mode{.fixed_bytes = need - resident, .allow_graph = options.graph};
  const auto pick = vram::pick(limit, prefix, {&mode, 1}, 13.09, 1000.0);
  if (need > limit || pick.index < 0 || pick.resident_blocks != options.resident)
    throw std::runtime_error("trajectory: live set exceeds free-based budget required=" +
                             std::to_string(need) + " available=" + std::to_string(limit));
  model.vram_budget = limit;
  model.resident_blocks = pick.resident_blocks;
}

}

std::unique_ptr<DitModel<float>> load(const std::filesystem::path& path, const TrajectoryOptions& options,
                                       Slots slots, int steps, TrajectoryStats& result, cudaStream_t stream,
                                       const detail::DitShape& shape) {
  if (options.resident < 0 || options.resident > block_count || steps < 1 || steps > k_max_steps ||
      options.slots < 1 || options.slots > 2 || (options.stage_refiner && options.graph))
    throw std::invalid_argument("model::load: invalid fixed residency");
  auto model = std::make_unique<DitModel<float>>();
  using Clock = std::chrono::steady_clock;
  const auto begin = Clock::now();
  auto file = std::make_shared<Safetensors>(path);
  const auto setup = Clock::now();
  result.checkpoint_ms = std::chrono::duration<double, std::milli>(setup - begin).count();
  const auto linears = linears_for();
  auto& w = model->weights;
  w.formats = checkpoint::stored_formats(*file, linears);
  if ((options.path != linear::Path::base && options.path != linear::Path::w4a16) ||
      (options.expected_storage && *options.expected_storage != w.formats.blocks) ||
      (w.formats.blocks == linear::Format::int4) != (options.path == linear::Path::w4a16))
    throw std::runtime_error("model::load: checkpoint does not match requested DiT path");
  detail::Conversions staging;
  auto measure = Bump::measure();
  Load l{.path = path, .file = *file, .heap = model->heap, .stream = stream, .checkpoint_owner = file,
         .root = detail::detect_root(*file), .layout = &measure, .conversions = &staging};
  load_fixed(l, w, linears);
  const auto fixed_bytes = measure.bytes();
  measure = Bump::measure();
  load_refiner(l, w, linears);
  const auto refiner_bytes = measure.bytes();
  w.non_block_bytes = fixed_bytes + (options.stage_refiner ? 0 : refiner_bytes);
  const auto blocks = detail::plan_blocks(detail::block_header_bytes(false), 256, [&](int i, int j) {
    const auto& lin = linears.block_gemms()[std::size_t(i) * 4 + j];
    measure = Bump::measure();
    projection(l, lin, w.formats.blocks);
    return measure.bytes();
  });
  if (shape.rows) result.scratch_bytes = prepare_dit_plan(slots, *model, shape, options);
  auto& b = model->buffers;
  if (options.stage_refiner) {
    b.refiner_stage_bytes = refiner_bytes;
    slots.add(b.refiner_stage, refiner_bytes, detail::setup, detail::refiner);
  }
  plan_dit_residency(*model, options, blocks, slots.peak(), result);
  slots.place_into(model->arena, 0);
  static_assert(text_dim <= hidden);
  b.text_states = b.text;
  l.layout = nullptr;
  load_fixed(l, w, linears);
  if (b.refiner_stage) stage_refiner(*model, l, linears, b.refiner_stage, refiner_bytes);
  else load_refiner(l, w, linears);
  if (model->heap.used() != w.non_block_bytes) throw std::logic_error("H3 fixed layout mismatch");

  const bool tail = options.resident < block_count;
  if (tail) model->heap.grow(result.weight_bytes);
  place_blocks(*model, l, linears, blocks, options.source, steps);
  if (!tail) model->heap.grow(result.weight_bytes);
  if (model->heap.mapped() != result.weight_bytes) throw std::logic_error("H3 heap plan mismatch");
  result.weight_transfer_bytes = 0;
  for (const auto& copy : staging.copies) result.weight_transfer_bytes += copy.src.bytes;
  for (const auto& batch : model->stream_pieces.copies)
    for (const auto& copy : batch) result.weight_transfer_bytes += copy.bytes;
  result.prepare_ms = std::chrono::duration<double, std::milli>(Clock::now() - setup).count();
  gpu::Event start(cudaEventDefault), finish(cudaEventDefault);
  gpu::StreamSyncGuard drain(stream);
  start.record(stream);
  detail::upload_batch(l, staging.copies);
  finish.record(stream);
  finish.sync();
  drain.dismiss();
  result.pinned_bytes = Pinned::total_pinned_bytes();
  model->refiner_pinned.reset();
  float elapsed = 0;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, finish));
  result.weight_upload_ms = elapsed;
  return model;
}

}
