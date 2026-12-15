#include "plan/plan.h"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/ring.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/reuse.h"
#include "plan/cache.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace tela::plan {

struct AdaptiveBoundary {
  std::unique_ptr<Pinned> h_step1, h_step2;
  std::size_t bytes = 0;

  void release() noexcept {
    h_step1.reset();
    h_step2.reset();
    bytes = 0;
  }

  void prepare(std::size_t boundary_bytes, std::size_t copy_bytes) {
    bytes = 0;
    if (boundary_bytes == 0) return;
    const std::size_t owned = (h_step1 ? h_step1->size() : 0) + (h_step2 ? h_step2->size() : 0);
    if (2 * boundary_bytes > host_pin_budget_bytes(owned)) {
      release();
      return;
    }
    const std::size_t headroom = os::host_pin_headroom_bytes();
    if (!h_step1 || h_step1->size() < boundary_bytes) h_step1 = try_pin(boundary_bytes, headroom);
    if (!h_step2 || h_step2->size() < boundary_bytes) h_step2 = try_pin(boundary_bytes, headroom);
    bytes = copy_bytes;
  }
};

namespace {

using parse::fail;
using parse::number;

constexpr double k_ref_cache_auto_ratio = 0.35;

int cached_reuse_blocks(const ReuseCache* cache, int reusable, int max_blocks) {
  if (!cache || reusable <= 0 || cache->heads() <= 0 || cache->head_dim() <= 0 || cache->hidden() <= 0 ||
      max_blocks <= 0)
    return 0;
  const std::size_t host = cache->host_bytes(),
                    b_bytes = ReuseCache::boundary_bytes(reusable, cache->hidden()),
                    s_bytes = ReuseCache::slot_bytes(reusable, cache->heads(), cache->head_dim());
  return (host >= b_bytes && s_bytes > 0) ? std::min(max_blocks, int((host - b_bytes) / s_bytes)) : 0;
}

bool ref_cache_is_full_step(const Settings& settings, int step, int steps) {
  if (settings.ref_cache == RefCache::off) return false;
  if (step == 0) return true;
  if (settings.ref_cache == RefCache::steps)
    return step > 0 && step < 64 && ((settings.ref_cache_mask >> step) & 1ULL) != 0;
  return steps > 8 && step == steps / 2;
}

int step_reuse_max_blocks(const Settings& settings, int blocks) {
  if (settings.reuse_blocks == 0 || blocks <= 0) return 0;
  if (settings.reuse_adaptive) return scaled_blocks(k_adaptive_max_ratio, blocks);
  const int base = settings.reuse_blocks < 0 ? scaled_blocks(k_default_reuse_ratio, blocks) : settings.reuse_blocks;
  return std::min(base, blocks);
}

}

Resources::Resources() = default;
Resources::~Resources() = default;
Resources::Resources(Resources&&) noexcept = default;
Resources& Resources::operator=(Resources&&) noexcept = default;

int resolve_qkv_chunk(const Settings& settings, int rows, std::size_t) {
  if (settings.qkv_chunk == 0) return 0;
  if (settings.qkv_chunk > 0) return rows > settings.qkv_chunk ? settings.qkv_chunk : 0;
  return rows > 32768 ? 4096 : 0;
}

std::size_t dense_state_bytes(const plan::Layout& layout, int heads) {
  return 2 * std::size_t(heads) * layout.rows * sizeof(std::int32_t);
}

int reusable_begin(const plan::Layout& layout) { return layout.reusable_begin; }

bool ref_cache_active(const Settings& settings, const plan::Layout& layout) {
  if (settings.ref_cache == RefCache::off || layout.rows <= 0) return false;
  const int reusable = layout.rows - reusable_begin(layout);
  if (reusable <= 0) return false;
  if (settings.ref_cache == RefCache::auto_)
    return double(reusable) / double(layout.rows) >= k_ref_cache_auto_ratio;
  return true;
}

void record_ref_cache_perf(const Settings& settings, const plan::Layout& layout, int steps,
                           const Resources& resources) {
  if (!ref_cache_active(settings, layout) || !resources.cache || resources.cache->host_bytes() == 0) return;
  const int reusable = layout.rows - reusable_begin(layout);
  const int ref_pct = int(std::lround(100.0 * double(reusable) / std::max(1, layout.rows)));
  perf::state().set_ref_cache({.active = true, .steps = ref_cache_steps_label(settings, steps), .ref_pct = ref_pct});
}

int reuse_max_blocks(const Settings& settings, int blocks) {
  if (settings.ref_cache == RefCache::on || settings.ref_cache == RefCache::steps) return blocks;
  return step_reuse_max_blocks(settings, blocks);
}

int reuse_max_blocks(const Settings& settings, const plan::Layout& layout, int blocks) {
  if (ref_cache_active(settings, layout)) return blocks;
  return step_reuse_max_blocks(settings, blocks);
}

int reuse_blocks_for_step(const Settings& settings, int step, int, int blocks) {
  if (settings.ref_cache == RefCache::on || settings.ref_cache == RefCache::steps) return blocks;
  if (settings.reuse_blocks == 0 || step < settings.reuse_anchor || blocks <= 0) return 0;
  if (!settings.reuse_adaptive) {
    const int base = settings.reuse_blocks < 0 ? scaled_blocks(k_default_reuse_ratio, blocks) : settings.reuse_blocks;
    return std::min(base, blocks);
  }
  const int rel = step - settings.reuse_anchor;
  if (rel == 1) return scaled_blocks(k_adaptive_step1_ratio, blocks);
  if (rel == 2) return scaled_blocks(k_adaptive_step2_ratio, blocks);
  return reuse_max_blocks(settings, blocks);
}

int reuse_blocks_for_step(const Settings& settings, const Position& at) {
  if (at.layout && ref_cache_active(settings, *at.layout)) return at.blocks;
  return reuse_blocks_for_step(settings, at.step, at.steps, at.blocks);
}

attn::Rows decide_rows(const Settings& settings, const Position& at) {
  const plan::Layout& layout = *at.layout;
  const int tail = reusable_begin(layout);
  if (ref_cache_active(settings, layout)) {
    if (at.block >= at.blocks || tail >= layout.rows) return {layout.rows, attn::Reuse::none};
    return ref_cache_is_full_step(settings, at.step, at.steps) ? attn::Rows{layout.rows, attn::Reuse::store}
                                                               : attn::Rows{tail, attn::Reuse::load};
  }
  const int depth = reuse_blocks_for_step(settings, at.step, at.steps, at.blocks);
  if (depth <= 0 || at.block >= depth || tail >= layout.rows || at.step < settings.reuse_anchor)
    return {layout.rows, attn::Reuse::none};
  return at.step == settings.reuse_anchor ? attn::Rows{layout.rows, attn::Reuse::store}
                                          : attn::Rows{tail, attn::Reuse::load};
}

bool should_skip_step(const Settings& settings, int step, int steps, float last_rel_l1, bool have_metric,
                      bool have_prev2, int consec_skips, float last_audio_rel_l1, bool check_audio) {
  if (steps < 5) return false;
  if (settings.reuse_blocks != 0 && step == settings.reuse_anchor) return false;
  if (ref_cache_is_full_step(settings, step, steps)) return false;
  if (steps >= 12) {
    const int warmup = int(std::lround(0.24 * steps)), cooldown = int(std::lround(0.20 * steps));
    if (step < warmup || step >= steps - cooldown || consec_skips >= 2 || !have_metric) return false;
    if (settings.step_cache == StepCache::taylor && !have_prev2) return false;
    if (settings.step_cache != StepCache::tea && settings.step_cache != StepCache::taylor) return false;
    return last_rel_l1 <= settings.tea_threshold && (!check_audio || last_audio_rel_l1 <= settings.tea_threshold);
  }
  if (step < 3 || step >= steps - 1 || consec_skips > 0) return false;
  if (settings.step_cache == StepCache::tea) return have_metric && last_rel_l1 <= settings.tea_threshold;
  if (settings.step_cache == StepCache::taylor) return have_prev2 && step == steps - 2;
  return false;
}

Resources open(const Settings& settings) {
  Resources resources;
  if (settings.variant == Variant::spark && settings.reblock_reuse) resources.reblock_cache = std::make_unique<ReblockCache>();
  if (settings.reuse_blocks != 0 || settings.ref_cache != RefCache::off) {
    resources.cache = std::make_unique<ReuseCache>();
    if (settings.reuse_adaptive) resources.adaptive_boundaries = std::make_unique<AdaptiveBoundary>();
  }
  return resources;
}

void close(Resources& resources) {
  resources.cache.reset();
  resources.adaptive_boundaries.reset();
  resources.reblock_cache.reset();
  resources.step_cache = {};
}

void release_caches(Resources& resources) {
  sync(resources);
  if (resources.cache) resources.cache->release();
  if (resources.reblock_cache) resources.reblock_cache->release();
  if (resources.adaptive_boundaries) resources.adaptive_boundaries->release();
}

void sync(const Resources& resources) {
  if (resources.cache) gpu::sync_download(resources.cache->copy_stream());
  if (resources.reblock_cache) resources.reblock_cache->sync();
}

std::size_t state_bytes(const Settings& settings, const plan::Layout& layout, const ModelDims& dims) {
  const bool use_spark = settings.variant == Variant::spark && spark_rows_in_range(layout);
  std::size_t bytes = dense_state_bytes(layout, dims.heads) + (use_spark ? spark::state_bytes(layout, dims.heads) : 0);
  if (reuse_max_blocks(settings, layout, dims.blocks) > 0) {
    const int reusable = layout.rows - reusable_begin(layout);
    if (reusable > 0) bytes = round_up(bytes, 256) + ReuseCache::slot_bytes(reusable, dims.heads, dims.head_dim);
  }
  return bytes;
}

std::size_t scratch_bytes(const Settings& settings, const plan::Layout& layout, int heads) {
  return (settings.variant == Variant::spark && spark_rows_in_range(layout)) ? spark::scratch_bytes(layout, heads) : 0;
}

void begin(const Settings& settings, const plan::Layout& layout, const ModelDims& dims, Resources& resources,
           void* state, cudaStream_t stream, bool prepare_reblock) {
  const std::vector<std::int32_t> tables = dense::order(layout, dims.heads);
  CUDA_CHECK(cudaMemcpyAsync(state, tables.data(), tables.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
  std::size_t used = dense_state_bytes(layout, dims.heads);
  const bool ref_active = ref_cache_active(settings, layout);
  if (settings.variant == Variant::spark) {
    if (spark_rows_in_range(layout)) {
      spark::begin(layout, dims.heads, static_cast<char*>(state) + used, stream, ref_active);
      if (prepare_reblock && settings.reblock_reuse) {
        if (!resources.reblock_cache) resources.reblock_cache = std::make_unique<ReblockCache>();
        resources.reblock_cache->prepare(dims.blocks, spark::sparse_rows(layout), dims.heads);
      }
      used += spark::state_bytes(layout, dims.heads);
    } else {
      log_spark_fallback(layout);
    }
  }
  const int max_blocks = reuse_max_blocks(settings, layout, dims.blocks);
  const int reusable = max_blocks > 0 ? layout.rows - reusable_begin(layout) : 0;
  if (reusable <= 0) return;
  if (!resources.cache) throw std::runtime_error("plan::begin: reuse enabled without an open ReuseCache");
  resources.cache->prepare(max_blocks, reusable, dims.heads, dims.head_dim, dims.hidden,
                           static_cast<char*>(state) + round_up(used, 256), stream);
  const int eff_max = cached_reuse_blocks(resources.cache.get(), reusable, max_blocks);
  if (!ref_active && settings.reuse_adaptive && eff_max > scaled_blocks(k_adaptive_step1_ratio, dims.blocks)) {
    if (!resources.adaptive_boundaries) resources.adaptive_boundaries = std::make_unique<AdaptiveBoundary>();
    resources.adaptive_boundaries->prepare(ReuseCache::boundary_bytes(reusable, dims.hidden),
                                           std::size_t(reusable) * std::size_t(dims.hidden) * sizeof(__nv_bfloat16));
  } else if (resources.adaptive_boundaries) {
    resources.adaptive_boundaries->bytes = 0;
  }
}

attn::Rows begin_block(const Settings& settings, const Position& at, Resources& resources, void*, __nv_bfloat16* h,
                       cudaStream_t stream) {
  attn::Rows rows = decide_rows(settings, at);
  const bool ref_active = ref_cache_active(settings, *at.layout);
  const int max_blocks = reuse_max_blocks(settings, *at.layout, at.blocks);
  if (max_blocks <= 0 || !resources.cache) return rows;
  const int tail = reusable_begin(*at.layout), reusable = at.layout->rows - tail;
  if (reusable <= 0) return rows;

  const int eff_max = cached_reuse_blocks(resources.cache.get(), reusable, max_blocks);
  const auto& ab = resources.adaptive_boundaries;
  const bool use_ab = !ref_active && settings.reuse_adaptive;
  const bool have_ab = use_ab && ab && ab->bytes > 0;
  int depth = std::min(reuse_blocks_for_step(settings, at), eff_max);
  if (use_ab && !have_ab && depth > 0) depth = eff_max;
  if (eff_max <= 0 || depth <= 0 || at.block >= depth) rows = {at.layout->rows, attn::Reuse::none};
  if (eff_max <= 0) return rows;

  __nv_bfloat16* h_tail = h ? h + std::size_t(tail) * std::size_t(resources.cache->hidden()) : nullptr;
  const int b_step1 = scaled_blocks(k_adaptive_step1_ratio, at.blocks);
  const int b_step2 = scaled_blocks(k_adaptive_step2_ratio, at.blocks);
  auto boundary_buf = [&](int b) -> void* {
    if (!have_ab || b >= eff_max) return nullptr;
    return b == b_step1 ? ab->h_step1->data() : (b == b_step2 ? ab->h_step2->data() : nullptr);
  };
  const bool is_store_step =
      ref_active ? ref_cache_is_full_step(settings, at.step, at.steps) : (at.step == settings.reuse_anchor);
  const bool is_load_step =
      ref_active ? (!is_store_step && depth > 0) : (at.step > settings.reuse_anchor && depth > 0);
  if (is_store_step && h_tail) {
    if (void* dst = boundary_buf(at.block))
      CUDA_CHECK(cudaMemcpyAsync(dst, h_tail, ab->bytes, cudaMemcpyDeviceToHost, stream));
    if (at.block == eff_max) resources.cache->store_boundary(h_tail, stream);
  } else if (is_load_step) {
    if (at.block == 0) {
      resources.cache->begin_load_step(stream);
    } else if (at.block == depth && h_tail) {
      if (void* src = boundary_buf(depth))
        CUDA_CHECK(cudaMemcpyAsync(h_tail, src, ab->bytes, cudaMemcpyHostToDevice, stream));
      else if (depth == eff_max)
        resources.cache->load_boundary(h_tail, stream);
    }
  }
  return rows;
}

attn::Plan make(const Settings& settings, const Position& at, const attn::Rows& rows, const attn::Args& args,
                Resources& resources, void* state, void* scratch, cudaStream_t stream) {
  if (rows.reuse == attn::Reuse::store) {
    if (!resources.cache) throw std::runtime_error("plan::make: reuse store without an open ReuseCache");
    __nv_bfloat16* slot = resources.cache->acquire_store(at.block, stream);
    attn::extract_reuse_kv(attn::source(args, args.rows), reusable_begin(*at.layout), args.rows, args.heads, slot, stream);
    resources.cache->commit_store(at.block, stream);
  } else if (rows.reuse == attn::Reuse::load) {
    if (!resources.cache) throw std::runtime_error("plan::make: reuse load without an open ReuseCache");
    const int reusable = at.layout->rows - reusable_begin(*at.layout);
    const int eff_depth = std::min(reuse_blocks_for_step(settings, at),
                                   cached_reuse_blocks(resources.cache.get(), reusable,
                                                       reuse_max_blocks(settings, *at.layout, at.blocks)));
    const __nv_bfloat16* slot = resources.cache->acquire_load(at.block, stream);
    attn::fill_reuse_qkv(attn::source(args, rows.active_rows), rows.active_rows, args.rows, args.heads, slot,
                         const_cast<__nv_bfloat16*>(args.qkv), stream);
    resources.cache->release_load(at.block, stream, at.block + 1 < eff_depth);
  }
  attn::Plan plan = is_dense_step(settings, at)
                        ? dense::make(at, args, state)
                        : spark::make(settings, at, rows, args, settings.reblock_reuse ? resources.reblock_cache.get() : nullptr,
                                      static_cast<char*>(state) + dense_state_bytes(*at.layout, args.heads), scratch,
                                      stream);
  plan.rows = rows;
  return plan;
}

void finish(const Settings&, const Position&, const attn::Plan&, Resources& resources, void*, __nv_bfloat16*,
            cudaStream_t stream) {
  if (resources.reblock_cache) resources.reblock_cache->wait_d2h(stream);
}


}
