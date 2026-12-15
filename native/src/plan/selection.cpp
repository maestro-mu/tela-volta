#include "plan/plan.h"
#include "core/log.h"
#include "kernels/attn/phases.h"

namespace tela::plan {

bool spark_rows_in_range(const plan::Layout& layout) {
  return spark::sparse_rows(layout) >= attn::k_spark_min_sparse_rows &&
         layout.rows <= attn::k_spark_max_rows;
}

void log_spark_fallback(const plan::Layout& layout) {
  log("plan", "spark_fallback=dense sparse_rows=" + std::to_string(spark::sparse_rows(layout)) +
                  " rows=" + std::to_string(layout.rows) +
                  " valid_sparse>=" + std::to_string(attn::k_spark_min_sparse_rows) +
                  " max_rows=" + std::to_string(attn::k_spark_max_rows));
}

int warmup_steps(const Settings& settings, int steps) { return int(std::ceil(float(steps) * settings.warmup)); }

bool is_dense_step(const Settings& settings, const Position& at) {
  if (settings.variant == Variant::dense || at.step < warmup_steps(settings, at.steps) || at.layout->rows < settings.min_rows)
    return true;
  if (!spark_rows_in_range(*at.layout)) {
    if (at.block == 0 && at.step == warmup_steps(settings, at.steps)) log_spark_fallback(*at.layout);
    return true;
  }
  return false;
}

namespace spark {

bool reuse_permutation(const Settings& settings, const Position& at, int warmup, bool cache_can_reuse) {
  return settings.reblock_reuse && cache_can_reuse && at.steps >= warmup + 2 && at.step > warmup;
}

int sparse_rows(const plan::Layout& layout) {
  int n = 0;
  for (const plan::Segment& s : layout.segments)
    if (s.is_sparse) n += s.end - s.begin;
  return n;
}

SparkOrder order(const plan::Layout& layout) {
  SparkOrder out;
  for (const plan::Segment& s : layout.segments)
    if (s.is_sparse)
      for (int r = s.begin; r < s.end; ++r) out.rows.push_back(r);
  out.sparse_rows = int(out.rows.size());
  for (const plan::Segment& s : layout.segments)
    if (!s.is_sparse)
      for (int r = s.begin; r < s.end; ++r) out.rows.push_back(r);
  return out;
}

}
}
