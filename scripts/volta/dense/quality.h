struct Blas {
  cublasHandle_t handle{};
  Blas() { TELA_CHECK(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "create cublas"); }
  ~Blas() { cublasDestroy(handle); }
  Blas(const Blas&) = delete;
  Blas& operator=(const Blas&) = delete;
};

struct Result {
  std::vector<double> out, lse;
};

struct Metrics {
  double sq = 0, ref = 0, out = 0, dot = 0, peak = 0, error = 0, logdiff = 0, rounding = 0;
  int nonfinite = 0;
  bool representable = false;
  void add(double a, double b) {
    if (!std::isfinite(a) || !std::isfinite(float(a)) || !std::isfinite(b)) {
      ++nonfinite;
      return;
    }
    representable |= float(a) != 0;
    rounding += (double(float(a)) - a) * (double(float(a)) - a);
    ref += a * a;
    out += b * b;
    dot += a * b;
    sq += (a - b) * (a - b);
    peak = std::max(peak, std::abs(a));
    error = std::max(error, std::abs(a - b));
  }
};

void measure(const Case& c, int g, bool scaled, const char* group, int first, int end,
             const char* comparison, const Result& a, const Result& b) {
  Metrics m;
  for (int i = first; i < end; ++i) {
    if (!std::isfinite(a.lse[i]) || !std::isfinite(b.lse[i])) ++m.nonfinite;
    m.logdiff = std::max(m.logdiff, std::abs(a.lse[i] - b.lse[i]));
    for (int d = i * width; d < (i + 1) * width; ++d) m.add(a.out[d], b.out[d]);
  }
  const char category = m.nonfinite ? 'E' : !m.ref ? 'B' : !m.representable ? 'C' : !m.out ? 'D' : 'A';
  const double relative = m.ref ? std::sqrt(m.sq / m.ref) : NAN;
  const double cosine = m.ref && m.out ? m.dot / (std::sqrt(m.ref) * std::sqrt(m.out)) : NAN;
  const bool ok = m.error <= .01 * std::max(1., m.peak) && m.logdiff <= .01 &&
      ((category == 'A' && relative <= .002 && cosine >= .99999) ||
       ((category == 'B' || category == 'C') && !m.out));
  const int h = c.capture.empty() ? g % c.heads : std::array{0, 27, 55}[g % c.heads];
  std::printf("%s,%d,%d,%d,%d,%s,%d,%s,%c,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%d,%d\n",
      c.name.c_str(), c.rows, g / c.heads, h, int(scaled), group, end - first, comparison,
      category, relative, cosine, m.error, m.peak, m.logdiff,
      m.ref ? std::sqrt(m.rounding / m.ref) : NAN, m.nonfinite, int(ok));
}

double audit(const std::vector<double>& q, const std::vector<double>& k, const std::vector<double>& v,
             int row, const Result& result) {
  const int n = int(result.lse.size());
  std::vector<double> score(n);
  double peak = -INFINITY;
  for (int t = 0; t < n; ++t) {
    double dot = 0;
    for (int d = 0; d < width; ++d) dot += q[row * width + d] * k[t * width + d];
    score[t] = dot / std::sqrt(128.);
    peak = std::max(peak, score[t]);
  }
  double sum = 0;
  std::array<double, width> out{};
  for (int t = 0; t < n; ++t) {
    const double p = std::exp(score[t] - peak);
    sum += p;
    for (int d = 0; d < width; ++d) out[d] += p * v[t * width + d];
  }
  auto diff = [](double a, double b) { return std::abs(a - b) / std::max(1., std::abs(a)); };
  double worst = diff(peak + std::log(sum), result.lse[row]);
  for (int d = 0; d < width; ++d) worst = std::max(worst, diff(out[d] / sum, result.out[row * width + d]));
  return worst;
}

void evaluate(Blas& blas, Case c) {
  Fixture f(c);
  gpu::Stream stream(true, true);
  TELA_CHECK(cublasSetStream(blas.handle, stream) == CUBLAS_STATUS_SUCCESS, "stream");
  Run base(f, Policy::normal, false, stream), trial(f, Policy::normal, false, stream);
  const int n = c.rows, features = n * width;
  Array<double> q(features), k(features), v(features), score(n * chunk), out(features), lse(n);
  gpu::StreamSyncGuard guard(stream);
  base.numeric(0, stream);
  trial.numeric(count - 1, stream);
  for (auto* run : {&base, &trial})
    for (unsigned value : run->status.get()) TELA_CHECK(!value, "normal status");
  const auto flags = base.trace.get();
  const auto a = base.out.get(), b = trial.out.get(), x = base.lse.get(), y = trial.lse.get();
  const auto& m = base.buffers;
  double worst = 0;
  int audited = 0;
  for (int g = 0; g < c.batches * c.heads; ++g) {
    auto reference = [&](bool raw) {
      dense_reference(blas.handle, stream, {f.q.ptr(), m.half_q, m.qe}, {f.k.ptr(), m.half_k, m.ke},
                      {f.v.ptr(), m.half_v, m.ve}, {q.ptr(), k.ptr(), v.ptr(), score.ptr(), out.ptr(), lse.ptr()},
                      n, c.heads, g, raw);
      gpu::sync_download(stream);
      Result result{out.get(), lse.get()};
      if (g == 0 || !c.capture.empty()) {
        auto qa = q.get(), ka = k.get(), va = v.get();
        for (int r : {0, 63, 64, 179, 180, 649, 650, 30889, 30890, n - 1}) {
          if (r >= n) continue;
          worst = std::max(worst, audit(qa, ka, va, r, result));
          ++audited;
        }
      }
      return result;
    };
    auto extract = [&](const auto& data, const auto& logs) {
      Result r;
      r.out.resize(features);
      r.lse.assign(logs.begin() + g * n, logs.begin() + (g + 1) * n);
      for (int i = 0; i < n; ++i) {
        const auto index = ((g / c.heads * n + i) * c.heads + g % c.heads) * width;
        std::copy_n(data.data() + index, width, r.out.data() + i * width);
      }
      return r;
    };
    auto current = extract(a, x), k64 = extract(b, y);
    auto half = reference(false), raw = reference(true);
    auto record = [&](const char* group, int first, int end) {
      auto pair = [&](const char* mode, const Result& ref, const Result& test) {
        measure(c, g, flags[g] || flags[c.batches * c.heads + g], group, first, end, mode, ref, test);
      };
      pair("operand_current", half, current);
      pair("operand_k64", half, k64);
      pair("raw_current", raw, current);
      pair("raw_k64", raw, k64);
      pair("conversion", raw, half);
      pair("delta", current, k64);
    };
    if (!c.capture.empty()) {
      record("text", 0, 180);
      record("audio", 180, 650);
      record("video", 650, 30890);
      record("sheet", 30890, n);
    } else record("all", 0, n);
    std::fflush(stdout);
  }
  std::fprintf(stderr, "audit,%s,%d,%d,%.15g\n", c.name.c_str(), n, audited, worst);
  TELA_CHECK(worst < 1e-7, "CPU vs FP64");
}

int quality(const char* captures) {
  Blas blas;
  std::puts("case,rows,batch,head,scaled,group,queries,comparison,class,relative,cosine,max_abs,peak,lse,fp32_floor,nonfinite,pass");
  for (auto name : stress) evaluate(blas, {name, 129, 1});
  for (int n : {1, 63, 64, 65, 127, 128, 129}) evaluate(blas, {"edge", n, 4, 2});
  for (auto name : {"loss", "tiny"}) evaluate(blas, {name, 129, 4});
  evaluate(blas, {"reuse", 321, 4, 2, 4, true});
  for (int n : {short_rows, full})
    for (bool mixed : {false, true}) evaluate(blas, workload(n, mixed));
  for (int step : {2, 7})
    for (int block : {0, 24, 40, 45, 48, 49})
      evaluate(blas, {std::to_string(step) + "-" + std::to_string(block), full, 3, 1, 3, false, captures});
  return 0;
}
