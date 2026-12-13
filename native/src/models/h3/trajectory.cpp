#include "models/common/checkpoint.h"
#include "models/h3/trajectory.h"
#include "models/h3/dit_sampler_internal.h"
#include "models/h3/dit_io.h"

#include "core/bump.h"
#include "core/duty.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "models/h3/checkpoint.h"
#include "models/h3/kernels/dit_embed.h"
#include "models/common/vram.h"
#include "models/common/sampler.h"
#include "nn/f32/norm.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cmath>
#include <numeric>
#include <optional>
#include <unordered_map>

namespace tela::model::dense {
namespace {

using Clock = std::chrono::steady_clock;
using bf16 = __nv_bfloat16;
using Format = linear::Format;

double milliseconds(Clock::time_point begin) {
  return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

struct TensorData {
  std::vector<std::byte> bytes;
  std::size_t offset = 0;
  const std::byte* source = nullptr;
  std::size_t size = 0;
};

struct WeightOffset {
  std::size_t codes = 0;
  std::optional<std::size_t> scale, bias;
  int rows = 0, cols = 0;
  linear::Weight bind(std::byte* base) const {
    return {base + codes, scale ? reinterpret_cast<float*>(base + *scale) : nullptr,
            bias ? reinterpret_cast<bf16*>(base + *bias) : nullptr, rows, cols};
  }
};

class Upload {
 public:
  explicit Upload(const Safetensors& file) : file_(file) {}
  template<class T>
  std::size_t add(const std::string& key, std::initializer_list<std::int64_t> shape, bool bias = false) {
    expect_float(file_, key, shape);
    const auto found = offsets_.find(key);
    if (found != offsets_.end()) return found->second;
    const auto& tensor = file_.at(key);
    std::size_t count = 1;
    for (const auto dim : tensor.shape) count *= std::size_t(dim);
    const auto host = os::host_mem_info();
    const auto available = vram::sat_sub(std::min(host.available_bytes, host.commit_available_bytes), os::host_pin_headroom_bytes());
    if (count > available / (2 * sizeof(T))) throw std::runtime_error("trajectory: host conversion budget exceeded");
    auto values = read_as<T>(file_, key);
    if constexpr (std::is_same_v<T, float>) {
      if (bias) values = checkpoint::adaln_bias(file_, key, std::int64_t(values.size()));
    }
    for (const auto value : values)
      if (!std::isfinite(float(value))) throw std::runtime_error("nonfinite checkpoint tensor: " + key);
    const auto offset = round_up(measure_.offset, std::size_t(256));
    measure_.alloc<std::byte>(values.size() * sizeof(T));
    TensorData data{{}, offset};
    data.bytes.resize(values.size() * sizeof(T));
    std::memcpy(data.bytes.data(), values.data(), data.bytes.size());
    values_.push_back(std::move(data));
    offsets_.emplace(key, offset);
    return offset;
  }
  std::size_t raw(const std::string& key, Dtype dtype, std::initializer_list<std::int64_t> shape) {
    const auto& tensor = expect_tensor(file_, key, dtype, shape);
    const auto offset = round_up(measure_.offset, std::size_t(256));
    measure_.alloc<std::byte>(tensor.bytes);
    TensorData data{{}, offset};
    data.source = tensor.data;
    data.size = tensor.bytes;
    if (dtype == Dtype::f32) {
      const auto* values = reinterpret_cast<const float*>(tensor.data);
      for (std::size_t i = 0; i < tensor.bytes / sizeof(float); ++i)
        if (!(values[i] > 0.f) || !std::isfinite(values[i])) throw std::runtime_error("invalid scale: " + key);
    }
    values_.push_back(std::move(data));
    offsets_[key] = offset;
    return offset;
  }
  std::size_t bytes() const { return round_up(measure_.bytes(), std::size_t(256)); }
  std::size_t payload_bytes() const {
    std::size_t result=0;
    for (const auto& value:values_) result+=value.source ? value.size : value.bytes.size();
    return result;
  }
  void upload(std::byte* target, cudaStream_t stream) const {
    for (const auto& copy : copies())
      CUDA_CHECK(cudaMemcpyAsync(target + copy.offset, copy.host, copy.bytes, cudaMemcpyHostToDevice, stream));
  }
  std::vector<Copy> copies() const {
    std::vector<Copy> result;
    for (const auto& value : values_)
      result.push_back({value.source ? value.source : value.bytes.data(), value.offset,
                        value.source ? value.size : value.bytes.size()});
    return result;
  }
  template<class T> const T* at(std::byte* target, const std::string& key) const {
    return reinterpret_cast<const T*>(target + offsets_.at(key));
  }
  WeightOffset linear(const std::string& key, int rows, int cols) {
    const auto format = tela::checkpoint::linear_format(file_, key, rows, cols);
    const auto codes = format == Format::int8 ? raw(key + ".weight", Dtype::i8, {rows, cols}) : add<bf16>(key + ".weight", {rows, cols});
    const auto scale = format == Format::int8 ? raw(key + ".weight_scale", Dtype::f32, {rows, 1}) : 0;
    const auto bias = file_.has(key + ".bias") ? add<bf16>(key + ".bias", {rows}) : 0;
    return {codes, format == Format::int8 ? std::optional<std::size_t>(scale) : std::nullopt,
             file_.has(key + ".bias") ? std::optional<std::size_t>(bias) : std::nullopt, rows, cols};
  }
 private:
  const Safetensors& file_;
  Bump measure_ = Bump::measure();
  std::vector<TensorData> values_;
  std::unordered_map<std::string, std::size_t> offsets_;
};

struct BlockData {
  Upload upload;
  std::array<WeightOffset, 4> linears;
  std::array<std::size_t, 4> norms{};
  Format storage;
  BlockData(const Safetensors& file, const std::string& prefix, std::span<const lora::Linear> projections) : upload(file) {
    if (projections.size()!=linears.size()) throw std::runtime_error("trajectory: invalid block descriptor count");
    for (std::size_t i=0;i<projections.size();++i) {
      const auto& desc=projections[i];
      const auto key=desc.key.substr(std::string_view("diffusion_model.").size());
      const auto format=tela::checkpoint::linear_format(file,key,desc.rows,desc.cols);
      if (i==0) storage=format;
      if (format!=storage) throw std::runtime_error("mixed block projection formats unavailable");
      linears[i]=upload.linear(key,desc.rows,desc.cols);
    }
    norms[0] = upload.add<bf16>(prefix + "norm1.weight", {hidden});
    norms[1] = upload.add<bf16>(prefix + "norm2.weight", {hidden});
    norms[2] = upload.add<bf16>(prefix + "attn.q_norm.weight", {head_dim});
    norms[3] = upload.add<bf16>(prefix + "attn.k_norm.weight", {head_dim});
  }
  model::Block bind(std::byte* base) const {
    model::Block w;
    w.qkv = linears[0].bind(base); w.out = linears[1].bind(base);
    w.fc1 = linears[2].bind(base); w.fc2 = linears[3].bind(base);
    w.norm1 = reinterpret_cast<bf16*>(base + norms[0]); w.norm2 = reinterpret_cast<bf16*>(base + norms[1]);
    w.q_norm = reinterpret_cast<bf16*>(base + norms[2]); w.k_norm = reinterpret_cast<bf16*>(base + norms[3]);
    return w;
  }
};

struct Events {
  std::vector<gpu::Event> values;
  std::vector<cudaEvent_t> handles;
  explicit Events(int count) {
    for (int i = 0; i < count; ++i) values.push_back(gpu::Event::create(cudaEventDefault));
    for (const auto& value : values) handles.push_back(value.get());
  }
  void record(int i, cudaStream_t s) { values[i].record(s); }
  double between(int a, int b) const {
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, values[a], values[b])); return ms;
  }
};

void save_tensor(const std::filesystem::path& path, const std::string& name, const float* data,
                  std::vector<std::int64_t> shape, cudaStream_t stream) {
  const std::uint64_t bytes = std::accumulate(shape.begin(), shape.end(), std::uint64_t(sizeof(float)), std::multiplies<>());
  const TensorSpec spec{name, "F32", std::move(shape), bytes};
  SafetensorsStreamWriter writer(path, {&spec, 1});
  writer.write_dev(data, bytes, stream);
  writer.finish();
}

}

void check_schedule(Sampler sampler, std::span<const float> sigmas) {
  if (sampler != Sampler::lcm && sampler != Sampler::res_multistep)
    throw std::runtime_error("Volta native: supported samplers are lcm and res_multistep");
  if (sigmas.size() < 2 || sigmas.size() > k_max_steps + 1 || sigmas.front() != 1.f || sigmas.back() != 0.f)
    throw std::runtime_error("trajectory: explicit full sigma schedule required");
  for (std::size_t i = 1; i < sigmas.size(); ++i)
    if (!std::isfinite(sigmas[i]) || sigmas[i] >= sigmas[i - 1]) throw std::runtime_error("trajectory: invalid sigma order");
}

void check_request(const Request& r) {
  check_schedule(r.sampler, r.sigmas);
  layout::validate(r.layout);
  if (!r.control_latent.empty() || !r.cond_audio.empty() || !r.mask_video.empty() || !r.mask_audio.empty() ||
      !std::isfinite(r.cfg_scale) || r.cfg_scale > 1.f || r.cfg_scale < 0.f ||
      (r.sampler == Sampler::res_multistep && r.cfg_scale != 0.f && r.cfg_scale != 1.f) ||
      r.shift_video != model::shift_video || r.shift_audio != model::shift_audio ||
      r.audio_scale != model::shift_video / model::shift_audio || !r.text_uncond.empty() ||
      r.layout_uncond.rows || !r.extra_layouts.empty() || r.layout_no_kf.rows || r.layout_uncond_no_kf.rows ||
      !r.dwd_adapter.empty() || r.diff_diffusion || r.keyframe_until != 0.f || r.stop_after_step != 0 ||
      r.cond_video_no_kf_rows != 0 || r.min_timesteps != 0 || r.min_ranges != 0 || r.force_row_mod || r.force_video_head_t)
    throw std::runtime_error("Volta native: unsupported packed request features");
  if (r.video_t <= 0 || r.video_t > 8192 || r.video_h <= 0 || r.video_h > 8192 || r.video_w <= 0 ||
      r.video_w > 8192 || r.video_h % patch || r.video_w % patch || r.audio_t <= 0 || r.audio_t > 1000000 ||
      r.text.empty() || r.text.dtype() != Dtype::f32 || r.text.features() != text_dim || r.text.rows() > 32768 ||
      r.layout.rows > 1000000 ||
      !std::isfinite(r.visual_aug) || r.visual_aug < 0.f || r.visual_aug > 1.f ||
      !std::isfinite(r.audio_aug) || r.audio_aug < 0.f || r.audio_aug > 1.f)
    throw std::runtime_error("Volta native: invalid request geometry, precision or augmentation");
  int references = 0, reference_rows = 0;
  for (const auto& segment : r.layout.segments) {
    if (segment.is_sparse) throw std::runtime_error("Volta native: sparse reference is unsupported");
    switch (segment.kind) {
      case layout::Kind::text:
        if (segment.end - segment.begin != r.text.rows()) throw std::runtime_error("Volta native: text shape mismatch");
        break;
      case layout::Kind::ref_img:
        if (++references > 1 || segment.t != 1) throw std::runtime_error("Volta native: requires at most one reference image");
        reference_rows += segment.end - segment.begin;
        break;
      case layout::Kind::audio:
      case layout::Kind::video: break;
      default: throw std::runtime_error("Volta native: unsupported conditioning segment");
    }
  }
  const auto video = layout::output_segment(r.layout, layout::Kind::video);
  const auto audio = layout::output_segment(r.layout, layout::Kind::audio);
  const std::size_t nv = std::size_t(r.video_t) * r.video_h * r.video_w * latent_channels;
  const std::size_t na = std::size_t(r.audio_t) * audio_streams * audio_in;
  if (video.t != r.video_t || video.h * patch != r.video_h || video.w * patch != r.video_w ||
      std::size_t(audio.end - audio.begin) * audio_in != na || r.video.size() != nv || r.audio.size() != na ||
      r.cond_video.size() != std::size_t(reference_rows) * video_in)
    throw std::runtime_error("Volta native: latent or conditioning shape mismatch");
  if (r.noise_video.size() != nv || r.noise_audio.size() != na)
    throw std::runtime_error("Volta native: initial noise modality shape mismatch");
  const auto count = std::size_t(noise_count(r.sampler, r.sigmas));
  if (r.step_noise_video.size() != count || r.step_noise_audio.size() != count)
    throw std::runtime_error("Volta native: step noise count mismatch");
  for (std::size_t step = 0; step < count; ++step)
    if (r.step_noise_video[step].size() != nv || r.step_noise_audio[step].size() != na)
      throw std::runtime_error("Volta native: step noise modality shape mismatch");
  const auto finite = [](const auto& values) {
    if (std::any_of(values.begin(), values.end(), [](float value) { return !std::isfinite(value); }))
      throw std::runtime_error("Volta native: nonfinite latent, conditioning or noise");
  };
  finite(r.noise_video); finite(r.noise_audio);
  finite(r.cond_video); finite(r.video); finite(r.audio);
  for (const auto& values : r.step_noise_video) finite(values);
  for (const auto& values : r.step_noise_audio) finite(values);
}

static TrajectoryResult run_trajectory(const std::filesystem::path& checkpoint_path, const TrajectoryInput& input,
                         int device_id, cudaStream_t stream, TrajectoryOptions options, const std::filesystem::path& output,
                         const Request* canonical) {
  if (options.resident < 0 || options.resident > block_count || options.slots < 1 || options.slots > 2 ||
      options.chunk_rows <= 0 || (options.graph && (options.resident != block_count || options.trace)))
    throw std::runtime_error("trajectory: invalid residency/chunk/graph policy");
  if (options.policy != kernels::numeric::Policy::normal && options.policy != kernels::numeric::Policy::strict &&
      options.policy != kernels::numeric::Policy::diagnostic) throw std::runtime_error("trajectory: invalid numeric policy");
  if (options.source != WeightSource::pageable && options.source != WeightSource::pinned && options.source != WeightSource::staged)
    throw std::runtime_error("trajectory: invalid weight source");
  if (!output.empty() && std::filesystem::exists(output) && !std::filesystem::is_empty(output))
    throw std::runtime_error("trajectory: output directory must be empty");
  const auto load_begin = Clock::now();
  gpu::DeviceGuard device(device_id);
  if (stream) {
    int owner = -1;
    CUDA_CHECK(cudaStreamGetDevice(stream,&owner));
    if (owner != device_id) throw std::runtime_error("trajectory: stream device mismatch");
  }
  if (options.trace && output.empty()) throw std::runtime_error("trajectory: trace requires diagnostic output");
  (void)gpu::pick_block(gpu::read(device_id), gpu::compiled_backends(), {});
  Safetensors file(checkpoint_path);
  const std::vector<std::int64_t> vshape{1,latent_channels,input.video_t,input.video_h,input.video_w};
  const std::vector<std::int64_t> ashape{1,audio_in,audio_streams,input.audio_t};
  const std::vector<std::int64_t> tshape{std::int64_t(input.text.size()/text_dim),text_dim};
  if (vshape.size() != 5 || vshape[0] != 1 || vshape[1] != latent_channels || vshape[3] % 2 || vshape[4] % 2 ||
      ashape.size() != 4 || ashape[0] != 1 || ashape[1] != audio_in || ashape[2] != audio_streams ||
      tshape.size() != 2 || tshape[1] != text_dim)
    throw std::runtime_error("trajectory: unsupported latent/text shape");
  for (const auto dim : vshape) if (dim <= 0 || dim > 8192) throw std::runtime_error("trajectory: video dimensions out of bounds");
  for (const auto dim : ashape) if (dim <= 0 || dim > 1000000) throw std::runtime_error("trajectory: audio dimensions out of bounds");
  if (tshape[0] <= 0 || tshape[0] > 32768) throw std::runtime_error("trajectory: text rows out of bounds");
  if (vshape[2] * (vshape[3] / patch) * (vshape[4] / patch) + ashape[3] * 2 + tshape[0] > 1000000)
    throw std::runtime_error("trajectory: sequence exceeds bounded plan");
  const int vt = int(vshape[2]), vh = int(vshape[3]), vw = int(vshape[4]), at = int(ashape[3]), text = int(tshape[0]);
  const int vr = vt * (vh / patch) * (vw / patch), ar = audio_streams * at, rows = canonical ? canonical->layout.rows : text + ar + vr;
  const auto nv = std::size_t(vt) * vh * vw * latent_channels, na = std::size_t(at) * audio_streams * audio_in, floats = nv + na;
  const auto sigmas = input.sigmas;
  if (!canonical) check_schedule(Sampler::lcm, sigmas);
  const int count = int(sigmas.size()) - 1, steps = options.steps ? options.steps : count;
  if (steps <= 0 || steps > count) throw std::runtime_error("trajectory: invalid step limit");
  if (input.text.size() != std::size_t(text)*text_dim || input.video.size()!=nv || input.audio.size()!=na ||
      input.positions.size()!=std::size_t(rows)*3 || (!canonical && input.row_mod.size()!=std::size_t(count)*rows) ||
      (!canonical && input.times.size()!=std::size_t(count)*2) || (!canonical && input.step_noise.size()!=std::size_t(count-1)*floats))
    throw std::runtime_error("trajectory: incomplete typed input spans");
  const auto* position_values = input.positions.data();
  for (const auto value : input.positions)
    if (!std::isfinite(value)) throw std::runtime_error("trajectory: nonfinite position");
  for (const auto span : {input.video,input.audio,input.text,input.step_noise})
    for (const auto value : span)
      if (!std::isfinite(value)) throw std::runtime_error("trajectory: nonfinite input");
  Request legacy;
  if (!canonical) {
    legacy.video_t=vt; legacy.video_h=vh; legacy.video_w=vw; legacy.audio_t=at;
    legacy.shift_video=shift_video; legacy.shift_audio=shift_audio; legacy.audio_scale=shift_video/shift_audio;
    legacy.sigmas.assign(sigmas.begin(),sigmas.end());
    for (int step=0;step<count-1;++step) {
      const auto first=input.step_noise.begin()+std::size_t(step)*floats;
      legacy.step_noise_video.emplace_back(first,first+nv);
      legacy.step_noise_audio.emplace_back(first+nv,first+floats);
    }
    const std::vector<layout::Segment> segments{{0,text,layout::Kind::text}, {text,text+ar,layout::Kind::audio},
        {text+ar,rows,layout::Kind::video,vt,vh/patch,vw/patch}};
    legacy.layout=layout::regroup(segments,input.positions,std::vector<std::uint8_t>(text,1));
    canonical=&legacy;
  }
  std::vector<Modulation> step_mods;
  step_mods.reserve(count);
  int max_timesteps=1;
  for (int step=0;step<count;++step) {
    auto mod=assign_modulation(*canonical,sigmas[step]);
    if (!input.times.empty()) {
      const float first=input.times[2*step], last=input.times[2*step+1];
      if (mod.timesteps.size()>2 || !std::isfinite(first) || !std::isfinite(last) || first<0.f || last>1.f || first>last ||
          std::abs(first-mod.timesteps.front())>1e-6f || std::abs(last-mod.timesteps.back())>1e-6f)
        throw std::runtime_error("trajectory: timestep disagrees with shared modulation");
      for (int row=0;row<rows;++row)
        if (input.row_mod[std::size_t(step)*rows+row]!=mod.row_mod[row])
          throw std::runtime_error("trajectory: row mapping disagrees with shared modulation");
      mod.timesteps.front()=first;
      if (mod.timesteps.size()>1) mod.timesteps.back()=last;
    }
    max_timesteps=std::max(max_timesteps,int(mod.timesteps.size()));
    step_mods.push_back(std::move(mod));
  }
  const auto video_segment=layout::output_segment(canonical->layout,layout::Kind::video);
  const auto audio_segment=layout::output_segment(canonical->layout,layout::Kind::audio);
  const int video_begin=video_segment.begin, audio_begin=audio_segment.begin;
  for (const auto& name : file.names()) {
    for (const auto& [prefix, limit] : std::array<std::pair<std::string_view, int>, 2>{{{"blocks.", block_count}, {"token_refiner.blocks.", refiner_block_count}}}) {
      if (!name.starts_with(prefix)) continue;
      const auto end = name.find('.', prefix.size());
      const auto index = std::stoi(name.substr(prefix.size(), end - prefix.size()));
      if (index < 0 || index >= limit) throw std::runtime_error("trajectory: extra checkpoint block");
    }
    if (name.find("lora_") != std::string::npos || name.find("basis_proj") != std::string::npos)
      throw std::runtime_error("trajectory: extra blocks/LoRA/basis head unavailable");
  }
  const auto h3_linears=linears_for();
  std::vector<BlockData> blocks;
  for (int i = 0; i < block_count; ++i)
    blocks.emplace_back(file, "blocks." + std::to_string(i) + ".",h3_linears.block_gemms().subspan(std::size_t(i)*4,4));
  std::vector<BlockData> refiners;
  for (int i = 0; i < refiner_block_count; ++i)
    refiners.emplace_back(file, "token_refiner.blocks." + std::to_string(i) + ".",h3_linears.refiner_gemms().subspan(std::size_t(i)*4,4));
  Upload fixed(file);
  const auto condition_format = tela::checkpoint::linear_format(file, "condition_proj", hidden, text_dim);
  auto condition = fixed.linear("condition_proj", h3_linears.condition().rows, h3_linears.condition().cols);
  fixed.add<bf16>("token_refiner.final_norm.weight", {hidden});
  fixed.add<bf16>("video_patch_proj.weight", {hidden, video_in});
  fixed.add<float>("video_patch_proj.bias", {hidden});
  fixed.add<bf16>("audio_patch_proj.weight", {hidden, audio_in});
  fixed.add<float>("audio_patch_proj.bias", {hidden});
  fixed.add<float>("adaln_t_table", {curve_rows, curve_dim});
  fixed.add<float>("rope.inv_freq", {rope_freqs});
  fixed.add<bf16>("final_layer.norm.weight", {hidden});
  fixed.add<bf16>("final_layer.adaln_proj.linear.weight", {2 * hidden, curve_dim});
  fixed.add<float>("final_layer.adaln_proj.linear.bias", {2 * hidden}, true);
  for (const std::string key : {"video", "audio"}) {
    const int dim = key == "video" ? video_in : audio_in;
    fixed.add<bf16>("final_layer." + key + "_out.weight", {dim, hidden});
    fixed.add<float>("final_layer." + key + "_out.bias", {dim});
  }
  for (int i = 0; i < block_count; ++i) {
    const auto prefix = "blocks." + std::to_string(i) + ".adaln_proj.linear.";
    fixed.add<bf16>(prefix + "weight", {modalities * 6 * hidden, curve_dim});
    fixed.add<float>(prefix + "bias", {modalities * 6 * hidden}, true);
  }
  std::vector<std::size_t> offsets(block_count), sizes;
  std::size_t weight_bytes = fixed.bytes();
  for (const auto& r : refiners) weight_bytes += r.upload.bytes();
  for (int i = 0; i < block_count; ++i) {
    sizes.push_back(blocks[i].upload.bytes());
    if (i < options.resident) { offsets[i] = weight_bytes; weight_bytes += sizes.back(); }
  }
  const auto stride = *std::max_element(sizes.begin(), sizes.end());
  const auto ring_bytes = options.resident < block_count ? stride * options.slots : 0;
  const auto initial_v = input.video, initial_a = input.audio;
  std::vector<float> identity(6 * hidden);
  std::fill(identity.begin() + 2 * hidden, identity.begin() + 3 * hidden, 1.f);
  std::fill(identity.begin() + 5 * hidden, identity.end(), 1.f);
  const auto text_input = input.text;
  Arena weights, arena, ring_arena;
  float *h = nullptr, *refined = nullptr, *modulation = nullptr, *curve = nullptr, *head_mod = nullptr;
  float *x = nullptr, *prediction = nullptr, *noise = nullptr, *vrows = nullptr, *arows = nullptr, *head_rows = nullptr;
  float* cond_video = nullptr;
  bf16* rope = nullptr;
  std::int32_t* row_mod = nullptr;
  double* positions = nullptr;
  float* time_values = nullptr;
  float* ref_table = nullptr;
  int* scales = nullptr;
  float *samples = nullptr, *head_samples = nullptr, *head_values = nullptr, *embed_samples = nullptr;
  Slots slots;
  slots.add(head_samples, options.trace ? std::size_t(steps * 2 * 17 * hidden) : 0, 0, 8);
  slots.add(head_values, options.trace ? std::size_t(steps * 2 * 17 * video_in) : 0, 0, 8);
  slots.add(embed_samples, options.trace ? std::size_t(2 * 17 * hidden) : 0, 0, 8);
  slots.add(samples, options.trace ? std::size_t(steps * 3 * 17 * hidden) : 0, 0, 8);
  slots.add(scales, options.trace ? std::size_t(steps * block_count * 9 * heads) : 0, 0, 8);
  slots.add(h, std::size_t(rows) * hidden, 0, 8);
  slots.add(cond_video, canonical->cond_video.size(), 0, 8);
  slots.add(refined, std::size_t(text) * hidden, 0, 8);
  slots.add(modulation, std::size_t(max_timesteps) * modalities * 6 * hidden, 0, 8);
  slots.add(curve, std::size_t(max_timesteps) * curve_dim, 0, 8);
  slots.add(head_mod, std::size_t(max_timesteps) * 2 * hidden, 0, 8);
  slots.add(x, floats, 0, 8);
  slots.add(prediction, floats, 0, 8);
  slots.add(noise, noise_count(canonical->sampler, sigmas) ? floats : 0, 0, 8);
  detail::StepHistory history;
  slots.add(history.prev, steps > 1 && history_count(canonical->sampler) ? floats : 0, 0, 8);
  slots.add(vrows, std::size_t(vr) * video_in, 1, 1); slots.add(arows, std::size_t(ar) * audio_in, 1, 1);
  slots.add(head_rows, std::max(nv, na), 7, 7);
  slots.add(rope, std::size_t(rows) * 4 * 3 * rope_freqs, 0, 8);
  slots.add(row_mod, std::size_t(rows), 0, 8); slots.add(positions, std::size_t(rows) * 3, 0, 8);
  slots.add(time_values, std::size_t(max_timesteps), 0, 8); slots.add(ref_table, std::size_t(6 * hidden), 0, 8);
  const Shape shape{rows, hidden, heads, ffn, options.chunk_rows};
  const auto scratch_bytes = 256 + dense::scratch_bytes(shape, options.policy);
  TrajectoryResult result;
  result.total_steps = count;
  result.reference_rows = int(canonical->cond_video.size()/video_in); result.max_timesteps = max_timesteps;
  result.rows = rows; result.text_rows = text; result.video_rows = vr; result.audio_rows = ar;
  result.weight_transfer_bytes=fixed.payload_bytes();
  for (const auto& refiner:refiners) result.weight_transfer_bytes+=refiner.upload.payload_bytes();
  for (int i=0;i<block_count;++i)
    result.weight_transfer_bytes+=blocks[i].upload.payload_bytes()*std::size_t(i<options.resident ? 1 : steps);
  result.weight_bytes = weight_bytes; result.ring_bytes = ring_bytes; result.scratch_bytes = scratch_bytes;
  CUDA_CHECK(cudaMemGetInfo(&result.free_before, &result.total_bytes));
  const auto required = weight_bytes + slots.peak() + scratch_bytes + ring_bytes;
  auto limit = vram::sat_sub(result.free_before, options.margin_bytes);
  if (options.cap_bytes) {
    const auto external = result.total_bytes - result.free_before;
    const auto capped_free = vram::sat_sub(options.cap_bytes, external);
    limit = std::min(limit, vram::sat_sub(capped_free, options.margin_bytes));
  }
  const vram::Option memory_option{.fixed_bytes = required - std::accumulate(sizes.begin(), sizes.begin() + options.resident, std::size_t(0)),
                                   .allow_graph = options.graph};
  const auto selected = vram::pick(limit, std::span(sizes).first(options.resident), {&memory_option, 1}, 13.09, 1000.0);
  if (required > limit || selected.index < 0 || selected.resident_blocks != options.resident) throw std::runtime_error("trajectory: live set exceeds free-based budget required=" +
      std::to_string(required) + " available=" + std::to_string(limit));
  weights.resize(weight_bytes); slots.place_into(arena, 0);
  if (ring_bytes) ring_arena.resize(ring_bytes);
  auto workspace = std::make_shared<Workspace>(shape, options.policy, device_id, stream, scratch_bytes);
  gpu::StreamSyncGuard drain(stream);
  Weights w;
  w.condition = condition.bind(weights.at(0));
  w.refiner_norm = fixed.at<bf16>(weights.at(0), "token_refiner.final_norm.weight");
  w.io.video_patch = fixed.at<bf16>(weights.at(0), "video_patch_proj.weight");
  w.io.video_patch_bias = fixed.at<float>(weights.at(0), "video_patch_proj.bias");
  w.io.audio_patch = fixed.at<bf16>(weights.at(0), "audio_patch_proj.weight");
  w.io.audio_patch_bias = fixed.at<float>(weights.at(0), "audio_patch_proj.bias");
  w.io.head_adaln = fixed.at<bf16>(weights.at(0), "final_layer.adaln_proj.linear.weight");
  w.io.head_adaln_bias = fixed.at<float>(weights.at(0), "final_layer.adaln_proj.linear.bias");
  w.curve_table = fixed.at<float>(weights.at(0), "adaln_t_table");
  w.inv_freq = fixed.at<float>(weights.at(0), "rope.inv_freq");
  w.head_norm = fixed.at<bf16>(weights.at(0), "final_layer.norm.weight");
  w.head.video_w = fixed.at<bf16>(weights.at(0), "final_layer.video_out.weight");
  w.head.video_b = fixed.at<float>(weights.at(0), "final_layer.video_out.bias");
  w.head.audio_w = fixed.at<bf16>(weights.at(0), "final_layer.audio_out.weight");
  w.head.audio_b = fixed.at<float>(weights.at(0), "final_layer.audio_out.bias");
  if (!canonical->cond_video.empty())
    CUDA_CHECK(cudaMemcpyAsync(cond_video, canonical->cond_video.data(), canonical->cond_video.size()*sizeof(float),
                               cudaMemcpyHostToDevice, stream));
  Events upload_events(2), refiner_events(2);
  upload_events.record(0, stream);
  fixed.upload(weights.at(0), stream);
  std::vector<std::byte*> ref_bases;
  std::size_t cursor = fixed.bytes();
  for (const auto& r : refiners) { ref_bases.push_back(weights.at(cursor)); r.upload.upload(weights.at(cursor), stream); cursor += r.upload.bytes(); }
  for (int i = 0; i < options.resident; ++i) blocks[i].upload.upload(weights.at(offsets[i]), stream);
  upload_events.record(1, stream);
  CUDA_CHECK(cudaMemcpyAsync(x, initial_v.data(), nv * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(x + nv, initial_a.data(), na * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(positions, position_values, std::size_t(rows) * 3 * sizeof(double), cudaMemcpyHostToDevice, stream));
  embed::build_rope(positions, rows, w.inv_freq, rope, stream);
  CUDA_CHECK(cudaMemcpyAsync(ref_table, identity.data(), identity.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  result.load_ms = milliseconds(load_begin);
  result.weight_upload_ms = upload_events.between(0, 1);
  std::vector<std::unique_ptr<Block>> refiner_bound;
  const auto ref_begin = Clock::now();
  refiner_events.record(0, stream);
  {
    auto c = workspace->context();
    CUDA_CHECK(cudaMemcpyAsync(refined, text_input.data(), text_input.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    const auto status = workspace->status();
    nn::f32::Execution exec{{1, 1, device_id, stream}, options.policy, status, status + 3, status + 4, status + 5};
    nn::f32::Linear{w.condition, condition_format, options.chunk_rows}.forward(c,
        nn::Tensor<const float>{refined, text, text_dim}, {h, text, hidden}, exec);
    for (int i = 0; i < refiner_block_count; ++i) {
      Input in{h, ref_table, {nullptr, nullptr, 0, 1, 6 * hidden}, nullptr, 1, 1, 1};
      refiner_bound.push_back(std::make_unique<Block>(Shape{text, hidden, heads, ffn, options.chunk_rows}, refiners[i].bind(ref_bases[i]),
          gpu::pick_block(gpu::read(device_id), gpu::compiled_backends(), {.storage = refiners[i].storage}), options.policy, in, device_id, stream, workspace));
      refiner_bound.back()->run(1, 1, 1);
    }
    linear::compat::a16::rms_norm(h, w.refiner_norm, refined, text, hidden, eps, stream);
  }
  refiner_events.record(1, stream);
  result.refiner_status=workspace->finish();
  if (!result.refiner_status.ok())
    throw std::runtime_error("trajectory: fatal refiner status linear="+std::to_string(result.refiner_status.linear)+
        " attention="+std::to_string(result.refiner_status.attention)+" epilogue="+std::to_string(result.refiner_status.epilogue));
  result.refiner_event_ms = refiner_events.between(0, 1);
  result.refiner_ms = milliseconds(ref_begin);
  if (!output.empty()) std::filesystem::create_directories(output);
  const auto refiner_output_begin = Clock::now();
  if (!output.empty()) save_tensor(output / "refined.safetensors", "hidden", refined, {text, hidden}, stream);
  const auto refiner_output_ms = milliseconds(refiner_output_begin);
  const auto plan_begin = Clock::now();
  std::vector<std::unique_ptr<Block>> bound;
  for (int i = 0; i < options.resident; ++i) {
    Input in{h, modulation, {nullptr, row_mod, 0, max_timesteps * modalities, 6 * hidden}, rope, std::uint64_t(i + 1), 1, 1};
    bound.push_back(std::make_unique<Block>(shape, blocks[i].bind(weights.at(offsets[i])),
        gpu::pick_block(gpu::read(device_id), gpu::compiled_backends(), {.storage = blocks[i].storage}), options.policy, in, device_id, stream, workspace));
  }
  const int tail_blocks = block_count - options.resident;
  std::unique_ptr<Pinned> pinned_tail;
  if (tail_blocks && options.source == WeightSource::pinned) {
    const auto bytes = stride * tail_blocks;
    const PinBudget budget{.span_bytes = bytes, .headroom_bytes = os::host_pin_headroom_bytes(),
                           .pinned_bytes = Pinned::total_pinned_bytes(), .pin_limit_bytes = os::host_pin_limit_bytes(),
                           .mem = os::host_mem_info(), .is_reserved = true};
    const auto pin_plan = check_pin_budget(budget);
    if (pin_plan == PinPlan::low_host_ram || pin_plan == PinPlan::pin_limit)
      throw std::runtime_error("trajectory: host pinned-tail budget exceeded before allocation");
    pinned_tail = Pinned::unpinned(bytes);
    for (int i = 0; i < tail_blocks; ++i)
      for (const auto& copy : blocks[options.resident + i].upload.copies())
        std::memcpy(pinned_tail->data() + std::size_t(i) * stride + copy.offset, copy.host, copy.bytes);
    if (!pinned_tail->pin(0, pinned_tail->size())) throw std::runtime_error("trajectory: pinned tail unavailable");
  }
  Pieces pieces;
  pieces.slot_bytes = stride;
  for (int step = 0; step < steps; ++step) for (int i = 0; i < tail_blocks; ++i)
    pieces.copies.push_back(pinned_tail ? std::vector<Copy>{{pinned_tail->data() + std::size_t(i) * stride, 0, sizes[options.resident + i]}} :
                                        blocks[options.resident + i].upload.copies());
  std::unique_ptr<PinnedUploader> uploader;
  if (tail_blocks && options.source == WeightSource::staged) uploader = std::make_unique<PinnedUploader>();
  std::vector<std::unique_ptr<Block>> streamed;
  for (int i = options.resident; i < block_count; ++i) for (int slot = 0; slot < options.slots; ++slot) {
    auto* base = ring_arena.at(std::size_t(slot) * stride);
    Input in{h, modulation, {nullptr, row_mod, 0, max_timesteps * modalities, 6 * hidden}, rope, std::uint64_t(i + 1), 1, 1};
    streamed.push_back(std::make_unique<Block>(shape, blocks[i].bind(base),
        gpu::pick_block(gpu::read(device_id), gpu::compiled_backends(), {.storage = blocks[i].storage}), options.policy, in, device_id, stream, workspace));
  }
  result.pinned_bytes = Pinned::total_pinned_bytes();
  result.arena_bytes = arena.capacity();
  std::size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total)); result.free_peak = free;
  std::array<const bf16*, block_count> adaln_weight{};
  std::array<const float*, block_count> adaln_bias{};
  for (int i = 0; i < block_count; ++i) {
    const auto key = "blocks." + std::to_string(i) + ".adaln_proj.linear.";
    adaln_weight[i] = fixed.at<bf16>(weights.at(0), key + "weight");
    adaln_bias[i] = fixed.at<float>(weights.at(0), key + "bias");
  }
  Events events(5), head_events(3), block_events(block_count + 1), copy_begin(steps * tail_blocks), copy_end(steps * tail_blocks);
  Events layer_events(options.trace ? 5*block_count : 0);
  std::unique_ptr<Ring> ring;
  if (tail_blocks) ring = std::make_unique<Ring>(pieces, options.slots, ring_arena.at(0), stream, uploader.get(),
      Ring::Trace{copy_begin.handles, copy_end.handles});
  result.plan_ms = milliseconds(plan_begin);
  result.steps.reserve(steps);
  const InputBuffers input_buffers{h, refined, cond_video, static_cast<const float*>(nullptr), vrows, arows, nv};
  const Latents latents{.step_noise=noise, .video_floats=nv, .floats=floats};
  const auto begin = Clock::now();
  gpu::PaceWindow pace_window;
  for (int step = 0; step < steps; ++step) {
    const auto step_begin = Clock::now();
    events.record(0, stream);
    const float sigma = sigmas[step], sigma_a = shift_sigma(sigma, shift_video, shift_audio);
    const auto& mod=step_mods[step];
    const int timestep_count=int(mod.timesteps.size());
    CUDA_CHECK(cudaMemcpyAsync(row_mod, mod.row_mod.data(),
                               std::size_t(rows) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(time_values, mod.timesteps.data(), mod.timesteps.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    embed::sample_curve(w.curve_table, time_values, timestep_count, curve, stream);
    embed_layout_inputs(w.io, input_buffers, *canonical, sigma, x, stream);
    if (options.trace && step == 0)
      for (int modality = 0; modality < 2; ++modality) for (int r = 0; r < 17; ++r) {
        const int first = modality == 0 ? video_begin : audio_begin, count_rows = modality == 0 ? vr : ar;
        CUDA_CHECK(cudaMemcpyAsync(embed_samples + std::size_t(modality * 17 + r) * hidden,
          h + std::size_t(first + r * (count_rows - 1) / 16) * hidden, std::size_t(hidden) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
    events.record(1, stream);
    if (ring && step == 0) ring->prefetch();
    double lease_wall_ms = 0;
    for (int i = 0; i < block_count; ++i) {
      if (options.on_block) options.on_block(step, i);
      block_events.record(i, stream);
      norm::project_adaln(curve, timestep_count, adaln_weight[i], adaln_bias[i], modalities * 6 * hidden, modulation, stream);
      Trace trace;
      if (options.trace) {
        trace.scales = {scales + std::size_t(step * block_count + i) * 9 * heads, std::size_t(9 * heads)};
        trace.normalized=layer_events.handles[5*i]; trace.qkv=layer_events.handles[5*i+1];
        trace.attention=layer_events.handles[5*i+2]; trace.out=layer_events.handles[5*i+3];
        trace.mlp=layer_events.handles[5*i+4];
      }
      if (i < options.resident) bound[i]->run(i + 1, 1, 1, options.graph && step > 0, trace);
      else {
        const int piece = step * tail_blocks + i - options.resident;
        const auto lease_begin = Clock::now();
        auto lease = ring->lease(piece);
        if (piece == 0 && uploader && !uploader->ready()) throw std::runtime_error("trajectory: requested pinned staging is unavailable");
        lease_wall_ms += milliseconds(lease_begin);
        streamed[(i - options.resident) * options.slots + piece % options.slots]->run(i + 1, 1, 1, false, trace);
      }
      if (options.on_block_done) options.on_block_done(step,i);
      gpu::pace(stream);
      if (options.trace && (i == 0 || i == 24 || i == 49)) {
        const int selected_block = i == 0 ? 0 : i == 24 ? 1 : 2;
        for (int r = 0; r < 17; ++r)
          CUDA_CHECK(cudaMemcpyAsync(samples + std::size_t((step * 3 + selected_block) * 17 + r) * hidden,
              h + std::size_t(r * (rows - 1) / 16) * hidden, std::size_t(hidden) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
    }
    block_events.record(block_count, stream);
    events.record(2, stream);

    if (!workspace->finish().ok()) throw std::runtime_error("trajectory: fatal block status at step " + std::to_string(step));
    head_events.record(0, stream);
    norm::project_adaln(curve, timestep_count, w.io.head_adaln, w.io.head_adaln_bias, 2 * hidden, head_mod, stream);
    if (options.trace)
      for (int modality = 0; modality < 2; ++modality) for (int r = 0; r < 17; ++r) {
        const int first = modality == 0 ? video_begin : audio_begin, count_rows = modality == 0 ? vr : ar;
        CUDA_CHECK(cudaMemcpyAsync(head_samples + std::size_t((step * 2 + modality) * 17 + r) * hidden,
          h + std::size_t(first + r * (count_rows - 1) / 16) * hidden, std::size_t(hidden) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
    project_output(*canonical, sigma, layout::Kind::video, h, w.head_norm, head_mod, mod.video_t,
                    {w.head.video_w,w.head.video_b}, head_rows, stream);
    if (options.trace) for (int r = 0; r < 17; ++r)
      CUDA_CHECK(cudaMemcpyAsync(head_values + std::size_t(step * 2 * 17 + r) * video_in,
        head_rows + std::size_t(r * (vr - 1) / 16) * video_in, std::size_t(video_in) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    embed::denoise(head_rows, vt, vh, vw, x, sigma, prediction, stream, nullptr, false);
    head_events.record(1, stream);
    project_output(*canonical, sigma, layout::Kind::audio, h, w.head_norm, head_mod, mod.audio_t,
                    {w.head.audio_w,w.head.audio_b}, head_rows, stream);
    if (options.trace) for (int r = 0; r < 17; ++r) {
      auto* destination = head_values + std::size_t((step * 2 + 1) * 17 + r) * video_in;
      CUDA_CHECK(cudaMemsetAsync(destination, 0, std::size_t(video_in) * sizeof(float), stream));
      CUDA_CHECK(cudaMemcpyAsync(destination, head_rows + std::size_t(r * (ar - 1) / 16) * audio_in,
                                 std::size_t(audio_in) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    embed::denoise_audio(head_rows, at, x + nv, sigma, sigma_a, shift_video / shift_audio, prediction + nv, stream, false);
    head_events.record(2, stream);
    norm::f32::check_finite(prediction, floats, workspace->status() + 2, stream);
    if (!workspace->finish().ok()) throw std::runtime_error("trajectory: fatal head status at step " + std::to_string(step));
    events.record(3, stream);
    if (options.on_step_x0) options.on_step_x0(step,prediction,milliseconds(step_begin));
    step_sampler(*canonical, latents, step, prediction, history.d1(step), history.d2(step), x, stream);
    if (step + 1 < steps) history.push(prediction, floats, stream);
    norm::f32::check_finite(x, floats, workspace->status() + 2, stream);
    events.record(4, stream); events.values.back().sync();
    if (!workspace->finish().ok()) throw std::runtime_error("trajectory: fatal scheduler status at step " + std::to_string(step));
    result.steps.push_back({events.between(0, 1), events.between(1, 2), events.between(2, 3), events.between(3, 4),
                             milliseconds(step_begin), 0, 0, head_events.between(0, 1), head_events.between(1, 2), workspace->finish()});
    result.steps.back().lease_wall_ms = lease_wall_ms;
    for (int i = 0; i < tail_blocks; ++i) {
      float transfer = 0;
      CUDA_CHECK(cudaEventElapsedTime(&transfer, copy_begin.values[step * tail_blocks + i], copy_end.values[step * tail_blocks + i]));
      result.steps.back().h2d_ms += transfer;
    }
    for (int i = 0; i < block_count; ++i) {
      auto& timing=result.steps.back();
      timing.block_ms[i] = block_events.between(i, i + 1);
      if (options.trace) {
        timing.attention_ms+=layer_events.between(5*i+1,5*i+2);
        timing.linear_ms+=layer_events.between(5*i,5*i+1)+layer_events.between(5*i+2,5*i+3);
        timing.mlp_ms+=layer_events.between(5*i+3,5*i+4);
      }
    }
    result.pinned_bytes = std::max(result.pinned_bytes, Pinned::total_pinned_bytes());
    ++result.forwards;
    CUDA_CHECK(cudaMemGetInfo(&free, &total)); result.free_peak = std::min(result.free_peak, free);
    const auto archive_begin = Clock::now();
    if (!output.empty()) save_tensor(output / ("prediction-" + std::to_string(step) + ".safetensors"), "packed", prediction, {std::int64_t(floats)}, stream);
    if (!output.empty()) save_tensor(output / ("latent-" + std::to_string(step) + ".safetensors"), "packed", x, {std::int64_t(floats)}, stream);
    if (options.trace && history.prev) {
      save_tensor(output / ("history-" + std::to_string(step) + ".safetensors"), "packed", history.prev, {std::int64_t(floats)}, stream);
      if (cond_video)
        save_tensor(output / ("reference-" + std::to_string(step) + ".safetensors"), "rows", cond_video,
                    {std::int64_t(canonical->cond_video.size()/video_in),video_in}, stream);
    }
    result.output_ms += milliseconds(archive_begin);
  }
  result.wall_ms = milliseconds(begin) - result.output_ms;
  const auto output_begin = Clock::now();
  if (!output.empty()) save_tensor(output / "video.safetensors", "latent", x, vshape, stream);
  std::vector<float> audio(na);
  CUDA_CHECK(cudaMemcpyAsync(audio.data(), x + nv, na * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  for (auto& value : audio) value /= shift_video / shift_audio;
  const std::pair<std::string, TensorView> tensor{"latent", {Dtype::f32, ashape, reinterpret_cast<const std::byte*>(audio.data()), na * sizeof(float)}};
  if (!output.empty()) write_safetensors(output / "audio.safetensors", {&tensor, 1});
  if (options.trace) {
    if (!canonical->cond_video.empty())
      save_tensor(output / "reference.safetensors", "rows", cond_video,
                  {std::int64_t(canonical->cond_video.size()/video_in),video_in}, stream);
    save_tensor(output / "head-inputs.safetensors", "hidden", head_samples, {steps, 2, 17, hidden}, stream);
    save_tensor(output / "head-values.safetensors", "values", head_values, {steps, 2, 17, video_in}, stream);
    save_tensor(output / "embed-values.safetensors", "hidden", embed_samples, {2, 17, hidden}, stream);
    save_tensor(output / "block-samples.safetensors", "hidden", samples, {steps, 3, 17, hidden}, stream);
    const TensorSpec spec{"scales", "I32", {steps, block_count, 9, heads}, std::uint64_t(steps * block_count * 9 * heads) * sizeof(int)};
    SafetensorsStreamWriter writer(output / "attention-scales.safetensors", {&spec, 1});
    writer.write_dev(scales, spec.bytes, stream); writer.finish();
  }
  result.video.resize(nv);
  CUDA_CHECK(cudaMemcpyAsync(result.video.data(),x,nv*sizeof(float),cudaMemcpyDeviceToHost,stream));
  gpu::sync_download(stream);
  result.audio = std::move(audio);
  result.output_ms += milliseconds(output_begin) + refiner_output_ms;
  return result;
}

TrajectoryResult denoise(const std::filesystem::path& checkpoint, const TrajectoryInput& input,
                         int device, cudaStream_t stream, TrajectoryOptions options, const std::filesystem::path& output) {
  return run_trajectory(checkpoint,input,device,stream,std::move(options),output,nullptr);
}

TrajectoryResult denoise(const std::filesystem::path& checkpoint, const Request& request,
                         int device, cudaStream_t stream, TrajectoryOptions options, const std::filesystem::path& output) {
  check_request(request);
  if (options.graph && request.sampler == Sampler::res_multistep)
    throw std::runtime_error("Volta native: res_multistep requires --cuda-graph off");
  if (options.graph && !request.cond_video.empty())
    throw std::runtime_error("Volta native: reference CUDA Graph is not qualified");
  const TrajectoryInput input{request.video_t,request.video_h,request.video_w,request.audio_t,
      request.video,request.audio,request.text.fp32(),request.sigmas,{},{},request.layout.positions,{}};
  return run_trajectory(checkpoint,input,device,stream,std::move(options),output,&request);
}

TrajectoryResult denoise(const std::filesystem::path& checkpoint, const std::filesystem::path& fixture,
                         const std::filesystem::path& output, TrajectoryOptions options) {
  if (output.empty()) throw std::runtime_error("trajectory: diagnostic output directory required");
  const Safetensors inputs(fixture/"inputs.safetensors");
  const auto& v = inputs.at("initial_video").shape;
  const auto& a = inputs.at("initial_audio").shape;
  if (v.size()!=5 || a.size()!=4 || v[0]!=1 || v[1]!=latent_channels || a[0]!=1 || a[1]!=audio_in || a[2]!=audio_streams)
    throw std::runtime_error("trajectory: unsupported fixture shapes");
  for (const auto dim:v) if (dim<=0 || dim>8192) throw std::runtime_error("trajectory: video dimensions out of bounds");
  for (const auto dim:a) if (dim<=0 || dim>1000000) throw std::runtime_error("trajectory: audio dimensions out of bounds");
  const auto& text_shape=inputs.at("text_states").shape;
  if (text_shape.size()!=2 || text_shape[1]!=text_dim || text_shape[0]<=0 || text_shape[0]>32768)
    throw std::runtime_error("trajectory: unsupported text shape");
  const auto rows=text_shape[0]+a[3]*audio_streams+v[2]*(v[3]/patch)*(v[4]/patch);
  if (rows>1000000) throw std::runtime_error("trajectory: sequence exceeds bounded plan");
  const auto& sigmas_shape=inputs.at("sigmas").shape;
  if (sigmas_shape.size()!=1 || sigmas_shape[0]<2 || sigmas_shape[0]>k_max_steps+1)
    throw std::runtime_error("trajectory: sigma schedule shape");
  const auto count=sigmas_shape[0]-1;
  expect_tensor(inputs,"row_mod",Dtype::i32,{count,rows});
  expect_float(inputs,"times",{count,2});
  const auto floats=latent_channels*v[2]*v[3]*v[4]+audio_in*audio_streams*a[3];
  expect_tensor(inputs,"step_noise",Dtype::f32,{count-1,floats});
  const auto video = read_as<float>(inputs,"initial_video"), audio = read_as<float>(inputs,"initial_audio");
  const auto text = read_as<float>(inputs,"text_states"), sigmas = read_as<float>(inputs,"sigmas");
  const auto times = read_as<float>(inputs,"times"), noise = read_as<float>(inputs,"step_noise");
  const auto& pos = expect_tensor(inputs,"positions",Dtype::f64,{std::int64_t(text.size()/text_dim)+a[3]*audio_streams+v[2]*(v[3]/patch)*(v[4]/patch),3});
  const auto& mod = inputs.at("row_mod");
  if (mod.dtype!=Dtype::i32) throw std::runtime_error("trajectory: row_mod dtype mismatch");
  gpu::DeviceGuard device(0);
  gpu::Stream stream = gpu::Stream::create(true,true);
  return denoise(checkpoint,{int(v[2]),int(v[3]),int(v[4]),int(a[3]),video,audio,text,sigmas,times,noise,
      {reinterpret_cast<const double*>(pos.data),pos.bytes/sizeof(double)},
      {reinterpret_cast<const std::int32_t*>(mod.data),mod.bytes/sizeof(std::int32_t)}},0,stream,options,output);
}

}
