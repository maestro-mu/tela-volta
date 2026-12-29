#include "check.h"
#include "gpu/capability.h"
#if defined(TELA_VOLTA_DENSE)
#include "engine/engine_internal.h"
#include "latent_output.h"
#include "models/h3/pipeline/internal.h"
#include "kernels/norm/f32.h"
#include "models/h3/checkpoint.h"
#include "models/common/checkpoint.h"
#include "models/h3/pipeline.h"
#include "models/h3/trajectory.h"
#endif

#include <limits>
#include <array>

using namespace tela;

#if defined(TELA_VOLTA_DENSE)
namespace {

void check_int8() {
  check::ScratchDir tmp("h3-int8");
  const auto path = tmp.dir / "linear.safetensors";
  constexpr std::string_view schema = R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})";
  const auto load = [&](float last, std::string_view json, Dtype type = Dtype::u8, int rows = 2) {
    const std::array<std::byte, 512> codes{};
    const std::array<float, 2> scales{1.f, last};
    const std::pair<std::string, TensorView> tensors[] = {
        {"proj.weight", {Dtype::i8, {2, 256}, codes.data(), codes.size()}},
        {"proj.weight_scale", {Dtype::f32, {2, 1}, reinterpret_cast<const std::byte*>(scales.data()), sizeof(scales)}},
        {"proj.comfy_quant", {type, {std::int64_t(json.size())}, reinterpret_cast<const std::byte*>(json.data()), json.size()}}};
    write_safetensors(path, tensors);
    return checkpoint::linear_format(Safetensors(path), "proj", rows, 256);
  };
  check::require(load(2.f, schema) == linear::Format::int8, "valid H3 ConvRot");
  for (float last : {0.f, -1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
    check::require(!check::error_of([&] { load(last, schema); }).empty(), "invalid final INT8 scale accepted");
  check::require(!check::error_of([&] { load(2.f, schema, Dtype::i8); }).empty(), "metadata requires U8");
  check::require(!check::error_of([&] { load(2.f, schema, Dtype::u8, 1); }).empty(), "wrong projection shape");
  for (const auto& invalid : {std::string(schema) + " ", std::string(schema).replace(schema.find("256"), 3, "128")})
    check::require(!check::error_of([&] { load(2.f, invalid); }).empty(), "unsupported metadata accepted");
}

void check_packed_projection() {
  check::ScratchDir tmp("h3-packed");
  const auto path = tmp.dir / "projection.safetensors";
  const lora::Linear lin{"diffusion_model.proj", 2, 256};
  const std::array<std::byte, 32 * 256 * 2> data{};
  const std::vector<std::pair<std::string, TensorView>> fields{
      {"proj.q_weight", {Dtype::u8, {2, 128}, data.data(), 256}},
      {"proj.w_scale", {Dtype::f16, {2, 1}, data.data(), 4}},
      {"proj.smooth_scale", {Dtype::bf16, {256}, data.data(), 512}},
      {"proj.lora_down", {Dtype::bf16, {32, 256}, data.data(), data.size()}},
      {"proj.lora_up", {Dtype::bf16, {2, 32}, data.data(), 128}}};
  const auto inspect = [&](const auto& tensors) {
    write_safetensors(path, tensors);
    const Safetensors file(path);
    const auto p = model::checkpoint::packed_projection(file, lin);
    check::require(p.codes.bytes == 256 && p.scales.bytes == 4 && p.smooth.bytes == 512 &&
                   p.down.bytes == data.size() && p.up.bytes == 128 && !p.global_scale, "packed projection extents");
  };
  inspect(fields);
  for (std::size_t i = 0; i < fields.size(); ++i) {
    auto invalid = fields;
    invalid[i].first += ".unknown";
    check::require(!check::error_of([&] { inspect(invalid); }).empty(), "missing packed component");
    invalid = fields;
    auto& t = invalid[i].second;
    t.dtype = t.dtype == Dtype::u8 ? Dtype::i8 : t.dtype == Dtype::bf16 ? Dtype::f16 : Dtype::bf16;
    check::require(!check::error_of([&] { inspect(invalid); }).empty(), "packed dtype mismatch");
    t = fields[i].second;
    t.shape.push_back(1);
    check::require(!check::error_of([&] { inspect(invalid); }).empty(), "packed shape mismatch");
  }
}

using Fields = std::vector<std::pair<std::string, TensorView>>;

void add_fixed_fields(Fields& fields) {
  static const std::array<std::byte, model::curve_rows * model::curve_dim * 2> zeros{};
  const auto add = [&](const std::string& name, int n, int k = 0) {
    std::vector<std::int64_t> shape{n};
    if (k) shape.push_back(k);
    const auto bytes = std::size_t(n) * (k ? k : 1) * 2;
    check::require(bytes <= zeros.size(), "fixed test field bounds");
    fields.push_back({name, {Dtype::bf16, shape, zeros.data(), bytes}});
  };
  add("adaln_t_table", model::curve_rows, model::curve_dim);
  add("rope.inv_freq", model::rope_freqs);
  add("final_layer.norm.weight", model::hidden);
  add("token_refiner.final_norm.weight", model::hidden);
  add("condition.weight", 1, 1);
  add("condition.bias", 1);
  for (int i = 0; i < model::block_count + model::refiner_block_count; ++i) {
    const auto at = i < model::block_count ? "blocks." + std::to_string(i) + "." :
        "token_refiner.blocks." + std::to_string(i - model::block_count) + ".";
    add(at + "norm1.weight", model::hidden);
    add(at + "norm2.weight", model::hidden);
    add(at + "attn.q_norm.weight", model::head_dim);
    add(at + "attn.k_norm.weight", model::head_dim);
  }
}

void check_packed_header(const std::filesystem::path& path, const model::H3Linears& lines) {
  std::string valid;
  {
    const os::MappedFile file(path);
    valid.resize(file.size());
    std::memcpy(valid.data(), file.data(), valid.size());
  }
  const auto corrupt = [&](std::string_view before, std::string_view after, std::string_view reason) {
    std::string bytes = valid;
    const auto pos = bytes.find(before);
    check::require(pos != std::string::npos && before.size() == after.size(), "header mutation");
    bytes.replace(pos, before.size(), after);
    check::write_text(path, bytes);
    const auto error = check::error_of([&] { model::checkpoint::stored_formats(Safetensors(path), lines); });
    check::require(error.find(reason) != std::string::npos, "wrong I16E rejection: " + error);
  };
  corrupt("walsh_size", "group_size", "duplicate JSON key");
  corrupt("norm2.weight", "norm1.weight", "duplicate JSON key");
  corrupt(R"("data_offsets":[0,4])", R"("data_offsets":[1,5])", "discontiguous");
  corrupt(R"("data_offsets":[0,4])", R"("data_offsets":[0,5])", "data_offsets");
}

void check_i16e() {
  check::ScratchDir tmp("h3-i16e");
  const auto path = tmp.dir / "packed.safetensors";
  const model::H3Linears lines{.all = {{"proj", 2, 256}, {"condition", 1, 1}},
                               .block_gemms_count = 1, .condition_idx = 1};
  std::array<std::byte, 256> codes{};
  std::array<std::byte, 32> scales{};
  scales.fill(std::byte{126});
  scales.back() = std::byte{};
  codes[0] = std::byte{0x87};
  float g = .25f;
  std::array<std::uint16_t, 256> smooth{};
  smooth.fill(0x3f80);
  std::array<std::uint16_t, 32 * 256> down{};
  std::array<std::uint16_t, 2 * 32> up{};
  Fields fields{
      {"proj.q_weight", {Dtype::u8, {2, 128}, codes.data(), codes.size()}},
      {"proj.w_scale", {Dtype::u8, {2, 16}, scales.data(), scales.size()}},
      {"proj.global_scale", {Dtype::f32, {1}, std::as_bytes(std::span(&g, 1)).data(), sizeof(g)}},
      {"proj.smooth_scale", {Dtype::bf16, {256}, std::as_bytes(std::span(smooth)).data(), sizeof(smooth)}},
      {"proj.lora_down", {Dtype::bf16, {32, 256}, std::as_bytes(std::span(down)).data(), sizeof(down)}},
      {"proj.lora_up", {Dtype::bf16, {2, 32}, std::as_bytes(std::span(up)).data(), sizeof(up)}}};
  add_fixed_fields(fields);
  std::vector<std::pair<std::string, std::string>> meta{
      {"format", "tela_w4_i16e_v1"}, {"group_size", "16"}, {"rank", "32"}, {"walsh_size", "256"},
      {"hadamard", "walsh"}, {"symmetric_7", "False"}, {"self_contained", "true"}};
  const auto load = [&] { return model::checkpoint::stored_formats(Safetensors(path), lines).blocks; };
  const auto reject = [&] {
    write_safetensors(path, fields, meta);
    check::require(!check::error_of(load).empty(), "accepted corrupt I16E");
  };
  write_safetensors(path, fields, meta);
  check::require(load() == linear::Format::int4, "valid I16E");
  {
    const Safetensors file(path);
    const auto p = model::checkpoint::packed_projection(file, lines.all.front());
    check::require(p.global_scale == &file.at("proj.global_scale") && p.scales.bytes == 32, "I16E scales");
  }
  check_packed_header(path, lines);
  for (auto& [name, value] : meta) {
    const auto original = value;
    value = "invalid";
    reject();
    value = original;
  }
  meta.emplace_back("transform", "convrot");
  reject();
  meta.pop_back();
  const Dtype bad[] = {Dtype::i8, Dtype::f8_e4m3, Dtype::i32, Dtype::f16, Dtype::f16, Dtype::f16};
  for (std::size_t i = 0; i < std::size(bad); ++i) {
    auto& field = fields[i];
    const auto original = field;
    field.first += ".missing";
    reject();
    field.first = original.first;
    field.second.dtype = bad[i];
    reject();
    field = original;
    field.second.shape.push_back(1);
    reject();
    field = original;
  }
  for (const auto s : {127, 128, 255}) {
    scales.back() = static_cast<std::byte>(s);
    reject();
  }
  scales.back() = std::byte{};
  for (const auto nibble : {1, 0x80}) {
    codes.back() = static_cast<std::byte>(nibble);
    reject();
  }
  codes.back() = std::byte{};
  for (float bad_g : {0.f, -1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    g = bad_g;
    reject();
  }
  g = .25f;
  for (auto* value : {&smooth.back(), &down.back(), &up.back()}) {
    const auto original = *value;
    *value = 0x7fc0;
    reject();
    *value = original;
  }
  smooth.back() = 0;
  reject();
  smooth.back() = 0x3f80;
  fields.push_back({"proj.extra", fields[0].second});
  reject();
  fields.pop_back();
  write_safetensors(path, fields, meta);
  check::require(load() == linear::Format::int4, "I16E reload");
}

void check_latents() {
  check::ScratchDir tmp("av-latents");
  tela_engine engine;
  models::h3::RenderState state;
  auto& r = state.request;
  r.video_t = 1, r.video_h = 2, r.video_w = 2, r.audio_t = 3;
  state.eff_pack.audio_mode = engine::AudioMode::generate;
  const std::vector<float> video(model::video_in, 0.25f);
  std::vector<float> audio(model::audio_in * model::audio_streams * r.audio_t);
  for (std::size_t i = 0; i < audio.size(); ++i) audio[i] = float(i) - 20.f;
  const std::vector<std::int64_t> shape{model::latent_channels, 1, 2, 2};
  const auto input = tmp.dir / "request.safetensors";
  const std::pair<std::string, TensorView> tensor{"video", {Dtype::f32, shape,
      reinterpret_cast<const std::byte*>(video.data()), video.size() * sizeof(float)}};
  write_safetensors(input, {&tensor, 1});
  const Safetensors request(input);
  for (float scale : {4.f, 1.f, 0.f}) {
    r.audio_scale = scale;
    model::Result result{video, scale ? audio : std::vector<float>{}};
    auto& out = engine.last_result;
    out = {};
    state.take_latents(result, out);
    tela_outputs view{};
    view.latent = out.latent.data();
    view.latent_floats = out.latent.size();
    for (bool replay : {false, true}) {
      tela_output_spec spec{24, out.latent_c, out.latent_t, out.latent_h, out.latent_w, "h3"};
      if (replay) spec.latent_c = spec.latent_t = spec.latent_h = spec.latent_w = 0;
      const auto path = tmp.dir / (replay ? "replay.safetensors" : "clip.safetensors");
      cli::write_latent_output(&engine, view, spec, path, replay ? &request : nullptr);
      const Safetensors saved(path);
      check::require(saved.metadata().at("format") == "tela_av_latent_v1" && saved.metadata().at("family") == "h3" &&
                     saved.at("video").shape == shape && check::read<float>(saved, "video") == video &&
                     saved.has("audio") == (scale != 0), "latent output format");
      if (!scale) continue;
      const auto values = check::read<float>(saved, "audio");
      check::require(saved.at("audio").shape == std::vector<std::int64_t>{32, 2, 3} && values.size() == audio.size(),
                     "audio latent shape");
      for (std::size_t i = 0; i < values.size(); ++i)
        check::require(values[i] == audio[i] / scale, "audio latent normalized once");
    }
    const float* data = nullptr;
    tela_inputs in{};
    check::require(tela_render(&engine, &in, &view) != 0 && !view.latent, "unconfigured engine rejects render");
    check::require(!tela_get_audio_latent(&engine, &data, nullptr, nullptr, nullptr) && !data,
                   "failed render discards previous audio");
  }
}

void check_h3_specs() {
  using models::h3::ModelVariant;
  const auto image = models::h3::model_spec(ModelVariant::image_only);
  const auto both = models::h3::model_spec(ModelVariant::image_and_video);
  check::require(image.supports_image && !image.supports_video && !image.supports_audio &&
                 !image.supports_controlnet && image.default_fps == 0.f, "H3 image-only capabilities");
  check::require(both.supports_image && both.supports_video && both.supports_audio &&
                 both.supports_controlnet && both.default_fps == 24.f, "H3 image and video capabilities");

  const auto families = engine::families();
  check::require(families.size() == 1 && std::string_view(families.front().name) == "h3" &&
                 !engine::codec_gazer_available(), "only H3 is registered without codec gazer");
  const auto& family = families.front();
  check::require(engine::parse_refmod_retention("WEAK_REFERENCE") == 0.15f &&
                 !engine::parse_refmod_retention("invalid"), "shared retention presets");
  const auto unavailable = [](auto call) {
    check::require(check::error_of(call).find("Volta native") != std::string::npos, "unbuilt export was not refused");
  };
  unavailable([] { engine::build_refmod({}); });
  unavailable([] { engine::detail::try_quantize_encoder({}, {}, nullptr, nullptr, nullptr); });
  unavailable([&] { family.quantize({}, {}, nullptr, nullptr, nullptr); });
  check::ScratchDir tmp("volta-probe");
  const auto path = tmp.dir / "probe.safetensors";
  const auto probe = [&](std::initializer_list<const char*> keys) {
    const std::byte value{};
    std::vector<std::pair<std::string, TensorView>> tensors;
    for (const char* key : keys) tensors.emplace_back(key, TensorView{Dtype::i8, {1}, &value, 1});
    write_safetensors(path, tensors);
    return family.probe(Safetensors(path));
  };
  constexpr auto qkv = "blocks.0.attn.qkv_proj.weight";
  constexpr auto audio = "audio_patch_proj.weight";
  check::require(!probe({qkv}) && !probe({audio}) && !probe({"blocks.0.attn.qkv_proj.q_weight", audio}) &&
                 !probe({"diffusion_model.blocks.0.attn.qkv_proj.weight", audio}), "Volta H3 checkpoint keys");
  {
    const std::byte value{};
    const std::pair<std::string, TensorView> tensors[] = {
        {"blocks.0.attn.qkv_proj.q_weight", {Dtype::u8, {1}, &value, 1}},
        {audio, {Dtype::i8, {1}, &value, 1}}};
    for (const char* format : {"tela_w4a4_v1", "tela_w4_i16e_v1"}) {
      const std::pair<std::string, std::string> meta[] = {{"format", format}};
      write_safetensors(path, tensors, meta);
      check::require(family.probe(Safetensors(path)).has_value(), "declared W4 family");
    }
    engine::Options options;
    bool loras = false;
    check::require(engine::apply_option(options, "quant", "dit=w4a16", loras) &&
                   options.overrides.weights == linear::Format::int4 &&
                   options.overrides.linear == linear::Path::w4a16, "explicit packed H3 option");
  }
  const auto video = probe({qkv, audio});
  check::require(video.has_value(), "Volta H3 checkpoint not recognized");
  const auto pipeline = family.create();
  for (const auto& spec : {*video, pipeline->spec()}) {
    check::require(std::string_view(spec.family) == "h3" && spec.total_blocks == 50 && spec.spatial_multiple == 32 &&
                   spec.latent_channels == 24 && spec.default_fps == 24.f && spec.supports_video && spec.supports_audio &&
                   !spec.supports_image && !spec.supports_controlnet && spec.requires_prompt && !spec.is_upscaler &&
                   spec.min_vram_bytes == 0, "Volta H3 probe and pipeline must advertise video with audio only");
  }
}

}
#endif

int main() {
  return check::run("volta_contract", [] {
#if defined(TELA_VOLTA_DENSE)
    check_h3_specs();
    check_latents();
    const std::vector<float> audio{1.5f, -3.f, 0.f};
    for (float scale : {0.f, 1.f, 0.5f, 3.f, 4.f, 8.f}) {
      const auto decoded = model::unscale_audio_latent(audio, scale);
      check::require(decoded.size() == audio.size(), "audio latent shape");
      for (std::size_t i = 0; i < decoded.size(); ++i)
        check::require(decoded[i] == (scale == 0.f ? audio[i] : audio[i] / scale), "audio decoder scale");
    }
    check::require(audio[0] == 1.5f && audio[1] == -3.f, "preserve DiT result for repeat decode");
    check_int8();
    check_packed_projection();
    check_i16e();
    {
      model::Request r;
      r.video_t=1; r.video_h=2; r.video_w=2; r.audio_t=1;
      r.shift_video=model::shift_video; r.shift_audio=model::shift_audio; r.audio_scale=4.f;
      r.sigmas={1.f,0.5f,0.f};
      r.text=TextStates(std::vector<float>(std::size_t(2)*model::text_dim),2,model::text_dim);
      const std::array<layout::Segment,3> segs{{{0,2,layout::Kind::text},{2,4,layout::Kind::audio},
          {4,5,layout::Kind::video,1,1,1}}};
      r.layout=layout::regroup(segs,std::vector<double>(15),std::vector<std::uint8_t>(2,1));
      r.video.resize(model::video_in); r.audio.resize(2*model::audio_in);
      r.noise_video=r.video; r.noise_audio=r.audio;
      r.step_noise_video={std::vector<float>(r.video.size())};
      r.step_noise_audio={std::vector<float>(r.audio.size())};
      model::dense::check_request(r);
      const auto rejected = [](const model::Request& bad) {
        check::require(!check::error_of([&] { model::dense::check_request(bad); }).empty(),
                       "invalid sampler inputs must fail before GPU execution");
      };
      auto res = r;
      res.sampler = model::Sampler::res_multistep;
      res.step_noise_video.clear();
      res.step_noise_audio.clear();
      model::dense::check_request(res);
      for (const auto& [name, sampler] : model::sampler_names) {
        if (sampler == model::Sampler::lcm || sampler == res.sampler) continue;
        auto bad = model::needs_step_noise(sampler) ? r : res;
        bad.sampler = sampler;
        rejected(bad);
      }
      for (const auto* request : {&r, &res}) {
        for (int defect = 0; defect < 10; ++defect) {
          auto bad = *request;
          if (defect == 0) bad.noise_video.clear();
          if (defect == 1) bad.noise_audio.push_back(1.f);
          if (defect == 2) bad.noise_video[0] = std::numeric_limits<float>::infinity();
          if (defect == 3) bad.noise_audio[0] = std::numeric_limits<float>::quiet_NaN();
          if (defect == 4) bad.sigmas[0] = 0.9f;
          if (defect == 5) bad.sigmas[1] = 1.f;
          if (defect == 6) bad.sigmas[1] = std::numeric_limits<float>::quiet_NaN();
          if (defect == 7) bad.sigmas.back() = 0.1f;
          if (defect == 8) bad.step_noise_audio.push_back(r.audio);
          if (defect == 9) bad.step_noise_video.push_back(r.video);
          rejected(bad);
        }
      }
      res.sigmas = {1.f, 0.f};
      model::dense::check_request(res);
      res.sigmas.clear();
      for (int i = 1000; i >= 0; --i) res.sigmas.push_back(float(i) / 1000);
      model::dense::check_request(res);
      res.sigmas.insert(res.sigmas.begin() + 1, 0.9995f);
      rejected(res);
      for (int defect=0;defect<8;++defect) {
        auto bad=r;
        if (defect==0) bad.layout.tags[0]=2;
        if (defect==1) bad.stop_after_step=1;
        if (defect==2) bad.min_timesteps=4;
        if (defect==3) bad.force_row_mod=true;
        if (defect==4) bad.force_video_head_t=true;
        if (defect==5) bad.cond_video.push_back(1.f);
        if (defect==6) bad.text=TextStates(std::vector<float>(2),2,1);
        if (defect==7) bad.cond_video_no_kf_rows=1;
        check::require(!check::error_of([&] { model::dense::check_request(bad); }).empty(),
                       "unsupported packed features rejected before GPU execution");
      }
    }
    {
      model::Request r;
      r.video_t=1; r.video_h=2; r.video_w=4; r.audio_t=2;
      r.shift_video=model::shift_video; r.shift_audio=model::shift_audio; r.audio_scale=4.f;
      r.visual_aug=0.999f; r.sigmas={1.f,0.5f,0.f};
      r.text=TextStates(std::vector<float>(2*model::text_dim),2,model::text_dim);
      r.video.resize(2*model::video_in); r.audio.resize(4*model::audio_in);
      r.cond_video.resize(2*model::video_in,0.25f);
      r.noise_video=r.video; r.noise_audio=r.audio;
      r.step_noise_video={std::vector<float>(r.video.size())};
      r.step_noise_audio={std::vector<float>(r.audio.size())};
      const std::vector<layout::Segment> segments{{0,2,layout::Kind::text},{2,4,layout::Kind::ref_img,1,1,2},
          {4,8,layout::Kind::audio},{8,10,layout::Kind::video,1,1,2}};
      r.layout=layout::regroup(segments,std::vector<double>(30),std::vector<std::uint8_t>{1,0});
      model::dense::check_request(r);
      check::require(r.layout.engine_row[2]!=2 && model::assign_modulation(r,0.5f).timesteps.size()==3,
                     "packed reference admits Vision rows, nonidentity mapping and three timesteps");
      for (int defect=0;defect<17;++defect) {
        auto bad=r;
        if (defect==0) bad.cond_video.pop_back();
        if (defect==1) bad.cond_video.push_back(0.f);
        if (defect==2) bad.cond_video[0]=std::numeric_limits<float>::quiet_NaN();
        if (defect==3) bad.cond_video[0]=std::numeric_limits<float>::infinity();
        if (defect==4) bad.visual_aug=std::numeric_limits<float>::quiet_NaN();
        if (defect==5) bad.visual_aug=1.1f;
        if (defect==6) { bad.step_noise_video[0].pop_back(); bad.step_noise_audio[0].push_back(0.f); }
        if (defect==7) bad.step_noise_video.clear();
        if (defect==8) bad.step_noise_audio[0][0]=std::numeric_limits<float>::infinity();
        if (defect==9) bad.text=TextStates(std::vector<float>(model::text_dim),1,model::text_dim);
        if (defect==10) bad.layout.engine_row[2]=bad.layout.engine_row[0];
        if (defect==11) std::swap(bad.layout.engine_row[2],bad.layout.engine_row[3]);
        if (defect==12) bad.layout.segments[1].is_sparse=true;
        if (defect==13) bad.layout.segments[1].kind=layout::Kind::cond;
        if (defect==14) { bad.layout.segments[1].t=2; bad.layout.segments[1].w=1; }
        if (defect==15) bad.video.pop_back();
        if (defect==16) bad.sampler=model::Sampler::euler;
        check::require(!check::error_of([&] { model::dense::check_request(bad); }).empty(),
                       "reference admission rejects malformed shapes, times, maps, data and unsupported modes");
      }
      r.layout.engine_row={8,9,0,1,2,3,4,5,6,7};
      model::dense::check_request(r);
      check::require(layout::output_segment(r.layout,layout::Kind::video).begin==6,
                     "generated heads exclude reference rows under a nonzero text offset");
    }
    alignas(16) std::array<float, 32> values{};
    alignas(16) unsigned status = 0;
    const norm::f32::Rows map{.mods=1,.stride=4};
    const auto rejects = [](auto call) {
      const auto error = check::error_of(call);
      check::require(error.find("compat:") != std::string::npos || error.find("FP32") != std::string::npos,
                     "malformed FP32 binding rejected before launch");
    };
    rejects([&] { norm::f32::modulate(values.data(),values.data(),values.data()+8,map,0,1,4,&status,nullptr); });
    rejects([&] { norm::f32::gate(values.data(),values.data()+1,values.data()+8,map,0,1,4,&status,nullptr); });
    rejects([&] { norm::f32::modulate(values.data(),values.data()+8,values.data()+16,map,
        std::numeric_limits<int>::max(),2,4,&status,nullptr); });
    rejects([&] { norm::f32::swiglu(values.data(),values.data()+1,1,4,&status,nullptr); });
    rejects([&] { norm::f32::swiglu(nullptr,values.data(),1,4,&status,nullptr); });
    rejects([&] { norm::f32::check_finite(values.data(),std::numeric_limits<std::size_t>::max(),&status,nullptr); });
    rejects([&] { norm::f32::check_finite(values.data(),1,reinterpret_cast<unsigned*>(values.data()),nullptr); });
    rejects([&] { norm::f32::accumulate(nullptr,&status,nullptr); });
    rejects([&] { norm::f32::accumulate(&status,&status,nullptr); });
    rejects([&] { norm::f32::accumulate(reinterpret_cast<unsigned*>(reinterpret_cast<char*>(values.data())+1),&status,nullptr); });
    auto alias_map = map; alias_map.row_mod=reinterpret_cast<const int*>(values.data());
    rejects([&] { norm::f32::modulate(values.data(),values.data()+8,values.data()+16,alias_map,0,1,4,&status,nullptr); });
    rejects([&] { norm::f32::gate(values.data(),values.data()+8,values.data()+16,alias_map,0,1,4,&status,nullptr); });
    alias_map=map; alias_map.ranges=reinterpret_cast<const norm::Range*>(values.data()); alias_map.count=1;
    rejects([&] { norm::f32::modulate(values.data(),values.data()+8,values.data()+16,alias_map,0,1,4,&status,nullptr); });
    rejects([&] { norm::f32::modulate(values.data(),reinterpret_cast<const float*>(&status),values.data()+16,map,0,1,4,&status,nullptr); });
    rejects([&] { norm::f32::gate(values.data(),values.data()+8,reinterpret_cast<const float*>(&status),map,0,1,4,&status,nullptr); });
    rejects([&] { norm::f32::swiglu(values.data(),values.data()+16,1,4,reinterpret_cast<unsigned*>(values.data()),nullptr); });
#endif
    const int cubins[] = {80, 86, 89, 120};
    for (int cc : {61, 70, 75, 80, 86, 89, 120}) {
      const gpu::Facts facts{.cc = cc, .has_fp8 = cc >= 89, .has_fp4 = cc == 120};
      for (bool modern : {false, true}) for (bool volta : {false, true}) {
        const gpu::Build build{modern, volta, cubins, 80};
        const auto c = gpu::capability(facts, build);
        check::require(c.bf16_fp32 == (cc == 70 && volta) && c.int8_split == c.bf16_fp32,
                       "foundation requires both hardware and built backend");
        check::require(c.model == (cc >= 80 && modern), "model capability");
        check::require(check::error_of([&] { gpu::require_model(facts, build); }).empty() == c.model,
                       "model load guard agrees with capability");
      }
      if (cc < 80) {
        check::require(check::error_of([&] { gpu::pick(facts, {}); }).empty()==gpu::capability(facts,gpu::compiled_backends()).model,
                       "profile admission follows integrated build capability");
        for (auto format : {linear::Format::int8, linear::Format::bf16, linear::Format::int4, linear::Format::nvfp4})
          check::require(!gpu::supported(format, facts), "storage support does not imply model support");
        for (auto path : {attn::Path::mma_int8_f16, attn::Path::mma_int8, attn::Path::mma_fp8, attn::Path::mma_fp4})
          check::require(!gpu::supported(path, facts), "modern attention is unavailable");
      }
    }
    const int sm86[] = {86};
    const gpu::Build complete{.modern = true, .volta = true, .cubins = sm86, .volta_dense = true,
                              .volta_dit = true, .volta_pipeline = true};
    for (int cc : {61, 70, 75, 86, 89, 120}) {
      for (auto format : {linear::Format::int8, linear::Format::bf16, linear::Format::int4, linear::Format::nvfp4}) {
        const gpu::Overrides options{.weights = format, .linear = linear::Path::w4a16};
        const bool ok = cc == 70 && format == linear::Format::int4;
        check::require(check::error_of([&] { gpu::pick({.cc = cc}, options, complete); }).empty() == ok,
                       "W4A16 requires integrated SM70 and INT4");
      }
    }
    for (int cc:{61,70,75,86}) for (bool volta:{false,true}) for (bool dense:{false,true})
      for (bool dit:{false,true}) for (bool pipeline:{false,true}) {
        const gpu::Build build{.volta=volta,.volta_dense=dense,.volta_dit=dit,.volta_pipeline=pipeline};
        check::require(gpu::capability({.cc=cc},build).model==(cc==70 && volta && dense && dit && pipeline),
                       "full native capability requires all built stages and hardware");
      }
    for (int cc : {61, 70, 75, 86, 89, 120}) for (bool integrated : {false, true}) {
      const gpu::Build build{.volta = true, .volta_dense = true, .volta_dit = integrated};
      const gpu::Facts facts{.cc = cc};
      check::require(gpu::capability(facts, build).dit_block == (cc == 70 && integrated), "limited block capability is scoped");
      for (auto format : {linear::Format::bf16, linear::Format::int8, linear::Format::int4, linear::Format::nvfp4}) {
        const bool legal = cc == 70 && integrated && (format == linear::Format::bf16 || format == linear::Format::int8);
        check::require(check::error_of([&] { gpu::pick_block(facts, build, {.storage = format}); }).empty() == legal,
                       "limited storage policy rejects unsupported ISA before load");
      }
    }
    for (gpu::BlockFeatures features : {gpu::BlockFeatures{.cfg = 2}, {.spark = true}, {.dwd = true},
                                        {.reuse = true}, {.window = true}, {.lora = true}})
      check::require(!check::error_of([&] { gpu::pick_block({.cc = 70}, {.volta = true, .volta_dense = true, .volta_dit = true}, features); }).empty(),
                     "unsupported features fail before plan without silent fallback");
    for (int cc : {70, 75, 80}) for (bool dense : {false, true}) for (bool volta : {false, true}) {
      const auto capability = gpu::capability({.cc = cc}, {.volta = volta, .volta_dense = dense});
      check::require(capability.dense_full_fp32 == (cc == 70 && dense && volta) && !capability.model,
                     "optional full D128 leaf does not enable model inference");
    }
    check::require(!gpu::capability({.cc = 80}, {true, false, sm86, 86}).model, "sm86 build cannot run on sm80");
    check::require(gpu::capability({.cc = 89}, {true, false, sm86, 0}).model, "native minor compatibility");
    check::require(!gpu::capability({.cc = 120}, {true, false, sm86, 0}).model, "real-only build cannot cross major CC");
    check::require(gpu::capability({.cc = 120}, {true, false, sm86, 86}).model, "PTX forward compatibility");
    const int sm120[] = {120};
    check::require(gpu::capability({.cc = 120}, {.modern = true, .exact = sm120}).model &&
                   !gpu::capability({.cc = 121}, {.modern = true, .exact = sm120}).model, "a target requires exact CC");
    check::require(gpu::capability({.cc = 121}, {.modern = true, .family = sm120}).model &&
                   !gpu::capability({.cc = 130}, {.modern = true, .family = sm120}).model, "f target stays within family");
    {
      for (int cc : {86, 89, 120}) {
        const gpu::Facts f{.cc = cc, .has_fp8 = cc >= 89, .has_fp4 = cc == 120};
        const auto profile = gpu::pick(f, {}, {true, false, cubins, 80});
        check::require(profile.precision.weights == linear::Format::int8 && profile.precision.linear == linear::Path::base,
                       "modern linear defaults unchanged");
        check::require(profile.precision.dense == (cc >= 89 ? attn::Path::mma_fp8 : attn::Path::mma_int8),
                       "modern dense defaults unchanged");
        const bool executable = gpu::capability(f, gpu::compiled_backends()).model;
        check::require(check::error_of([&] { gpu::pick(f, {}); }).empty() == executable, "actual build gate");
      }
    }
  });
}
