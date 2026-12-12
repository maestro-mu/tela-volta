#include "check.h"
#include "core/sha256.h"
#include "models/common/blob_store.h"
#include "models/h3/cache.h"
#include "models/h3/pack.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/request.h"

#include <fstream>
#include <limits>
#include <thread>

using namespace tela;
namespace fs = std::filesystem;

namespace {

engine::Prompt prompt() {
  engine::Prompt p;
  std::vector<float> values(std::size_t(4) * model::text_dim);
  for (std::size_t i = 0; i < values.size(); ++i) values[i] = i % 2 ? -0.f : 1.f + float(i + 1) * 0x1p-23f;
  p.states = TextStates(std::move(values), 4, model::text_dim);
  p.tags.assign(4, 1);
  p.keep.assign(4, 1);
  return p;
}

void replace_tensor(const Safetensors& original, const fs::path& file, std::string_view name, TensorView value) {
  std::vector<std::pair<std::string, TensorView>> tensors;
  for (const auto& key : original.names()) tensors.emplace_back(key, key == name ? value : original.at(key));
  write_safetensors(file, tensors);
}

void request_roundtrip(const fs::path& root) {
  tela_inputs in{};
  in.prompt="precision fixture"; in.width=64; in.height=64; in.frames=5; in.seed=702026;
  engine::PackSettings settings;
  settings.knots={1.f,0.5f,0.f}; settings.audio_mode=engine::AudioMode::generate;
  engine::Encoded encoded;
  encoded.prompt=prompt(); encoded.prompt_neg=prompt();
  const auto expected=encoded.prompt.states;
  const auto* owned=encoded.prompt.states.fp32().data();
  auto r=engine::pack(std::move(encoded),in,settings);
  check::require(r.text == expected && r.text.fp32().data() == owned && encoded.prompt.states.empty(),
                 "rvalue pack transfers FP32 ownership without rounding or copying");
  {
    const int audio_rows=r.audio_t*model::audio_streams, video_rows=r.video_t*(r.video_h/2)*(r.video_w/2);
    model::ContextWindow a,b;
    a.video_len=b.video_len=r.video_t; a.audio_len=b.audio_len=r.audio_t;
    a.text=r.text;
    b.text=TextStates(std::vector<float>(std::size_t(6)*model::text_dim,1.00000011920928955078125f),6,model::text_dim);
    const auto make_layout=[&](int text,int refs) {
      std::vector<layout::Segment> segs{{0,text,layout::Kind::text}};
      if (refs) segs.push_back({text,text+refs,layout::Kind::ref_img,1,1,refs});
      const int first=text+refs;
      segs.push_back({first,first+audio_rows,layout::Kind::audio});
      segs.push_back({first+audio_rows,first+audio_rows+video_rows,layout::Kind::video,r.video_t,r.video_h/2,r.video_w/2});
      return layout::regroup(segs,std::vector<double>(std::size_t(first+audio_rows+video_rows)*3),std::vector<std::uint8_t>(text,1));
    };
    a.layout=make_layout(4,3); a.cond_video.resize(std::size_t(3)*model::video_in);
    b.layout=make_layout(6,0);
    const std::array windows{a,b};
    const auto joint=model::make_window_request(r,windows,0);
    check::require(joint.text.dtype()==Dtype::f32 && joint.text.rows()==6 &&
                       std::memcmp(joint.text.bytes().data(),r.text.bytes().data(),r.text.bytes().size())==0,
                   "heterogeneous window host sizing preserves FP32 bytes and pads without rounding");
  }
  const auto file=root/"fp32.safetensors", bad=root/"bad.safetensors";
  engine::request::write(r,file);
  auto restored=engine::request::read(file);
  check::require(restored.text == r.text && restored.video == r.video && restored.audio == r.audio,
                 "FP32 request bit-exact including signed zero");
  const Safetensors source(file);
  check::require(source.at("text").dtype == Dtype::f32, "old BF16 reader rejects new F32 text dtype");
  std::vector<__nv_bfloat16> bf(expected.size(),__nv_bfloat16(1.5f));
  replace_tensor(source,bad,"text",{Dtype::bf16,{4,model::text_dim},std::as_bytes(std::span(bf)).data(),bf.size()*sizeof(bf[0])});
  check::require(engine::request::read(bad).text == TextStates(bf,4,model::text_dim), "legacy BF16 request remains readable");
  for (auto dtype : {Dtype::i32,Dtype::f16}) {
    const std::size_t width=dtype == Dtype::i32 ? 4 : 2;
    std::vector<std::byte> values(expected.size()*width);
    replace_tensor(source,bad,"text",{dtype,{4,model::text_dim},values.data(),values.size()});
    check::require(!check::error_of([&] { engine::request::read(bad); }).empty(), "unsupported dtype rejected");
  }
  std::vector<float> short_values(expected.size()/2);
  replace_tensor(source,bad,"text",{Dtype::f32,{4,model::text_dim/2},std::as_bytes(std::span(short_values)).data(),short_values.size()*4});
  check::require(!check::error_of([&] { engine::request::read(bad); }).empty(), "invalid shape rejected");
  for (float value : {std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
    std::vector<float> values(expected.fp32().begin(),expected.fp32().end()); values[0]=value;
    replace_tensor(source,bad,"text",{Dtype::f32,{4,model::text_dim},std::as_bytes(std::span(values)).data(),values.size()*4});
    check::require(!check::error_of([&] { engine::request::read(bad); }).empty(), "nonfinite serialized values rejected");
  }
  fs::copy_file(file,bad,fs::copy_options::overwrite_existing); fs::resize_file(bad,fs::file_size(bad)-1);
  check::require(!check::error_of([&] { engine::request::read(bad); }).empty(), "truncated request rejected");
  r.text_uncond=expected; r.layout_uncond=r.layout; r.cfg_scale=2.f;
  engine::request::write(r,bad); restored=engine::request::read(bad);
  check::require(restored.text_uncond == expected && restored.cfg_scale == 2.f && restored.layout_uncond.engine_row == r.layout.engine_row,
                 "unconditional FP32 state and layout round-trip");
  const Safetensors enhanced(bad);
  check::require(!enhanced.has("text") && enhanced.has("text_v2"), "old readers fail on required versioned text field");  const auto incomplete=root/"incomplete.safetensors";
  for (const auto missing:{"text_uncond","segments_uncond","positions_uncond","tags_uncond","cfg_scale","request_version"}) {
    std::vector<std::pair<std::string,TensorView>> tensors;
    for (const auto& name:enhanced.names()) if (name!=missing) tensors.emplace_back(name,enhanced.at(name));
    write_safetensors(incomplete,tensors);
    check::require(!check::error_of([&] { engine::request::read(incomplete); }).empty(), "incomplete v2 conditioning rejected");
  }
  const std::int32_t unknown=99;
  std::vector<std::pair<std::string,TensorView>> tensors;
  for (const auto& name:source.names()) tensors.emplace_back(name,source.at(name));
  tensors.emplace_back("request_version",TensorView{Dtype::i32,{},std::as_bytes(std::span(&unknown,1)).data(),sizeof(unknown)});
  write_safetensors(incomplete,tensors);
  check::require(!check::error_of([&] { engine::request::read(incomplete); }).empty(), "unknown version rejected on legacy text");

}

void cache_roundtrip(const fs::path& root) {
  const auto fresh=prompt();
  const auto packed=engine::pack_prompt(fresh);
  engine::Prompt restored;
  check::require(engine::unpack_prompt(packed,restored) && restored.states == fresh.states && restored.tags == fresh.tags &&
                     restored.keep == fresh.keep, "FP32 prompt cache is bit-exact");
  for (std::size_t offset : {std::size_t(0),std::size_t(8),std::size_t(16),std::size_t(24),std::size_t(48)}) {
    auto corrupt=packed; corrupt[offset]^=std::byte{0xff};
    check::require(!engine::unpack_prompt(corrupt,restored) && restored.states == fresh.states,
                   "corrupt cache rejected atomically");
  }
  check::require(!engine::unpack_prompt(std::span(packed).first(packed.size()-1),restored), "short cache rejected");
  for (std::pair<std::size_t,std::uint64_t> field : {std::pair{8u,99ull},std::pair{16u,~0ull},std::pair{24u,0ull}}) {
    auto corrupt=packed; std::memcpy(corrupt.data()+field.first,&field.second,8);
    const auto digest=Sha256::bytes(corrupt.data(),corrupt.size()-32);
    std::memcpy(corrupt.data()+corrupt.size()-32,digest.data(),32);
    check::require(!engine::unpack_prompt(corrupt,restored), "unknown dtype and overflowing/invalid shape rejected with valid checksum");
  }
  auto nonfinite=packed;
  const float nan=std::numeric_limits<float>::quiet_NaN();
  std::memcpy(nonfinite.data()+48,&nan,4);
  const auto digest=Sha256::bytes(nonfinite.data(),nonfinite.size()-32);
  std::memcpy(nonfinite.data()+nonfinite.size()-32,digest.data(),32);
  check::require(!engine::unpack_prompt(nonfinite,restored), "nonfinite cache rejected with valid checksum");

  text_encoder::Clip clip{.prompt="precision fixture"};
  engine::PromptKeyInputs key{.text_encoder=root/"encoder",.clip=&clip,
                              .encoding={Dtype::f32,model::text_dim,"volta-a16",1,4}};
  const auto identity=engine::prompt_blob_key(key);
  for (int field=0;field<7;++field) {
    auto changed=key;
    if (field==0) changed.encoding.dtype=Dtype::bf16;
    if (field==1) changed.encoding.features=2;
    if (field==2) changed.encoding.backend="modern";
    if (field==3) ++changed.encoding.weight_generation;
    if (field==4) changed.text_encoder=root/"different"/"encoder";
    if (field==5) ++changed.encoding.rows;
    if (field==6) changed.text_precision=text_encoder::WeightPrecision::bf16;
    check::require(engine::prompt_blob_key(changed) != identity, "cache identity distinguishes precision/backend/shape/weights/checkpoint");
  }
  BlobStore legacy(root/"prompts",1), current(root/"prompts"/"v2",engine::k_prompt_blob_version);
  const std::vector<std::byte> old{std::byte{1},std::byte{2}};
  legacy.store(identity,old);
  std::vector<std::jthread> writers;
  for (int i=0;i<4;++i) writers.emplace_back([&] { for (int j=0;j<8;++j) current.store(identity,packed); });
  writers.clear();
  std::vector<std::byte> loaded;
  check::require(current.load(identity,loaded) && engine::unpack_prompt(loaded,restored) && restored.states == fresh.states,
                 "concurrent FP32 disk writers publish complete states");
  check::require(legacy.load(identity,loaded) && loaded == old, "v1 namespace survives v2 writes and reads");

  int calls=0;
  engine::Encoders enc;
  enc.prompt=[&](const tela_inputs&,const engine::Geometry&) { ++calls; return prompt(); };
  engine::Cache cache("checkpoint-generation",enc);
  tela_inputs in{}; in.prompt=clip.prompt.c_str(); in.width=64; in.height=64; in.frames=5;
  engine::PackSettings settings; settings.audio_mode=engine::AudioMode::generate;
  const auto geometry=engine::geometry(in,settings);
  engine::PromptCacheKey pk{.encoding=key.encoding};
  check::require(!cache.refresh(in,geometry,false,nullptr,pk).is_hit && calls == 1, "fresh FP32 encoding");
  const auto hit=cache.refresh(in,geometry,false,nullptr,pk);
  check::require(hit.is_hit && calls == 1 && hit.encoded.prompt.states == fresh.states, "memory hit equals fresh encoding");
  ++pk.encoding.weight_generation;
  check::require(!cache.refresh(in,geometry,false,nullptr,pk).is_hit && calls == 2, "weight reload invalidates memory cache");
  pk.encoding.dtype=Dtype::bf16;
  check::require(!check::error_of([&] { cache.refresh(in,geometry,false,nullptr,pk); }).empty(), "encoder dtype mismatch fails");
  pk.encoding.dtype=Dtype::f32;
  check::require(cache.refresh(in,geometry,false,nullptr,pk).encoded.prompt.states == fresh.states, "failed precision switch can retry");  bool malformed=true;
  engine::Encoders retry_enc;
  int retries=0;
  retry_enc.prompt=[&](const tela_inputs&,const engine::Geometry&) {
    ++retries;
    auto p=prompt();
    if (malformed) p.tags.pop_back();
    return p;
  };
  engine::Cache retry("shape-failure",retry_enc);
  check::require(!check::error_of([&] { retry.refresh(in,geometry,false,nullptr,pk); }).empty(), "bad encoder row metadata fails before cache commit");
  malformed=false;
  const auto retried=retry.refresh(in,geometry,false,nullptr,pk);
  check::require(!retried.is_hit && retries==2 && retried.encoded.prompt.states==fresh.states,
                 "same-key retry reencodes after malformed encoder output");

}

}

int main() {
  return check::run("text_precision", [] {
    check::ScratchDir root("text_precision");
    request_roundtrip(root.dir);
    cache_roundtrip(root.dir);
  });
}
