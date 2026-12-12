#include "core/sha256.h"
#include "models/common/blob_store.h"
#include "models/h3/cache.h"
#include "models/h3/request.h"

#include <cstdio>
#include <stdexcept>

using namespace tela;

int main(int argc,char** argv) {
  if (argc!=3) return 2;
  const auto request=engine::request::read(argv[1]);
  if (request.text.dtype()!=Dtype::f32) throw std::runtime_error("fresh Native Encoder state must be FP32");
  engine::Prompt fresh;
  fresh.states=request.text; fresh.tags=request.layout.tags; fresh.keep.assign(fresh.tags.size(),1);
  const auto packed=engine::pack_prompt(fresh);
  const auto key=Sha256::hex_of(packed.data(),packed.size());
  BlobStore store(std::filesystem::path(argv[2])/"v2",engine::k_prompt_blob_version);
  store.store(key,packed);
  std::vector<std::byte> blob;
  engine::Prompt hit;
  if (!store.load(key,blob) || !engine::unpack_prompt(blob,hit) || hit.states!=fresh.states || hit.tags!=fresh.tags || hit.keep!=fresh.keep)
    throw std::runtime_error("actual Native FP32 disk cache hit differs from fresh encoding");
  int calls=0;
  engine::Encoders enc;
  enc.prompt=[&](const tela_inputs&,const engine::Geometry&) { ++calls; return fresh; };
  engine::Cache cache(key,enc);
  tela_inputs in{}; in.prompt="fixed fresh Native Encoder output"; in.width=640; in.height=1152; in.frames=141;
  engine::PackSettings settings; settings.audio_mode=engine::AudioMode::generate;
  const auto geometry=engine::geometry(in,settings);
  engine::PromptCacheKey pk{.encoding={Dtype::f32,model::text_dim,"volta-a16",1,fresh.states.rows()}};
  if (cache.refresh(in,geometry,false,nullptr,pk).is_hit) throw std::runtime_error("unexpected initial memory hit");
  const auto cached=cache.refresh(in,geometry,false,nullptr,pk);
  if (!cached.is_hit || calls!=1 || cached.encoded.prompt.states!=fresh.states)
    throw std::runtime_error("actual Native FP32 memory cache hit differs from fresh encoding");
  std::printf("native_fp32_cache_exact rows=%d features=%d calls=%d state_sha256=%s blob_sha256=%s\n",
              fresh.states.rows(),fresh.states.features(),calls,
              Sha256::hex_of(fresh.states.bytes().data(),fresh.states.bytes().size()).c_str(),key.c_str());
}
