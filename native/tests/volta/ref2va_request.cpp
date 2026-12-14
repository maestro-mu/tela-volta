#include "check.h"
#include "core/sha256.h"
#include "models/h3/request.h"
#include "models/h3/trajectory.h"

#include <iostream>

using namespace tela;

namespace {

bool same_bits(std::span<const float> a, std::span<const float> b) {
  const auto left=std::as_bytes(a), right=std::as_bytes(b);
  return std::equal(left.begin(),left.end(),right.begin(),right.end());
}

}

int main(int argc, char** argv) {
  if (argc!=5) return 2;
  return check::run("volta_ref2va_request",[&] {
    auto request=engine::request::read(argv[2]);
    if (request.text.dtype()==Dtype::bf16) {
      std::vector<float> values;
      for (auto value:request.text.bf16()) values.push_back(float(value));
      request.text=TextStates(std::move(values),request.text.rows(),model::text_dim);
    }
    const auto original=request.cond_video;
    check::require(!original.empty(),"real-model test requires reference conditioning");
    gpu::DeviceGuard device(0);
    gpu::Stream stream=gpu::Stream::create(true,true);
    model::dense::TrajectoryOptions options;
    const std::string mode=argv[4];
    check::require(mode=="one" || mode=="eight" || mode=="lifecycle" || mode=="zero-reference" || mode=="strict" || mode=="diagnostic",
                   "explicit fixed-request validation mode");
    const bool res = request.sampler == model::Sampler::res_multistep;
    options.steps=mode=="eight" || mode=="strict" || mode=="diagnostic" || (mode=="lifecycle" && res) ? 0 : 1;
    if (mode=="strict") options.policy=kernels::numeric::Policy::strict;
    if (mode=="diagnostic") options.policy=kernels::numeric::Policy::diagnostic;
    options.trace=mode=="eight" || mode=="one";
    if (mode=="zero-reference") std::fill(request.cond_video.begin(),request.cond_video.end(),0.f);
    const auto run=[&](const std::filesystem::path& out) {
      model::dense::TrajectoryStats stats;
      std::vector<std::vector<float>> previews;
      auto run_options = options;
      run_options.on_step_x0 = [&](int step, const float* ptr, double) {
        check::require(step == int(previews.size()) && ptr, "X0 step and pointer");
        auto& values = previews.emplace_back(request.video.size());
        CUDA_CHECK(cudaMemcpyAsync(values.data(), ptr, values.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        gpu::sync_download(stream);
      };
      auto result = model::dense::denoise(argv[1], request, 0, stream, stats, std::move(run_options), out);
      check::require(stats.rows==request.layout.rows && stats.reference_rows==int(original.size()/model::video_in) &&
                     result.video.size()==request.video.size() && result.audio.size()==request.audio.size(),
                     "reference rows and generated latent shapes follow the shared Request");
      const int steps = options.steps ? options.steps : int(request.sigmas.size()) - 1;
      check::require(stats.forwards == steps && int(stats.steps.size()) == steps, "one evaluation per step");
      check::require(int(previews.size()) == steps && int(result.step_ms.size()) == steps, "X0 count and step times");
      for (int i = 0; i < steps; ++i) {
        const auto prediction = read_as<float>(Safetensors(out / ("prediction-" + std::to_string(i) + ".safetensors")), "packed");
        check::require(prediction.size() == result.video.size() + result.audio.size(), "packed prediction length");
        check::require(same_bits(previews[i], std::span(prediction).first(request.video.size())), "borrowed X0 prediction");
      }
      const auto final = read_as<float>(Safetensors(out / ("latent-" + std::to_string(steps - 1) + ".safetensors")), "packed");
      check::require(final.size() == result.video.size() + result.audio.size(), "packed latent length");
      check::require(same_bits(result.video, std::span(final).first(request.video.size())) &&
                     same_bits(result.audio, std::span(final).subspan(request.video.size())), "unscaled result");
      const auto audio = read_as<float>(Safetensors(out / "audio.safetensors"), "latent");
      check::require(audio.size() == result.audio.size(), "decoder audio length");
      for (std::size_t i = 0; i < audio.size(); ++i)
        check::require(audio[i] == result.audio[i] / request.audio_scale, "decoder audio scale");
      if (options.trace)
        check::require(same_bits(read_as<float>(Safetensors(out/"reference.safetensors"),"rows"),request.cond_video),
                       "device reference conditioning is bit-exact after the executed trajectory");
      for (const auto* values:{&result.video,&result.audio})
        check::require(std::all_of(values->begin(),values->end(),[](float v) { return std::isfinite(v); }),"finite real-model output");
      std::cout<<"rows="<<stats.rows<<" text="<<stats.text_rows<<" reference="<<stats.reference_rows
          <<" video="<<stats.video_rows<<" audio="<<stats.audio_rows<<" max_times="<<stats.max_timesteps
          <<" scratch_bytes="<<stats.scratch_bytes<<" arena_bytes="<<stats.arena_bytes
          <<" weight_bytes="<<stats.weight_bytes<<" weight_transfer_bytes="<<stats.weight_transfer_bytes<<" refiner_ms="<<stats.refiner_event_ms
          <<" refiner_linear="<<stats.refiner_status.linear<<" refiner_attention="<<stats.refiner_status.attention
          <<" refiner_epilogue="<<stats.refiner_status.epilogue<<" refiner_warnings="<<stats.refiner_status.warnings<<'\n';
      for (std::size_t i=0;i<stats.steps.size();++i) {
        const auto& step=stats.steps[i];
        check::require(step.status.ok(),"real-model fatal numeric status is zero");
        std::cout<<"step="<<i<<" embed_ms="<<step.embed_ms<<" blocks_ms="<<step.blocks_ms
            <<" attention_ms="<<step.attention_ms<<" qkv_out_ms="<<step.linear_ms<<" mlp_ms="<<step.mlp_ms
            <<" head_ms="<<step.head_ms<<" sampler_ms="<<step.sampler_ms<<" wall_ms="<<step.wall_ms
            <<" h2d_ms="<<step.h2d_ms
            <<" linear_status="<<step.status.linear<<" attention_status="<<step.status.attention
            <<" epilogue_status="<<step.status.epilogue<<" warnings="<<step.status.warnings<<'\n';
      }
      return result;
    };
    const std::filesystem::path root=argv[3];
    const auto baseline=run(root/"result");
    if (mode!="zero-reference") check::require(same_bits(request.cond_video,original),"source reference latent is immutable");
    if (mode=="lifecycle") {
      std::size_t before=0,after=0,total=0;
      CUDA_CHECK(cudaMemGetInfo(&before,&total));
      const auto pins=Pinned::total_pinned_bytes();
      const int cancel_step = res && request.sigmas.size() > 2 ? 1 : 0;
      options.on_block=[cancel_step](int step,int block) {
        if (step==cancel_step && block==2) throw std::runtime_error("reference cancellation");
      };
      check::require(check::error_of([&] { run(root/"cancel"); }).find("reference cancellation")!=std::string::npos,
                     "reference cancel propagates after queued work");
      options.on_block={};
      options.graph=true;
      const auto reason = res ? "res_multistep requires --cuda-graph off" : "reference CUDA Graph";
      check::require(check::error_of([&] { run(root/"graph"); }).find(reason)!=std::string::npos,
                     "unqualified reference graph is rejected");
      options.graph=false;
      const auto retry=run(root/"retry");
      CUDA_CHECK(cudaMemGetInfo(&after,&total));
      check::require(before==after && pins==Pinned::total_pinned_bytes(),"reference failure and retry release VRAM and pins");
      check::require(same_bits(baseline.video,retry.video) && same_bits(baseline.audio,retry.audio) && same_bits(request.cond_video,original),
                     "reference retry is bit-exact and preserves original conditioning");
      std::cout<<"memory_before="<<before<<" memory_after="<<after<<" pins_before="<<pins
          <<" pins_after="<<Pinned::total_pinned_bytes()<<'\n';
    }
    const auto bytes=std::as_bytes(std::span(request.cond_video));
    std::cout<<"reference_sha256="<<Sha256::hex_of(bytes.data(),bytes.size())<<'\n';
  });
}
