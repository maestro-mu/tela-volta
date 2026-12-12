#include "check.h"
#include "core/safetensors.h"
#include "models/h3/request.h"
#include "models/h3/stages.h"
#include "models/h3/dit.h"

#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <vector>

using namespace tela;

int main() {
  return check::run("model_modulation", [] {
    {
      float audio_dummy = 0.f;
      tela_inputs syn_in{};
      syn_in.guide_frames = 22, syn_in.guide_width = 64, syn_in.guide_height = 64, syn_in.guide_fps = 24.f;
      syn_in.sheet_width = 64, syn_in.sheet_height = 64;
      syn_in.width = 512, syn_in.height = 512, syn_in.frames = 22;
      syn_in.audio = &audio_dummy, syn_in.audio_samples = 48000, syn_in.audio_rate = 48000, syn_in.audio_channels = 2;
      syn_in.seed = 42;
      engine::PackSettings syn_s;
      syn_s.knots = {1.f, 0.8f, 0.5f, 0.f};
      const engine::Geometry syn_g = engine::geometry(syn_in, syn_s);
      engine::Encoded syn_enc;
      syn_enc.prompt.tags.assign(8, 1);
      syn_enc.prompt.states = TextStates(std::vector<__nv_bfloat16>(std::size_t(8) * model::text_dim, __nv_bfloat16(0.f)), 8, model::text_dim);
      const int sh = syn_g.sheet_height / 16, sw = syn_g.sheet_width / 16;
      const int gt = engine::latent_frames(syn_g.guides[0].frames);
      const int gh = syn_g.guides[0].height / 16, gw = syn_g.guides[0].width / 16;
      syn_enc.sheet = {std::vector<float>(std::size_t(24) * sh * sw, 0.2f), sh, sw};
      syn_enc.guides = {{std::vector<float>(std::size_t(24) * gt * gh * gw, -0.2f), gt, gh, gw}};
      syn_enc.sound.target = {std::vector<float>(std::size_t(64) * syn_g.audio_t, 0.1f), syn_g.audio_t};
      syn_enc.sound.guide_refs = {{std::vector<float>(std::size_t(64) * syn_g.guides[0].audio.reference_t, 0.2f),
                                   syn_g.guides[0].audio.reference_t}};

      model::Request r = engine::pack(syn_enc, syn_in, syn_s);
      const std::vector<layout::Segment>& segments = r.layout.segments;
      const auto video = std::find_if(segments.begin(), segments.end(),
                                      [](const layout::Segment& s) { return s.kind == layout::Kind::video; });
      const auto audio = std::find_if(segments.begin(), segments.end(),
                                      [](const layout::Segment& s) { return s.kind == layout::Kind::audio; });
      check::require(video != segments.end() && audio != segments.end(), "synthetic request has video and audio");

      r.mask_audio.assign(r.mask_audio.size(), 1.f);
      const model::Modulation free_audio = model::assign_modulation(r, r.sigmas[1]);
      const auto audio_range = std::find_if(
          free_audio.ranges.begin(), free_audio.ranges.end(),
          [&](const norm::Range& range) { return range.end - range.begin == audio->end - audio->begin; });
      check::require(audio_range != free_audio.ranges.end() && free_audio.audio_t == 1 && audio_range->mod == 1 * 3 + 2,
                     "an unmasked audio stream is on its own timestep");

      const int pin_t = 2;
      const std::size_t spatial = std::size_t(r.video_h) * std::size_t(r.video_w);
      r.mask_video.assign(std::size_t(model::latent_channels) * r.video_t * spatial, 1.f);
      for (int c = 0; c < model::latent_channels; ++c)
        for (int t = 0; t < pin_t; ++t)
          std::fill_n(r.mask_video.data() + (std::size_t(c) * r.video_t + t) * spatial, spatial, 0.f);
      const model::Modulation prefix_mod = model::assign_modulation(r, r.sigmas[1]);
      const int patches = (r.video_h / 2) * (r.video_w / 2);
      const int v_first = r.layout.engine_row[video->begin];
      const auto r_pin = std::find_if(prefix_mod.ranges.begin(), prefix_mod.ranges.end(),
                                      [&](const norm::Range& rng) { return rng.begin == v_first; });
      const auto r_act = std::find_if(prefix_mod.ranges.begin(), prefix_mod.ranges.end(),
                                      [&](const norm::Range& rng) { return rng.begin == v_first + pin_t * patches; });
      check::require(r_pin != prefix_mod.ranges.end() && r_pin->end == v_first + pin_t * patches,
                     "pinned prefix video range covers [0, pin_t)");
      check::require(r_act != prefix_mod.ranges.end() && r_act->end == v_first + r.video_t * patches,
                     "active suffix video range covers [pin_t, T)");
      check::require(r_pin->mod != r_act->mod && r_act->mod == prefix_mod.video_t * 3 + 0,
                     "pinned prefix and active suffix use distinct video modulation rows");

      {
        model::Request a_req = r;
        a_req.mask_video.clear();
        const int pin_a = 10;
        const std::size_t a_lanes = std::size_t(model::audio_in) * model::audio_streams;
        a_req.mask_audio.assign(a_lanes * a_req.audio_t, 1.f);
        for (std::size_t l = 0; l < a_lanes; ++l)
          std::fill_n(a_req.mask_audio.data() + l * a_req.audio_t, pin_a, 0.f);
        const model::Modulation am = model::assign_modulation(a_req, r.sigmas[1]);
        const int a_first = r.layout.engine_row[audio->begin], a_end = a_first + (audio->end - audio->begin);
        std::vector<norm::Range> ar;
        for (const norm::Range& rng : am.ranges)
          if (rng.begin >= a_first && rng.end <= a_end) ar.push_back(rng);
        check::require(ar.size() == 4, "prefix-pinned stereo audio emits 4 ranges (2 per stream)");
        check::require(ar[0].begin == a_first && ar[0].end == a_first + pin_a &&
                           ar[1].begin == a_first + pin_a && ar[1].end == a_first + a_req.audio_t &&
                           ar[2].begin == a_first + a_req.audio_t && ar[2].end == a_first + a_req.audio_t + pin_a &&
                           ar[3].begin == a_first + a_req.audio_t + pin_a && ar[3].end == a_end,
                       "stereo audio ranges match channel-first layout [L_clean, L_active, R_clean, R_active]");
        check::require(ar[0].mod == ar[2].mod && ar[1].mod == ar[3].mod && ar[0].mod != ar[1].mod,
                       "both stereo streams share clean/active audio modulation rows");
      }

      r.mask_video.assign(r.mask_video.size(), 1.f);
      r.mask_video[0] = 0.f;
      const model::Modulation sp_mod = model::assign_modulation(r, r.sigmas[1]);
      check::require(sp_mod.row_mod.size() == std::size_t(r.layout.rows), "spatial mask builds row_mod[rows]");
      for (const norm::Range& rng : sp_mod.ranges)
        for (int row = rng.begin; row < rng.end; ++row)
          check::require(sp_mod.row_mod[std::size_t(row)] == rng.mod, "row_mod matches ranges at every row");

      const std::size_t vf = std::size_t(model::latent_channels) * r.video_t * spatial;
      r.mask_video.assign(vf, 0.f);
      for (int c = 0; c < model::latent_channels; ++c)
        for (int y = 0; y < r.video_h; ++y)
          for (int x = 0; x < r.video_w; ++x)
            if (x < r.video_w / 2)
              r.mask_video[((std::size_t(c) * r.video_t + 0) * r.video_h + y) * r.video_w + x] = 1.f;
      const model::Modulation half_mod = model::assign_modulation(r, r.sigmas[1]);
      check::require(half_mod.use_row_mod, "2D spatial mask enables O(1) row_mod lookup");
      check::require(half_mod.video_head_t.size() == std::size_t(r.video_t) * patches,
                     "2D spatial mask populates per-row video_head_t");
      check::require(half_mod.video_head_t[0] != half_mod.video_head_t[r.video_w / 2 - 1],
                     "active and preserved columns get distinct video_head_t indices");
    }

    {
      model::Request r;
      r.video_t=1; r.video_h=2; r.video_w=4; r.audio_t=2;
      r.shift_video=12.f; r.shift_audio=3.f; r.visual_aug=0.999f; r.audio_aug=1.f;
      const std::vector<layout::Segment> segments{{0,2,layout::Kind::text}, {2,3,layout::Kind::cond,1,1,1},
          {3,5,layout::Kind::cond_audio}, {5,7,layout::Kind::ref_img,1,1,2}, {7,9,layout::Kind::ref_audio},
          {9,13,layout::Kind::audio}, {13,15,layout::Kind::video,1,1,2}};
      r.layout=layout::regroup(segments,std::vector<double>(45),std::vector<std::uint8_t>{1,0});
      const auto mod=model::assign_modulation(r,0.5f);
      check::require(mod.timesteps.size()==4 && r.layout.engine_row[5]!=5, "reference layout has four times and nonidentity mapping");
      for (const auto& segment:segments) {
        const float time=segment.kind==layout::Kind::cond || segment.kind==layout::Kind::ref_img ? r.visual_aug :
            segment.kind==layout::Kind::cond_audio || segment.kind==layout::Kind::ref_audio ? r.audio_aug :
            segment.kind==layout::Kind::audio ? 1.f-model::shift_sigma(0.5f,12.f,3.f) : 0.5f;
        const int time_row=int(std::find(mod.timesteps.begin(),mod.timesteps.end(),time)-mod.timesteps.begin());
        for (int row=segment.begin;row<segment.end;++row) {
          const int tag=segment.kind==layout::Kind::text ? r.layout.tags[row] :
              segment.kind==layout::Kind::audio || segment.kind==layout::Kind::cond_audio || segment.kind==layout::Kind::ref_audio ? 2 : 0;
          check::require(mod.row_mod[r.layout.engine_row[row]]==time_row*model::modalities+tag,
                         "every segment row uses its mapped modality and timestep");
        }
      }
      const auto video=layout::output_segment(r.layout,layout::Kind::video);
      const auto audio=layout::output_segment(r.layout,layout::Kind::audio);
      check::require(video.begin==r.layout.engine_row[13] && video.end-video.begin==2 &&
                         audio.begin==r.layout.engine_row[9] && audio.end-audio.begin==4,
                     "output heads select only generated rows");
      check::require(!check::error_of([&] { layout::output_segment(r.layout,layout::Kind::ref_img); }).empty(),
                     "reference rows cannot be selected as output heads");
      for (int defect=0;defect<4;++defect) {
        auto broken=r;
        if (defect==0) broken.layout.engine_row[0]=-1;
        if (defect==1) broken.layout.engine_row[0]=r.layout.rows;
        if (defect==2) broken.layout.engine_row[0]=broken.layout.engine_row[1];
        if (defect==3) broken.layout.engine_row.pop_back();
        check::require(!check::error_of([&] { model::assign_modulation(broken,0.5f); }).empty(), "invalid row mappings rejected");
      }
      for (int defect=0;defect<6;++defect) {
        auto broken=r;
        if (defect==0) broken.shift_audio=std::numeric_limits<float>::quiet_NaN();
        if (defect==1) broken.shift_video=0.f;
        if (defect==2) broken.mask_video={1.f};
        if (defect==3) broken.mask_audio={std::numeric_limits<float>::infinity()};
        if (defect==4) broken.video_t=2;
        if (defect==5) broken.shift_video=1e30f;
        check::require(!check::error_of([&] { model::assign_modulation(broken,defect==5 ? 1.f : 0.5f); }).empty(), "invalid shifts, masks and geometry rejected");
      }
      for (int row : {std::numeric_limits<int>::min(),std::numeric_limits<int>::max()}) {
        auto broken=r.layout; broken.engine_row[13]=row;
        check::require(!check::error_of([&] { layout::output_segment(broken,layout::Kind::video); }).empty(),
                       "output head helper rejects extreme indices before addition");
      }
      engine::Encoded encoded;
      encoded.prompt.tags.assign(2,1);
      encoded.prompt.states=TextStates(std::vector<float>(std::size_t(2)*model::text_dim),2,model::text_dim);
      tela_inputs in{}; in.width=64; in.height=64; in.frames=5;
      engine::PackSettings settings; settings.knots={1.f,0.8f,0.5f,0.f}; settings.audio_mode=engine::AudioMode::generate;
      const auto t2va=engine::pack(encoded,in,settings);
      for (float sigma:{1.f,0.8f,0.5f}) {
        const auto m=model::assign_modulation(t2va,sigma);
        const float tv=1.f-sigma,ta=1.f-model::shift_sigma(sigma,12.f,3.f);
        check::require(m.timesteps.front()==std::min(tv,ta) && m.timesteps.back()==std::max(tv,ta),
                       "T2VA preserves the historical conditioning times");
        check::require(m.timesteps.size()==(tv==ta ? 1u : 2u), "time count follows distinct times");
      }
    }

    const std::filesystem::path data_root = check::data_root();
    const std::filesystem::path req_path =
        data_root.empty() ? std::filesystem::path{} : (data_root / "p01/crush-05mp/request.safetensors");
    const std::filesystem::path steps_path =
        data_root.empty() ? std::filesystem::path{} : (data_root / "p01/crush-05mp/steps.safetensors");
    if (!req_path.empty() && std::filesystem::exists(req_path) && std::filesystem::exists(steps_path)) {
      const model::Request r = engine::request::read(req_path);
      const Safetensors steps(steps_path);
      const std::vector<layout::Segment>& segments = r.layout.segments;

      std::vector<int> comfy_row(r.layout.rows);
      for (int row = 0; row < r.layout.rows; ++row) comfy_row[r.layout.engine_row[row]] = row;
      const auto video = std::find_if(segments.begin(), segments.end(),
                                      [](const layout::Segment& s) { return s.kind == layout::Kind::video; });
      const auto audio = std::find_if(segments.begin(), segments.end(),
                                      [](const layout::Segment& s) { return s.kind == layout::Kind::audio; });
      check::require(video != segments.end() && audio != segments.end(), "the capture has a video and an audio segment");

      const int step_count = int(r.sigmas.size()) - 1;
      check::require(step_count == 6, "the capture has 6 steps");
      for (int step = 0; step < step_count; ++step) {
        const std::string name = "step" + std::to_string(step);
        const model::Modulation mod = model::assign_modulation(r, r.sigmas[step]);
        const auto unique_t = check::read<double>(steps, name + ".unique_t");
        check::require(mod.timesteps.size() == unique_t.size(),
                       name + ": " + std::to_string(unique_t.size()) + " distinct timesteps");
        for (std::size_t i = 0; i < unique_t.size(); ++i)
          check::require(mod.timesteps[i] == float(unique_t[i]), name + ": timestep " + std::to_string(i));

        const auto golden = check::read<std::int32_t>(steps, name + ".mod_segments");
        std::vector<std::array<int, 3>> got;
        int row = 0;
        for (const norm::Range& range : mod.ranges) {
          check::require(range.begin == row, name + ": the ranges tile the rows in engine order");
          row = range.end;
          got.push_back({comfy_row[range.begin], comfy_row[range.end - 1] + 1, range.mod});
        }
        check::require(row == r.layout.rows, name + ": the ranges end at the last row");
        std::sort(got.begin(), got.end());
        check::require(got.size() * 3 == golden.size(),
                       name + ": " + std::to_string(golden.size() / 3) + " ranges, got " + std::to_string(got.size()));
        for (std::size_t i = 0; i < got.size(); ++i)
          check::require(got[i][0] == golden[3 * i] && got[i][1] == golden[3 * i + 1] && got[i][2] == golden[3 * i + 2],
                         name + ": range " + std::to_string(i) + " is [" + std::to_string(got[i][0]) + ", " +
                             std::to_string(got[i][1]) + ") at modulation row " + std::to_string(got[i][2]));
        for (std::size_t i = 0; i < golden.size(); i += 3) {
          if (golden[i] == video->begin) check::require(mod.video_t == golden[i + 2] / 3, name + ": video_t");
          if (golden[i] == audio->begin) check::require(mod.audio_t == golden[i + 2] / 3, name + ": audio_t");
        }
      }
    }
  });
}
