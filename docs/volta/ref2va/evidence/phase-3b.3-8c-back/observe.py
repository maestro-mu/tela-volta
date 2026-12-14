"""Relink 8B's probes and 8C's transfer injection against the shared result and separate statistics."""
from pathlib import Path

root = Path(__file__).resolve().parent.parent
front = root / "phase-3b.3-8c-front/probes.py"
old = root / "phase-3b.3-8b/observe.py"
helpers = {"__file__": str(front)}
exec(front.read_text().split("if sys.argv[1]")[0], helpers)
extend, replace = helpers["extend"], helpers["replace"]


def adapt(src):
    extend(src)
    text = src.read_text()
    i = text.index("INTERCEPT(model::dense::TrajectoryResult")
    j = text.index("INTERCEPT(Bytes, video", i)
    call = text[i:j].replace("model::dense::TrajectoryResult", "model::Result")
    call = replace(call, "model::dense::TrajectoryOptions options",
                   "model::dense::TrajectoryStats& stats, model::dense::TrajectoryOptions options")
    call = replace(call, "device, stream, std::move(options)", "device, stream, stats, std::move(options)")
    call = call.replace("result.", "stats.").replace("stats.video", "result.video").replace("stats.audio", "audio")
    call = replace(call, '  mark("dit_return");', r'''  mark("dit_return");
  const auto audio = model::unscale_audio_latent(result.audio, request.audio_scale);
  auto reconstructed = audio;
  for (auto& value : reconstructed) value *= request.audio_scale;
  if (hash(reconstructed) != hash(result.audio)) throw std::runtime_error("lossy scale round trip");
  std::cerr << "raw_dit_audio=" << hash(result.audio) << " reconstructed=" << hash(reconstructed) << '\n';
  for (const auto& step : stats.steps)
    std::cerr << "iteration wall_ms=" << step.wall_ms << " embed_ms=" << step.embed_ms
              << " blocks_ms=" << step.blocks_ms << " head_ms=" << step.head_ms
              << " sampler_ms=" << step.sampler_ms << '\n';''')
    src.write_text(text[:i] + call + text[j:])


script = replace(old.read_text(), "objects = [", "adapt(src)\nobjects = [")
exec(compile(script, str(old), "exec"), {"__file__": str(old), "adapt": adapt})
