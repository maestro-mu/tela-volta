"""Compile instrumented copies. Leave the normal Release objects and sources untouched."""
from pathlib import Path
import shlex
import subprocess as sp

assert __debug__
build = Path("build").resolve()
src = Path("source/native/src")
out = Path("observed").resolve()
out.mkdir(exist_ok=True)
lab = Path(__file__).resolve().parent
objects = []


def instrument(unit, replacements):
    file = src / (unit + ".cpp")
    code = file.read_text()
    for marker, before, after in replacements:
        assert code.count(marker) == 1, (marker, unit)
        code = code.replace(marker, before + marker + after)
    copy = out / file.name
    copy.write_text('#include "observe.h"\n' + code)
    obj = copy.with_suffix(".o")
    flags = (build / "CMakeFiles/tela_h3_dit.dir/flags.make").read_text().splitlines()
    opts = [s for line in flags if line.startswith("CXX_") for s in shlex.split(line.split("=", 1)[1])]
    sp.run(["ccache", "g++-14", *opts, "-I", lab, "-I", file.parent, "-c", copy, "-o", obj], check=True)
    objects.append(str(obj))


def after(marker, text):
    return marker, "", "\n" + text


def before(marker, text):
    return marker, text + "\n", ""


instrument("nn/f32/linear", [
    after("norm::f32::accumulate(e.warnings, e.diagnostic, c.stream);",
          "if constexpr (std::is_same_v<T,float>) record::op(e.operation,c.stream,x.data,x.rows,x.cols,y.cols);")])
instrument("models/h3/dense", [
    after("norm::f32::accumulate(status + 3, status + 5, c.stream);", "record::op(status+4,c.stream);")])
instrument("models/h3/dit_render_fp32", [
    after("check_request(request);", """
    if (options.graph || options.trace || options.resident != 50) throw std::runtime_error("expected eager resident");
    options.policy = kernels::numeric::Policy::diagnostic;
    record::start();
    record::stage("load");
    record::hash("text", request.text.fp32());
    for (auto& v : request.step_noise_video) record::hash("step_video", v);
    for (auto& v : request.step_noise_audio) record::hash("step_audio", v);
    """ + "\n".join(f'record::hash("{k}",request.{k});' for k in
                      ("video", "audio", "cond_video", "noise_video", "noise_audio", "sigmas"))),
    after("metrics.load_ms = milliseconds(load_begin);", 'record::stage("dit");'),
    before("refiner_bound.push_back", "record::block = int(refiner_bound.size());"),
    before("if (options.on_block) options.on_block(step, i);", "record::step = step; record::block = i;"),
    before("if (options.on_block_done) options.on_block_done(step, at.block);",
           "if (record::detailed) record::save(record::hidden, h, std::size_t(rows)*hidden, stream);"),
    before("metrics.steps.push_back(", """
    record::save(record::latent, x, floats, stream);
    auto st = workspace->finish();
    record::log << "step " << step << ' ' << st.linear << ' ' << st.attention << ' ' << st.epilogue << ' ' << st.warnings << std::endl;
    """),
    before("stats = std::move(metrics);", """
    record::stage("release");
    record::log << "audio_scale " << request.audio_scale << std::endl;
    record::log << "refiner " << metrics.refiner_status.warnings << std::endl;
    """ + "\n".join(f'record::log << "{k} " << metrics.{k} << std::endl;' for k in
                      ("rows", "forwards", "spark_hits", "spark_misses", "checkpoint_ms", "refiner_ms",
                       "weight_bytes", "weight_transfer_bytes", "arena_bytes", "scratch_bytes", "ring_bytes",
                       "load_ms", "wall_ms", "total_bytes", "free_peak")))])
instrument("models/h3/dit_fp32", [
    before("auto file = std::make_shared<Safetensors>(path);", 'record::stage("load_check");'),
    after("w.formats = checkpoint::stored_formats(*file, linears);", 'record::stage("load_rest");')])
instrument("models/h3/pipeline/volta", [
    before("const Safetensors checkpoint(o.checkpoint);", 'record::stage("check");'),
    after("const auto stored = model::checkpoint::stored_formats(checkpoint, model::linears_for()).blocks;",
          'record::stage("setup");'),
    before("s.begin_encode();", 'record::stage("encode");'),
    before('log("[tela:perf]", std::format("prompt_ms=', 'record::stage("pack");'),
    after("s.denoise_ms = stats.wall_ms;", 'record::stage("decode");')])
instrument("models/h3/codecs_fp32", [
    before("const auto& cfg = text.config();", 'record::stage("text");'),
    before("auto video = vae::Encoder::load", 'record::stage("video_encode");'),
    before("vae::Fp16Decoder decoder(", 'record::stage("video_decode");'),
    before("const auto decoder = audio_vae::DecoderHostModel::load", 'record::stage("audio_decode");'),
    before("return out;", 'record::stage("mux");')])
link = shlex.split((build / "CMakeFiles/tela-cli.dir/link.txt").read_text())
link = [x.replace("\\$ORIGIN", "$ORIGIN") for x in link if "--dependency-file" not in x]
link[link.index("-o") + 1] = out / "tela"
sp.run(link[:1] + objects + link[1:], cwd=build, check=True)
