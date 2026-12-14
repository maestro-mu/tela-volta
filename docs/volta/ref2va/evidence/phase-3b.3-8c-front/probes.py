"""Apply small additions to the 8B diagnostic relink and profile in the isolated build only."""
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
old = here.parent / 'phase-3b.3-8b'
tmp = Path('tmp')


def replace(text, key, value):
    assert text.count(key) == 1, key
    return text.replace(key, value)


def extend(src):
    text = src.read_text()
    marker = '  mark("dit_return");'
    text = replace(text, marker, marker + r'''
  std::cerr << "allocation checkpoint_ms=" << result.checkpoint_ms << " preparation_ms=" << result.prepare_ms
            << " upload_ms=" << result.weight_upload_ms << " heap=" << result.weight_bytes
            << " load_ms=" << result.load_ms << " refiner_ms=" << result.refiner_ms << " plan_ms=" << result.plan_ms
            << " denoise_ms=" << result.wall_ms << " pinned=" << result.pinned_bytes
            << " arena=" << result.arena_bytes << " ring=" << result.ring_bytes << " scratch=" << result.scratch_bytes
            << " noise_pairs=" << request.step_noise_video.size()
            << " generation_bytes=" << (request.video.size() + request.audio.size()) * sizeof(float) << '\n';''')
    marker = '  const auto code = real_copy(dst, src, bytes, kind, stream);'
    text = replace(text, marker, r'''  if (target == "transfer" && !fired && stage == "dit" && kind == cudaMemcpyHostToDevice && ++launches == 40) {
    fired = true;
    std::cerr << "injected DiT H2D failure after 39 accepted transfers\n";
    return cudaErrorInvalidValue;
  }
''' + marker)
    src.write_text(text)


if sys.argv[1] == 'observe':
    template = old / 'observe.py'
    script = replace(template.read_text(), 'objects = [', 'extend(src)\nobjects = [')
    exec(compile(script, str(template), 'exec'), {'__file__': str(template), 'extend': extend})
elif sys.argv[1] == 'profile':
    text = Path('source/scripts/profile_mem.py').read_text()
    marker = '    for k in set(live_io) | set(dead_io):'
    text = replace(text, marker, '''    writes = live_io.get("write_bytes", 0) + dead_io.get("write_bytes", 0)
    if writes > peak_io.get("write_bytes", 0):
        acc["write_peak"] = {"live": {pid: last_io.get(pid, {}).get("write_bytes", 0) for pid in live},
                             "dead": dead_io.get("write_bytes", 0)}
''' + marker)
    marker = '            "run_index": run_index,'
    text = replace(text, marker, '''            "io_bytes": {"root": proc.pid, "parents": acc["parent"], "last_by_pid": acc["last_io"],
                         "at_write_peak": acc.get("write_peak"),
                         "tree_peak": pio, "wait4_read": fs_in, "wait4_write": fs_out,
                         "cgroup_read": cg_rb, "cgroup_write": cg_wb},
''' + marker)
    (tmp / 'profile_mem.py').write_text(text)
    text = replace((old / 'full.sh').read_text(), 'source/scripts/profile_mem.py', 'tmp/profile_mem.py')
    text = replace(text, 'here=$(dirname "$0")', 'here=source/docs/volta/ref2va/evidence/phase-3b.3-8b')
    (tmp / 'full.sh').write_text(text)
