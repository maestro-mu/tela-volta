#!/usr/bin/env bash
# Instrument a copy of one translation unit and relink separately from both production binaries.
set -euo pipefail
umask 077
source source/docs/volta/ref2va/evidence/phase-3b.3-7.1/env.sh
python3 - <<'PY'
from pathlib import Path
text = Path('source/native/src/models/h3/dit_fp32.cpp').read_text()
text = '#include <cstdio>\n' + text + r'''
static double probe_time = 0;
static int probes = 0;
extern "C" tela::os::HostMemInfo __real__ZN4tela2os13host_mem_infoEv() noexcept;
extern "C" tela::os::HostMemInfo __wrap__ZN4tela2os13host_mem_infoEv() noexcept {
  using C = std::chrono::steady_clock;
  auto tick = C::now();
  auto result = __real__ZN4tela2os13host_mem_infoEv();
  probe_time += std::chrono::duration<double, std::milli>(C::now()-tick).count();
  ++probes;
  return result;
}
'''
text = text.replace('static double probe_time = 0;\nstatic int probes = 0;', '')
text = 'static double probe_time = 0;\nstatic int probes = 0;\n' + text
key = '  const auto begin = Clock::now();'
assert text.count(key) == 1
text = text.replace(key, key + r'''
  double prior = 0;
  probes = 0;
  probe_time = 0;
  const auto tick = [&](const char* label) {
    double now = std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
    std::fprintf(stderr,"timing %s ms=%.3f host_info_calls=%d host_info_ms=%.3f\n", label, now-prior, probes, probe_time);
    prior = now;
    probes = 0;
    probe_time = 0;
  };''')
for key, label in [('const auto setup = Clock::now();','file'),('w.formats = checkpoint::stored_formats(*file, linears);','formats'),
                   ('plan_dit_residency(*model, options, blocks, slots.peak(), result);','plan'),
                   ('slots.place_into(model->arena, 0);','arena'),
                   ('else load_refiner(l, w, linears);','fixed_refiner'),
                   ('place_blocks(*model, l, linears, blocks, options.source, steps);','blocks'),
                   ('finish.sync();','upload')]:
    assert text.count(key) == 1
    text = text.replace(key,key+'\n  tick("'+label+'");')
grow = 'model->heap.grow(result.weight_bytes);'
assert text.count(grow) in (1, 2)
text = text.replace(grow, '{ ' + grow + ' tick("grow"); }')
Path("tmp/timing.cpp").write_text(text)
PY
(
  cd "$b"
  args=$(sed -n 's/^CXX_.* = //p' CMakeFiles/tela_volta_dit.dir/flags.make)
  ccache g++-14 $args -c ../tmp/timing.cpp -o timing.o
  link=$(sed -E 's@-Wl,--dependency-file=[^ ]+@@;s@ -o tela @ timing.o -Wl,--wrap=_ZN4tela2os13host_mem_infoEv -o timing @' CMakeFiles/tela-cli.dir/link.txt)
  eval "$link"
)
sha256sum base/tela "$b/tela" "$b/timing"
for run in base1 timing1 final1 final2 timing2 base2; do
  case "$run" in
    base*) exe=base/tela ;;
    final*) exe=$b/tela ;;
    timing*) exe=$b/timing ;;
  esac
  out="run/timing-$run.mp4"
  test ! -e "$out"
  python3 locked.py "$exe" "${common[@]}" "${ref[@]}" "${short[@]}" -o "$out" >"logs/timing-$run.log" 2>&1
  cmp "$out" run/lcm-cli.mp4
  sha256sum "$out"
  grep -E '^timing |^\[tela:perf\] pack|^exit |^idle ' "logs/timing-$run.log"
done
