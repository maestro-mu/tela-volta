#!/usr/bin/env bash
# Run from a fresh validation directory with the archived evidence under source/.
set -euo pipefail
umask 077
here=$(dirname "$0")
prev=$here/../phase-3b.3-8b
front=$here/../phase-3b.3-8c-front
back=$here/../phase-3b.3-8c-back
source "$here/../phase-3b.3-7.1/env.sh"
case "$1" in
  prepare)
    cp "$front/views.tsv" logs/old.tsv
    ln -s "$HOME/tela-phase3b3-8c-front/run/views-old" run/
    # Only the private scratch copies of historical probes use the new object paths.
    sed -i 's/tela_volta_pipeline.dir/tela_h3_pipeline.dir/' "$prev/observe.py"
    sed -i 's/tela_volta_dit.dir/tela_h3_dit.dir/' "$front/views.sh"
    python3 "$back/observe.py" >logs/observe.log
    python3 source/scripts/check_spills.py "$b" --strict-hot --jobs 3 --json logs/spills.json >logs/spills.log 2>&1
    tail -6 logs/spills.log
    ;;
  installed)
    root=$PWD
    mkdir install-test
    cp "$b/test_volta_ref2va_api" install/bin/
    mv "$b" tmp/hidden-build
    trap 'cd "$root"; mv tmp/hidden-build "$b"; mv tmp/hidden-assets source/native/assets; mv tmp/hidden-presets source/native/presets; rm install/bin/test_volta_ref2va_api' EXIT
    mv source/native/assets tmp/hidden-assets
    mv source/native/presets tmp/hidden-presets
    cd install-test
    export LD_LIBRARY_PATH="$root/install/lib"
    ldd -r ../install/bin/test_volta_ref2va_api | grep -F "libtela.so => $root/install/lib/libtela.so"
    for name in cli api; do
      if [[ $name == cli ]]; then
        cmd=(../install/bin/tela "${common[@]}" "${ref[@]}" "${short[@]}" -o)
      else
        cmd=(../install/bin/test_volta_ref2va_api "${api[@]:1}" short)
      fi
      python3 ../locked.py "${cmd[@]}" "$name.mp4"
      cmp "$name.mp4" ../run/lcm-cli.mp4
      sha256sum "$name.mp4"
    done
    ;;
  qwen)
    ln -s "$HOME/tela-phase3b3-8c-back/run/qwen-after" run/qwen-before
    cp "$back/logs/qwen-after.sha256" logs/qwen-before.sha256
    # Reuse the actual diagnostic CLI link list, including CUDA, from this build.
    sed -e "s|^here=.*|here=$back|" -e '/^source <(/c\
source <(sed -n "/^cuda=/,/^libs=(/{ /^libs=(/!p; }" "$e/build.sh")\
read -ra libs < <(sed -E "s/.* -o tela-volta-text //; s@ libtela_@ build-sm70/libtela_@g" build-sm70/CMakeFiles/tela-volta-text.dir/link.txt)' \
      "$back/qwen.sh" >tmp/qwen.sh
    bash tmp/qwen.sh after >logs/qwen-after.log 2>&1
    ;;
  short|saved|views|sanitizer) bash "$back/gates.sh" "$1" ;;
  full|transfer) bash "$front/gates.sh" "$1" ;;
  core|api|cancel|memcheck) bash "$prev/gates.sh" "$1" ;;
  trajectory) bash "$front/trajectory.sh" final ;;
  repeat)
    python3 locked.py "$b/test_volta_trajectory_repeat" "$checkpoint" \
      "$HOME/tela-phase3a/build-phase3a/safety-fixture" run/repeat
    ;;
  *) exit 2 ;;
esac
