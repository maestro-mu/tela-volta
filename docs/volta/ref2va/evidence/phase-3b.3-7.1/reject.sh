#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
reject() {
  local name=$1 pattern=$2
  shift 2
  local path=run/rejected-$name.safetensors
  case $name in raw|steps|sigma) path=run/rejected-$name.mp4 ;; esac
  if "$b/tela" render --checkpoint "$checkpoint" --models "$models" --spark off --reuse off --lora none --cuda-graph off \
      "$@" -o "$path" > "tmp/$name.log" 2>&1; then exit 1; fi
  test ! -e "$path"
  echo "$name"
  grep -iE -- "$pattern" "tmp/$name.log" | tail -1
}
saved=(--request run/res1/request.safetensors)
reject conflict 'conflicts with saved request' "${saved[@]}" --sampler lcm
reject reverse 'conflicts with saved request' --request "$prior/short-cli/request.safetensors" --sampler res_multistep
reject graph 'cuda-graph off' "${saved[@]}" --cuda-graph on
reject auto 'cuda-graph off' "${saved[@]}" --cuda-graph auto
for name in euler res_2s dpmpp_2m; do
  reject "$name" 'supported samplers' "${saved[@]}" --sampler "$name"
done
reject raw 'cuda-graph off' --sampler res_multistep --cuda-graph on "${ref[@]}" "${short[@]}"
reject steps '1000 steps' --sampler res_multistep --steps 1001 "${toy[@]}" "${short[@]}"
reject sigma 'full sigma' --sampler res_multistep --knots 1,0.5 "${toy[@]}" "${short[@]}"
