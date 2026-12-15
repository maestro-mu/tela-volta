set -euo pipefail
test "$(readlink /proc/$$/fd/9)" = /tmp/tela-volta-phase2a.lock
flock -n 9
mkdir -p run-final
models=$MODELS
checkpoint=$CHECKPOINT
fixture=$FIXTURE
prior=$PRIOR
knots=1,0.9882352948188782,0.9729729890823364,0.9523809552192688,0.9230769276618958,0.8780487775802612,0.800000011920929,0.6315789222717285,0
IFS= read -r -d '' prompt < "$fixture/prompt.txt" || :
export OMP_NUM_THREADS=4
common=(render --checkpoint "$checkpoint" --models "$models" --sampler lcm --knots "$knots" --cfg 1 --shift 12/3
        --reuse off --audio generate --lora none --quant dit=int8 --quant text=int8
        --quant vae-video-dec=fp16 --cuda-graph off --encode-cache off)
ref=(--prompt "$prompt" --ref "$fixture/reference.png:320x192" --seed 703033)
toy=(--prompt "@$PWD/source/native/tests/fixtures/volta_t2va.txt" --seed 702026)
short=(--size 320x192 --frames 22)
case "$1" in
  api)
    ./build/test_volta_pipeline "$checkpoint" "$models" source/native/tests/fixtures/volta_t2va.txt run-final/pipeline "$REQUEST_INPUTS" --request-only
    ./build/test_volta_ref2va_api "$checkpoint" "$models" "$fixture/reference.png" "$fixture/prompt.txt" "$knots" short run-final/api.mp4
    cmp run-final/api.mp4 "$prior/lcm-cli.mp4"
    sha256sum run-final/api.mp4 ;;
  dense)
    for name in toy-lcm lcm short; do
      args=("${ref[@]}" --spark off)
      expected=lcm-cli
      if [[ $name == toy-lcm ]]; then args=("${toy[@]}" --spark off); expected=toy-lcm-cli; fi
      if [[ $name == short ]]; then args=("${ref[@]}" --spark on); fi
      test ! -e "run-final/$name.mp4"
      ./build/tela "${common[@]}" "${args[@]}" "${short[@]}" -o "run-final/$name.mp4"
      cmp "run-final/$name.mp4" "$prior/$expected.mp4"
      sha256sum "run-final/$name.mp4"
    done ;;
  spark)
    test ! -e run-final/spark.mp4
    ./build/tela "${common[@]}" "${ref[@]}" --spark on --spark-min-rows 1088 --size 512x352 --frames 22 -o run-final/spark.mp4
    sha256sum run-final/spark.mp4 ;;
esac
