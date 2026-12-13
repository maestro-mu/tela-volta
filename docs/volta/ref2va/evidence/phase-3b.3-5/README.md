# Phase 3B.3-5 の検査記録と再現手順

[報告書](../../phase-3b.3-5-report.md)の数値判定は **FAIL**。[verify.py](verify.py) は標準 Python だけで記録を再照合し、[verdict.json](verdict.json) と同じ出力と終了値 1 を返す。比較失敗を検出しているため、終了値 0 を期待する CI には登録していない。リポジトリ直下で次を実行できる。

```bash
e=docs/volta/ref2va/evidence/phase-3b.3-5
sha256sum -c "$e/source.sha256"
python3 "$e/verify.py"
```

## 記録の読み方

- [baseline.json](baseline.json) と [limits.json](limits.json) は候補 kernel の実行前に固定した入力、実行環境と判定式。比較基準に用いた旧 [shapes.json](../phase-3b.3-4/shapes.json)、[全尺の履歴](../phase-3b.3-4/history.json)、[固定短尺](../phase-3b.3-4/short.json) は変更していない。
- [conv-full.log](conv-full.log) は CTest の行頭番号に続く JSON を1件ずつ読む。小規模9件と全34層の shape、実際に比較した行、FP32 FMA、FP64、2種類の丸め床、最大差、status、CUDA Event 3回の昇順時間を収録。計測区間は準備後の `convolve`。最初の plan 選択の待ち時間も入り得る。[local.log](local.log) は実モデルの各 Conv に同じ入力を与えた測定で、`fp64` は生の FP64 解に対する相対 L2、`fp32_half` は順次 FP32 FMA と FP32 加算後に half にした値に対する相対 L2。プローブの時間は性能比較に使わない。
- [rgb.json](rgb.json) と [model.json](model.json) は独立に最後まで走らせた比較。`joined` は Native の左右の出力から再構成し、`reconstruction` で実際の最終出力と一致を検査。`compare.py` は不一致を記録して終了値 1 を返す。[rounding.json](rounding.json) と [bias.json](bias.json) は事後の原因調査に限る。
- [identity.json](identity.json) は開始時と現実装の両ビルド、対象 object、外部依存、再実行の照合結果。[commands.json](commands.json) は変更境界の実コンパイルコマンド。[request-comparison.json](request-comparison.json) は同一条件で参照値だけを変えた短尺結果。[timing.json](timing.json) は nvprof の1回目と2回目および別実行の温間中央値。計測単位はキーに付した。
- モデル、各層の値、画像、動画、音声、profiler の生データは Git に置かない。専用ディスク領域だけを使用する。旧 `capture-before.log` と `default-before.log` は修正前の不具合、`asan-skip.log` は起動時のスキップで、最終試験とは分けた。

## sweet 上での再現

同じ既存環境、許可済み fixture を使用する。以下の作業ディレクトリは新規のディスク領域とし、`source` に当該ツリーの `native`、`scripts`、`LICENSE`、`THIRD_PARTY_NOTICES.txt`、`docs/volta/ref2va/evidence/phase-3b.3-4/shapes.json` を置く。作業直下にも `docs/volta/ref2va/evidence/phase-3b.3-{3,4,5}` を保持する。`locked.py` は既存の `/tmp/tela-volta-phase2a.lock` を非待機で取り、ComfyUI の待ち数・既存サービスの稼働状態・GPU 使用量を確認する。不明なクライアントや競合があれば検査を開始しない。実験中のビルドと GPU 処理は直列にする。

```bash
set -euo pipefail
umask 077
mkdir tmp logs
export TMPDIR="$PWD/tmp" PATH="/usr/local/cuda-12.9/bin:$PATH"
e=docs/volta/ref2va/evidence/phase-3b.3-5
p=docs/volta/ref2va/evidence/phase-3b.3-4
cp "$e"/*.py "$e/source.sha256" .
py="$HOME/venvs/comfy-v100/bin/python"
vae="$HOME/ComfyUI/models/vae/minimax_h3_video_vae_fp16.safetensors"
python3 baseline.py > logs/baseline.json
cmp "$e/baseline.json" logs/baseline.json
cmake -S source/native -B build-sm70 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DTELA_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat" -DTELA_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass" -DTELA_TESTS=ON -DTELA_WARNINGS_AS_ERRORS=OFF
cmake --build build-sm70 --parallel 4 --target tela-cli tela test_volta_ref2va_request test_volta_video_plan test_kernels_conv_prepare test_volta_contract test_text_precision test_text_states test_layout_regroup test_model_modulation test_engine_pack test_engine_request test_engine_cache test_model_blob_store test_engine_geometry test_volta_{a16,text,video_ops,component,ref2va,trajectory,integration} test_volta_encoder_conv test_volta_video_encoder
ctest --test-dir build-sm70 --output-on-failure -L cpu --no-tests=error
cmake -S source/native -B modern -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 -DCMAKE_CUDA_ARCHITECTURES='75-real;86-real' -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DTELA_TESTS=ON -DTELA_WARNINGS_AS_ERRORS=ON
ninja -C modern -t targets all | grep -E '/(video_vae_encode.cpp|models/h3/codecs.cpp|vae_encode.cpp|kernels_conv_(convolve|prepare).cpp|kernels/conv/(convolve|prepare|packing).cu).o:' | cut -d: -f1 > modern-objects
cat modern-objects
test "$(wc -l < modern-objects)" -eq 8
cmake --build modern --parallel 2 --target $(cat modern-objects) >logs/modern.log 2>&1 || { tail -28 logs/modern.log; exit 1; }
tail logs/modern.log
python3 source/scripts/check_spills.py build-sm70 --strict-hot --jobs 4 --json logs/spills.json
python3 source/scripts/check_spills.py modern --strict-hot --jobs 2 --json logs/modern-spills.json
python3 docs/volta/ref2va/evidence/phase-3b.3-4/coverage.py > logs/coverage.log; tail -6 logs/coverage.log
```

開始時とのバイト比較には、上記のビルドより前に同じ絶対パスへ `cb5415e` の source を展開し、同じ SM70 設定で `tela-cli tela test_volta_ref2va_request` だけをビルドする。`cp -a build-sm70 pre-build` の後に [前回の probe.sh](../phase-3b.3-4/probe.sh) 冒頭の decode リンク部分だけを実行する。後半の旧 target 用変異試験は今回の検査対象外。次に候補 source へ更新し、上記の configure から再開する。比較用 GPU tensor の生成は専用 process で行い、既存サービスへ workflow を送信しない。

```bash
python3 locked.py "$py" -B compare_reference.py reference --repo source
cmp reference/limits.json "$e/limits.json"
python3 locked.py ctest --test-dir build-sm70 --output-on-failure -L l0 --no-tests=error
python3 locked.py ctest --test-dir build-sm70 --no-tests=error -V -R '^volta_encoder_shapes$'
enc=(build-sm70/test_volta_video_encoder "$vae" reference)
python3 locked.py "${enc[@]}" lifecycle
python3 locked.py "${enc[@]}" tiles
python3 locked.py "${enc[@]}" traced
python3 locked.py "${enc[@]}" rechecked
diff -qr traced rechecked
diff -qr traced/rgb traced/model
for t in memcheck initcheck synccheck racecheck; do
  python3 locked.py compute-sanitizer --error-exitcode 90 --tool "$t" build-sm70/test_volta_encoder_conv small
done
python3 locked.py compute-sanitizer --error-exitcode 90 --tool memcheck --leak-check full "${enc[@]}" lifecycle
python3 host.py
python3 locked.py env ASAN_OPTIONS=protect_shadow_gap=0 tmp/sanitized "$vae" reference lifecycle
python3 locked.py tmp/clocked "$vae" reference bench
python3 -B same-input.py
python3 locked.py tmp/local-check "$vae" reference profile | tee logs/local.log
python3 locked.py "$py" -B bias-probe.py
"$py" -B rounding.py traced/rgb logs/rounding.json
python3 locked.py python3 source/scripts/profile_mem.py --ram-cap 8G --repeat 2 --warm-max-write-mb 0 --max-swap-mb 0 --max-vram-leak-mb 0 --forbid-orphans --forbid-nonzero --poll-ms 10 --json logs/memory.json -- build-sm70/test_volta_video_encoder ~/ComfyUI/models/vae/minimax_h3_video_vae_fp16.safetensors reference bench 2>&1 | tee logs/memory.log
python3 locked.py nvprof --csv --print-gpu-trace --log-file tmp/events.csv "${enc[@]}" profile
python3 trace.py >logs/timing.json
bash "$e/request-run.sh" source build-sm70 traced/rgb/latent.f32 connection
python3 "$p/regression.py" history > logs/history.json
python3 identity.py > logs/identity.json
```

最後の比較は入力別に独立して実行する。`set -e` で片方が省略されないよう終了値を集計する。診断用の `rounding.py` は CPU での倍精度畳み込みを含む。4スレッドで実行し、GPU の時間には含めない。

```bash
failed=0
for key in rgb model; do
  "$py" -B compare.py reference "traced/$key" "logs/$key.json" || failed=1
done
exit "$failed"
```

映像確認は `connection/run` で `fixed.mp4` と `native.mp4` をそれぞれ ffmpeg で復号した。フレーム番号は0起算。`select=eq(n\,0)+eq(n\,5)+eq(n\,10)+eq(n\,16)+eq(n\,21),tile=5x1` と `select=eq(n\,10),crop=160:160:80:16` を両方に適用した。数値指標は [request-compare.py](request-compare.py) の全フレームとステレオ PCM に基づく。
