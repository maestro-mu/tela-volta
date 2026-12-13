# Phase 3B.3-7.1 の検証記録

[報告書](../../phase-3b.3-7.1-report.md)の対象は `feature/volta-ref2va`。通常 CLI と共有ライブラリは `177e142` の製品コードを使用し、`e289a7b` までにテストを追加した。起点は `876c4d7`。比較基準は測定前の [b1a8709](criteria.md) で固定した。媒体やテンソルは sweet の専用ディレクトリ `/home/mune/tela-phase3b3-7.1/` にある。

## 手元で記録を検査する

リポジトリのルートから実行する。GPU やモデルは不要。`verify.py` は保存結果の整合性を調べる。新たな実機試験や聴感評価は行わない。

```bash
e=docs/volta/ref2va/evidence/phase-3b.3-7.1
sha256sum -c "$e/source.sha256"
python3 "$e/verify.py"
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict
git diff --check 876c4d7 HEAD
```

## sweet で再測定する

既存の固定モデルと専用の比較資産を使う。既存の結果への上書きを避け、sweet の home 直下の新しいディスク領域を選ぶ。GPU 実行にはすべて [既存ラッパー](../phase-3b.3-5/locked.py) を使った。`/tmp/tela-volta-phase2a.lock` を取得し、待ち数、health、GPU 利用率と既存クライアントの使用量を前後に検査する。重いビルドと計測を重ねない。既存のサービス、ドライバー、モデルは変更しない。

手元で `NEW` に未使用のディレクトリ名を指定して展開する。実測では起点からビルドを始め、テスト、実装、観測用スクリプトの順に同じビルド先へ同期した。再現時には起点の拒否を再検査する場合に限り、最初に `876c4d7` の native を展開し、試験用の `native/tests/volta/contract.cpp` のみ最終版に置き換える。

```bash
set -euo pipefail
ssh sweet "umask 077; mkdir '$NEW' && cd '$NEW' && mkdir source tmp logs run review base"
git archive HEAD native scripts LICENSE THIRD_PARTY_NOTICES.txt docs/volta/ref2va/evidence |
  ssh sweet "cd '$NEW/source' && umask 077 && tar xf -"
git show 876c4d7:native/src/models/h3/dit_sampler.cpp |
  ssh sweet "cd '$NEW' && umask 077 && cat >base/dit_sampler.cpp"
```

以降は sweet の新しいディレクトリ直下で実行する。通常の SM70 の手順は [SM70.md](../../../../SM70.md#build)。再リンク用に Unix Makefiles を使う。`base/tela` と `base/libtela.so` は起点を同じ構成でビルドしたファイルを使う。実測時の [起点と変更後の識別情報](build-final.log) を参照。下記は起点と最終版の両方で使える初期設定。

```bash
set -euo pipefail
umask 077
source source/docs/volta/ref2va/evidence/phase-3b.3-7.1/env.sh
cp "$e/../phase-3b.3-5/locked.py" .
sha256sum -c "$e/../phase-3b.3-7/inputs.log" > logs/inputs.log
cmake -S source/native -B "$b" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DTELA_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DTELA_WARNINGS_AS_ERRORS=OFF \
  -DTELA_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat" -DTELA_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass"
cmake --build "$b" --parallel 4 --target tela-cli tela test_volta_contract
```

起点では `cp "$b"/{tela,libtela.so} base/` を実行し、`"$b"/test_volta_contract` と `python3 locked.py base/tela "${res[@]}" "${short[@]}" "${ref[@]}" -o run/before.mp4` の拒否を確認した。検査後に最終版を展開して CMake を再構成する。起点の再測定を省略する場合、ABI 比較には sweet の実測ディレクトリの `base/{tela,libtela.so}` を複製して使える。

```bash
source source/docs/volta/ref2va/evidence/phase-3b.3-7.1/env.sh
cmake --build "$b" --parallel 4 --target tela-cli tela test_sampler_oracle test_volta_trajectory test_engine_request
python3 "$e/../phase-3b.3-7/observe.py" >logs/observe.log
bash "$e/build.sh" >logs/build-final.log 2>&1
bash "$e/provenance.sh" >logs/provenance.log
bash "$e/modern.sh" >logs/modern.log 2>&1
python3 locked.py "$b/test_volta_trajectory" >logs/trajectory.log 2>&1
bash "$e/short.sh" >logs/short.log 2>&1
python3 locked.py "$py" -B "$e/compare_steps.py" >logs/steps.log 2>&1
for group in core cli api leak; do
  bash "$e/gates.sh" "$group" >"logs/$group-suite.log" 2>&1
done
```

[short.sh](short.sh) は前回の [observe.py](../phase-3b.3-7/observe.py) と [observe.cpp](../phase-3b.3-7/observe.cpp) で再リンクした観測版を使う。`OBSERVE=short` のときだけ Request と全段の診断データを保存する。通常版の短尺とも MP4 を比較する。`run/res1/result/` で `prediction-i`、`latent-i`、`history-i` は各段の FP32、`reference-i` は GPU 上の参照。添字は0始まり。`history-7` は最後に保存した `prediction-6` である。短尺の一致と数値基準に合格した後に全尺を開始する。

```bash
for label in res lcm-full toy; do
  bash "$e/profile.sh" "$label" >"logs/$label.log" 2>&1
done
"$py" -B "$e/lcm_compare.py"
"$py" -B "$e/controls.py" prepare
for label in B E F; do
  bash "$e/additional.sh" "$label" >"logs/$label.log" 2>&1
done
"$py" -B "$e/controls.py" verify >logs/controls.log
MPLCONFIGDIR="$PWD/tmp/matplotlib" "$py" -B "$e/review.py" >logs/review.log 2>&1
```

- 主測定は `profile.sh res` の通常 CLI 2回。`profile_mem.py` のプロセス起動から終了までを比較する。`lcm-full` と `toy` は旧 MP4 との照合。実測時には通常 CLI の res 測定後に追加テストをビルドし、GPU の検査と追加生成を直列で実施した。通常版のハッシュは同じ。
- [capture.py](capture.py) が前回の観測ツールで解決したシンボルと通常版オブジェクトを使い、[計測用の別バイナリ](capture.cpp) をリンクする。B はそのままの Request、E と F だけは [controls.py](controls.py) の指定どおり既存の比較資産で入力を制御する。どの条件でも元と使用時の Request、最終 latent、圧縮前 PCM を保存し、B の MP4 が通常版と一致することを確認する。追加のファイル入出力時間は主測定に含めない。`sampler_ms` は既存の CUDA event 間の時間で、progress 通知と有限性検査、終端以外では履歴保存を含む。
- 既存実験の `~/tela-mug-sampler-20261213` のうち、承認済み入力、比較媒体、測定コード `signals.py`、`charts.py`、`listen-template.html` を再利用する。[provenance.log](provenance.log) にハッシュを記録した。今回の [review.py](review.py) は前回の [compare.py](../phase-3b.3-7/compare.py) と同じ時刻、画像・音声の復号検査を行う。Git 上のログは行末の空白を除いた。
