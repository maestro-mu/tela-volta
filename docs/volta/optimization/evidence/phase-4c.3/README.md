# Phase 4C.3 の検証手順

[統合報告](../../phase-4c.3-report.md) ・ [SM70 のビルドと CLI](../../../../SM70.md) ・ [4C.2F の再現手順](../phase-4c.2f/README.md) ・ [数値の受入条件](../../phase-4c.2e-restart.md)

## 公開記録を照合する

検証した製品コードは `e583fc2b49e3a54c8cd108a26c9744f92e91fc16`。`checks.log` 冒頭の `[red]` は入力の重複検査を加える前に不正な指定が通った記録。修正後は `[first]` の alias と direct permutation slots を含めて合格した。

このディレクトリで `python3 -B verify.py` を実行する。Python 3.10 以上の標準ライブラリを使う。`-O` は使わない。隣の 4C.2F の表と同じ評価対象を行単位で突き合わせ、既知の失敗 ID、policy、Cache の標本順、各時間の和、P、静的検査、回帰ログと LF 正規化 SHA-256 を確認する。`native.sha256` はリポジトリ直下からの変更ソース 40 件。LF の checkout ではルートで次も実行できる。

```sh
sha256sum -c docs/volta/optimization/evidence/phase-4c.3/native.sha256
```

- [numeric.csv](numeric.csv) は固定置換、[project.csv](project.csv) は GPU で FP64 射影を再計算した群。[dense.csv](dense.csv) は製品 Dense の再実行。各行は選んだ query の集合で、`rows` は標本行数。video は pure_video と mixed_video を含む。判定は `new` 列。`old` は過去の基準での判定。
- [numeric-policy.csv](numeric-policy.csv) と [project-policy.csv](project-policy.csv) は normal と他の policy の照合。拒否時は O と LSE の全要素が NaN、受理時は normal とビット一致を要求する。
- [controls.csv](controls.csv) は当初の k15 12 条件、Dense 6 条件、製品で表現できる tiny / unit の 4 条件。[wide.csv](wide.csv) の current は同一 operand、fixed は GPU logit 固定参照。[extra.csv](extra.csv) では製品での直接照合 8 件と、独立版の人工 mask 専用 6 件を区別する。独立版の追加 14 条件と tiny / unit 6 条件は再実行後に 4C.2F と `cmp` した。
- [samples.csv](samples.csv) は最終ビルド。[samples-before.csv](samples-before.csv) は入力の重なり検査を追加する前の同じ測定。各 mode は 4 回予熱後の 44 回。hit=0 は再計算、1 は直接読出し。`load_ms` ～ `store_ms` は CUDA Event の連続 7 区間、`total_ms` は両端。`host_ms` は呼出しから最終 Event 同期まで、`status_ms` は別途実行した status 回収。入力のファイル読込みと fixture upload は除外する。
- [checks.log](checks.log) には前述の再現記録と修正後の合否、各実行前の GPU 状態、MP4 の SHA-256、メモリと時間を収録した。[memory.json](memory.json) は小形テスト 2 回。静的検査は [build 全体](spills.json) と [Sparse オブジェクト](sparse-spills.log)、[CPU](cpu.log)、[style と共通境界](style.log) を分離した。

## sweet で GPU を再実行する

実機は V100 PCIe 32 GB、CUDA 12.9、GCC 14、Release、`CMAKE_CUDA_ARCHITECTURES=70`、`TELA_TESTS=ON`。固定依存は [VoltaDense.cmake](../../../../../native/cmake/VoltaDense.cmake) が commit と未変更状態を検査する。作業用の非公開ディレクトリに本リビジョンを `source/` として置き、[SM70 の手順](../../../../SM70.md#build) で `source/native` から `build/` を構成する。以下の 4 ファイルを作業ディレクトリ直下にコピーする。`gpu.sh`、`smoke.sh`、`audit_gpu.py`、`controls_gpu.py` を使用する。ログ、`tmp/`、`run-final/` などの出力先は新しいディレクトリとする。

```sh
umask 077
mkdir -p logs metrics tmp
flock /tmp/tela-volta-phase2a.lock cmake --build build --parallel 4 --target \
  tela-cli tela test_volta_component test_volta_spark test_volta_integration \
  test_volta_ref2va test_volta_trajectory test_volta_pipeline test_volta_ref2va_api \
  test_text_precision test_text_states test_engine_cache test_engine_geometry \
  test_sampler_oracle test_engine_pack test_engine_request test_volta_contract \
  test_layout_regroup test_model_blob_store test_model_modulation test_volta_vision_tokens \
  test_volta_video_plan
ctest --test-dir build -L cpu --no-tests=error --output-on-failure
(cd source && python3 scripts/style_scan.py . --include-tests --strict && python3 scripts/perf_lint.py --strict)
python3 source/scripts/check_spills.py build --strict-hot --arch sm_70 --jobs 4
python3 source/scripts/check_spills.py build/CMakeFiles/tela_kernels.dir/src/kernels/attn/compat/sparse.cu.o \
  --arch sm_70 --strict-all --all
```

GPU は [4C.2D の起動前検査](../phase-4c.2d/gpu.sh) と同じロック、アイドル確認、空き 30,000 MiB 以上を使う。他の利用者が動作中なら終了する。CPU・ビルドを先に済ませる。手元で既存の小形試験だけを行う場合はアイドル確認後に `flock /tmp/tela-volta-phase2a.lock ./build/test_volta_spark` で実行できる。

全群の再実行には保存済みの非公開入力が必要。`PREV,C,D,A,B,HP,R,F` は順に 4C.2B、2C、2D、2E-0、2E-0B、2E-0C、2E-1～8、2F の作業ディレクトリを環境変数に設定する。`D/env.sh` と `D/gpu.sh`、`F/public` の比較表、`F/k15` と `F/dense`、`A/references` の FP64 参照を使用する。`F/cases.json` を作業ディレクトリにもコピーする。過去の入力、参照、ダンプの再生成や新しいモデル観測は行わない。

```sh
set -e
cp "$F/cases.json" .
for task in first sanitize memory bench numeric project wide extra baseline; do
  bash gpu.sh "$task" >"logs/$task.log" 2>&1
done
```

`--replay` はテスト実行ファイル専用。標準入力の 1 行は入力ディレクトリ、mode、policy、出力 prefix の 4 語。`description` は rows、heads、sparse の整数、`fp` は保存済み 3 面 FP32。テスト側で行ごとの QKV に並べ替える。`project` と時間計測には `table` が必要。`p20` と `all` は既に置換済みの入力向け。製品 CLI は人工 mask、固定置換、全選択のテスト指定を公開しない。

短尺のみの統合試験では [8D の固定条件](../../../ref2va/evidence/phase-3b.3-8d/README.md) を使う。`MODELS`、`CHECKPOINT`、`FIXTURE`（赤いマグの prompt と静止画）、`PRIOR`（8D の短尺 MP4）、`REQUEST_INPUTS`（保存済みの小形 Request 用入力）を設定する。toy boat の prompt はリポジトリ内の `native/tests/fixtures/volta_t2va.txt`。seed は 702026 と 703033。画像・動画・音声・実モデルの配列は配布しない。

```sh
for task in dense api spark; do
  bash gpu.sh smoke "$task" >"logs/$task.log" 2>&1
done
```

`api` は `test_volta_pipeline --request-only` 相当と `test_volta_ref2va_api` の short のみ。通常の CLI と API の短尺出力は過去の同一条件とバイト比較する。Spark 短尺のハッシュは再現性の確認用で、生成品質の合格基準には用いない。
