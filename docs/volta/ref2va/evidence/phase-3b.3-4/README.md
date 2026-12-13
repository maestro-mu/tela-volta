# Phase 3B.3-4 の証拠と再現手順

2026-12-13 JST。対象は `51c7ede` → `e9ae94e`。測定対象、主張の範囲と残件は[報告書](../../phase-3b.3-4-report.md)を参照。検証スクリプト、ログ、比較結果と hash を保存し、モデル、画像、動画、音声、テンソルは含めていない。検証用の Python は `assert` を使うため、最適化を無効にした通常の `python3` で実行する。

| 何を確認するか | 記録 |
| --- | --- |
| 本家との対応 | [開始時の remote](remote.txt)、[14件の履歴](revisions.txt)、[patch ID、blob、SHA-256](integration.json)、[変更一覧](changed-files.txt)、[統合前](conflicts-before.txt)と[統合後](merge-tree.txt)の競合 |
| コンパイルと依存 | [環境](environment.log)、[主要コマンド](commands.json)、[SM70](build.log)、[modern](modern.log)、[テストなしの構成](no-tests.log)、[強制リンクの失敗](expected-link-failure.log) |
| CPU とテストの検出力 | [期待値修正前](cpu-initial.log)、[修正後](cpu.log)、[故意に領域を過少にした場合](probe.log)、[本家 L0 と同じコンパイル条件での再ビルド](oracle-build.log) |
| V100 | [実行順・排他](gpu.log)、[従来7件](l0.log)、[前処理13ケース](conv-full.log)、[最終8件](l0-all.log)、[再試験の排他](ctest-gpu.log) |
| 前処理 small | [通常](conv-small.log)、[memcheck](memcheck.log)、[initcheck](initcheck.log)、[synccheck](synccheck.log)、[racecheck](racecheck.log) |
| spill | [SM70](spills.json)、[前処理の内訳](prep-spills.log)、[modern](modern-spills.json)、[読取確認](coverage.log) |
| 回帰 | [製品・試験バイナリ](identity.json)、[保存済み全尺の再照合](history.json)、[今回の短尺](short.json)、[復号](decode.log) |
| 次 Phase の設計 | [モデルの header と層別の静的見積もり](shapes.json)。Encoder の実行結果は含まない |

## Git と静的検査

fork のルートで実行する。本家の Git オブジェクトがなければ[台帳](../../upstream-integration.md)の固定 SHA を fetch する。`merge-tree` は両端とも既存10件の競合で終了1を期待する。旧識別子の検索は該当なしで終了1。`style_scan` は `--diff` を使わず、規則該当数と重複候補の表示を区別した。

```bash
e=docs/volta/ref2va/evidence/phase-3b.3-4
python3 "$e/integration.py" | cmp - "$e/integration.json"
git diff --check 51c7ede HEAD
git grep -nE 'moments_bytes|finalize_moments|finalize_moments_kernel|out_moments|out_groups|EmitMoments|has_stats|emit_next_stats' e9ae94e -- native/
git merge-tree --write-tree --messages 51c7ede 86971e1
git merge-tree --write-tree --messages e9ae94e 86971e1
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict
```

## sweet でのビルド

実測場所は `~/tela-phase3b3-4`。再現時には sweet のホーム直下の空の別ディレクトリを選び、既存結果を保持する。保存済みの `~/tela-phase3b3-3` の source、build-sm70、実測バイナリ、許可済み fixture と出力を読み取り専用で参照する。[前回の証拠](../phase-3b.3-3/) の manifest、provenance、比較 JSON と `decode.cpp` はリポジトリ内と同じ相対パスへ置く。このディレクトリの Python と shell を作業先の直下に置く。`source/` にはまず `git archive 51c7ede native scripts` の内容を展開する。固定依存は [SM70 手順](../../../../SM70.md)に従い revision と作業ツリーを確認する。

```bash
set -euo pipefail
mkdir -p tmp logs
export TMPDIR="$PWD/tmp" PATH="/usr/local/cuda-12.9/bin:$PATH"
configure_sm70() {
  cmake -S source/native -B build-sm70 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
  -DTELA_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat" \
  -DTELA_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass" \
  -DTELA_TESTS=ON \
  -DTELA_WARNINGS_AS_ERRORS=OFF
}
configure_sm70
cmake --build build-sm70 --parallel 4 --target tela-cli tela test_volta_ref2va_request
mv build-sm70 pre-build
```

次に `git archive e9ae94e native scripts` を同じ `source/` に展開する。この区間に削除ファイルはない。前後で絶対パスを変えずに別々にビルドする。以下は最終状態を直接再現する手順で、途中の期待値修正と試験オプションの修正は [rebuild.log](rebuild.log) と [oracle-build.log](oracle-build.log) に記録した。

```bash
configure_sm70
cmake --build build-sm70 --parallel 4 --target tela-cli tela test_volta_ref2va_request test_volta_video_plan test_kernels_conv_prepare \
  test_volta_contract test_text_precision test_text_states test_layout_regroup test_model_modulation \
  test_engine_pack test_engine_request test_engine_cache test_model_blob_store test_engine_geometry \
  test_volta_{a16,text,video_ops,component,ref2va,trajectory,integration}
ctest --test-dir build-sm70 --output-on-failure -L cpu --no-tests=error
bash probe.sh
python3 identity.py > logs/identity.json
python3 shapes.py > logs/shapes.json
python3 regression.py history > logs/history.json
```

`probe.sh` は既存 decode と両ビルドのライブラリをリンクし、後半で統計の端数を切り捨てる変更を `tmp/` のコピーだけに適用する。`identity.py` の強制リンクは未解決4関数の確認用。前回の絶対パスで作った成果物と今回の同一パスでの比較を分ける。`TELA_TESTS=OFF` も別ディレクトリ `no-tests` へ構成し、`compile_commands.json` の各 output と command をテスト有効時と比較した。テスト無効構成ではビルドを実行していない。

```bash
cmake -S source/native -B modern -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_ARCHITECTURES='75-real;86-real' \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
  -DTELA_TESTS=ON \
  -DTELA_WARNINGS_AS_ERRORS=ON
ninja -C modern -t targets all | grep -E '/(video_vae_encode.cpp|kernels_conv_(convolve|prepare).cpp|kernels/conv/(convolve|prepare).cu).o:' | cut -d: -f1 > modern-objects
test "$(wc -l < modern-objects)" -eq 5
cmake --build modern --parallel 2 --target $(cat modern-objects)
python3 source/scripts/check_spills.py build-sm70 --strict-hot --jobs 4 --json logs/spills.json
python3 source/scripts/check_spills.py modern --strict-hot --jobs 2 --json logs/modern-spills.json
python3 coverage.py
```

`coverage.py` は全対象で resource と SASS のキーを突き合わせる。`l2.cu.o` はホスト関数だけで、ELF の SM70 と空のコード領域を別途確認する。modern は指定5オブジェクトのみ。実行は SM70 に限る。

## GPU 実行

重いビルド終了後に実施する。`gpu.py` は既存の `/tmp/tela-volta-phase2a.lock` を取得し、queue 数、health と非私的な GPU 稼働情報を確認する。ロック失敗、他の利用、検査不能時は実行しない。1回目は既存7件、前処理、sanitizer、固定 Request の短尺、Native 復号、保存ファイルとの照合を行う。2回目は最終 CTest 一式。skip は合格に含めない。

```bash
python3 gpu.py | tee logs/gpu.log
python3 gpu.py --l0 | tee logs/ctest-gpu.log
```

1回目は `d608126` で実行した。`e9ae94e` で前処理試験の CXX に本家と同じ `-fno-fast-math -ffp-contract=off`、CTest に `SKIP_RETURN_CODE 77` を設定した。再ビルド前後の試験バイナリの SHA-256 は一致した。最終状態で CPU、L0 全件、製品バイナリの同一性と spill 読取を再検査した。全尺の今回の処理は保存済み出力の再照合に限る。
