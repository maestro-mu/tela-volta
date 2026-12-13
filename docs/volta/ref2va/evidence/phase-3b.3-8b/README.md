# 8B 検証の再現方法

対象は sweet の既存 V100 PCIe 32 GB、CUDA 12.9、GCC 14.3。比較対象は [8A](../phase-3b.3-8a/baseline.json)、[7.1](../phase-3b.3-7.1/README.md)、[7](../phase-3b.3-7/README.md) の固定データ。生成物、モデル、ビルド成果物は Git に含めない。

## ローカルの証拠確認

このディレクトリで `python3 -B verify.py` と `sha256sum -c evidence.sha256` を実行する。前者は保存された基準、ハッシュ、ログ、試験件数、性能と資源の判定を照合する。後者はチェックサム一覧自体を除く証拠を確認する。リポジトリのルートで `sha256sum -c docs/volta/ref2va/evidence/phase-3b.3-8b/source.sha256` を実行すると、変更した native ファイルも照合できる。

## sweet の専用ディレクトリでの順序

実測ディレクトリは `~/tela-phase3b3-8b`。再実行時はディスク上の空ディレクトリを使う。既存の 7.1 と 8A のアーカイブ、固定 fixture、読み取り専用のモデル、1Cat / CUTLASS の指定 revision を使う。以下は Bash。すべての GPU 実行は [locked.py](../phase-3b.3-5/locked.py) が既存の `/tmp/tela-volta-phase2a.lock` を取得し、前後に稼働状況を検査する。ロック失敗・他ジョブ使用時は開始しない。ビルドも計測も順次実行する。

1. `umask 077`、`mkdir -p source base logs run tmp`、`export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH`。起点 21fb391 の `native scripts docs/volta/ref2va/evidence LICENSE THIRD_PARTY_NOTICES.txt` を `git archive` で `source/` へ展開する。8B の検証スクリプトも今回のディレクトリと同じ相対位置に配置し、`e=source/docs/volta/ref2va/evidence/phase-3b.3-8b` とする。起点の `native/tests/volta/contract.cpp` を `base/contract.cpp` として保存する。
2. `bash "$e/../phase-3b.3-8a/build.sh" base` を実行する。SM70 Release の警告設定は 8A と同じ。Modern Release は SM86、-O3、-Werror。固定入力13件を照合する。変更前の不具合再現は B1 の `native/tests/volta/pipeline.cpp` のみを差し替えて `bash "$e/iterate.sh" before test_volta_pipeline`。未消費 tensor の検査で失敗することを確認する。
3. 各段階の native を同じ場所へ反映する。B1 は `bash "$e/iterate.sh" b1 test_volta_pipeline test_engine_request`、B2 は `bash "$e/iterate.sh" b2 test_volta_contract`、B3 は `bash "$e/iterate.sh" b3`。各段階で通常 CLI 4本を 8A の保存媒体と cmp する。first.log は B4 の初回結線時の追加確認。B4 の確定差分は次の試験で検証する。
4. B4 の 7ef629f で以下を実行する。観測では [7 の wrapper](../phase-3b.3-7/observe.cpp) をビルドディレクトリ内にだけ展開する。[差分](observe.patch) でデコーダーの入力、タグ、転送量を追加し、[新しい呼出元](observe.py) からシンボルを解決する。通常 CLI と共有ライブラリには組み込まない。

```bash
set -euo pipefail
bash "$e/build.sh" b4
python3 "$e/observe.py" >logs/observe.log
for suite in core short api saved cancel memcheck; do
  bash "$e/gates.sh" "$suite" >"logs/$suite-suite.log" 2>&1
done
python3 "$e/boundary.py" --short >logs/check-short.json
```

短尺は診断ディレクトリ全体の diff、通常 CLI と観測実行の cmp、[8A の検査](../phase-3b.3-8a/compare.py) と short.json の一致をすべて要求する。T2VA の途中データは 7.1 の保存済み観測バイナリで同じ入力を再生する。MP4 のほか、旧 Request の tags と実行時の prompt tags、最終音声と decoder 入力も照合する。テスト用の `--wrap` では直接呼び出した `cudaMemcpy` と `cudaMemcpyAsync` の成功時に明示方向の転送バイトを累計する。ドライバ内部、外部ライブラリ内部、D2D、Unified Memory の移動は含まない。

5. [Modern の試験](modern-debug.sh) の `before` は起点のテスト本体と B4 のテスト本体をそれぞれ同じ SM86 Debug のリンク規則で検証する。次に 62acf5f を適用し、テストソースがオブジェクトよりも新しいことを確認して引数なしで実行する。SM70 の test_volta_contract と test_volta_ref2va_api も再ビルドし、前者は直接実行し、後者は locked.py を使って short を再試験する。Ninja の出力名の衝突を避けて `tela-cli` と `libtela.so` を明示する。Modern GPU は実行しない。
6. `bash "$e/audio.sh" >logs/pcm.log 2>&1` で T2VA の保存済み補正済み音声を、既存 FP32 decoder 単体で復号する。7 に保存された latent ハッシュと一致することが前提。全尺の圧縮前 PCM を照合するための再復号であり、過去に記録された生 PCM の測定値とは区別する。
7. `bash "$e/series.sh" >logs/series.log 2>&1`。通常 CLI の Ref2VA 各2回、T2VA 1回を profile_mem で検査する。cold / warm は別プロセスで、OS キャッシュは消去しない。7.1 の保存ファイルとバイト比較し、[同じ復号手順](media.py) で全141フレームの個別ハッシュ、音声末尾の padding を含む全 PCM、時刻、有限性を検査する。5枚の strip と native crop は専用領域のみに書き出す。続いて各条件1回の観測用再リンクで stage の寿命、転送、最終 latent と生 PCM を比較する。観測実行を通常 CLI の性能集計に含めない。
8. ここまでの結果を判定してから B5 のソースを反映する。削除したファイルが残らないようにする。事前の core のログを別名で保存し、以下を実行する。

```bash
bash "$e/build.sh" >logs/install-check.log 2>&1
bash "$e/modern.sh" final >logs/modern-final.log 2>&1
bash "$e/modern-debug.sh" >logs/modern-debug.log 2>&1
python3 "$e/../phase-3b.3-8a/closure.py" >logs/closure-final.json
bash "$e/gates.sh" core >logs/core-final.log 2>&1
bash "$e/smoke.sh" b5 >logs/b5.log 2>&1
bash "$e/after.sh" >logs/after.log 2>&1
```

手元で各条件の *-memory.json と *-profile.log を配置して `python3 performance.py` を実行すると performance.json と同じ集計を得られる。

再リンク前後に CLI、共有ライブラリ、static engine の SHA-256 を照合する。配布物では起点の動的 export 一覧、公開ヘッダー、C11 caller の sizeof、ライセンス、assets、presets、依存ライブラリを確認する。Modern Release の [検査スクリプト](modern.sh) は既知の警告エラーを記録して他の結果と区別し、警告を緩和しない。実行結果の解釈と未達は[報告書](../../phase-3b.3-8b-report.md)を参照。
