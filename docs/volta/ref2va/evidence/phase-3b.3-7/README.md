# Phase 3B.3-7 の再現と証拠

[報告書](../../phase-3b.3-7-report.md) の実装終端は `e46ef089eabffe4f6874bd9093aa6584be7a0825`。通常版 CLI / 共有ライブラリは [identity.log](identity.log)、計測・中断専用の再リンク版は [observe.log](observe.log) に記録した。比較したモデルと入力は [inputs.log](inputs.log) に限定する。出力媒体、私的なファイル、巨大な比較用配列は Git に含めていない。

## Git の記録のみで照合する

実装終端と同じ native ソースを持つこの文書の commit で、次をリポジトリ直下から実行する。`verify.py` は保存した SHA-256 と JSON、ログ間の整合性を検査する。GPU の再実行も品質の自動判定も行わない。

```bash
e=docs/volta/ref2va/evidence/phase-3b.3-7
sha256sum -c "$e/source.sha256"
python3 "$e/verify.py"
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict
git diff --check 8de1848 HEAD
```

## 実機での再現

sweet の既存 CUDA 12.9、GCC 14、既存モデル、[固定外部依存](../../../../SM70.md#build)と過去の検証用ディレクトリを使用する。専用の新しいディスク領域に `source`、`tmp`、`logs`、`run`、`base` を作る。実測ディレクトリは `~/tela-phase3b3-7`。保存済みの出力へ上書きしない。`NEW` には再現用の空ディレクトリの絶対パスを指定する。作業者のリポジトリからの最終版の展開例を示す。

```bash
git archive HEAD native scripts LICENSE THIRD_PARTY_NOTICES.txt docs/volta/ref2va/evidence |
  ssh sweet "cd '$NEW/source' && umask 077 && tar xf -"
```

実測では同じパスへ最初に `8de1848` を展開し、[checks.sh](checks.sh) の最初の configure と同じ指定で `tela-cli tela test_volta_ref2va_request` を build、3ファイルを `base/` にコピーした。次に `1a88782` で通常入口とステージ計測を試し、最後に実装終端のソースを同期した。各回の CMake build は最大4並列、GPU 実行と並行させない。GPU コマンドはすべて [既存ラッパー](../phase-3b.3-5/locked.py) 内で実行した。同じホストの `/tmp/tela-volta-phase2a.lock` と、開始・終了時の GPU 使用率、常駐量、サービスの待ち数と health を検査する。

以下のシェルは sweet の再現用ディレクトリ直下の Bash。プログラムは `source/` を参照し、検証スクリプトは本ディレクトリの版を使用する。古い版ではスクリプトだけ先に配置する。シェルの配列、モデル・fixture パスと9個の knots は [env.sh](env.sh) にある。ビルドディレクトリは `build-sm70`。再リンクには Unix Makefiles の `link.txt` が必要。

```bash
set -euo pipefail
umask 077
source source/docs/volta/ref2va/evidence/phase-3b.3-7/env.sh
cp "$e/../phase-3b.3-5/locked.py" .
sha256sum -c "$e/inputs.log"
ln -s "$checkpoint" run/alias.safetensors
bash "$e/before.sh" >logs/before.log 2>&1
```

- 起点の拒否と競合の再現後、`1a88782` の `tela-cli tela test_volta_ref2va_api test_volta_ref2va_request` を同じ指定で build した。短尺の通常 CLI / C API、同一 engine での lifecycle を試し、下記の計測を行った。[initial-binaries.log](initial-binaries.log) の `observed/tela` を使った2回は、ピーク報告修正前の補助測定。
- `observe.py` は Release のオブジェクトと検査用の [observe.cpp](observe.cpp) をリンクする。通常 CLI と C API のファイルは置き換えない。中間比較時は `OBSERVE=short` で既存の trace と Request 書き出しを有効にする。全尺の計測時は trace を無効にする。CUDA 起動と転送を捕捉するのは `cancel/libtela.so` だけ。
- 最終版だけで試す場合は、次の修正前の手順と `rebuild.sh` の旧版比較を省ける。最終版の `checks.sh`、`observe.py`、`short.sh` を実行し、[rebuild.sh](rebuild.sh) 内の通常 CLI / C API 短尺を `run/final-cli.mp4`、`run/final-api.mp4` に出力する。

```bash
# 1a88782
python3 "$e/observe.py" >logs/observe.log
bash "$e/short.sh" >logs/short.log
bash "$e/profile.sh" native >logs/native.log 2>&1

# 実装終端のソースを同じ場所へ展開後
bash "$e/rebuild.sh" >logs/recheck.log 2>&1
for label in release toy toy-observed; do
  bash "$e/profile.sh" "$label" >"logs/$label.log" 2>&1
done
bash "$e/switch.sh" >logs/switch.log 2>&1
bash "$e/fixed.sh" >logs/fixed.log 2>&1
bash "$e/checks.sh"
bash "$e/gates.sh" >logs/gates.log 2>&1
bash "$e/cancel.sh" >logs/cancel.log 2>&1
bash "$e/host.sh" >logs/asan.log 2>&1
bash "$e/provenance.sh" >logs/provenance.log
for mode in media toy request; do
  OPENBLAS_NUM_THREADS=1 "$py" -B "$e/compare.py" "$mode"
done
```

[profile.sh](profile.sh) の `release` が通常版2回の主測定。`toy` は通常版 T2VA の全尺、`toy-observed` は同じ引数で latent のハッシュを取る補助実行。[switch.sh](switch.sh) は C API の短尺→全尺→短尺を同じ engine で実行し、全尺だけ Request と latent を保存する。追加 I/O があるため性能の主測定から除外した。[fixed.sh](fixed.sh) は保存済み全尺 Request を読み、-3 の保存結果と比較する。

[compare.py](compare.py) は CPU で FFmpeg の RGB24 と AAC 復号後の FP32 PCM を全長比較し、0、35、70、105、140 番の strip と70番の等倍 crop を実機の `run/` に残す。ログ末尾の空白は Git 収録時に除いた。比較対象となる媒体やテンソルのバイト列に変換は加えていない。

## 検査の読み方

- [provenance.log](provenance.log) にツールチェーン、1Cat-vLLM / CUTLASS の revision と clean 状態、実機への同期確認、ライブラリの SHA-256 を収録した。SM70 は GCC 14、CUDA 12.9、Release、CXX / CUDA とも ccache、従来どおり `TELA_WARNINGS_AS_ERRORS=OFF`。
- modern では最初に18個のオブジェクトを CMake の target として指定した。Ninja が order-only の依存先も build し、SM75 を含む設定で [既存の Attention がコンパイルエラー](modern-order-only.log) になった。ログは該当するエラーの抜粋。[modern.py](modern.py) で同じ build のコンパイルコマンドから対象のものだけを実行し、[結果と生成物の SHA-256](modern.log) を記録した。C++ は `-Werror`、Qwen CUDA は SM75 / SM86。modern 全体のビルドやリンク、実機実行の成否はこの検査からは判定しない。
- 1回の短尺内で `cancel/libtela.so` の注入は最初の1回のみ。指定した段階の CUDA 起動を5回確認した直後、または LM の host-to-device 転送を3回確認した直後に公開 `tela_cancel` を呼ぶ。通常の中断フラグと既存のエラー処理を使い、同じ engine での miss、hit の順で結果を比較する。DiT の中断だけは通常版の公開 progress callback から行う。
- CLI の失敗試験では保存済み媒体と短尺の生成物を使用した。各試験で非ゼロ終了、該当エラーメッセージ、出力ファイルが生成されないことを確認する。

通常版の全尺2回を開始した SSH セッションは途中で切断された。実機の測定プロセスと共通 lock は維持され、2回の完了、結果 JSON、終了コード0、GPU の待機状態への復帰を確認した。後続試験はその後に開始した。
