# Phase 4C.2C　独立 SM70 Spark-H3 の再現

[報告書](../../phase-4c.2c-report.md) ・ [Dense 実装](../../../../../native/src/kernels/attn/compat/) ・ [4C.1 Oracle](../phase-4c.1/oracle.py) ・ [4C.2B の取得手順](../phase-4c.2b/README.md)

## 保存結果だけの照合

リポジトリ内のこのディレクトリで `python3 -B verify.py` を実行する。Python 3.10 以上の標準ライブラリを使う。[verify.py](verify.py) はソース SHA、全ケースの出力担当、policy、許容誤差、旧映像統計、計時、SASS、spill、counter、Sanitizer を照合する。[実行ログ](audit.log)。集計値の再構成と、元データからの数値再計算は別作業である。

- [cases.json](cases.json)、[controls.json](controls.json)、[pair.json](pair.json) に shape、モード、各 head の Q/K/KS の非ゼロ指数の**行数**と V 指数を記録した。実モデルはファイル名に対応する step-block-head で識別し、独立実行時のローカル head 番号は 0。実際の出力担当と変換損失は [diagnostics.csv](diagnostics.csv) を参照。
- [numeric.csv](numeric.csv)、[controls.csv](controls.csv)、[pair.csv](pair.csv) は単発の実行記録。[policy.csv](policy.csv) は [jobs.py](jobs.py) の事前期待値との比較用。[faults.csv](faults.csv) は統合の前後に限定した異常注入。性能比較には [bench.csv](bench.csv)、[accepted.csv](accepted.csv)、[timed.csv](timed.csv) のみ使う。
- `*-error.csv` は同一 head、同一 modality の抽出行を連結した相対 L2、cosine、最大絶対差、参照ピーク、自然対数 LSE 最大絶対差。空欄は未定義。`GPU_vs_C` が主比較。`GPU_strata` のうち純映像・混合映像だけを追加で数える。`observe` は近似や変換の計測。`*-coverage.csv` は全行の有限性、旧出力とのビット比較、padding 非書込みの件数。`*-rounding.csv` は [4C.2B の P16 分解](../phase-4c.2b/rounding.py) と同じ二乗和。各群で ref の合計を分母にする。
- [real-quality.csv](real-quality.csv) は FP64 の Mask-only、Spark を Dense と比較したもの。selected は Dense の選択キー確率質量。[numeric.json](numeric.json)、[quality.json](quality.json)、[performance.csv](performance.csv) を `verify.py --write` で再集計できる。

## 実機の用意

sweet の通常ユーザーで実行する。入力は前回の承認済み単体試験の保存先に限定する。PREV 以下の `data` には 4C.2B 合成入力と各モードの `.S.out`、`.S.lse`、`private` には 36 組の `.fp32`、`.i32`、`.rows.npy`、`tests70` には前回の SM70 Release 回帰ビルドが必要。取得版 [observe.cpp](../phase-4c.2b/observe.cpp) の保存結果を再使用した。実モデルや映像の再生成は行わない。生データは sweet 内に限定。合成試験と再計算の一時領域は今回約 54 GiB。ディスク、RAM、使用中のジョブを確認し、RAM 上の /tmp は共通 lock のみに使う。

```bash
set -euo pipefail
umask 077
repo=/path/to/tela-volta
export PREV=/path/to/retained-phase-4c2b
phase=docs/volta/optimization/evidence
here=$repo/$phase/phase-4c.2c
work=$(mktemp -d "$HOME/tela-phase4c2c.XXXXXXXX")
cd "$work"
df -h .
free -h
mkdir source tmp data
git -C "$repo" -c core.autocrlf=false archive eda0e6b020d75bfccc6d31ce266ce5380551b147 | tar xf - -C source
cp "$here/"{*.py,*.sh,*.cu,*.cuh,sources.sha256} .
export E=$PWD/source/$phase
export PYTHONPATH=$E/phase-4c.1:$E/phase-4c.2b
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c sources.sha256
python3 "$E/phase-4c.1/test_oracle.py" >oracle.log 2>&1
python3 "$E/phase-4c.2b/test_summary.py" >summary.log 2>&1
ctest --test-dir "$PREV/tests70" --no-tests=error -L cpu --output-on-failure >cpu.log
(cd source && python3 scripts/perf_lint.py --strict >../perf.log && python3 scripts/style_scan.py . --include-tests --strict >../style.log)
python3 -u fixtures_scaled.py >fixtures.log
python3 jobs.py
python3 controls.py
python3 pair.py
bash build.sh "$PWD/source" >build.log 2>&1
bash build.sh "$PWD/source" faults >faults-build.log 2>&1
```

Python 3.14.4、NumPy 2.3.5。CUDA 12.9.86、GCC 14.3、1Cat `d02a050666497ba88c9c048f656f46ae544fc170`、CUTLASS `da5e086dab31d63815acafdac9a9c5893b1c69e2`。既設の `$HOME/tela-phase2c-1cat` と `$HOME/tela-phase2c-cutlass` を [build.sh](build.sh) が固定照合する。各ビルドは単一翻訳単位、SM70 のみ。[share.py](share.py) が Git blob を固定して Dense と前回のホスト処理を抽出する。生成した shared.inc、バイナリは登録しない。[BUSL-1.1](../../../../../LICENSE) と [第三者 notice](../../../../../THIRD_PARTY_NOTICES.txt) に従う。

## 実行と数値比較

```bash
for group in policy numeric controls pair bench accepted timed sanitize faults regression; do
  bash gpu.sh "$group" >"$group.log" 2>&1
done
python3 jobs.py check >policy-check.log
grep -E 'Test +#|100% tests|Passed|Test command|Test timeout|^before|^end |^after |MiB|no experiment process' regression.log | cut -c1-240 >focused.log
python3 -u compare_scaled.py real >real.log
python3 -u compare_scaled.py synth >synth.log
python3 -u compare_scaled.py controls >controls-compare.log
python3 -u compare_scaled.py pair >pair-compare.log
python3 diagnostics.py
```

[gpu.sh](gpu.sh) が `/tmp/tela-volta-phase2a.lock` を試験開始前から終了後の解放確認まで保持する。競合時には中止する。ビルドや別 GPU 作業との並行実行を避ける。[l0.cu](l0.cu) の標準入力は `case mode policy action repeats`。既知の生成済み fixture 専用。入力の fp は FP32 [3,R,H,128]、kv64 は FP64 [2,H,W,128]、bias64 は FP64 [H,W]、W はタイル数を 16 に切り上げた値。expected は Q/K [R,H]、V [H]、KS [H,W] の int32 連結。カーネルの指数は実測ピークで決定し、expected の数値を復元には使わない。入力は ID と補集合を [4C.2B Map](../phase-4c.2b/l0.cu) で検査する。dump は実際の half と指数、担当 CTA 数を保存する。

反復計測は有限な合成入力に限る。validate は不正な入力要素を 0 に置換して状態を記録するので、非有限試験は単発で再読込みする。retry は同一割当のまま不正入力と指数ヒントを正常値へ交換し、V 補正ありからなしへ戻す試験。新たに補正が必要になる別形状への再計画はこの harness の対象外。異常系の入力変更や status を性能測定に混ぜない。

## 限定 Nsight Compute と保存

[profile_inputs.sh](profile_inputs.sh) でバイナリ、依存、Nsight Compute 2025.2.1、合成入力の所有者・権限・ハッシュを確認する。今回の [実行ファイル](provenance.log) は `0e90db62c18cb14614e3361e6a98a565b29aa82bad1041f4a8f2f54c5781dc78`。再ビルド時はソース、入力、依存、安全性を再確認して検証した SHA を指定する。[counters.sh](counters.sh) は専用 TMPDIR と既存 lock を使用し、sudo の対象を既設 ncu と検証済み l0 の合成入力に限る。クロック変更なし、cache-control all、kernel replay。強制形状 54 CTA を先に確認する。権限を変更しない。取得不能の場合は欠測として扱い、完全な監査は通さない。

```bash
bash profile_inputs.sh >provenance.log
cat provenance.log
sha256sum -c synthetic.sha256
# After inspecting these results and validating the new build:
export BENCH_SHA256=$(awk '$2=="l0" && length($1)==64 {print $1}' build.log)
bash gpu.sh counters >counters.log 2>&1
python3 extract.py
bash gpu.sh final >final.log 2>&1
python3 -B verify.py --write
python3 -B verify.py >audit.log
python3 collect.py
```

[collect.py](collect.py) で必要な表とログを許可リストで選び、作業パス、アドレス、常駐プロセス名を除く。export 以外の実験ファイルは転送しない。ソースと表をリポジトリ内で照合して audit.log を再出力する。全生データ、raw trace、モデル、latent、生成媒体、行別指数を登録しない。
