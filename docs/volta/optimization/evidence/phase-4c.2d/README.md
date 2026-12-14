# Phase 4C.2D の再現手順

[技術報告](../../phase-4c.2d-report.md) · [4C.1 Oracle](../phase-4c.1/oracle.py) · [保存入力と4C.2Cの試験](../phase-4c.2c/README.md)

## 保存した証拠の監査

**数値 gate は未達。** [edge の head 2](synth-attention.csv) とその再現用 [tiny](limits-check.csv) は参照出力が FP32 最小正数より小さく、相対 L2 が 1、cosine が未定義。監査はこの失敗を保持したまま整合性を検証する。全条件の合格を要求する `python3 -B verify.py --require-pass` は終了コード 1 を返す。

このディレクトリを作業場所にして `python3 -B verify.py` を実行する。Python 3.10 以上の標準ライブラリのみ使用。前回の policy と fault の CSV も参照する。テキストは LF に正規化してハッシュを照合する。実測 CSV から [results.json](results.json)、[performance.json](performance.json)、[memory.json](memory.json) を再計算する。監査結果は [audit.log](audit.log)。元の入力からの再試験は次節に分ける。

| ファイル | 内容 |
|---|---|
| [generate.cuh](generate.cuh)、[l0.cu](l0.cu) | 検証専用の統計・ルーティング・代表生成と GPU Attention。出力は FP32、LSE は自然対数 |
| [inputs.py](inputs.py)、[manifest.json](manifest.json) | 保存済み FP32 と行写像の照合、合成対照、ジョブ一覧の作成。head はファイル中のローカル番号。実モデルの case は step-block-head |
| [compare_gpu.py](compare_gpu.py)、[changed.py](changed.py) | GPU 実値を FP64 参照に渡す。*-stats.csv は生成・変換を各 head で比較。*-selection.csv の changed は選択集合が変わった query tile 数、swaps は外れた key tile 数、float_swaps は別計測の FP32 積和。mass は抽出 query、[changed.csv](changed.csv) は変化した全行 |
| *-anchor.csv、*-attention.csv | mass_error は q=a での相対質量誤差、weighted_v は元質量で割った分子の最大絶対差。operand_* は変換後。D_oracle、all_oracle、dense_oracle が同一 operand の判定。分母 0 の相対値・cosine は空欄。observe は異なる入力間の測定 |
| [dense.cu](dense.cu)、[dense.csv](dense.csv)、[real.csv](real.csv)、[policy.py](policy.py) | 既設 Dense と全選択・A・D の admission/warnings。Spark の input から result までは段階別の admission と warnings の OR。[確率丸め](probability.csv) は受理時の数学的対照。strict で未実行の処理には帰属させない |
| [regression.py](regression.py)、[regression.csv](regression.csv) | A の出力と LSE の全バイト比較、拒否時 NaN、normal/diagnostic、反復の照合。policy.csv と faults.csv は旧バイナリを再実行した対照、invalid.csv は今回の異常注入 |
| [bench.csv](bench.csv)、[bench.memory](bench.memory)、[counters.csv](counters.csv) | 2 warm-up 後の11回のみを通常性能とする。その他の CSV の時間には検証コピーや単発起動も混在。メモリはバイト、Event と host は ms。カウンタは replay 各1起動 |

## sweet 上の前提とビルド

専用のディスク上に空き 100 GiB 以上を見込む。前回の 4C.2B と 4C.2C の保存先が必要。4C.2B の private に36組の取得済み入力、tests70 に SM70 Release の静的ライブラリとテスト、4C.2C に data、source、cases.json、controls.json、pair.json、policy.jobs、l0、faults、元の検証ソース一式があること。source は 4C.2B 完了点 eda0e6b のアーカイブで、4C.2C 完了点 ffe1c98 と native と scripts は同一。固定依存は [build.sh](build.sh) で SHA と clean を検査する。新たに取得・生成するモデルや動画はない。データ、指数列、行写像、permutation と profiler 生ログを持ち出さない。

```bash
set -euo pipefail
umask 077
repo=/path/to/tela-volta
export PREV=/path/to/retained-phase-4c2b
export C=/path/to/retained-phase-4c2c
here=$repo/docs/volta/optimization/evidence/phase-4c.2d
work=$(mktemp -d "$HOME/tela-phase4c2d.XXXXXXXX")
cd "$work"
df -h .
free -h
cp "$here"/{*.py,*.sh,*.cu,*.cuh} .
source env.sh
cp "$C/cases.json" .
python3 inputs.py >inputs.log
bash build.sh "$C/source" >build.log 2>&1
bash dense.sh >dense-build.log 2>&1
bash ids.sh >ids-build.log 2>&1
python3 "$E/phase-4c.1/test_oracle.py" >oracle.log 2>&1
python3 "$E/phase-4c.2b/test_summary.py" >summary.log 2>&1
ctest --test-dir "$PREV/tests70" --no-tests=error -L cpu --output-on-failure >cpu.log
(cd "$C/source" && python3 scripts/perf_lint.py --strict && python3 scripts/style_scan.py . --include-tests --strict) >lint.log
```

CUDA 12.9.86、GCC 14.3、Python 3.14 と NumPy を使用。`share.py` が固定ソースの必要部分を private な shared.inc に取り出す。Dense は別実行ファイルに既存の compat をリンクする。build は逐次。ライセンスは [BUSL-1.1](../../../../../LICENSE) と [第三者 notice](../../../../../THIRD_PARTY_NOTICES.txt) を維持する。

## 実行と検証

```bash
for x in guard smoke numeric real dense invalid legacy old regression ids; do
  bash gpu.sh "$x" >"$x.log" 2>&1
done
python3 regression.py before >before.log
bash gpu.sh repeat >repeat.log 2>&1
python3 regression.py after >repeat-check.log
for x in bench sanitize; do bash gpu.sh "$x" >"$x.log" 2>&1; done
python3 regression.py check >check.log
python3 -u compare_gpu.py real >captures.log
python3 -u compare_gpu.py synth >synth.log
python3 changed.py
python3 policy.py
python3 limits.py prepare
bash gpu.sh limits >limits.log 2>&1
python3 limits.py check
```

[gpu.sh](gpu.sh) は共通 lock を取得し、使用率、メモリと既存 context を確認してから起動する。競合時は計測を見送る。常駐ジョブは停止しない。`l0` の各行は `case mode policy action path repeats` の順。A は CPU mask と CPU 代表、B は GPU mask、C は GPU 代表、D は両方 GPU。`all` は全選択の強制対照、`p10/p20/p50` は sink 付き。A には旧来の強制 mask も与える。D の dump は小形状の all でも統計・代表を比較用に残すが、全選択の統合は行わない。実モデル all の check は代表の生成も省略する。rank は選択まで、stats は統計単体。time の反復は有限な合成入力に限定する。非有限入力は validate が 0 にするため各試験で入力を読み直す。異常注入は専用の bad1～bad5 に隔離する。

## 限定計測と集計

通常ユーザーで [profile_inputs.sh](profile_inputs.sh) を実行し、バイナリ、依存、固定したツール、合成入力、所有者・権限を確認する。今回の [照合記録](provenance.log) と [合成入力](synthetic.sha256)。再ビルドでは確認した SHA を指定する。sudo の使用は [counters.sh](counters.sh) の専用 TMPDIR での既設 ncu のみに限定する。設定変更なし。実モデルを profiler に渡さない。

```bash
bash profile_inputs.sh >provenance.log
# 検証済みの l0 のみ
export BENCH_SHA256=54d992bddce89e775839737f718a39cdef38c3ac9be719506552b072d4347bca
bash gpu.sh counters >counters.log 2>&1
python3 extract.py
bash gpu.sh final >final.log 2>&1
bash collect.sh
mkdir -p phase-4c.2c
cp "$C"/{policy,faults}.csv phase-4c.2c/
(cd export && python3 -B verify.py --write && python3 -B verify.py >audit.log)
```

[collect.sh](collect.sh) のリスト外は登録しない。GPU 実行順による温度差、時刻、割当、コンパイラのバイナリ識別子は保存結果と異なり得る。GPU Reblock、製品でのメモリ共有、全尺生成はこの手順の対象外。
